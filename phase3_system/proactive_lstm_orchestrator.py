#!/usr/bin/env python3

import argparse
import fcntl
import importlib
import json
import math
import shlex
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from phase3_system.workload_generator import (
    ACTUATION_LOCK_PATH,
    MAX_MEMORY_MIB_PER_VM as WORKLOAD_MAX_MEMORY_MIB_PER_VM,
    MIN_GUEST_AVAILABLE_RESERVE_MIB as WORKLOAD_GUEST_RESERVE_MIB,
)


VM_NAMES = ("testvm1", "testvm2", "testvm3")
POLL_INTERVAL_SECONDS = 5.0
SEQUENCE_LENGTH = 6
FORECAST_HORIZON = 2
SAFETY_MARGIN_MIB = 250.0
ALLOCATION_STEP_MIB = 64
MIN_MEMORY_MIB = 512
MAX_MEMORY_MIB = 4096
MIN_GUEST_HEADROOM_MIB = 128
MIN_HOST_AVAILABLE_RESERVE_MIB = 4096
REAL_ACTION_COOLDOWN_SECONDS = 60.0
VERIFICATION_TIMEOUT_SECONDS = 5.0
VERIFICATION_POLL_SECONDS = 0.1
POST_DECREASE_TELEMETRY_POLL_SECONDS = 0.5
MAX_TELEMETRY_AGE_SECONDS = 10.0
MAX_CUMULATIVE_INCREASE_MIB = 512
MAX_INCREASE_PER_ACTION_MIB = 256
MAX_DECREASE_PER_ACTION_MIB = 64
LOW_DEMAND_HYSTERESIS_MIB = 128
LOW_DEMAND_PREDICTIONS_REQUIRED = 3
MAX_GUEST_SWAP_USED_MIB = 64
FEATURE_NAMES = ("guest_memory_used_mib", "cpu_utilization_pct")
DEFAULT_VM_NAME = "testvm1"
_EVENT_LOG_STREAM = None


class TelemetryBaselinePending(RuntimeError):
    pass


@dataclass(frozen=True)
class BaselineAllocation:
    memory_kib: int


@dataclass(frozen=True)
class SafetyConfig:
    minimum_memory_mib: int = MIN_MEMORY_MIB
    maximum_memory_mib: int = MAX_MEMORY_MIB
    maximum_increase_mib: int = MAX_INCREASE_PER_ACTION_MIB
    maximum_decrease_mib: int = MAX_DECREASE_PER_ACTION_MIB
    cooldown_seconds: float = REAL_ACTION_COOLDOWN_SECONDS
    hysteresis_mib: int = LOW_DEMAND_HYSTERESIS_MIB
    low_demand_predictions: int = LOW_DEMAND_PREDICTIONS_REQUIRED
    guest_usage_margin_mib: int = MIN_GUEST_HEADROOM_MIB
    host_available_reserve_mib: int = MIN_HOST_AVAILABLE_RESERVE_MIB
    guest_available_reserve_mib: int = WORKLOAD_GUEST_RESERVE_MIB
    workload_memory_cap_mib: int = WORKLOAD_MAX_MEMORY_MIB_PER_VM
    maximum_swap_used_mib: int = MAX_GUEST_SWAP_USED_MIB
    prediction_safety_margin_mib: float = SAFETY_MARGIN_MIB
    allocation_step_mib: int = ALLOCATION_STEP_MIB

    def validate(self):
        integer_values = (
            self.minimum_memory_mib, self.maximum_memory_mib,
            self.maximum_increase_mib, self.maximum_decrease_mib,
            self.hysteresis_mib, self.low_demand_predictions,
            self.guest_usage_margin_mib, self.host_available_reserve_mib,
            self.guest_available_reserve_mib, self.workload_memory_cap_mib,
            self.maximum_swap_used_mib, self.allocation_step_mib,
        )
        if any(type(value) is not int or value < 0 for value in integer_values):
            raise ValueError("memory safety limits must be non-negative integers")
        if (
            self.minimum_memory_mib < MIN_MEMORY_MIB
            or self.maximum_memory_mib > MAX_MEMORY_MIB
            or self.minimum_memory_mib > self.maximum_memory_mib
            or self.minimum_memory_mib % ALLOCATION_STEP_MIB
            or self.maximum_memory_mib % ALLOCATION_STEP_MIB
        ):
            raise ValueError(
                "configured allocation bounds must be aligned 64 MiB values "
                "within the model's 512–4096 MiB limits"
            )
        if (
            self.maximum_increase_mib > MAX_INCREASE_PER_ACTION_MIB
            or self.maximum_decrease_mib > MAX_DECREASE_PER_ACTION_MIB
            or self.cooldown_seconds < REAL_ACTION_COOLDOWN_SECONDS
            or self.hysteresis_mib < LOW_DEMAND_HYSTERESIS_MIB
            or self.low_demand_predictions < LOW_DEMAND_PREDICTIONS_REQUIRED
            or self.guest_usage_margin_mib < MIN_GUEST_HEADROOM_MIB
            or self.host_available_reserve_mib
            < MIN_HOST_AVAILABLE_RESERVE_MIB
            or self.guest_available_reserve_mib
            < WORKLOAD_GUEST_RESERVE_MIB
            or self.workload_memory_cap_mib
            < WORKLOAD_MAX_MEMORY_MIB_PER_VM
            or self.maximum_swap_used_mib > MAX_GUEST_SWAP_USED_MIB
        ):
            raise ValueError(
                "configured safety values may only be more conservative than "
                "the validated controller/workload defaults"
            )
        if (
            self.maximum_increase_mib == 0
            or self.maximum_decrease_mib == 0
            or self.maximum_increase_mib % ALLOCATION_STEP_MIB
            or self.maximum_decrease_mib % ALLOCATION_STEP_MIB
            or self.low_demand_predictions == 0
        ):
            raise ValueError(
                "per-action changes and low-demand confirmation must be "
                "positive 64 MiB-aligned values"
            )
        if not math.isfinite(self.cooldown_seconds) or self.cooldown_seconds < 0:
            raise ValueError("cooldown must be a finite non-negative number")
        if (
            not math.isfinite(self.prediction_safety_margin_mib)
            or self.prediction_safety_margin_mib < 0
        ):
            raise ValueError("prediction safety margin must be non-negative")


@dataclass
class VMState:
    name: str
    domain: object = None
    history: deque = field(
        default_factory=lambda: deque(maxlen=SEQUENCE_LENGTH)
    )
    previous_cpu_snapshot: Optional[tuple] = None
    previous_monotonic_timestamp: Optional[float] = None
    actuator: object = None
    last_real_action_timestamp: Optional[float] = None
    baseline: Optional[BaselineAllocation] = None
    sample_index: int = 0
    last_sample_timestamp: Optional[str] = None
    pending_forecasts: list = field(default_factory=list)
    latest_guest_stats: Optional[dict] = None
    consecutive_low_demand_predictions: int = 0
    decreases_disabled_reason: Optional[str] = None
    verified_allocation_kib: Optional[int] = None


def _log(**fields):
    fields.setdefault(
        "timestamp",
        datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
    )
    message = " ".join(
        f"{key}={shlex.quote(str(value))}" for key, value in fields.items()
    )
    print(message, flush=True)
    if _EVENT_LOG_STREAM is not None:
        _EVENT_LOG_STREAM.write(json.dumps(fields, default=str, sort_keys=True) + "\n")
        _EVENT_LOG_STREAM.flush()


def _load_inference_module():
    phase3_dir = Path(__file__).resolve().parent
    repo_root = phase3_dir.parent
    if str(phase3_dir) not in sys.path:
        sys.path.insert(0, str(phase3_dir))

    previous_cwd = Path.cwd()
    try:
        # The validated inference module resolves its artifact paths from the
        # project root; restore the caller's working directory after loading.
        import os

        os.chdir(repo_root)
        from contextlib import redirect_stdout
        from io import StringIO

        with redirect_stdout(StringIO()):
            return importlib.import_module("live_lstm_inference")
    finally:
        os.chdir(previous_cwd)


def _validate_inference_contract(inference):
    model_config = inference.model_config
    if model_config.get("features") != list(FEATURE_NAMES):
        raise RuntimeError("LSTM feature order does not match the live contract")
    if model_config.get("sequence_length") != SEQUENCE_LENGTH:
        raise RuntimeError("LSTM sequence length does not match the live contract")
    if model_config.get("forecast_horizon") != FORECAST_HORIZON:
        raise RuntimeError("LSTM forecast horizon does not match the live contract")
    if inference.SAFETY_MARGIN_MIB != SAFETY_MARGIN_MIB:
        raise RuntimeError("LSTM safety margin differs from the approved value")
    if inference.ALLOCATION_STEP_MIB != ALLOCATION_STEP_MIB:
        raise RuntimeError("LSTM allocation step differs from the approved value")
    if inference.MIN_MEMORY_MIB != MIN_MEMORY_MIB:
        raise RuntimeError("LSTM minimum allocation differs from the approved value")
    if inference.MAX_MEMORY_MIB != MAX_MEMORY_MIB:
        raise RuntimeError("LSTM maximum allocation differs from the approved value")

    input_shape = tuple(inference.model.input_shape)
    output_shape = tuple(inference.model.output_shape)
    if (
        len(input_shape) != 3
        or input_shape[1:] != (SEQUENCE_LENGTH, len(FEATURE_NAMES))
    ):
        raise RuntimeError(f"Unexpected LSTM input shape: {input_shape}")
    if len(output_shape) != 2 or output_shape[1] != 1:
        raise RuntimeError(f"Unexpected LSTM output shape: {output_shape}")


def _finite_number(value):
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return result if math.isfinite(result) else None


def _read_domain_memory(state):
    if state.domain is None or not state.domain.isActive():
        raise RuntimeError("domain is not active")

    info = state.domain.info()
    if len(info) < 3:
        raise RuntimeError("libvirt returned incomplete domain information")

    current_kib = _finite_number(info[2])
    maximum_kib = _finite_number(info[1])
    if current_kib is None or maximum_kib is None:
        raise RuntimeError("libvirt returned invalid memory allocation values")
    if current_kib <= 0 or maximum_kib <= 0:
        raise RuntimeError("libvirt returned non-positive memory allocation values")
    if not current_kib.is_integer() or not maximum_kib.is_integer():
        raise RuntimeError("libvirt returned non-integer memory allocation values")
    if current_kib > maximum_kib:
        raise RuntimeError("libvirt current allocation exceeds the domain maximum")

    return int(current_kib), int(maximum_kib)


def _host_available_memory_mib(path="/proc/meminfo"):
    try:
        with open(path, encoding="ascii") as meminfo:
            for line in meminfo:
                if line.startswith("MemAvailable:"):
                    value = float(line.split()[1]) / 1024.0
                    if not math.isfinite(value) or value < 0:
                        raise RuntimeError("host MemAvailable is invalid")
                    return value
    except (OSError, ValueError, IndexError) as exc:
        raise RuntimeError(f"could not read host MemAvailable: {exc}") from exc
    raise RuntimeError("host /proc/meminfo does not contain MemAvailable")


def _host_memory_check(
    delta_mib, reserve_mib=MIN_HOST_AVAILABLE_RESERVE_MIB
):
    if not math.isfinite(delta_mib) or delta_mib < 0:
        return False, None, None
    available_mib = _host_available_memory_mib()
    required_mib = reserve_mib + delta_mib
    return available_mib >= required_mib, available_mib, required_mib


def _host_increase_reservation(states):
    reserved_mib = 0.0
    for state in states.values():
        if state.domain is None:
            return None
        try:
            active = state.domain.isActive()
        except Exception:
            return None
        if not active:
            continue
        if state.baseline is None or state.verified_allocation_kib is None:
            return None
        reserved_mib += max(
            0,
            state.verified_allocation_kib - state.baseline.memory_kib,
        ) / 1024.0
    return reserved_mib


def _collect_sample(state, inference):
    if state.domain is None or not state.domain.isActive():
        state.history.clear()
        state.consecutive_low_demand_predictions = 0
        state.latest_guest_stats = None
        state.previous_cpu_snapshot = None
        state.previous_monotonic_timestamp = None
        raise RuntimeError("domain is not active")

    current_cpu = inference.get_cpu_snapshot(state.domain)
    sample_timestamp = time.monotonic()
    if len(current_cpu) != 2 or int(current_cpu[1]) <= 0:
        state.history.clear()
        state.previous_cpu_snapshot = current_cpu
        state.previous_monotonic_timestamp = sample_timestamp
        raise RuntimeError("invalid CPU snapshot")

    if (
        state.previous_cpu_snapshot is None
        or state.previous_monotonic_timestamp is None
    ):
        state.previous_cpu_snapshot = current_cpu
        state.previous_monotonic_timestamp = sample_timestamp
        raise TelemetryBaselinePending(
            "CPU baseline initialized; waiting for next sample"
        )

    elapsed_seconds = sample_timestamp - state.previous_monotonic_timestamp
    previous_cpu = state.previous_cpu_snapshot
    state.previous_cpu_snapshot = current_cpu
    state.previous_monotonic_timestamp = sample_timestamp

    if not math.isfinite(elapsed_seconds) or elapsed_seconds <= 0:
        state.history.clear()
        raise RuntimeError("invalid elapsed time for CPU utilization")
    if int(current_cpu[0]) < int(previous_cpu[0]):
        state.history.clear()
        raise RuntimeError("CPU time counter moved backwards")

    cpu_pct = inference.calculate_cpu_utilization(
        previous_cpu,
        current_cpu,
        elapsed_seconds,
    )
    if hasattr(inference, "get_guest_memory_stats"):
        guest_stats = inference.get_guest_memory_stats(state.domain)
        state.latest_guest_stats = guest_stats
        memory_mib = guest_stats.get("used_mib")
    else:
        state.latest_guest_stats = None
        memory_mib = inference.get_guest_memory_used_mib(state.domain)

    memory_mib = _finite_number(memory_mib)
    cpu_pct = _finite_number(cpu_pct)
    if memory_mib is None or memory_mib < 0:
        state.history.clear()
        raise RuntimeError("guest memory telemetry is invalid")
    if cpu_pct is None or not 0 <= cpu_pct <= 100:
        state.history.clear()
        raise RuntimeError("CPU utilization telemetry is invalid")

    sample = [memory_mib, cpu_pct]
    state.history.append(sample)
    state.sample_index += 1
    state.last_sample_timestamp = datetime.now(timezone.utc).isoformat()
    _evaluate_pending_forecasts(state, sample)
    return sample


def _ceil_allocation_mib(value, safety):
    return int(
        math.ceil(value / safety.allocation_step_mib)
        * safety.allocation_step_mib
    )


def _validated_guest_stats(stats):
    if not isinstance(stats, dict):
        return None
    names = ("total_mib", "available_mib", "used_mib", "swap_used_mib")
    values = {name: _finite_number(stats.get(name)) for name in names}
    if any(value is None or value < 0 for value in values.values()):
        return None
    if (
        values["total_mib"] <= 0
        or values["available_mib"] > values["total_mib"]
        or values["used_mib"] > values["total_mib"]
        or values["available_mib"] + values["used_mib"]
        > values["total_mib"] + 1
    ):
        return None
    return values


def _reserve_log_fields(plan):
    return {
        name: plan.get(name, "")
        for name in (
            "predicted_growth_mib",
            "projected_guest_available_mib",
            "required_guest_available_mib",
            "projected_reserve_deficit_mib",
            "expansion_trigger",
            "forecast_driven_expansion",
            "remaining_reserve_deficit_mib",
        )
    }


def _make_safe_plan(
    state,
    predicted_memory_mib,
    recommended_mib,
    safety,
    increase_only=False,
    workload_active=False,
    workload_state=None,
):
    safety.validate()
    predicted = _finite_number(predicted_memory_mib)
    recommended = _finite_number(recommended_mib)
    if predicted is None or predicted < 0 or recommended is None:
        raise RuntimeError("prediction or recommendation is invalid")
    if workload_state is None and workload_active:
        workload_state = {
            "active": True,
            "phase": "workload",
            "profile": "unknown",
            "memory_reserve_mib": safety.workload_memory_cap_mib,
        }
    workload_state = workload_state or {}
    workload_phase = str(workload_state.get("phase", "unscheduled"))
    workload_profile = str(workload_state.get("profile", ""))
    is_workload_active = bool(workload_state.get("active", False))
    try:
        workload_reserve_mib = int(
            workload_state.get("memory_reserve_mib", 0)
        )
    except (TypeError, ValueError):
        workload_reserve_mib = safety.workload_memory_cap_mib
    workload_reserve_mib = min(
        safety.workload_memory_cap_mib, max(0, workload_reserve_mib)
    )

    current_kib, maximum_kib = _read_domain_memory(state)
    current_mib = current_kib / 1024
    stats = _validated_guest_stats(state.latest_guest_stats)
    scheduled_workload_reserve_mib = (
        0 if is_workload_active else workload_reserve_mib
    )
    required_guest_available = (
        safety.guest_available_reserve_mib + scheduled_workload_reserve_mib
    )
    predicted_growth_mib = (
        None
        if stats is None
        else max(0.0, predicted - stats["used_mib"])
    )
    projected_guest_available_mib = (
        None
        if stats is None
        else stats["available_mib"] - predicted_growth_mib
    )
    projected_reserve_deficit_mib = (
        None
        if stats is None
        else max(0.0, required_guest_available - projected_guest_available_mib)
    )
    base = {
        "current_kib": current_kib,
        "maximum_kib": maximum_kib,
        "recommended_mib": int(recommended),
        "predicted_memory_mib": predicted,
        "safety_adjusted_target_mib": current_mib,
        "predicted_growth_mib": predicted_growth_mib,
        "projected_guest_available_mib": projected_guest_available_mib,
        "required_guest_available_mib": required_guest_available,
        "projected_reserve_deficit_mib": projected_reserve_deficit_mib,
        "expansion_trigger": "none",
        "forecast_driven_expansion": False,
        "remaining_reserve_deficit_mib": projected_reserve_deficit_mib,
        "guest_stats": stats,
        "safety_checks": {},
        "workload_phase": workload_phase,
        "workload_profile": workload_profile,
        "workload_active": is_workload_active,
        "workload_reserve_mib": workload_reserve_mib,
        "error": None,
    }

    def hold(reason, result="would_skip"):
        base.update(
            target_kib=current_kib,
            action="hold",
            delta_kib=0,
            cooldown="allowed",
            result=result,
            error=reason,
            reason=reason,
        )
        return base

    if stats is not None and projected_reserve_deficit_mib > 0:
        state.consecutive_low_demand_predictions = 0
        current_guest_reserve_deficit = max(
            0.0, safety.guest_available_reserve_mib - stats["available_mib"]
        )
        if current_guest_reserve_deficit > 0:
            expansion_trigger = "reactive_guest_reserve"
        elif stats["available_mib"] < required_guest_available:
            expansion_trigger = "scheduled_workload_reserve"
        else:
            expansion_trigger = "forecast_guest_reserve"
        forecast_driven = expansion_trigger == "forecast_guest_reserve"

        requested_increase_mib = _ceil_allocation_mib(
            projected_reserve_deficit_mib, safety
        )
        domain_maximum_mib = (maximum_kib // 1024 // ALLOCATION_STEP_MIB) * (
            ALLOCATION_STEP_MIB
        )
        effective_maximum_mib = min(
            safety.maximum_memory_mib, domain_maximum_mib
        )
        allowable_increase_mib = min(
            safety.maximum_increase_mib,
            max(0, effective_maximum_mib - current_mib),
        )
        limit_reason = "maximum allocation"
        if state.baseline is not None:
            cumulative_room_mib = (
                MAX_CUMULATIVE_INCREASE_MIB
                - (current_kib - state.baseline.memory_kib) / 1024
            )
            cumulative_room_mib = max(0, cumulative_room_mib)
            if cumulative_room_mib < allowable_increase_mib:
                limit_reason = "cumulative increase limit"
            allowable_increase_mib = min(
                allowable_increase_mib,
                int(cumulative_room_mib // ALLOCATION_STEP_MIB)
                * ALLOCATION_STEP_MIB,
            )
        allowable_increase_mib = (
            int(allowable_increase_mib // ALLOCATION_STEP_MIB)
            * ALLOCATION_STEP_MIB
        )
        planned_increase_mib = min(
            requested_increase_mib, allowable_increase_mib
        )
        base.update(
            expansion_trigger=expansion_trigger,
            forecast_driven_expansion=forecast_driven,
            remaining_reserve_deficit_mib=max(
                0.0, projected_reserve_deficit_mib - planned_increase_mib
            ),
            safety_checks={
                "prediction_valid": True,
                "guest_telemetry_valid": True,
                "current_guest_available_mib": stats["available_mib"],
                "required_guest_available_mib": required_guest_available,
                "scheduled_workload_reserve_mib": (
                    scheduled_workload_reserve_mib
                ),
                "projected_guest_available_mib": (
                    projected_guest_available_mib
                ),
                "projected_reserve_deficit_mib": (
                    projected_reserve_deficit_mib
                ),
                "requested_reserve_increase_mib": requested_increase_mib,
                "planned_reserve_increase_mib": planned_increase_mib,
            },
        )
        if planned_increase_mib <= 0:
            reason = (
                "guest reserve deficit cannot be reduced because the "
                f"{limit_reason} has no remaining capacity"
            )
            return hold(
                reason,
                result=(
                    "blocked_cumulative_increase_limit"
                    if limit_reason == "cumulative increase limit"
                    else "blocked_maximum_allocation"
                ),
            )
        target_mib = current_mib + planned_increase_mib
        plan = _make_plan(state, target_mib, safety.cooldown_seconds)
        base.update(plan)
        base["safety_adjusted_target_mib"] = target_mib
        if planned_increase_mib < requested_increase_mib:
            base["reason"] = (
                "bounded reserve-driven partial expansion; "
                f"{base['remaining_reserve_deficit_mib']:.1f} MiB of projected "
                "guest reserve deficit remains after this target"
            )
        else:
            base["reason"] = (
                "projected guest reserve deficit requires a memory expansion"
            )
        return base

    if increase_only:
        if recommended <= current_mib:
            plan = _make_plan(
                state,
                int(recommended),
                safety.cooldown_seconds,
                increase_only=True,
            )
            base.update(plan)
            base["safety_adjusted_target_mib"] = plan["target_kib"] / 1024
            base["reason"] = plan.get("error") or "increase-only live policy"
            return base
        if stats is None:
            return hold(
                "fresh guest memory telemetry is unavailable",
                result="blocked_invalid_guest_memory",
            )
        target_mib = max(
            int(recommended),
            _ceil_allocation_mib(
                predicted + safety.prediction_safety_margin_mib, safety
            ),
            _ceil_allocation_mib(
                stats["used_mib"] + safety.guest_usage_margin_mib, safety
            ),
        )
        target_mib = _ceil_allocation_mib(target_mib, safety)
        if (
            target_mib > current_mib + safety.maximum_increase_mib
            or target_mib > safety.maximum_memory_mib
        ):
            return hold(
                "safe target exceeds a per-action or configured increase limit",
                result="blocked_action_limit",
            )
        plan = _make_plan(state, target_mib, safety.cooldown_seconds)
        base.update(plan)
        base["safety_adjusted_target_mib"] = target_mib
        base["reason"] = "forecast demand exceeds the current allocation"
        base["expansion_trigger"] = "lstm_recommendation"
        base["forecast_driven_expansion"] = (
            stats["available_mib"] >= required_guest_available
        )
        return base

    predicted_floor = max(
        safety.minimum_memory_mib,
        _ceil_allocation_mib(
            predicted + safety.prediction_safety_margin_mib, safety
        ),
    )
    guest_usage_floor = (
        None
        if stats is None
        else _ceil_allocation_mib(
            stats["used_mib"] + safety.guest_usage_margin_mib, safety
        )
    )
    base["safety_checks"] = {
        "prediction_valid": True,
        "guest_telemetry_valid": stats is not None,
        "prediction_floor_mib": predicted_floor,
        "guest_usage_floor_mib": guest_usage_floor,
    }

    if recommended > current_mib + safety.hysteresis_mib:
        state.consecutive_low_demand_predictions = 0
        if stats is None:
            return hold(
                "fresh guest memory telemetry is unavailable",
                result="blocked_invalid_guest_memory",
            )
        target_mib = max(int(recommended), predicted_floor, guest_usage_floor)
        target_mib = _ceil_allocation_mib(target_mib, safety)
        if target_mib > current_mib + safety.maximum_increase_mib:
            return hold(
                "safe forecast target exceeds the per-action increase limit",
                result="blocked_action_limit",
            )
        if target_mib > safety.maximum_memory_mib:
            return hold(
                "safe target exceeds the configured maximum allocation",
                result="blocked_maximum_allocation",
            )
        base["safety_adjusted_target_mib"] = target_mib
        base["safety_checks"]["target_above_prediction_and_usage"] = True
        plan = _make_plan(state, target_mib, safety.cooldown_seconds)
        base.update(plan)
        base["safety_adjusted_target_mib"] = target_mib
        base["reason"] = "forecast demand exceeds the current allocation"
        return base

    if recommended >= current_mib - safety.hysteresis_mib:
        state.consecutive_low_demand_predictions = 0
        return hold("forecast is within the allocation hysteresis band")

    if is_workload_active:
        state.consecutive_low_demand_predictions = 0
        return hold(
            "memory decreases are suspended while the controlled workload is active",
            result="blocked_workload_active",
        )

    state.consecutive_low_demand_predictions += 1
    base["consecutive_low_demand_predictions"] = (
        state.consecutive_low_demand_predictions
    )
    base["safety_checks"]["low_demand_predictions_required"] = (
        safety.low_demand_predictions
    )
    if state.consecutive_low_demand_predictions < safety.low_demand_predictions:
        return hold(
            "waiting for consecutive low-demand forecasts before reclamation",
            result="hold_low_demand_confirmation",
        )
    if state.decreases_disabled_reason:
        return hold(
            state.decreases_disabled_reason,
            result="blocked_decreases_disabled",
        )
    if stats is None:
        return hold(
            "fresh guest memory and swap telemetry is unavailable",
            result="blocked_invalid_guest_memory",
        )
    if stats["swap_used_mib"] > safety.maximum_swap_used_mib:
        return hold(
            "guest swap usage exceeds the decrease safety limit",
            result="blocked_guest_swap_pressure",
        )

    releasable_by_guest_mib = (
        stats["available_mib"] - required_guest_available
    )
    guest_available_floor = _ceil_allocation_mib(
        current_mib - max(0.0, releasable_by_guest_mib), safety
    )
    safe_floor = max(
        safety.minimum_memory_mib,
        predicted_floor,
        guest_usage_floor,
        guest_available_floor,
    )
    target_mib = max(
        safe_floor,
        current_mib - safety.maximum_decrease_mib,
    )
    target_mib = _ceil_allocation_mib(target_mib, safety)
    base["safety_adjusted_target_mib"] = target_mib
    base["safety_checks"].update(
        {
            "guest_available_mib": stats["available_mib"],
            "required_guest_available_mib": required_guest_available,
            "workload_reserve_mib": workload_reserve_mib,
            "guest_swap_used_mib": stats["swap_used_mib"],
            "maximum_swap_used_mib": safety.maximum_swap_used_mib,
            "target_above_prediction_and_usage": target_mib
            >= max(predicted_floor, guest_usage_floor),
            "workload_reserve_preserved": (
                stats["available_mib"] - (current_mib - target_mib)
                >= required_guest_available
            ),
        }
    )
    if target_mib >= current_mib:
        return hold(
            "guest, prediction, or workload reserves prevent a safe decrease",
            result="hold_safety_floor",
        )
    if current_mib - target_mib > safety.maximum_decrease_mib:
        return hold(
            "requested decrease exceeds the per-action reduction limit",
            result="blocked_decrease_limit",
        )
    if target_mib < safety.minimum_memory_mib:
        return hold(
            "safe target is below the configured minimum allocation",
            result="blocked_minimum_allocation",
        )
    plan = _make_plan(state, target_mib, safety.cooldown_seconds)
    base.update(plan)
    base["safety_adjusted_target_mib"] = target_mib
    base["consecutive_low_demand_predictions"] = (
        state.consecutive_low_demand_predictions
    )
    base["reason"] = (
        "sustained low LSTM demand; one conservative allocation step "
        "preserves guest and workload reserves"
    )
    return base


def _register_forecast(state, predicted_memory_mib):
    if state.last_sample_timestamp is None:
        raise RuntimeError("cannot register a forecast without a sample timestamp")
    input_end = datetime.fromisoformat(state.last_sample_timestamp)
    target_timestamp = input_end.timestamp() + (
        FORECAST_HORIZON * POLL_INTERVAL_SECONDS
    )
    forecast = {
        "prediction_id": f"{state.name}:{state.sample_index}",
        "predicted_memory_mib": predicted_memory_mib,
        "input_end_timestamp": state.last_sample_timestamp,
        "target_timestamp": datetime.fromtimestamp(
            target_timestamp, tz=input_end.tzinfo
        ).isoformat(),
        "target_sample_index": state.sample_index + FORECAST_HORIZON,
    }
    state.pending_forecasts.append(forecast)
    return forecast


def _evaluate_pending_forecasts(state, actual_sample):
    remaining = []
    for forecast in state.pending_forecasts:
        if state.sample_index < forecast["target_sample_index"]:
            remaining.append(forecast)
            continue
        actual_timestamp = datetime.fromisoformat(state.last_sample_timestamp)
        input_end_timestamp = datetime.fromisoformat(
            forecast["input_end_timestamp"]
        )
        target_timestamp = datetime.fromisoformat(forecast["target_timestamp"])
        _log(
            vm_id=state.name,
            event="forecast_evaluation",
            prediction_id=forecast["prediction_id"],
            predicted_memory_mib=forecast["predicted_memory_mib"],
            actual_memory_mib=actual_sample[0],
            error_mib=actual_sample[0] - forecast["predicted_memory_mib"],
            horizon_elapsed_seconds=(
                actual_timestamp - input_end_timestamp
            ).total_seconds(),
            target_timing_error_seconds=(
                actual_timestamp - target_timestamp
            ).total_seconds(),
        )
    state.pending_forecasts = remaining


def _predict_memory(state, inference):
    import numpy as np
    import pandas as pd

    if len(state.history) != SEQUENCE_LENGTH:
        raise RuntimeError("prediction requested before history is full")

    sequence = np.asarray(state.history, dtype=np.float32)
    if sequence.shape != (SEQUENCE_LENGTH, len(FEATURE_NAMES)):
        raise RuntimeError(f"invalid feature sequence shape: {sequence.shape}")
    if not np.isfinite(sequence).all():
        raise RuntimeError("feature sequence contains NaN or infinity")

    sequence_frame = pd.DataFrame(sequence, columns=list(FEATURE_NAMES))
    scaled_sequence = inference.feature_scaler.transform(sequence_frame)
    scaled_sequence = np.asarray(scaled_sequence)
    if (
        scaled_sequence.shape != sequence.shape
        or not np.isfinite(scaled_sequence).all()
    ):
        raise RuntimeError("feature scaler returned invalid values or shape")

    model_input = scaled_sequence.reshape(1, SEQUENCE_LENGTH, len(FEATURE_NAMES))
    scaled_prediction = np.asarray(
        inference.model.predict(model_input, verbose=0)
    )
    if (
        scaled_prediction.shape != (1, 1)
        or not np.isfinite(scaled_prediction).all()
    ):
        raise RuntimeError(
            f"model returned invalid prediction shape or values: "
            f"{scaled_prediction.shape}"
        )

    prediction = np.asarray(
        inference.target_scaler.inverse_transform(scaled_prediction)
    )
    if prediction.shape != (1, 1) or not np.isfinite(prediction).all():
        raise RuntimeError("target scaler returned an invalid prediction")

    predicted_mib = float(prediction[0, 0])
    if predicted_mib < 0:
        raise RuntimeError("model predicted negative memory usage")

    allocation_mib = inference.recommended_allocation(predicted_mib)
    allocation_mib = _finite_number(allocation_mib)
    if allocation_mib is None or not allocation_mib.is_integer():
        raise RuntimeError("recommended allocation is not an integer MiB value")
    target_mib = int(allocation_mib)
    if target_mib % ALLOCATION_STEP_MIB != 0:
        raise RuntimeError("recommended allocation is not on a 64 MiB boundary")
    if not MIN_MEMORY_MIB <= target_mib <= MAX_MEMORY_MIB:
        raise RuntimeError("recommended allocation is outside configured bounds")

    return predicted_mib, target_mib


def _make_plan(state, target_mib, cooldown_seconds, increase_only=False):
    current_kib, maximum_kib = _read_domain_memory(state)
    target_value = _finite_number(target_mib)
    if (
        target_value is None
        or not target_value.is_integer()
        or int(target_value) % ALLOCATION_STEP_MIB != 0
        or not MIN_MEMORY_MIB <= target_value <= MAX_MEMORY_MIB
    ):
        raise RuntimeError("target allocation is invalid or outside configured bounds")
    target_kib = int(target_value) * 1024

    if target_kib < MIN_MEMORY_MIB * 1024:
        return {
            "current_kib": current_kib,
            "maximum_kib": maximum_kib,
            "target_kib": target_kib,
            "action": "none",
            "delta_kib": 0,
            "cooldown": "allowed",
            "result": "blocked",
            "error": "target is below configured minimum",
        }
    if target_kib > maximum_kib:
        return {
            "current_kib": current_kib,
            "maximum_kib": maximum_kib,
            "target_kib": target_kib,
            "action": "none",
            "delta_kib": 0,
            "cooldown": "allowed",
            "result": "blocked",
            "error": "target exceeds domain maximum",
        }

    delta_kib = target_kib - current_kib
    action = "increase" if delta_kib > 0 else "decrease" if delta_kib < 0 else "none"
    if increase_only and action == "decrease":
        return {
            "current_kib": current_kib,
            "maximum_kib": maximum_kib,
            "target_kib": target_kib,
            "action": action,
            "delta_kib": delta_kib,
            "cooldown": "allowed",
            "result": "blocked",
            "error": "increase-only policy blocks forecast-driven decreases",
        }
    if (
        (action == "increase" and delta_kib <= 0)
        or (action == "decrease" and delta_kib >= 0)
        or (action == "none" and delta_kib != 0)
    ):
        return {
            "current_kib": current_kib,
            "maximum_kib": maximum_kib,
            "target_kib": target_kib,
            "action": action,
            "delta_kib": delta_kib,
            "cooldown": "allowed",
            "result": "blocked",
            "error": "action and delta sign do not agree",
        }

    cooldown = "allowed"
    if delta_kib and state.last_real_action_timestamp is not None:
        elapsed = time.monotonic() - state.last_real_action_timestamp
        if elapsed < cooldown_seconds:
            cooldown = "blocked"

    result = "would_skip" if action == "none" else "would_apply"
    if action != "none" and cooldown == "blocked":
        result = "blocked"

    return {
        "current_kib": current_kib,
        "maximum_kib": maximum_kib,
        "target_kib": target_kib,
        "action": action,
        "delta_kib": delta_kib,
        "cooldown": cooldown,
        "result": result,
        "error": None,
    }


def _verify_allocation(state, target_kib):
    deadline = time.monotonic() + VERIFICATION_TIMEOUT_SECONDS
    observed_kib = None
    had_valid_observation = False
    last_error = None

    while True:
        try:
            observed_kib, maximum_kib = _read_domain_memory(state)
            had_valid_observation = True
            if observed_kib > maximum_kib:
                return (
                    "mismatch",
                    observed_kib,
                    "observed allocation exceeds domain maximum",
                )
            if observed_kib == target_kib:
                return "verified", observed_kib, None
        except Exception as exc:
            last_error = exc

        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        time.sleep(min(VERIFICATION_POLL_SECONDS, remaining))

    if had_valid_observation:
        return "timeout", observed_kib, None
    return "error", observed_kib, str(last_error or "no valid readback")


def _execute_live_action(
    state, plan, actuator_class, inference, increase_only=False, safety=None,
    host_reserved_increase_mib=0.0,
):
    safety = safety or SafetyConfig()
    safety.validate()
    with ACTUATION_LOCK_PATH.open("a", encoding="ascii") as lock_stream:
        fcntl.flock(lock_stream.fileno(), fcntl.LOCK_EX)
        try:
            return _execute_live_action_locked(
                state, plan, actuator_class, inference, increase_only, safety,
                host_reserved_increase_mib,
            )
        finally:
            fcntl.flock(lock_stream.fileno(), fcntl.LOCK_UN)


def _execute_live_action_locked(
    state, plan, actuator_class, inference, increase_only, safety,
    host_reserved_increase_mib,
):
    from phase3_system.workload_generator import get_workload_state

    workload_state = get_workload_state(state.name) or {}
    workload_phase = str(workload_state.get("phase", "unscheduled"))
    workload_profile = str(workload_state.get("profile", ""))
    workload_active = bool(workload_state.get("active", False))
    try:
        workload_reserve_mib = int(workload_state.get("memory_reserve_mib", 0))
    except (TypeError, ValueError):
        workload_reserve_mib = safety.workload_memory_cap_mib
    workload_reserve_mib = min(
        safety.workload_memory_cap_mib, max(0, workload_reserve_mib)
    )
    scheduled_workload_reserve_mib = (
        0 if workload_active else workload_reserve_mib
    )
    workload_log_fields = {
        "workload_phase": workload_phase,
        "workload_profile": workload_profile,
        "workload_active": workload_active,
        "workload_reserve_mib": workload_reserve_mib,
    }
    current_kib, maximum_kib = _read_domain_memory(state)
    target_kib = plan["target_kib"]
    delta_kib = target_kib - current_kib
    action = "increase" if delta_kib > 0 else "decrease" if delta_kib < 0 else "hold"
    if (
        target_kib > maximum_kib
        or target_kib > safety.maximum_memory_mib * 1024
        or target_kib < safety.minimum_memory_mib * 1024
    ):
        _log(
            vm_id=state.name,
            event="action",
            mode="live",
            prediction_id=plan.get("prediction_id", ""),
            predicted_memory_mib=plan.get("predicted_memory_mib", ""),
            recommended_mib=plan.get("recommended_mib", ""),
            current_kib=current_kib,
            requested_kib=target_kib,
            delta_kib=delta_kib,
            action="blocked",
            observed_kib=current_kib,
            verification="error",
            result="blocked",
            error="target is outside freshly read allocation bounds",
        )
        return

    if action == "decrease" and workload_active:
        state.consecutive_low_demand_predictions = 0
        _log(
            vm_id=state.name,
            event="decision",
            mode="live",
            prediction_id=plan.get("prediction_id", ""),
            predicted_memory_mib=plan.get("predicted_memory_mib", ""),
            recommended_mib=plan.get("recommended_mib", ""),
            safety_adjusted_target_mib=plan.get("safety_adjusted_target_mib", ""),
            current_kib=current_kib,
            requested_kib=target_kib,
            action="hold",
            result="blocked_workload_active",
            allocation_policy=(
                "increase_only" if increase_only else "bidirectional"
            ),
            **workload_log_fields,
            error=(
                "memory decreases are suspended while the controlled workload "
                f"phase {workload_phase} ({workload_profile}) is active"
            ),
        )
        return

    if increase_only and action == "decrease":
        _log(
            vm_id=state.name,
            event="action",
            mode="live",
            prediction_id=plan.get("prediction_id", ""),
            predicted_memory_mib=plan.get("predicted_memory_mib", ""),
            recommended_mib=plan.get("recommended_mib", ""),
            action=action,
            requested_kib=target_kib,
            current_kib=current_kib,
            delta_kib=delta_kib,
            observed_kib=current_kib,
            verification="not_attempted",
            result="blocked_decrease",
            error="increase-only policy blocks a decrease after fresh allocation read",
        )
        return
    if action == "hold":
        _log(
            vm_id=state.name,
            event="decision",
            mode="live",
            prediction_id=plan.get("prediction_id", ""),
            predicted_memory_mib=plan.get("predicted_memory_mib", ""),
            recommended_mib=plan.get("recommended_mib", ""),
            safety_adjusted_target_mib=plan.get("safety_adjusted_target_mib", ""),
            action=action,
            requested_kib=target_kib,
            current_kib=current_kib,
            delta_kib=delta_kib,
            result=plan.get("result", "hold"),
            reason=plan.get("reason", plan.get("error", "")),
            safety_checks=plan.get("safety_checks", {}),
        )
        return

    if state.last_real_action_timestamp is not None:
        elapsed = time.monotonic() - state.last_real_action_timestamp
        if elapsed < safety.cooldown_seconds:
            _log(
                vm_id=state.name,
                event="decision",
                mode="live",
                prediction_id=plan.get("prediction_id", ""),
                predicted_memory_mib=plan.get("predicted_memory_mib", ""),
                recommended_mib=plan.get("recommended_mib", ""),
                safety_adjusted_target_mib=plan.get("safety_adjusted_target_mib", ""),
                action=action,
                requested_kib=target_kib,
                current_kib=current_kib,
                delta_kib=delta_kib,
                result="blocked",
                error="per-VM cooldown became active before actuation",
            )
            return

    if (
        state.previous_monotonic_timestamp is None
        or time.monotonic() - state.previous_monotonic_timestamp
        > MAX_TELEMETRY_AGE_SECONDS
    ):
        _log(
            vm_id=state.name,
            event="decision",
            mode="live",
            prediction_id=plan.get("prediction_id", ""),
            predicted_memory_mib=plan.get("predicted_memory_mib", ""),
            recommended_mib=plan.get("recommended_mib", ""),
            result="blocked_stale_telemetry",
            current_kib=current_kib,
            requested_kib=target_kib,
            action=action,
            delta_kib=delta_kib,
            target_kib=target_kib,
            error="latest CPU telemetry is missing or stale",
        )
        return

    target_memory_mib = target_kib / 1024
    predicted_mib = _finite_number(plan.get("predicted_memory_mib"))
    if predicted_mib is None or predicted_mib < 0:
        _log(
            vm_id=state.name,
            event="decision",
            mode="live",
            prediction_id=plan.get("prediction_id", ""),
            recommended_mib=plan.get("recommended_mib", ""),
            current_kib=current_kib,
            requested_kib=target_kib,
            action=action,
            result="blocked_invalid_prediction",
            error="prediction is missing, stale, or invalid",
        )
        return

    if abs(delta_kib) > (
        safety.maximum_increase_mib if action == "increase"
        else safety.maximum_decrease_mib
    ) * 1024:
        _log(
            vm_id=state.name,
            event="decision",
            mode="live",
            prediction_id=plan.get("prediction_id", ""),
            predicted_memory_mib=predicted_mib,
            recommended_mib=plan.get("recommended_mib", ""),
            safety_adjusted_target_mib=plan.get("safety_adjusted_target_mib", ""),
            current_kib=current_kib,
            requested_kib=target_kib,
            action=action,
            delta_kib=delta_kib,
            result="blocked_action_limit",
            error="requested allocation change exceeds the per-action limit",
        )
        return

    if (
        action == "decrease"
        and state.consecutive_low_demand_predictions < safety.low_demand_predictions
    ):
        _log(
            vm_id=state.name,
            event="decision",
            mode="live",
            prediction_id=plan.get("prediction_id", ""),
            predicted_memory_mib=predicted_mib,
            recommended_mib=plan.get("recommended_mib", ""),
            safety_adjusted_target_mib=plan.get("safety_adjusted_target_mib", ""),
            current_kib=current_kib,
            requested_kib=target_kib,
            action="hold",
            result="hold_low_demand_confirmation",
            consecutive_low_demand_predictions=(
                state.consecutive_low_demand_predictions
            ),
            low_demand_predictions_required=safety.low_demand_predictions,
            error="consecutive low-demand forecast requirement is not met",
        )
        return

    if (
        action == "increase"
        and state.baseline is not None
        and target_kib - state.baseline.memory_kib
        > MAX_CUMULATIVE_INCREASE_MIB * 1024
    ):
        _log(
            vm_id=state.name,
            event="decision",
            mode="live",
            prediction_id=plan.get("prediction_id", ""),
            predicted_memory_mib=plan.get("predicted_memory_mib", ""),
            recommended_mib=plan.get("recommended_mib", ""),
            result="blocked_run_increase_limit",
            baseline_kib=state.baseline.memory_kib,
            current_kib=current_kib,
            requested_kib=target_kib,
            action=action,
            delta_kib=delta_kib,
            target_kib=target_kib,
            maximum_cumulative_increase_mib=MAX_CUMULATIVE_INCREASE_MIB,
        )
        return

    try:
        guest_stats = _validated_guest_stats(
            inference.get_guest_memory_stats(state.domain)
        )
    except Exception as exc:
        guest_stats = None
        guest_stats_error = exc
    else:
        guest_stats_error = "guest memory telemetry is invalid"
    if guest_stats is None:
        _log(
            vm_id=state.name,
            event="decision",
            mode="live",
            prediction_id=plan.get("prediction_id", ""),
            predicted_memory_mib=plan.get("predicted_memory_mib", ""),
            recommended_mib=plan.get("recommended_mib", ""),
            current_kib=current_kib,
            requested_kib=target_kib,
            action=action,
            delta_kib=delta_kib,
            result="blocked_invalid_guest_memory",
            error=f"fresh guest memory and swap telemetry failed: {guest_stats_error}",
        )
        return

    current_guest_memory_mib = guest_stats["used_mib"]
    required_guest_available_mib = (
        safety.guest_available_reserve_mib + scheduled_workload_reserve_mib
    )
    if (
        target_memory_mib
        < current_guest_memory_mib + safety.guest_usage_margin_mib
    ):
        _log(
            vm_id=state.name,
            event="decision",
            mode="live",
            prediction_id=plan.get("prediction_id", ""),
            predicted_memory_mib=plan.get("predicted_memory_mib", ""),
            recommended_mib=plan.get("recommended_mib", ""),
            current_kib=current_kib,
            requested_kib=target_kib,
            action=action,
            delta_kib=delta_kib,
            current_guest_memory_mib=current_guest_memory_mib,
            guest_available_mib=guest_stats["available_mib"],
            target_memory_mib=target_kib / 1024,
            required_minimum_mib=(
                current_guest_memory_mib + safety.guest_usage_margin_mib
            ),
            result="blocked_guest_headroom",
            error="target does not preserve the current guest usage safety margin",
        )
        return

    live_predicted_growth_mib = max(
        0.0, predicted_mib - guest_stats["used_mib"]
    )
    live_projected_guest_available_mib = (
        guest_stats["available_mib"] - live_predicted_growth_mib
    )
    live_projected_reserve_deficit_mib = max(
        0.0,
        required_guest_available_mib - live_projected_guest_available_mib,
    )
    live_expansion_trigger = plan.get("expansion_trigger", "none")
    live_forecast_driven_expansion = bool(
        plan.get("forecast_driven_expansion", False)
    )
    if action == "increase":
        if guest_stats["available_mib"] < safety.guest_available_reserve_mib:
            live_expansion_trigger = "reactive_guest_reserve"
            live_forecast_driven_expansion = False
        elif guest_stats["available_mib"] < required_guest_available_mib:
            live_expansion_trigger = "scheduled_workload_reserve"
            live_forecast_driven_expansion = False
        elif (
            live_projected_reserve_deficit_mib > 0
            and live_expansion_trigger
            in {
                "forecast_guest_reserve",
                "reactive_guest_reserve",
                "scheduled_workload_reserve",
            }
        ):
            live_expansion_trigger = "forecast_guest_reserve"
            live_forecast_driven_expansion = True
        elif live_expansion_trigger in {
            "forecast_guest_reserve",
            "reactive_guest_reserve",
            "scheduled_workload_reserve",
        }:
            _log(
                vm_id=state.name,
                event="decision",
                mode="live",
                prediction_id=plan.get("prediction_id", ""),
                predicted_memory_mib=predicted_mib,
                recommended_mib=plan.get("recommended_mib", ""),
                safety_adjusted_target_mib=plan.get(
                    "safety_adjusted_target_mib", ""
                ),
                current_kib=current_kib,
                requested_kib=target_kib,
                action="hold",
                result="blocked_reserve_forecast_cleared",
                **_reserve_log_fields(plan),
                error=(
                    "fresh guest telemetry no longer projects a guest reserve "
                    "deficit; refusing the stale reserve-driven increase"
                ),
            )
            return
        else:
            live_expansion_trigger = "lstm_recommendation"
            live_forecast_driven_expansion = True
    action_reserve_fields = {
        "predicted_growth_mib": live_predicted_growth_mib,
        "projected_guest_available_mib": live_projected_guest_available_mib,
        "required_guest_available_mib": required_guest_available_mib,
        "projected_reserve_deficit_mib": live_projected_reserve_deficit_mib,
        "expansion_trigger": live_expansion_trigger,
        "forecast_driven_expansion": live_forecast_driven_expansion,
        "remaining_reserve_deficit_mib": max(
            0.0,
            live_projected_reserve_deficit_mib
            - (max(0, delta_kib) / 1024),
        ),
    }
    if action == "decrease":
        fresh_prediction_floor = _ceil_allocation_mib(
            predicted_mib + safety.prediction_safety_margin_mib, safety
        )
        post_decrease_available_mib = (
            guest_stats["available_mib"] - (current_kib - target_kib) / 1024
        )
        if target_memory_mib < fresh_prediction_floor:
            _log(
                vm_id=state.name,
                event="decision",
                mode="live",
                prediction_id=plan.get("prediction_id", ""),
                predicted_memory_mib=predicted_mib,
                recommended_mib=plan.get("recommended_mib", ""),
                safety_adjusted_target_mib=plan.get("safety_adjusted_target_mib", ""),
                current_kib=current_kib,
                requested_kib=target_kib,
                action=action,
                result="blocked_prediction_margin",
                error="decrease target is below the fresh prediction safety floor",
            )
            return
        if post_decrease_available_mib < required_guest_available_mib:
            _log(
                vm_id=state.name,
                event="decision",
                mode="live",
                prediction_id=plan.get("prediction_id", ""),
                predicted_memory_mib=predicted_mib,
                recommended_mib=plan.get("recommended_mib", ""),
                safety_adjusted_target_mib=plan.get("safety_adjusted_target_mib", ""),
                current_kib=current_kib,
                requested_kib=target_kib,
                action=action,
                guest_available_mib=guest_stats["available_mib"],
                projected_guest_available_mib=post_decrease_available_mib,
                required_guest_available_mib=required_guest_available_mib,
                result="blocked_guest_headroom",
                error="decrease would violate the controlled-workload guest reserve",
            )
            return
        if guest_stats["swap_used_mib"] > safety.maximum_swap_used_mib:
            _log(
                vm_id=state.name,
                event="decision",
                mode="live",
                prediction_id=plan.get("prediction_id", ""),
                predicted_memory_mib=predicted_mib,
                recommended_mib=plan.get("recommended_mib", ""),
                safety_adjusted_target_mib=plan.get("safety_adjusted_target_mib", ""),
                current_kib=current_kib,
                requested_kib=target_kib,
                action=action,
                guest_swap_used_mib=guest_stats["swap_used_mib"],
                maximum_swap_used_mib=safety.maximum_swap_used_mib,
                result="blocked_guest_swap_pressure",
                error="guest swap usage exceeds the decrease safety limit",
            )
            return

    if action == "increase":
        try:
            host_ok, host_available_mib, required_host_mib = _host_memory_check(
                delta_kib / 1024 + host_reserved_increase_mib,
                safety.host_available_reserve_mib,
            )
        except Exception as exc:
            _log(
                vm_id=state.name,
                event="decision",
                mode="live",
                prediction_id=plan.get("prediction_id", ""),
                predicted_memory_mib=plan.get("predicted_memory_mib", ""),
                recommended_mib=plan.get("recommended_mib", ""),
                result="blocked_host_memory",
                current_kib=current_kib,
                requested_kib=target_kib,
                action=action,
                delta_kib=delta_kib,
                target_kib=target_kib,
                error=exc,
            )
            return
        if not host_ok:
            _log(
                vm_id=state.name,
                event="decision",
                mode="live",
                prediction_id=plan.get("prediction_id", ""),
                predicted_memory_mib=plan.get("predicted_memory_mib", ""),
                recommended_mib=plan.get("recommended_mib", ""),
                result="blocked_host_memory",
                current_kib=current_kib,
                requested_kib=target_kib,
                action=action,
                delta_kib=delta_kib,
                target_kib=target_kib,
                host_available_mib=host_available_mib,
                required_host_mib=required_host_mib,
                error="host reserve would be violated by the requested increase",
            )
            return

    if state.actuator is None or state.actuator.dom != state.domain:
        state.actuator = actuator_class(state.domain, dry_run=False)

    state.last_real_action_timestamp = time.monotonic()
    _log(
        vm_id=state.name,
        event="action_dispatch",
        mode="live",
        prediction_id=plan.get("prediction_id", ""),
        predicted_memory_mib=plan.get("predicted_memory_mib", ""),
        recommended_mib=plan.get("recommended_mib", ""),
        safety_adjusted_target_mib=plan.get("safety_adjusted_target_mib", ""),
        current_kib=current_kib,
        requested_kib=target_kib,
        delta_kib=delta_kib,
        action=action,
        allocation_policy="increase_only" if increase_only else "bidirectional",
        safety_checks=plan.get("safety_checks", {}),
        **workload_log_fields,
        result="dispatching",
        actual_memory_mib=current_guest_memory_mib,
        guest_available_mib=guest_stats["available_mib"],
        guest_swap_used_mib=guest_stats["swap_used_mib"],
        host_available_mib=(
            host_available_mib if action == "increase" else "not_required"
        ),
        host_reserved_increase_mib=(
            host_reserved_increase_mib if action == "increase" else "not_required"
        ),
        **action_reserve_fields,
    )
    actuator_success = False
    actuator_observed_kib = None
    actuator_message = ""
    actuator_error = None
    try:
        actuator_success, actuator_observed_kib, actuator_message = (
            state.actuator.apply(action, delta_kib, current_kib)
        )
    except Exception as exc:
        actuator_error = str(exc)

    verification, observed_kib, verification_error = _verify_allocation(
        state,
        target_kib,
    )
    if observed_kib is not None:
        state.verified_allocation_kib = observed_kib
    recovery_result = "not_required"
    recovery_error = ""
    if action == "decrease" and actuator_success and verification == "verified":
        required_guest_available_mib = (
            safety.guest_available_reserve_mib + workload_reserve_mib
        )
        post_stats = None
        consecutive_safe_samples = 0
        post_deadline = time.monotonic() + VERIFICATION_TIMEOUT_SECONDS
        while time.monotonic() < post_deadline:
            try:
                post_stats = _validated_guest_stats(
                    inference.get_guest_memory_stats(state.domain)
                )
            except Exception as exc:
                recovery_error = f"post-decrease guest telemetry failed: {exc}"
                post_stats = None
            if (
                post_stats is not None
                and post_stats["available_mib"] >= required_guest_available_mib
                and post_stats["swap_used_mib"] <= safety.maximum_swap_used_mib
            ):
                consecutive_safe_samples += 1
                if consecutive_safe_samples >= 2:
                    break
            else:
                consecutive_safe_samples = 0
            time.sleep(min(POST_DECREASE_TELEMETRY_POLL_SECONDS, max(
                0.0, post_deadline - time.monotonic()
            )))
        pressure = consecutive_safe_samples < 2
        if pressure and not recovery_error:
            recovery_error = (
                "guest reserve or swap limit did not recover after the decrease"
            )
        if pressure:
            state.decreases_disabled_reason = (
                "further decreases disabled after post-decrease guest pressure"
            )
            try:
                latest_kib, _ = _read_domain_memory(state)
                restore_delta_kib = current_kib - latest_kib
                if restore_delta_kib <= 0 or restore_delta_kib % (
                    ALLOCATION_STEP_MIB * 1024
                ):
                    raise RuntimeError("recovery allocation delta is invalid")
                recovered, recovery_observed_kib, recovery_message = (
                    state.actuator.apply(
                        "increase", restore_delta_kib, latest_kib
                    )
                )
                recovery_verification, recovery_readback_kib, recovery_verify_error = (
                    _verify_allocation(state, current_kib)
                )
                recovery_result = (
                    "verified"
                    if recovered and recovery_verification == "verified"
                    else "failed"
                )
                if recovery_result == "verified":
                    observed_kib = recovery_readback_kib
                    state.verified_allocation_kib = recovery_readback_kib
                else:
                    recovery_error = (
                        recovery_message or recovery_verify_error
                        or "allocation recovery could not be verified"
                    )
            except Exception as exc:
                recovery_result = "failed"
                recovery_error = str(exc)
            _log(
                vm_id=state.name,
                event="safety_recovery",
                mode="live",
                prediction_id=plan.get("prediction_id", ""),
                action="increase",
                requested_kib=current_kib,
                observed_kib=observed_kib,
                result=recovery_result,
                guest_available_mib=(
                    post_stats["available_mib"] if post_stats else "unavailable"
                ),
                guest_swap_used_mib=(
                    post_stats["swap_used_mib"] if post_stats else "unavailable"
                ),
                error=recovery_error,
            )
    if not actuator_success or verification != "verified":
        result = "error"
    elif recovery_result == "verified":
        result = "recovered"
    elif recovery_result == "failed":
        result = "error"
    else:
        result = "success"
    verified_increase_mib = (
        max(0, observed_kib - current_kib) / 1024
        if actuator_success and verification == "verified"
        else 0
    )
    action_reserve_fields["remaining_reserve_deficit_mib"] = max(
        0.0,
        live_projected_reserve_deficit_mib - verified_increase_mib,
    )
    _log(
        vm_id=state.name,
        event="action",
        mode="live",
        prediction_id=plan.get("prediction_id", ""),
        predicted_memory_mib=plan.get("predicted_memory_mib", ""),
        recommended_mib=plan.get("recommended_mib", ""),
        safety_adjusted_target_mib=plan.get("safety_adjusted_target_mib", ""),
        current_kib=current_kib,
        requested_kib=target_kib,
        action=action,
        delta_kib=delta_kib,
        observed_kib=observed_kib,
        actuator_observed_kib=actuator_observed_kib,
        verification=verification,
        result=result,
        actuator_success=actuator_success,
        actuator_message=actuator_message,
        recovery_result=recovery_result,
        verified_actual_allocation_mib=(
            observed_kib / 1024 if observed_kib is not None else "unknown"
        ),
        **action_reserve_fields,
        **workload_log_fields,
        error=actuator_error or verification_error or recovery_error or "",
    )

def _dispatch_action(
    live, state, plan, actuator_class, inference, increase_only=False, safety=None,
    host_reserved_increase_mib=0.0,
):
    if (
        not live
        or plan["result"] != "would_apply"
        or plan["cooldown"] != "allowed"
        or plan["action"] not in {"increase", "decrease"}
    ):
        return False
    if increase_only and plan["action"] == "decrease":
        return False
    kwargs = {"increase_only": increase_only}
    if safety is not None:
        kwargs["safety"] = safety
    if host_reserved_increase_mib:
        kwargs["host_reserved_increase_mib"] = host_reserved_increase_mib
    _execute_live_action(state, plan, actuator_class, inference, **kwargs)
    return True


def run(
    live=False, vm_name=None, increase_only=False, all_vms=False,
    safety_config=None,
):
    if vm_name is not None and vm_name not in VM_NAMES:
        raise ValueError(f"unsupported VM name: {vm_name}")
    if increase_only and not live:
        raise ValueError("--increase-only requires --live")
    safety = safety_config or SafetyConfig()
    safety.validate()

    selected_vm_names = (
        VM_NAMES if all_vms else (vm_name or DEFAULT_VM_NAME,)
    )

    try:
        import libvirt
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "libvirt Python bindings are required to run the controller"
        ) from exc

    try:
        inference = _load_inference_module()
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            f"missing Python dependency required by LSTM inference: {exc.name}"
        ) from exc
    _validate_inference_contract(inference)

    actuator_class = None
    if live:
        phase3_dir = str(Path(__file__).resolve().parent)
        if phase3_dir not in sys.path:
            sys.path.insert(0, phase3_dir)
        actuator_module = importlib.import_module("actuator")
        actuator_class = actuator_module.Actuator

    mode = "live" if live else "dry_run"
    allocation_policy = "increase_only" if increase_only else "bidirectional"
    _log(
        event="startup",
        mode=mode,
        allocation_policy=allocation_policy,
        vms=",".join(selected_vm_names),
        max_cumulative_increase_mib=MAX_CUMULATIVE_INCREASE_MIB,
        host_available_reserve_mib=safety.host_available_reserve_mib,
        minimum_memory_mib=safety.minimum_memory_mib,
        maximum_memory_mib=safety.maximum_memory_mib,
        maximum_increase_per_action_mib=safety.maximum_increase_mib,
        maximum_decrease_per_action_mib=safety.maximum_decrease_mib,
        cooldown_seconds=safety.cooldown_seconds,
        low_demand_predictions_required=safety.low_demand_predictions,
        guest_available_reserve_mib=safety.guest_available_reserve_mib,
        workload_memory_cap_mib=safety.workload_memory_cap_mib,
        maximum_swap_used_mib=safety.maximum_swap_used_mib,
    )

    connection = libvirt.open(inference.LIBVIRT_URI)
    if connection is None:
        raise RuntimeError(f"Could not connect to libvirt at {inference.LIBVIRT_URI}")

    states = {name: VMState(name=name) for name in selected_vm_names}
    try:
        active_count = 0
        for state in states.values():
            try:
                state.domain = connection.lookupByName(state.name)
                if not state.domain.isActive():
                    raise RuntimeError("domain is not active")
                active_count += 1
                if live:
                    try:
                        baseline_kib, _ = _read_domain_memory(state)
                        state.baseline = BaselineAllocation(baseline_kib)
                        state.verified_allocation_kib = baseline_kib
                        _log(
                            vm_id=state.name,
                            event="baseline_captured",
                            mode=mode,
                            baseline_kib=baseline_kib,
                        )
                    except Exception as exc:
                        _log(
                            vm_id=state.name,
                            stage="baseline_capture",
                            result="live_actions_disabled",
                            error=exc,
                        )
                state.previous_cpu_snapshot = inference.get_cpu_snapshot(state.domain)
                state.previous_monotonic_timestamp = time.monotonic()
                _log(
                    vm_id=state.name,
                    event="connected",
                    mode=mode,
                    vcpus=state.previous_cpu_snapshot[1],
                    history=f"0/{SEQUENCE_LENGTH}",
                )
            except Exception as exc:
                _log(vm_id=state.name, stage="connect", error=exc)
        if active_count == 0:
            raise RuntimeError("None of the configured VMs is active")

        _log(
            event="monitoring",
            mode=mode,
            interval_seconds=POLL_INTERVAL_SECONDS,
            sequence_length=SEQUENCE_LENGTH,
            forecast_horizon=FORECAST_HORIZON,
            cooldown_seconds=safety.cooldown_seconds,
            allocation_policy=allocation_policy,
        )

        while True:
            cycle_start = time.monotonic()
            for state in states.values():
                try:
                    if state.domain is None:
                        state.domain = connection.lookupByName(state.name)

                    sample = _collect_sample(state, inference)
                    _log(
                        vm_id=state.name,
                        event="telemetry",
                        mode=mode,
                        history=f"{len(state.history)}/{SEQUENCE_LENGTH}",
                        guest_memory_used_mib=f"{sample[0]:.3f}",
                        guest_available_mib=(
                            state.latest_guest_stats["available_mib"]
                            if state.latest_guest_stats else "unavailable"
                        ),
                        guest_swap_used_mib=(
                            state.latest_guest_stats["swap_used_mib"]
                            if state.latest_guest_stats else "unavailable"
                        ),
                        cpu_utilization_pct=f"{sample[1]:.3f}",
                    )
                except Exception as exc:
                    if isinstance(exc, TelemetryBaselinePending):
                        _log(
                            vm_id=state.name,
                            event="warmup",
                            mode=mode,
                            history=f"{len(state.history)}/{SEQUENCE_LENGTH}",
                            result="waiting_for_cpu_baseline",
                        )
                    else:
                        state.history.clear()
                        state.consecutive_low_demand_predictions = 0
                        state.latest_guest_stats = None
                        _log(vm_id=state.name, stage="telemetry", error=exc)
                    continue

                if len(state.history) < SEQUENCE_LENGTH:
                    _log(
                        vm_id=state.name,
                        event="warmup",
                        mode=mode,
                        history=f"{len(state.history)}/{SEQUENCE_LENGTH}",
                        missing_samples=SEQUENCE_LENGTH - len(state.history),
                        result="insufficient_history",
                    )
                    continue

                if live and state.baseline is None:
                    _log(
                        vm_id=state.name,
                        event="decision",
                        mode=mode,
                        history=f"{len(state.history)}/{SEQUENCE_LENGTH}",
                        result="blocked_baseline_missing",
                        error="live action disabled because baseline capture failed",
                    )
                    continue

                try:
                    predicted_mib, target_mib = _predict_memory(state, inference)
                except Exception as exc:
                    state.consecutive_low_demand_predictions = 0
                    _log(
                        vm_id=state.name,
                        event="prediction",
                        stage="prediction",
                        result="inference_error",
                        history=f"{len(state.history)}/{SEQUENCE_LENGTH}",
                        error=exc,
                    )
                    continue

                forecast = _register_forecast(state, predicted_mib)
                _log(
                    vm_id=state.name,
                    event="prediction",
                    mode=mode,
                    prediction_id=forecast["prediction_id"],
                    predicted_memory_mib=f"{predicted_mib:.3f}",
                    recommended_mib=target_mib,
                    input_end_timestamp=forecast["input_end_timestamp"],
                    target_timestamp=forecast["target_timestamp"],
                    action_policy=allocation_policy,
                )

                try:
                    from phase3_system.workload_generator import get_workload_state

                    workload_state = get_workload_state(state.name) or {}
                    plan = _make_safe_plan(
                        state,
                        predicted_mib,
                        target_mib,
                        safety,
                        increase_only=increase_only,
                        workload_state=workload_state,
                    )
                except Exception as exc:
                    _log(
                        vm_id=state.name,
                        event="decision",
                        mode=mode,
                        prediction_id=forecast["prediction_id"],
                        predicted_memory_mib=f"{predicted_mib:.3f}",
                        recommended_mib=target_mib,
                        requested_mib=target_mib,
                        result="blocked_invalid_target",
                        error=exc,
                    )
                    continue
                plan.update(
                    prediction_id=forecast["prediction_id"],
                    predicted_memory_mib=f"{predicted_mib:.3f}",
                    recommended_mib=target_mib,
                )
                host_reserved_increase_mib = 0.0
                if (
                    live
                    and plan["result"] == "would_apply"
                    and plan["action"] == "increase"
                ):
                    host_reserved_increase_mib = _host_increase_reservation(states)
                    if host_reserved_increase_mib is None:
                        plan.update(
                            result="blocked_host_reservation",
                            error=(
                                "host-wide allocation reservation is unknown; "
                                "an active VM baseline or verified allocation is missing"
                            ),
                        )

                _log(
                    vm_id=state.name,
                    event="decision",
                    mode=mode,
                    history=f"{len(state.history)}/{SEQUENCE_LENGTH}",
                    prediction_id=forecast["prediction_id"],
                    predicted_memory_mib=f"{predicted_mib:.3f}",
                    recommended_mib=target_mib,
                    allocation_policy=allocation_policy,
                    maximum_kib=plan["maximum_kib"],
                    current_kib=plan["current_kib"],
                    requested_kib=plan["target_kib"],
                    target_kib=plan["target_kib"],
                    action=plan["action"],
                    delta_kib=plan["delta_kib"],
                    actual_memory_mib=(
                        state.latest_guest_stats["used_mib"]
                        if state.latest_guest_stats else "unavailable"
                    ),
                    guest_available_mib=(
                        state.latest_guest_stats["available_mib"]
                        if state.latest_guest_stats else "unavailable"
                    ),
                    guest_swap_used_mib=(
                        state.latest_guest_stats["swap_used_mib"]
                        if state.latest_guest_stats else "unavailable"
                    ),
                    cooldown=plan["cooldown"],
                    result=plan["result"],
                    reason=plan.get("reason", ""),
                    safety_adjusted_target_mib=plan.get(
                        "safety_adjusted_target_mib", ""
                    ),
                    **_reserve_log_fields(plan),
                    workload_phase=plan.get("workload_phase", "unknown"),
                    workload_profile=plan.get("workload_profile", ""),
                    workload_active=plan.get("workload_active", False),
                    workload_reserve_mib=plan.get("workload_reserve_mib", 0),
                    consecutive_low_demand_predictions=plan.get(
                        "consecutive_low_demand_predictions", 0
                    ),
                    safety_checks=plan.get("safety_checks", {}),
                    host_reserved_increase_mib=(
                        host_reserved_increase_mib
                        if host_reserved_increase_mib is not None
                        else "unavailable"
                    ),
                    error=plan["error"] or "",
                )

                try:
                    _dispatch_action(
                        live,
                        state,
                        plan,
                        actuator_class,
                        inference,
                        increase_only=increase_only,
                        safety=safety,
                        host_reserved_increase_mib=(
                            host_reserved_increase_mib or 0.0
                        ),
                    )
                except Exception as exc:
                    _log(
                        vm_id=state.name,
                        event="action",
                        mode="live",
                        prediction_id=plan.get("prediction_id", ""),
                        predicted_memory_mib=plan.get("predicted_memory_mib", ""),
                        recommended_mib=plan.get("recommended_mib", ""),
                        current_kib=plan.get("current_kib", "unknown"),
                        requested_kib=plan["target_kib"],
                        delta_kib=plan.get("delta_kib", "unknown"),
                        action=plan.get("action", "unknown"),
                        observed_kib="unknown",
                        verification="error",
                        result="error",
                        error=exc,
                    )

            elapsed = time.monotonic() - cycle_start
            time.sleep(max(0.0, POLL_INTERVAL_SECONDS - elapsed))
    except KeyboardInterrupt:
        _log(event="stopped", mode=mode, reason="keyboard_interrupt")
    finally:
        if live:
            for state in states.values():
                try:
                    current_kib, maximum_kib = _read_domain_memory(state)
                    _log(
                        vm_id=state.name,
                        event="shutdown_allocation",
                        baseline_kib=(
                            state.baseline.memory_kib
                            if state.baseline is not None else "unknown"
                        ),
                        current_kib=current_kib,
                        maximum_kib=maximum_kib,
                        result="allocation_retained",
                        verification="readback",
                        action="none",
                    )
                except Exception as exc:
                    _log(
                        vm_id=state.name,
                        event="shutdown_allocation",
                        baseline_kib=(
                            state.baseline.memory_kib
                            if state.baseline is not None else "unknown"
                        ),
                        current_kib="unknown",
                        result="readback_failed",
                        verification="error",
                        error=exc,
                    )
        connection.close()
        _log(event="shutdown", mode=mode, result="connection_closed")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Closed-loop proactive LSTM VM memory orchestrator."
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Enable real memory actuation (default is dry-run).",
    )
    parser.add_argument(
        "--vm",
        choices=VM_NAMES,
        metavar="VM_NAME",
        help="Monitor one configured VM (default: testvm1).",
    )
    parser.add_argument(
        "--all-vms",
        action="store_true",
        help="Monitor all configured VMs instead of only testvm1.",
    )
    parser.add_argument(
        "--increase-only",
        action="store_true",
        help="Retain the live policy that blocks forecast-driven decreases.",
    )
    parser.add_argument(
        "--minimum-memory-mib", type=int, default=MIN_MEMORY_MIB,
        help="Configured minimum VM allocation (64 MiB aligned).",
    )
    parser.add_argument(
        "--maximum-memory-mib", type=int, default=MAX_MEMORY_MIB,
        help="Configured maximum VM allocation (64 MiB aligned).",
    )
    parser.add_argument(
        "--max-increase-per-action-mib", type=int,
        default=MAX_INCREASE_PER_ACTION_MIB,
        help="Maximum allocation increase per action (64 MiB aligned).",
    )
    parser.add_argument(
        "--max-decrease-per-action-mib", type=int,
        default=MAX_DECREASE_PER_ACTION_MIB,
        help="Maximum allocation reduction per action (64 MiB aligned).",
    )
    parser.add_argument(
        "--cooldown-seconds", type=float, default=REAL_ACTION_COOLDOWN_SECONDS,
        help="Minimum seconds between allocation changes for each VM.",
    )
    parser.add_argument(
        "--low-demand-hysteresis-mib", type=int,
        default=LOW_DEMAND_HYSTERESIS_MIB,
        help="Minimum forecast gap below allocation before a decrease is considered.",
    )
    parser.add_argument(
        "--low-demand-predictions", type=int,
        default=LOW_DEMAND_PREDICTIONS_REQUIRED,
        help="Consecutive low predictions required before a decrease.",
    )
    parser.add_argument(
        "--guest-usage-margin-mib", type=int,
        default=MIN_GUEST_HEADROOM_MIB,
        help="Minimum allocation above fresh guest memory usage.",
    )
    parser.add_argument(
        "--host-available-reserve-mib", type=int,
        default=MIN_HOST_AVAILABLE_RESERVE_MIB,
        help="Host MemAvailable reserve retained after an increase.",
    )
    parser.add_argument(
        "--guest-available-reserve-mib", type=int,
        default=WORKLOAD_GUEST_RESERVE_MIB,
        help="Guest MemAvailable reserve retained after workload headroom.",
    )
    parser.add_argument(
        "--workload-memory-cap-mib", type=int,
        default=WORKLOAD_MAX_MEMORY_MIB_PER_VM,
        help="Largest supported per-VM controlled memory workload.",
    )
    parser.add_argument(
        "--max-swap-used-mib", type=int, default=MAX_GUEST_SWAP_USED_MIB,
        help="Maximum guest swap usage permitted for memory reclamation.",
    )
    parser.add_argument(
        "--log-file",
        type=Path,
        help="Append structured controller events to this JSONL file as well as stdout.",
    )
    args = parser.parse_args(argv)
    if args.increase_only and not args.live:
        parser.error("--increase-only requires --live")
    try:
        safety = SafetyConfig(
            minimum_memory_mib=args.minimum_memory_mib,
            maximum_memory_mib=args.maximum_memory_mib,
            maximum_increase_mib=args.max_increase_per_action_mib,
            maximum_decrease_mib=args.max_decrease_per_action_mib,
            cooldown_seconds=args.cooldown_seconds,
            hysteresis_mib=args.low_demand_hysteresis_mib,
            low_demand_predictions=args.low_demand_predictions,
            guest_usage_margin_mib=args.guest_usage_margin_mib,
            host_available_reserve_mib=args.host_available_reserve_mib,
            guest_available_reserve_mib=args.guest_available_reserve_mib,
            workload_memory_cap_mib=args.workload_memory_cap_mib,
            maximum_swap_used_mib=args.max_swap_used_mib,
        )
        safety.validate()
    except ValueError as exc:
        parser.error(str(exc))
    log_stream = None
    try:
        if args.log_file:
            args.log_file.parent.mkdir(parents=True, exist_ok=True)
            log_stream = args.log_file.open("a", encoding="utf-8")
            global _EVENT_LOG_STREAM
            _EVENT_LOG_STREAM = log_stream
        run(
            live=args.live,
            vm_name=args.vm,
            increase_only=args.increase_only,
            all_vms=args.all_vms,
            safety_config=safety,
        )
    except Exception as exc:
        print(f"proactive LSTM controller failed: {exc}", file=sys.stderr)
        return 1
    finally:
        _EVENT_LOG_STREAM = None
        if log_stream is not None:
            log_stream.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

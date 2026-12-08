from __future__ import annotations

import json
import os
import sys
import threading
import time
from contextlib import redirect_stdout
from functools import lru_cache
from io import StringIO
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PHASE3_DIR = PROJECT_ROOT / "phase3_system"
CSV_PATH = PHASE3_DIR / "data" / "live_telemetry.csv"
RESULTS_PATH = PROJECT_ROOT / "results" / "phase3"
VM_NAMES = ["testvm1", "testvm2", "testvm3"]
POLL_INTERVAL_SECONDS = 5.0
MAX_SAMPLE_GAP_SECONDS = 15.0
LIVE_HISTORY_LIMIT = 2160
CONTROLLER_EVENT_COLUMNS = (
    "record_id",
    "timestamp",
    "event",
    "vm_id",
    "experiment_id",
    "experiment_label",
    "experiment_started_at",
    "experiment_ended_at",
    "experiment_signature",
    "run_id",
    "mode",
    "allocation_policy",
    "action",
    "result",
    "verification",
    "actuator_success",
    "verified_actual_allocation_mib",
    "prediction_id",
    "current_kib",
    "requested_kib",
    "observed_kib",
    "delta_kib",
    "recommended_mib",
    "predicted_memory_mib",
    "actual_memory_mib",
    "safety_adjusted_target_mib",
    "predicted_growth_mib",
    "projected_guest_available_mib",
    "required_guest_available_mib",
    "projected_reserve_deficit_mib",
    "expansion_trigger",
    "forecast_driven_expansion",
    "remaining_reserve_deficit_mib",
    "target_timestamp",
    "input_end_timestamp",
    "error",
    "reason",
    "workload_phase",
    "workload_profile",
    "source",
)
ACTUATION_HISTORY_COLUMNS = (
    "timestamp",
    "vm_id",
    "experiment_id",
    "experiment_label",
    "run_id",
    "record_id",
    "record_type",
    "mode",
    "action",
    "previous_mib",
    "requested_mib",
    "observed_mib",
    "adjustment_mib",
    "reason",
    "result",
    "status",
    "verification",
    "actuator_success",
    "prediction_id",
    "predicted_growth_mib",
    "projected_guest_available_mib",
    "required_guest_available_mib",
    "projected_reserve_deficit_mib",
    "expansion_trigger",
    "forecast_driven_expansion",
    "safety_adjusted_target_mib",
    "remaining_reserve_deficit_mib",
    "source",
)


def _empty_controller_events() -> pd.DataFrame:
    return pd.DataFrame(columns=CONTROLLER_EVENT_COLUMNS)


def _experiment_label(started_at, mode, policy, source: str) -> str:
    timestamp = pd.to_datetime(started_at, utc=True, errors="coerce")
    if pd.isna(timestamp):
        time_label = Path(source).name
    else:
        time_label = timestamp.tz_convert("Asia/Kolkata").strftime("%b %d %H:%M IST")
    mode_label = (
        "Unknown" if pd.isna(mode) or not str(mode).strip()
        else str(mode).replace("_", " ").title()
    )
    policy_label = (
        "" if pd.isna(policy) or not str(policy).strip()
        else str(policy).replace("_", " ").title()
    )
    suffix = f" · {policy_label}" if policy_label else ""
    return f"{time_label} · {mode_label}{suffix}"


def _assign_experiment_identity(frame: pd.DataFrame) -> pd.DataFrame:
    """Assign per-startup run identities while retaining the original log source."""
    if frame.empty:
        return frame

    frame = frame.copy()
    provided_experiment_ids = frame.get(
        "experiment_id", pd.Series(pd.NA, index=frame.index)
    ).copy()
    frame["experiment_id"] = pd.NA
    frame["experiment_label"] = pd.NA
    frame["experiment_started_at"] = pd.Series(
        pd.NaT, index=frame.index, dtype="object"
    )
    frame["experiment_ended_at"] = pd.Series(
        pd.NaT, index=frame.index, dtype="object"
    )
    frame["experiment_signature"] = pd.NA
    frame["run_id"] = frame.get("run_id", pd.Series(pd.NA, index=frame.index))

    for source, source_rows in frame.groupby("source", sort=False, dropna=False):
        ordered_indices = sorted(
            source_rows.index,
            key=lambda index: int(str(frame.at[index, "record_id"]).rsplit(":", 1)[-1])
            if str(frame.at[index, "record_id"]).rsplit(":", 1)[-1].isdigit()
            else index,
        )
        run_number = 0
        current_indices: list[int] = []
        current_started_at = pd.NaT
        current_mode = None
        current_policy = None
        current_has_startup = False

        def finish_run() -> None:
            if not current_indices:
                return
            explicit_ids = (
                frame.loc[current_indices, "run_id"]
                .dropna()
                .astype(str)
                .loc[lambda values: values.str.strip().ne("")]
            )
            if explicit_ids.empty:
                explicit_ids = (
                    provided_experiment_ids.loc[current_indices]
                    .dropna()
                    .astype(str)
                    .loc[lambda values: values.str.strip().ne("")]
                )
            run_key = (
                str(explicit_ids.iloc[0])
                if not explicit_ids.empty
                else f"{Path(str(source)).name}::run-{run_number}"
            )
            frame.loc[current_indices, "experiment_id"] = run_key
            frame.loc[current_indices, "run_id"] = run_key
            frame.loc[current_indices, "experiment_started_at"] = current_started_at
            signature = (
                f"{pd.Timestamp(current_started_at).isoformat()}|"
                f"{current_mode}|{current_policy}"
                if current_has_startup and not pd.isna(current_started_at)
                else pd.NA
            )
            frame.loc[current_indices, "experiment_signature"] = signature
            labels = _experiment_label(
                current_started_at, current_mode, current_policy, str(source)
            )
            frame.loc[current_indices, "experiment_label"] = labels
            run_rows = frame.loc[current_indices]
            terminal = run_rows.loc[
                run_rows["event"].isin(["stopped", "shutdown"])
            ]
            if not terminal.empty:
                frame.loc[current_indices, "experiment_ended_at"] = terminal[
                    "timestamp"
                ].max()

        for index in ordered_indices:
            event = str(frame.at[index, "event"])
            if event == "startup":
                if current_indices:
                    finish_run()
                    current_indices = []
                run_number += 1
                current_started_at = frame.at[index, "timestamp"]
                current_mode = frame.at[index, "mode"]
                current_policy = frame.at[index, "allocation_policy"]
                current_has_startup = True
            elif run_number == 0:
                run_number = 1
                current_started_at = frame.at[index, "timestamp"]
            if pd.isna(current_mode) and not pd.isna(frame.at[index, "mode"]):
                current_mode = frame.at[index, "mode"]
            if pd.isna(current_policy) and not pd.isna(
                frame.at[index, "allocation_policy"]
            ):
                current_policy = frame.at[index, "allocation_policy"]
            if (
                pd.isna(frame.at[index, "mode"])
                and not pd.isna(current_mode)
                and str(current_mode).strip()
            ):
                frame.at[index, "mode"] = current_mode
            current_indices.append(index)

        finish_run()
    return frame


def _drop_copied_run_records(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty or not {"experiment_signature", "source"}.issubset(frame):
        return frame
    metadata = {
        "record_id",
        "source",
        "experiment_id",
        "experiment_label",
        "experiment_started_at",
        "experiment_ended_at",
        "experiment_signature",
        "run_id",
    }
    kept_indices = []
    seen_copies: dict[tuple[str, str], str] = {}
    seen_in_source: set[tuple[str, str, str]] = set()
    for index, row in frame.iterrows():
        signature = row.get("experiment_signature")
        source = str(row.get("source", ""))
        if pd.isna(signature) or not str(signature):
            kept_indices.append(index)
            continue
        payload = {
            key: value
            for key, value in row.items()
            if key not in metadata and not _is_scalar_missing(value)
        }
        try:
            serialized = json.dumps(payload, sort_keys=True, default=str)
        except (TypeError, ValueError):
            kept_indices.append(index)
            continue
        key = (str(signature), serialized)
        source_key = (*key, source)
        prior_source = seen_copies.get(key)
        if prior_source is not None and prior_source != source:
            continue
        if source_key in seen_in_source:
            kept_indices.append(index)
            continue
        seen_in_source.add(source_key)
        seen_copies.setdefault(key, source)
        kept_indices.append(index)
    return frame.loc[kept_indices].copy()


def _is_scalar_missing(value) -> bool:
    if value is None or value is pd.NA:
        return True
    try:
        missing = pd.isna(value)
    except (TypeError, ValueError):
        return False
    return isinstance(missing, bool) and missing


def verified_successful_actions(records: pd.DataFrame) -> pd.DataFrame:
    """One conservative classification used by dashboard summaries and charts."""
    if records.empty:
        return records.copy()
    required = ("record_type", "mode", "result", "verification", "observed_mib")
    if any(column not in records for column in required):
        return records.iloc[0:0].copy()
    mask = (
        records["record_type"].eq("action")
        & records["mode"].eq("live")
        & records["result"].eq("success")
        & records["verification"].eq("verified")
        & records["observed_mib"].notna()
    )
    if "actuator_success" in records:
        mask &= ~(
            records["actuator_success"]
            .astype("string")
            .str.lower()
            .eq("false")
            .fillna(False)
        )
    return records.loc[mask].copy()


def verified_initial_allocations(controller_events: pd.DataFrame) -> pd.DataFrame:
    """Return live-run baseline allocations read from libvirt before monitoring."""
    columns = ["timestamp", "vm_id", "initial_allocation_mib"]
    if controller_events.empty or not {"event", "vm_id", "mode", "baseline_kib"}.issubset(
        controller_events.columns
    ):
        return pd.DataFrame(columns=columns)

    baseline = controller_events.loc[
        controller_events["event"].eq("baseline_captured")
        & controller_events["mode"].eq("live")
    ].copy()
    if baseline.empty:
        return pd.DataFrame(columns=columns)

    baseline["timestamp"] = pd.to_datetime(
        baseline.get("timestamp"), utc=True, errors="coerce"
    )
    baseline["initial_allocation_mib"] = pd.to_numeric(
        baseline["baseline_kib"], errors="coerce"
    ) / 1024.0
    baseline = baseline.dropna(
        subset=["timestamp", "vm_id", "initial_allocation_mib"]
    )
    baseline = baseline.loc[baseline["initial_allocation_mib"] > 0]
    return (
        baseline.sort_values("timestamp", kind="stable")
        .drop_duplicates("vm_id", keep="first")
        [columns]
        .reset_index(drop=True)
    )


def allocation_summary(
    records: pd.DataFrame,
    initial_allocations: pd.DataFrame | None = None,
) -> dict:
    verified = verified_successful_actions(records)
    if "adjustment_mib" not in verified:
        verified["adjustment_mib"] = (
            pd.to_numeric(
                verified.get("observed_mib", pd.Series(index=verified.index)),
                errors="coerce",
            )
            - pd.to_numeric(
                verified.get("previous_mib", pd.Series(index=verified.index)),
                errors="coerce",
            )
        )
    verified["adjustment_mib"] = pd.to_numeric(
        verified["adjustment_mib"], errors="coerce"
    )
    verified = verified.dropna(subset=["adjustment_mib"])
    if "timestamp" in verified:
        verified = verified.sort_values("timestamp", kind="stable")

    per_vm_rows = []
    if initial_allocations is not None:
        initial_rows = initial_allocations.copy()
        if {
            "vm_id",
            "initial_allocation_mib",
        }.issubset(initial_rows.columns):
            initial_rows["initial_allocation_mib"] = pd.to_numeric(
                initial_rows["initial_allocation_mib"], errors="coerce"
            )
            initial_rows = initial_rows.dropna(
                subset=["vm_id", "initial_allocation_mib"]
            )
        else:
            initial_rows = pd.DataFrame(
                columns=["vm_id", "initial_allocation_mib"]
            )
        initial_by_vm = (
            initial_rows.drop_duplicates("vm_id", keep="first")
            .set_index("vm_id")["initial_allocation_mib"]
            .to_dict()
        )
        action_vms = (
            set(verified["vm_id"].dropna())
            if "vm_id" in verified
            else set()
        )
        all_vms = sorted(set(initial_by_vm) | action_vms)
        for vm_id in all_vms:
            initial_value = initial_by_vm.get(vm_id)
            vm_actions = (
                verified.loc[verified["vm_id"] == vm_id]
                if "vm_id" in verified
                else pd.DataFrame()
            )
            observed = pd.to_numeric(
                vm_actions.get("observed_mib", pd.Series(dtype=float)),
                errors="coerce",
            ).dropna()
            final_value = (
                float(observed.iloc[-1])
                if not observed.empty
                else float(initial_value)
                if initial_value is not None
                else None
            )
            per_vm_rows.append(
                {
                    "vm_id": vm_id,
                    "initial_mib": (
                        float(initial_value)
                        if initial_value is not None
                        else None
                    ),
                    "final_mib": final_value,
                    "net_change_mib": (
                        final_value - float(initial_value)
                        if initial_value is not None and final_value is not None
                        else None
                    ),
                }
            )
    else:
        for vm_id, vm_actions in verified.groupby(
            "vm_id", sort=True, dropna=False
        ):
            vm_actions = (
                vm_actions.sort_values("timestamp", kind="stable")
                if "timestamp" in vm_actions
                else vm_actions
            )
            previous = pd.to_numeric(
                vm_actions.get("previous_mib", pd.Series(dtype=float)),
                errors="coerce",
            ).dropna()
            observed = pd.to_numeric(
                vm_actions.get("observed_mib", pd.Series(dtype=float)),
                errors="coerce",
            ).dropna()
            initial_value = float(previous.iloc[0]) if not previous.empty else None
            final_value = float(observed.iloc[-1]) if not observed.empty else None
            per_vm_rows.append(
                {
                    "vm_id": vm_id,
                    "initial_mib": initial_value,
                    "final_mib": final_value,
                    "net_change_mib": (
                        final_value - initial_value
                        if initial_value is not None and final_value is not None
                        else None
                    ),
                }
            )
    per_vm = pd.DataFrame(per_vm_rows)
    if per_vm.empty:
        per_vm = pd.DataFrame(
            columns=["vm_id", "initial_mib", "final_mib", "net_change_mib"]
        )
    initial_values = pd.to_numeric(
        per_vm["initial_mib"], errors="coerce"
    ).dropna()
    final_values = pd.to_numeric(
        per_vm["final_mib"], errors="coerce"
    ).dropna()
    complete_totals = (
        len(initial_values) == len(per_vm)
        and len(final_values) == len(per_vm)
        and not per_vm.empty
        and (
            initial_allocations is None
            or set(action_vms).issubset(initial_by_vm)
        )
    )
    initial_total = float(initial_values.sum()) if complete_totals else None
    final_total = float(final_values.sum()) if complete_totals else None
    net_change = (
        final_total - initial_total
        if initial_total is not None and final_total is not None
        else None
    )
    gross_added = float(
        verified.loc[
            verified["adjustment_mib"] > 0, "adjustment_mib"
        ].sum()
    )
    gross_reclaimed = float(
        -verified.loc[
            verified["adjustment_mib"] < 0, "adjustment_mib"
        ].sum()
    )
    return {
        "verified_actions": len(verified),
        "increases": int((verified["adjustment_mib"] > 0).sum()),
        "decreases": int((verified["adjustment_mib"] < 0).sum()),
        "gross_added_mib": gross_added,
        "gross_reclaimed_mib": gross_reclaimed,
        "initial_total_mib": initial_total,
        "final_total_mib": final_total,
        "net_change_mib": net_change,
        "reduction_pct": (
            100.0 * (initial_total - final_total) / initial_total
            if initial_total and final_total is not None
            else None
        ),
        "per_vm": per_vm,
    }


@lru_cache(maxsize=1)
def load_lstm():
    if str(PHASE3_DIR) not in sys.path:
        sys.path.insert(0, str(PHASE3_DIR))
    previous_cwd = Path.cwd()
    try:
        os.chdir(PROJECT_ROOT)
        with redirect_stdout(StringIO()):
            from live_lstm_inference import (
                POLL_INTERVAL_SECONDS,
                SEQUENCE_LENGTH,
                feature_scaler,
                model,
                model_config,
                recommended_allocation,
                target_scaler,
            )
    finally:
        os.chdir(previous_cwd)

    return {
        "model": model,
        "feature_scaler": feature_scaler,
        "target_scaler": target_scaler,
        "config": model_config,
        "features": list(model_config["features"]),
        "sequence_length": SEQUENCE_LENGTH,
        "forecast_horizon": int(model_config["forecast_horizon"]),
        "poll_interval_seconds": POLL_INTERVAL_SECONDS,
        "safety_margin": float(model_config["safety_margin_mib"]),
        "allocation_step": int(model_config["allocation_step_mib"]),
        "min_memory": int(model_config["min_memory_mib"]),
        "max_memory": int(model_config["max_memory_mib"]),
        "recommended_allocation": recommended_allocation,
    }


def _normalize_history(frames: list[pd.DataFrame], limit: int) -> pd.DataFrame:
    nonempty = [frame for frame in frames if frame is not None and not frame.empty]
    if not nonempty:
        return pd.DataFrame()
    combined = pd.concat(nonempty, ignore_index=True, sort=False)
    if "timestamp" not in combined or "vm_id" not in combined:
        return pd.DataFrame()
    combined["timestamp"] = pd.to_datetime(combined["timestamp"], utc=True, errors="coerce")
    combined = combined.dropna(subset=["timestamp", "vm_id"])
    dedupe_columns = ["timestamp", "vm_id"]
    dedupe_columns.extend(
        column
        for column in ("source", "source_file", "experiment_id")
        if column in combined
    )
    combined = combined.drop_duplicates(dedupe_columns, keep="last")
    combined = combined.sort_values(["timestamp", "vm_id"], kind="stable")
    combined = combined.groupby("vm_id", group_keys=False, sort=False).tail(limit)
    return combined.sort_values(["timestamp", "vm_id"], kind="stable").reset_index(drop=True)


class DashboardDataService:
    """Read-only bridge to the existing collector, CSV, model, and controller logs."""

    def __init__(self, csv_path: str | Path = CSV_PATH, results_path: str | Path = RESULTS_PATH):
        self.csv_path = Path(csv_path)
        self.results_path = Path(results_path)
        self._lock = threading.RLock()
        self._connection = None
        self._collector = None
        self._last_predictions: dict[str, dict] = {}
        self._last_live_sample_at = 0.0
        self._last_live_frame = pd.DataFrame()
        self._live_history = pd.DataFrame()
        self._last_live_errors: list[str] = []
        self._history_signature: tuple[tuple[str, int, int], ...] | None = None
        self._history_cache = pd.DataFrame()
        self.history_warning: str | None = None
        self._controller_signature: tuple[tuple[str, int, int, int], ...] | None = None
        self._controller_cache = pd.DataFrame()
        self._controller_errors: list[str] = []
        self._controller_file_states: dict[str, dict] = {}
        self.model_loaded = False
        self.model_error: str | None = None
        self.live_status = {name: "Unavailable" for name in VM_NAMES}
        self.libvirt_available = False

    def close(self) -> None:
        with self._lock:
            if self._collector is not None:
                self._collector.close()
                self._collector = None
            if self._connection is not None:
                self._connection.close()
                self._connection = None

    def read_history(self, limit: int = 50000) -> pd.DataFrame:
        paths = [self.csv_path]
        if self.csv_path.resolve() == CSV_PATH.resolve():
            paths.extend(
                path
                for path in sorted(self.csv_path.parent.glob("experiment_*.csv"))
                if path != self.csv_path
            )
        paths = list(dict.fromkeys(paths))
        existing_paths = []
        signatures = []
        access_errors = []
        for path in paths:
            try:
                stat = path.stat()
            except FileNotFoundError:
                continue
            except OSError as exc:
                access_errors.append(f"Could not access {path}: {exc}")
                continue
            existing_paths.append(path)
            signatures.append((str(path.resolve()), stat.st_mtime_ns, stat.st_size))
        signature = tuple(signatures)
        if not existing_paths:
            self._history_signature = None
            self._history_cache = pd.DataFrame()
            self.history_warning = (
                f"Historical telemetry CSV files were not found in {self.csv_path.parent}"
            )
            return pd.DataFrame()
        if signature == self._history_signature:
            return self._history_cache.copy()
        frames = []
        warnings = access_errors.copy()
        malformed_count = 0
        invalid_timestamps = 0
        invalid_vm_ids = 0
        duplicate_count = 0
        for path, (_, _, size) in zip(existing_paths, signature):
            if size == 0:
                warnings.append(f"Skipped empty historical telemetry CSV: {path.name}")
                continue
            malformed_lines = []
            try:
                frame = pd.read_csv(
                    path,
                    engine="python",
                    on_bad_lines=lambda values: malformed_lines.append(values),
                )
            except (
                OSError,
                pd.errors.ParserError,
                pd.errors.EmptyDataError,
                UnicodeError,
            ) as exc:
                warnings.append(f"Could not read historical telemetry CSV {path.name}: {exc}")
                continue
            malformed_count += len(malformed_lines)
            if frame.empty:
                warnings.append(f"Historical telemetry CSV contains no valid rows: {path.name}")
                continue
            missing_columns = {"timestamp", "vm_id"} - set(frame.columns)
            if missing_columns:
                warnings.append(
                    f"Historical telemetry CSV {path.name} is missing "
                    f"required column(s): {', '.join(sorted(missing_columns))}"
                )
                continue
            parsed_timestamps = pd.to_datetime(
                frame["timestamp"], utc=True, errors="coerce"
            )
            invalid_timestamps += int(parsed_timestamps.isna().sum())
            frame["timestamp"] = parsed_timestamps
            frame["vm_id"] = frame["vm_id"].astype("string").str.strip()
            frame.loc[frame["vm_id"] == "", "vm_id"] = pd.NA
            invalid_vm_ids += int(frame["vm_id"].isna().sum())
            frame["source"] = "Historical experiment CSV"
            frame["source_file"] = path.name
            if "experiment_id" in frame and "experiment_label" not in frame:
                labels = {}
                for experiment_id, run in frame.dropna(
                    subset=["experiment_id"]
                ).groupby("experiment_id", sort=False):
                    timestamp = run["timestamp"].min()
                    time_label = (
                        timestamp.tz_convert("Asia/Kolkata").strftime(
                            "%b %d %H:%M IST"
                        )
                        if pd.notna(timestamp)
                        else "Unknown time"
                    )
                    profile = (
                        str(run["workload_profile"].dropna().iloc[0]).replace(
                            "_", " "
                        )
                        if "workload_profile" in run
                        and run["workload_profile"].notna().any()
                        else "experiment"
                    )
                    labels[experiment_id] = (
                        f"{time_label} · {profile} · {path.name}"
                    )
                frame["experiment_label"] = frame["experiment_id"].map(labels)
            valid_rows = frame.dropna(subset=["timestamp", "vm_id"])
            dedupe_columns = ["timestamp", "vm_id", "source", "source_file"]
            dedupe_columns.extend(
                column for column in ("experiment_id",) if column in valid_rows
            )
            duplicate_count += int(valid_rows.duplicated(dedupe_columns).sum())
            frames.append(frame)
        if malformed_count:
            warnings.append(f"Skipped {malformed_count} malformed CSV row(s)")
        if invalid_timestamps:
            warnings.append(
                f"Ignored {invalid_timestamps} row(s) with invalid timestamps"
            )
        if invalid_vm_ids:
            warnings.append(
                f"Ignored {invalid_vm_ids} row(s) with missing VM identifiers"
            )
        if duplicate_count:
            warnings.append(
                f"Removed {duplicate_count} duplicate VM/timestamp row(s) within matching experiment runs"
            )
        normalized = _normalize_history(frames, limit)
        if normalized.empty and not warnings:
            warnings.append("Historical telemetry CSV files contain no valid rows")
        self._history_signature = signature
        self._history_cache = normalized.copy()
        self.history_warning = "; ".join(warnings) if warnings else None
        return normalized.copy()

    def host_memory(self) -> dict:
        values = {}
        try:
            with open("/proc/meminfo", "r", encoding="ascii") as meminfo:
                for line in meminfo:
                    if line.startswith(
                        ("MemTotal:", "MemAvailable:", "SwapTotal:", "SwapFree:")
                    ):
                        key, raw_value = line.split(":", 1)
                        values[key] = float(raw_value.split()[0]) / 1024.0
        except (OSError, ValueError, IndexError):
            return {
                "total_mib": None,
                "available_mib": None,
                "used_mib": None,
                "swap_total_mib": None,
                "swap_used_mib": None,
            }
        total = values.get("MemTotal")
        available = values.get("MemAvailable")
        swap_total = values.get("SwapTotal")
        swap_free = values.get("SwapFree")
        return {
            "total_mib": total,
            "available_mib": available,
            "used_mib": total - available if total is not None and available is not None else None,
            "swap_total_mib": swap_total,
            "swap_used_mib": (
                swap_total - swap_free
                if swap_total is not None and swap_free is not None
                else None
            ),
        }

    def _ensure_collector(self, libvirt):
        if self._connection is None:
            self._connection = libvirt.openReadOnly("qemu:///system")
            if self._connection is None:
                raise RuntimeError("Could not open read-only qemu:///system libvirt connection")
        active_names = []
        statuses = {}
        for name in VM_NAMES:
            try:
                domain = self._connection.lookupByName(name)
                statuses[name] = "Running" if domain.isActive() else "Stopped"
                if statuses[name] == "Running":
                    active_names.append(name)
            except Exception:
                statuses[name] = "Unavailable"
        self.live_status = statuses
        if self._collector is None or set(self._collector.domains) != set(active_names):
            if self._collector is not None:
                self._collector.close()
            self._collector = None
            if active_names:
                if str(PHASE3_DIR) not in sys.path:
                    sys.path.insert(0, str(PHASE3_DIR))
                from live_telemetry_collector import LiveTelemetryCollector

                self._collector = LiveTelemetryCollector(
                    active_names, uri="qemu:///system", connection=self._connection
                )
        return active_names

    def collect_live(self) -> tuple[pd.DataFrame, list[str]]:
        errors: list[str] = []
        with self._lock:
            now = time.monotonic()
            if self._last_live_sample_at and now - self._last_live_sample_at < POLL_INTERVAL_SECONDS:
                return self._last_live_frame.copy(), list(self._last_live_errors)
            self._last_live_sample_at = now
            try:
                import libvirt

                active_names = self._ensure_collector(libvirt)
                self.libvirt_available = True
                if not active_names or self._collector is None:
                    self._last_live_frame = pd.DataFrame()
                    self._last_live_errors = errors
                    return self._last_live_frame.copy(), list(errors)
                rows = []
                for name in active_names:
                    try:
                        row = self._collector.sample(
                            name, workload_profile="dashboard", phase="live"
                        )
                        # domain.info()[2] is libvirt's current assigned memory;
                        # keep it distinct from guest MemAvailable/MemUsed.
                        info = self._collector.domains[name].info()
                        row["current_allocation_mib"] = (
                            float(info[2]) / 1024.0 if len(info) > 2 else None
                        )
                        row["source"] = "Live collector"
                        rows.append(row)
                        if row.get("collection_errors"):
                            errors.append(str(row["collection_errors"]))
                    except Exception as exc:
                        errors.append(f"{name}: live telemetry collection failed: {exc}")
                self._last_live_frame = pd.DataFrame(rows)
                self._live_history = _normalize_history(
                    [self._live_history, self._last_live_frame],
                    LIVE_HISTORY_LIMIT,
                )
                self._last_live_errors = list(errors)
                return self._last_live_frame.copy(), list(errors)
            except Exception as exc:
                self.libvirt_available = False
                self.live_status = {name: "Unavailable" for name in VM_NAMES}
                if self._collector is not None:
                    self._collector.close()
                    self._collector = None
                if self._connection is not None:
                    try:
                        self._connection.close()
                    finally:
                        self._connection = None
                errors = [f"Live libvirt collection unavailable: {exc}"]
                self._last_live_frame = pd.DataFrame()
                self._last_live_errors = errors
                return self._last_live_frame.copy(), list(errors)

    def combine_live_and_history(
        self,
        limit: int = 50000,
        csv_history: pd.DataFrame | None = None,
    ) -> tuple[pd.DataFrame, list[str]]:
        if csv_history is None:
            csv_history = self.read_history(limit)
        _, errors = self.collect_live()
        with self._lock:
            live_history = self._live_history.copy()
        combined = _normalize_history([csv_history, live_history], limit)
        return combined, errors

    def predict(self, history: pd.DataFrame, vm_name: str) -> dict:
        result = {
            "predicted_mib": None,
            "recommended_mib": None,
            "timestamp": None,
            "target_timestamp": None,
            "horizon_samples": None,
            "status": "Unavailable",
            "error": None,
        }
        try:
            vm_state = self.live_status.get(vm_name, "Unavailable")
            if vm_state != "Running" or not self.libvirt_available:
                result["status"] = (
                    "VM is stopped"
                    if vm_state == "Stopped"
                    else "Live VM state is unavailable"
                )
                return result
            if (
                history.empty
                or "vm_id" not in history
                or "source" not in history
                or not (
                    (history["vm_id"] == vm_name)
                    & (history["source"] == "Live collector")
                ).any()
            ):
                result["status"] = "Waiting for live collector samples"
                return result
            lstm = load_lstm()
            self.model_loaded = True
            self.model_error = None
            features = lstm["features"]
            if any(name not in history for name in features):
                result["status"] = "Insufficient telemetry"
                return result
            samples = history.loc[history["vm_id"] == vm_name].copy()
            samples = samples.loc[samples["source"] == "Live collector"]
            samples["timestamp"] = pd.to_datetime(
                samples["timestamp"], utc=True, errors="coerce"
            )
            samples = samples.dropna(subset=features + ["timestamp"])
            samples = samples.sort_values("timestamp", kind="stable")
            samples = samples.tail(lstm["sequence_length"])
            if len(samples) != lstm["sequence_length"]:
                result["status"] = (
                    f"Waiting for {lstm['sequence_length'] - len(samples)} more valid samples"
                )
                return result
            gaps = samples["timestamp"].diff().dt.total_seconds().dropna()
            if not gaps.empty and (gaps <= 0).any():
                result["status"] = "Invalid sample order"
                return result
            if not gaps.empty and (gaps > MAX_SAMPLE_GAP_SECONDS).any():
                result["status"] = "Insufficient contiguous telemetry"
                return result

            import numpy as np

            sequence = samples[features].to_numpy(dtype=np.float32)
            if not np.isfinite(sequence).all():
                result["status"] = "Invalid telemetry values"
                return result
            input_timestamp = samples["timestamp"].iloc[-1]
            input_age = max(
                0.0, (pd.Timestamp.now(tz="UTC") - input_timestamp).total_seconds()
            )
            if input_age > MAX_SAMPLE_GAP_SECONDS:
                result["status"] = "Live telemetry is stale"
                return result
            signature = (
                input_timestamp.isoformat(),
                tuple(float(value) for value in sequence.ravel()),
            )
            cached = self._last_predictions.get(vm_name)
            if cached and cached["signature"] == signature:
                cached_result = cached["result"].copy()
                cached_result["stale_seconds"] = max(
                    0.0, (pd.Timestamp.now(tz="UTC") - input_timestamp).total_seconds()
                )
                return cached_result
            scaled = lstm["feature_scaler"].transform(
                pd.DataFrame(sequence, columns=features)
            )
            model_input = np.asarray(scaled).reshape(
                1, lstm["sequence_length"], len(features)
            )
            scaled_prediction = np.asarray(
                lstm["model"].predict(model_input, verbose=0)
            )
            if scaled_prediction.shape != (1, 1) or not np.isfinite(scaled_prediction).all():
                raise RuntimeError(f"Existing LSTM returned invalid output shape/values: {scaled_prediction.shape}")
            prediction = np.asarray(
                lstm["target_scaler"].inverse_transform(scaled_prediction)
            )
            predicted_mib = float(prediction[0, 0])
            if not np.isfinite(predicted_mib) or predicted_mib < 0:
                raise RuntimeError("Existing LSTM returned invalid predicted memory")
            target_timestamp = input_timestamp + pd.Timedelta(
                seconds=lstm["forecast_horizon"] * lstm["poll_interval_seconds"]
            )
            prediction_result = {
                **result,
                "predicted_mib": predicted_mib,
                "recommended_mib": float(lstm["recommended_allocation"](predicted_mib)),
                "timestamp": input_timestamp.isoformat(),
                "target_timestamp": target_timestamp.isoformat(),
                "horizon_samples": lstm["forecast_horizon"],
                "status": "Loaded",
                "stale_seconds": max(
                    0.0, (pd.Timestamp.now(tz="UTC") - input_timestamp).total_seconds()
                ),
            }
            self._last_predictions[vm_name] = {
                "signature": signature,
                "result": prediction_result.copy(),
            }
            return prediction_result
        except (ImportError, OSError, ValueError, RuntimeError, KeyError) as exc:
            result["status"] = "Unavailable"
            result["error"] = str(exc)
            self.model_error = str(exc)
            return result

    def controller_events(self) -> tuple[pd.DataFrame, list[str]]:
        paths = sorted(self.results_path.glob("*.jsonl"))
        signature_items = []
        errors = []
        path_stats = {}
        for path in paths:
            try:
                stat = path.stat()
            except OSError as exc:
                errors.append(f"{path.name}: could not inspect controller log ({exc})")
                continue
            signature_items.append(
                (path.name, stat.st_ino, stat.st_mtime_ns, stat.st_size)
            )
            path_stats[path.name] = stat
        signature = tuple(signature_items)
        if signature == self._controller_signature:
            return self._controller_cache.copy(), list(self._controller_errors)

        if not paths:
            errors.append(f"No controller JSONL logs found under {self.results_path}")
        for path in paths:
            stat = path_stats.get(path.name)
            if stat is None:
                continue
            state = self._controller_file_states.get(path.name)
            if (
                state is None
                or state["inode"] != stat.st_ino
                or stat.st_size < state["offset"]
                or (
                    stat.st_size == state["last_size"]
                    and stat.st_mtime_ns != state["last_mtime_ns"]
                )
            ):
                state = {
                    "inode": stat.st_ino,
                    "offset": 0,
                    "line_number": 0,
                    "last_size": 0,
                    "last_mtime_ns": stat.st_mtime_ns,
                    "records": [],
                    "errors": [],
                }
                self._controller_file_states[path.name] = state
            try:
                if stat.st_size > state["offset"]:
                    with path.open("rb") as log_file:
                        log_file.seek(state["offset"])
                        content = log_file.read()
                    segments = content.split(b"\n")
                    complete_segments = segments[:-1]
                    consumed_bytes = sum(len(segment) + 1 for segment in complete_segments)
                    for segment in complete_segments:
                        state["line_number"] += 1
                        line_number = state["line_number"]
                        if not segment.strip():
                            continue
                        try:
                            line = segment.decode("utf-8")
                            event = json.loads(line)
                        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                            state["errors"].append(
                                f"{path.name}:{line_number}: invalid or malformed JSON ({exc})"
                            )
                            continue
                        if not isinstance(event, dict):
                            state["errors"].append(
                                f"{path.name}:{line_number}: expected a JSON object; skipped record"
                            )
                            continue
                        event["source"] = path.name
                        event["record_id"] = f"{path.name}:{line_number}"
                        state["records"].append(event)
                    state["offset"] += consumed_bytes
                    if state["offset"] < stat.st_size:
                        errors.append(
                            f"{path.name}: incomplete final JSONL line is waiting for its newline"
                        )
                state["last_size"] = stat.st_size
                state["last_mtime_ns"] = stat.st_mtime_ns
            except OSError as exc:
                state["errors"].append(
                    f"{path.name}: could not read controller log ({exc})"
                )
        current_names = set(path_stats)
        self._controller_file_states = {
            name: state
            for name, state in self._controller_file_states.items()
            if name in current_names
        }
        rows = [
            record
            for name in sorted(self._controller_file_states)
            for record in self._controller_file_states[name]["records"]
        ]
        errors.extend(
            error
            for name in sorted(self._controller_file_states)
            for error in self._controller_file_states[name]["errors"]
        )
        frame = pd.DataFrame(rows)
        if frame.empty:
            self._controller_signature = signature
            self._controller_cache = _empty_controller_events()
            self._controller_errors = errors
            return self._controller_cache.copy(), errors
        for column in CONTROLLER_EVENT_COLUMNS:
            if column not in frame:
                frame[column] = pd.NA
        frame["timestamp"] = pd.to_datetime(frame.get("timestamp"), utc=True, errors="coerce")
        frame = frame.dropna(subset=["timestamp"])
        frame = _assign_experiment_identity(frame)
        frame = _drop_copied_run_records(frame)
        frame = frame.sort_values("timestamp", kind="stable")
        frame = frame.reset_index(drop=True)
        self._controller_signature = signature
        self._controller_cache = frame.copy()
        self._controller_errors = list(errors)
        return frame, errors

    def prediction_history(self, controller_events: pd.DataFrame) -> pd.DataFrame:
        if controller_events.empty or "event" not in controller_events:
            return pd.DataFrame()
        if not {"vm_id", "predicted_memory_mib", "target_timestamp"}.issubset(
            controller_events.columns
        ):
            return pd.DataFrame()
        predictions = controller_events.loc[
            controller_events["event"] == "prediction"
        ].copy()
        if predictions.empty:
            return predictions
        predictions["predicted_memory_mib"] = pd.to_numeric(
            predictions["predicted_memory_mib"], errors="coerce"
        )
        predictions["target_timestamp"] = pd.to_datetime(
            predictions["target_timestamp"], utc=True, errors="coerce"
        )
        return predictions.dropna(
            subset=["vm_id", "predicted_memory_mib", "target_timestamp"]
        ).sort_values("target_timestamp", kind="stable")

    def telemetry_history(self, controller_events: pd.DataFrame) -> pd.DataFrame:
        if controller_events.empty or "event" not in controller_events:
            return pd.DataFrame()
        telemetry = controller_events.loc[
            controller_events["event"].eq("telemetry")
        ].copy()
        if telemetry.empty or not {"timestamp", "vm_id"}.issubset(telemetry):
            return pd.DataFrame()
        telemetry["timestamp"] = pd.to_datetime(
            telemetry["timestamp"], utc=True, errors="coerce"
        )
        for column in (
            "guest_memory_used_mib",
            "guest_available_mib",
            "guest_memory_available_mib",
            "guest_swap_used_mib",
            "cpu_utilization_pct",
            "current_kib",
        ):
            if column not in telemetry:
                telemetry[column] = pd.NA
            telemetry[column] = pd.to_numeric(telemetry[column], errors="coerce")
        if "guest_memory_available_mib" not in telemetry:
            telemetry["guest_memory_available_mib"] = telemetry[
                "guest_available_mib"
            ]
        else:
            telemetry["guest_memory_available_mib"] = telemetry[
                "guest_memory_available_mib"
            ].fillna(telemetry["guest_available_mib"])
        telemetry["current_allocation_mib"] = telemetry["current_kib"] / 1024.0
        telemetry["source"] = "Controller JSONL telemetry"
        return telemetry.dropna(subset=["timestamp", "vm_id"]).sort_values(
            "timestamp", kind="stable"
        )

    def allocation_history(self, controller_events: pd.DataFrame) -> pd.DataFrame:
        if controller_events.empty or "event" not in controller_events:
            return pd.DataFrame(
                columns=[
                    "timestamp", "vm_id", "record_id", "previous_mib",
                    "requested_mib", "new_mib", "adjustment_mib", "action",
                    "reason", "result", "status", "verification",
                    "predicted_growth_mib", "projected_guest_available_mib",
                    "required_guest_available_mib",
                    "projected_reserve_deficit_mib", "expansion_trigger",
                    "forecast_driven_expansion", "safety_adjusted_target_mib",
                    "remaining_reserve_deficit_mib", "source",
                ]
            )
        mode = controller_events.get(
            "mode", pd.Series(pd.NA, index=controller_events.index)
        )
        actions = controller_events.loc[
            (controller_events["event"] == "action")
            & (mode.isna() | mode.eq("live"))
        ].copy()
        if actions.empty:
            return self.allocation_history(controller_events.iloc[0:0])
        for column in (
            "timestamp", "vm_id", "record_id", "requested_kib", "observed_kib",
            "current_kib", "action", "error", "result", "verification", "source",
            "verified_actual_allocation_mib", "experiment_id",
            "experiment_label", "run_id", "actuator_success",
            "predicted_growth_mib", "projected_guest_available_mib",
            "required_guest_available_mib", "projected_reserve_deficit_mib",
            "expansion_trigger", "forecast_driven_expansion",
            "safety_adjusted_target_mib", "remaining_reserve_deficit_mib",
        ):
            if column not in actions:
                actions[column] = pd.NA
        actions["source"] = actions["source"].fillna("controller JSONL")
        actions["previous_mib"] = pd.to_numeric(
            actions.get("current_kib", pd.Series(index=actions.index, dtype=object)),
            errors="coerce",
        ) / 1024.0
        actions["requested_mib"] = pd.to_numeric(
            actions.get("requested_kib", pd.Series(index=actions.index, dtype=object)),
            errors="coerce",
        ) / 1024.0
        actions["new_mib"] = pd.to_numeric(
            actions.get("observed_kib", pd.Series(index=actions.index, dtype=object)),
            errors="coerce",
        ) / 1024.0
        verified_allocation = pd.to_numeric(
            actions["verified_actual_allocation_mib"], errors="coerce"
        )
        actions["new_mib"] = actions["new_mib"].fillna(verified_allocation)
        actions["adjustment_mib"] = actions["new_mib"] - actions["previous_mib"]
        actions["reason"] = actions.get(
            "error", pd.Series("", index=actions.index, dtype=object)
        ).fillna("")
        result = actions.get(
            "result", pd.Series(pd.NA, index=actions.index, dtype="object")
        )
        verification = actions.get(
            "verification", pd.Series(pd.NA, index=actions.index, dtype="object")
        )
        actions["result"] = result
        actions["verification"] = verification
        has_readback = actions["new_mib"].notna()
        actions["status"] = "Result unavailable (not verified)"
        actions.loc[
            result.eq("success") & verification.eq("verified") & has_readback,
            "status",
        ] = "Succeeded (verified)"
        actions.loc[
            result.eq("success")
            & (~verification.eq("verified") | ~has_readback),
            "status",
        ] = (
            "Unverified (readback unavailable)"
        )
        actions.loc[result.isin(["error", "failed"]), "status"] = "Failed"
        actions.loc[result.eq("recovered"), "status"] = (
            "Recovered (unsafe decrease rolled back)"
        )
        actions.loc[result.astype(str).str.startswith("blocked"), "status"] = (
            "Blocked (not executed)"
        )
        actuator_failed = (
            actions["actuator_success"]
            .astype("string")
            .str.lower()
            .eq("false")
            .fillna(False)
        )
        actions.loc[actuator_failed, "status"] = "Failed (actuator reported failure)"
        return actions[
            [
                    "timestamp", "vm_id", "experiment_id", "experiment_label",
                "run_id", "record_id", "previous_mib",
                "requested_mib", "new_mib", "adjustment_mib", "action",
                    "reason", "result", "status", "verification",
                    "actuator_success", "predicted_growth_mib",
                    "projected_guest_available_mib",
                    "required_guest_available_mib",
                    "projected_reserve_deficit_mib", "expansion_trigger",
                    "forecast_driven_expansion", "safety_adjusted_target_mib",
                    "remaining_reserve_deficit_mib", "source",
            ]
        ].sort_values("timestamp", ascending=False)

    def actuation_history(self, controller_events: pd.DataFrame) -> pd.DataFrame:
        if controller_events.empty or "event" not in controller_events:
            return pd.DataFrame(columns=ACTUATION_HISTORY_COLUMNS)
        mode = controller_events.get(
            "mode", pd.Series(pd.NA, index=controller_events.index)
        )

        relevant = controller_events.loc[
            (
                (controller_events["event"] == "decision")
                & mode.isin(["dry_run", "live"])
            )
            | (
                (controller_events["event"] == "action_dispatch")
                & (mode.isna() | mode.eq("live"))
            )
            | (
                (controller_events["event"] == "action")
                & (mode.isna() | mode.eq("live"))
            )
            | (
                (controller_events["event"] == "safety_recovery")
                & (mode.isna() | mode.eq("live"))
            )
        ].copy()
        if relevant.empty:
            return pd.DataFrame(columns=ACTUATION_HISTORY_COLUMNS)
        for column in ACTUATION_HISTORY_COLUMNS:
            if column not in relevant:
                relevant[column] = pd.NA
        if "verified_actual_allocation_mib" not in relevant:
            relevant["verified_actual_allocation_mib"] = pd.NA

        def numeric_column(name: str) -> pd.Series:
            values = relevant[name] if name in relevant else pd.Series(
                pd.NA, index=relevant.index, dtype="object"
            )
            return pd.to_numeric(values, errors="coerce")

        relevant["previous_mib"] = numeric_column("current_kib") / 1024.0
        requested_mib = numeric_column("requested_kib") / 1024.0
        recommended_mib = pd.to_numeric(
            relevant.get("recommended_mib", pd.Series(pd.NA, index=relevant.index)),
            errors="coerce",
        )
        relevant["requested_mib"] = requested_mib.fillna(recommended_mib)
        relevant["observed_mib"] = numeric_column("observed_kib") / 1024.0
        verified_allocation = pd.to_numeric(
            relevant["verified_actual_allocation_mib"], errors="coerce"
        )
        relevant["observed_mib"] = relevant["observed_mib"].fillna(
            verified_allocation
        )
        requested_adjustment = relevant["requested_mib"] - relevant["previous_mib"]
        observed_adjustment = relevant["observed_mib"] - relevant["previous_mib"]
        relevant["adjustment_mib"] = observed_adjustment.where(
            relevant["observed_mib"].notna(), requested_adjustment
        )
        errors = relevant.get("error", pd.Series("", index=relevant.index, dtype=object))
        reasons = relevant.get("reason", pd.Series("", index=relevant.index, dtype=object))
        relevant["reason"] = errors.fillna("").astype(str).where(
            errors.fillna("").astype(str).str.strip().ne(""),
            reasons.fillna("").astype(str),
        )
        relevant["record_type"] = relevant["event"]
        result = relevant["result"]
        verification = relevant["verification"]
        has_readback = relevant["observed_mib"].notna()
        relevant["status"] = "Result unavailable (not verified)"
        has_result = result.notna() & result.astype(str).str.strip().ne("")
        relevant.loc[has_result, "status"] = (
            "Recorded (not verified): " + result.loc[has_result].astype(str)
        )
        dry_run_decisions = (
            (relevant["event"] == "decision")
            & (relevant["mode"] == "dry_run")
        )
        relevant.loc[
            dry_run_decisions & (relevant["result"] == "would_apply"),
            "status",
        ] = "Proposed (dry-run)"
        relevant.loc[
            dry_run_decisions & relevant["result"].astype(str).str.startswith("hold"),
            "status",
        ] = "Hold (dry-run)"
        relevant.loc[
            dry_run_decisions & relevant["result"].astype(str).str.startswith("blocked"),
            "status",
        ] = "Blocked (dry-run safety)"
        live_decisions = (
            (relevant["event"] == "decision")
            & (relevant["mode"] == "live")
        )
        relevant.loc[
            live_decisions & relevant["result"].astype(str).str.startswith("hold"),
            "status",
        ] = "Hold (not executed)"
        relevant.loc[
            live_decisions & relevant["result"].astype(str).str.startswith("blocked"),
            "status",
        ] = "Blocked (not executed)"
        relevant.loc[
            (relevant["event"] == "action_dispatch"),
            "status",
        ] = "Dispatched"
        verified_success = (
            (relevant["event"] == "action")
            & (relevant["result"] == "success")
            & (verification == "verified")
            & has_readback
            & ~(
                relevant["actuator_success"]
                .astype("string")
                .str.lower()
                .eq("false")
                .fillna(False)
            )
        )
        relevant.loc[verified_success.fillna(False), "status"] = "Succeeded (verified)"
        relevant.loc[
            (relevant["event"] == "action") & (relevant["result"] == "error"),
            "status",
        ] = "Failed (execution or verification)"
        relevant.loc[
            (relevant["event"] == "action") & (relevant["result"] == "failed"),
            "status",
        ] = "Failed (execution or verification)"
        actuator_failed = (
            relevant["actuator_success"]
            .astype("string")
            .str.lower()
            .eq("false")
            .fillna(False)
        )
        relevant.loc[
            (relevant["event"] == "action") & actuator_failed,
            "status",
        ] = "Failed (actuator reported failure)"
        relevant.loc[
            (relevant["event"] == "action") & (relevant["result"] == "recovered"),
            "status",
        ] = "Recovered (unsafe decrease rolled back)"
        relevant.loc[
            (relevant["event"] == "action") & (relevant["result"] == "blocked"),
            "status",
        ] = "Blocked (not executed)"
        relevant.loc[
            (relevant["event"] == "action")
            & (relevant["result"] == "success")
            & (verification.ne("verified") | ~has_readback),
            "status",
        ] = "Unverified (result recorded; readback unavailable)"
        relevant.loc[
            relevant["event"] == "safety_recovery",
            "status",
        ] = relevant["result"].map(
            {"verified": "Safety recovery verified", "failed": "Safety recovery failed"}
        ).fillna("Safety recovery recorded")
        relevant.loc[
            (relevant["event"] == "action")
            & result.astype(str).str.startswith("blocked"),
            "status",
        ] = "Blocked (not executed)"
        relevant["mode"] = relevant["mode"].fillna("unknown")
        relevant["source"] = relevant["source"].fillna("controller JSONL")
        return relevant[
            [
                *ACTUATION_HISTORY_COLUMNS[:6],
                "record_type",
                *ACTUATION_HISTORY_COLUMNS[7:],
            ]
        ].sort_values("timestamp", ascending=False, kind="stable")

    def forecast_evaluations(self, controller_events: pd.DataFrame) -> pd.DataFrame:
        if controller_events.empty or "event" not in controller_events:
            return pd.DataFrame()
        evaluations = controller_events.loc[
            controller_events["event"] == "forecast_evaluation"
        ].copy()
        if evaluations.empty:
            return evaluations
        if "actual_memory_mib" not in evaluations or "predicted_memory_mib" not in evaluations:
            return pd.DataFrame()
        if "target_timestamp" not in evaluations:
            evaluations["target_timestamp"] = pd.NaT
        evaluations["target_timestamp"] = pd.to_datetime(
            evaluations["target_timestamp"], utc=True, errors="coerce"
        )
        if "prediction_id" in evaluations and "prediction_id" in controller_events:
            prediction_columns = [
                column for column in (
                    "experiment_id", "vm_id", "prediction_id", "target_timestamp",
                    "input_end_timestamp", "timestamp",
                )
                if column in controller_events
            ]
            forecasts = controller_events.loc[
                controller_events["event"].eq("prediction"), prediction_columns
            ].copy()
            if not forecasts.empty and "target_timestamp" in forecasts:
                join_keys = [
                    column for column in
                    ("experiment_id", "vm_id", "prediction_id")
                    if column in evaluations and column in forecasts
                ]
                if {"vm_id", "prediction_id"}.issubset(join_keys):
                    forecasts = forecasts.drop_duplicates(
                        join_keys, keep="last"
                    ).rename(
                        columns={
                            "target_timestamp": "matched_target_timestamp",
                            "input_end_timestamp": "matched_input_end_timestamp",
                            "timestamp": "prediction_timestamp",
                        }
                    )
                    evaluations = evaluations.merge(
                        forecasts, on=join_keys, how="left", validate="many_to_one"
                    )
                    evaluations["target_timestamp"] = evaluations[
                        "target_timestamp"
                    ].fillna(evaluations["matched_target_timestamp"])
        join_keys = [
            column
            for column in ("experiment_id", "vm_id", "prediction_id")
            if column in evaluations and column in controller_events
        ]
        if {"vm_id", "prediction_id"}.issubset(join_keys):
            decision_columns = [
                column
                for column in (
                    "experiment_id",
                    "vm_id",
                    "prediction_id",
                    "workload_phase",
                    "workload_profile",
                )
                if column in controller_events
            ]
            decision_context = controller_events.loc[
                controller_events["event"].eq("decision"), decision_columns
            ].drop_duplicates(join_keys, keep="last")
            if not decision_context.empty:
                evaluations = evaluations.merge(
                    decision_context,
                    on=join_keys,
                    how="left",
                    validate="many_to_one",
                    suffixes=("", "_decision"),
                )
        for column in ("actual_memory_mib", "predicted_memory_mib", "error_mib", "absolute_error_mib"):
            evaluations[column] = pd.to_numeric(evaluations.get(column), errors="coerce")
        if "actual_timestamp" in evaluations:
            evaluations["actual_timestamp"] = pd.to_datetime(
                evaluations["actual_timestamp"], utc=True, errors="coerce"
            )
        if "target_timestamp" in evaluations:
            evaluations["target_timestamp"] = pd.to_datetime(
                evaluations["target_timestamp"], utc=True, errors="coerce"
            )
        else:
            return pd.DataFrame()
        return evaluations.dropna(
            subset=["vm_id", "actual_memory_mib", "predicted_memory_mib", "target_timestamp"]
        ).sort_values("target_timestamp", kind="stable")

    def decision_history(self, controller_events: pd.DataFrame) -> pd.DataFrame:
        if controller_events.empty or "event" not in controller_events:
            return pd.DataFrame()
        decisions = controller_events.loc[controller_events["event"] == "decision"].copy()
        if decisions.empty:
            return decisions
        decisions["current_mib"] = pd.to_numeric(decisions.get("current_kib"), errors="coerce") / 1024.0
        decisions["recommended_mib"] = pd.to_numeric(decisions.get("recommended_mib"), errors="coerce")
        decisions["delta_mib"] = pd.to_numeric(decisions.get("delta_kib"), errors="coerce") / 1024.0
        return decisions.sort_values("timestamp", ascending=False, kind="stable")

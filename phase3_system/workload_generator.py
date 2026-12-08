"""Bounded guest workload profiles launched through QEMU Guest Agent."""

from __future__ import annotations

import contextlib
import fcntl
import json
import math
import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from .live_telemetry_collector import LiveTelemetryCollector, TelemetryError


MAX_MEMORY_MIB_PER_VM = 512
MAX_TOTAL_MEMORY_MIB = 768
MIN_HOST_AVAILABLE_RESERVE_MIB = 2048
MIN_GUEST_AVAILABLE_RESERVE_MIB = 1024
WORKLOAD_STATE_DIR = Path(__file__).resolve().parent / "data" / ".workload_state"
ACTUATION_LOCK_PATH = Path(tempfile.gettempdir()) / "phase3-memory-actuation.lock"

_WORKER = r'''
import gc
import sys
import time

profile = sys.argv[1]
duration = float(sys.argv[2])
limit_mib = int(sys.argv[3])
chunk_mib = 16
blocks = []
allocated_mib = 0
start = time.monotonic()
counter = 0

def desired_memory(elapsed):
    if profile == "memory_burst":
        return limit_mib
    if profile in ("memory_ramp", "mixed"):
        ramp_seconds = max(1.0, duration * 0.6)
        if elapsed < ramp_seconds:
            return int(limit_mib * elapsed / ramp_seconds)
        if elapsed < duration * 0.85:
            return limit_mib
        return int(limit_mib * max(0.0, (duration - elapsed) / max(1.0, duration * 0.15)))
    return 0

while True:
    elapsed = time.monotonic() - start
    if elapsed >= duration:
        break
    target = desired_memory(elapsed)
    while allocated_mib + chunk_mib <= target:
        block = bytearray(chunk_mib * 1024 * 1024)
        for offset in range(0, len(block), 4096):
            block[offset] = 1
        blocks.append(block)
        allocated_mib += chunk_mib
    while blocks and allocated_mib > target + chunk_mib:
        blocks.pop()
        allocated_mib -= chunk_mib
    if profile in ("cpu_burst", "mixed"):
        until = time.monotonic() + 0.15
        while time.monotonic() < until:
            counter = (counter * 1664525 + 1013904223) & 0xffffffff
    else:
        time.sleep(0.15)
blocks.clear()
gc.collect()
'''


@dataclass
class GuestWorkload:
    vm_name: str
    pid: int
    profile: str


def _validate_workload_vm(vm_name: str) -> None:
    if vm_name not in {"testvm1", "testvm2", "testvm3"}:
        raise ValueError(f"Unsupported VM name for workload state: {vm_name}")


def _workload_state_marker(vm_name: str) -> Path:
    _validate_workload_vm(vm_name)
    return WORKLOAD_STATE_DIR / f"{vm_name}.pid"


@contextlib.contextmanager
def _actuation_lock():
    ACTUATION_LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with ACTUATION_LOCK_PATH.open("a", encoding="ascii") as lock_stream:
        fcntl.flock(lock_stream.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_stream.fileno(), fcntl.LOCK_UN)


def set_workload_phase(
    vm_name: str,
    phase: str,
    profile: str,
    requested_memory_mib: int,
) -> None:
    if phase not in {"baseline", "workload", "recovery"}:
        raise ValueError(f"Unsupported workload phase: {phase}")
    if type(requested_memory_mib) is not int or requested_memory_mib < 0:
        raise ValueError("requested workload memory must be a non-negative integer")
    marker = _workload_state_marker(vm_name)
    memory_reserve_mib = (
        min(requested_memory_mib, MAX_MEMORY_MIB_PER_VM)
        if phase in {"baseline", "workload"} and profile != "idle"
        else 0
    )
    state = {
        "pid": os.getpid(),
        "phase": phase,
        "profile": profile,
        "active": phase == "workload" and profile != "idle",
        "requested_memory_mib": requested_memory_mib,
        "memory_reserve_mib": memory_reserve_mib,
    }
    WORKLOAD_STATE_DIR.mkdir(parents=True, exist_ok=True)
    temporary_marker = marker.with_name(f"{marker.name}.{os.getpid()}.tmp")
    with _actuation_lock():
        temporary_marker.write_text(json.dumps(state), encoding="utf-8")
        temporary_marker.replace(marker)


def set_workload_active(vm_name: str, active: bool) -> None:
    marker = _workload_state_marker(vm_name)
    if active:
        set_workload_phase(
            vm_name, "workload", "unknown", MAX_MEMORY_MIB_PER_VM
        )
    else:
        with _actuation_lock():
            marker.unlink(missing_ok=True)


def get_workload_state(vm_name: str) -> dict | None:
    marker = _workload_state_marker(vm_name)
    unknown_state = {
        "phase": "unknown",
        "profile": "unknown",
        "active": True,
        "requested_memory_mib": MAX_MEMORY_MIB_PER_VM,
        "memory_reserve_mib": MAX_MEMORY_MIB_PER_VM,
    }
    try:
        raw_state = marker.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return None
    except OSError:
        return unknown_state
    try:
        state = json.loads(raw_state)
    except json.JSONDecodeError:
        try:
            state = {
                "pid": int(raw_state),
                "phase": "workload",
                "profile": "unknown",
                "active": True,
                "requested_memory_mib": MAX_MEMORY_MIB_PER_VM,
                "memory_reserve_mib": MAX_MEMORY_MIB_PER_VM,
            }
        except ValueError:
            return unknown_state
    if not isinstance(state, dict):
        try:
            legacy_pid = int(raw_state)
        except ValueError:
            return unknown_state
        state = {
            "pid": legacy_pid,
            "phase": "workload",
            "profile": "unknown",
            "active": True,
            "requested_memory_mib": MAX_MEMORY_MIB_PER_VM,
            "memory_reserve_mib": MAX_MEMORY_MIB_PER_VM,
        }
    try:
        pid = int(state["pid"])
    except (KeyError, TypeError, ValueError):
        return unknown_state
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return None
    except PermissionError:
        pass
    try:
        reserve_mib = int(state.get("memory_reserve_mib", MAX_MEMORY_MIB_PER_VM))
    except (TypeError, ValueError):
        reserve_mib = MAX_MEMORY_MIB_PER_VM
    state["memory_reserve_mib"] = min(
        MAX_MEMORY_MIB_PER_VM, max(0, reserve_mib)
    )
    state["active"] = bool(state.get("active", True))
    state["phase"] = str(state.get("phase", "workload"))
    state["profile"] = str(state.get("profile", "unknown"))
    return state


def workload_is_active(vm_name: str) -> bool:
    state = get_workload_state(vm_name)
    return bool(state and state["active"])


def validate_workload_request(vm_names: list[str], profile: str, duration: float,
                              memory_mib: int, host_available_mib: float,
                              guest_available_mib: dict[str, float]) -> None:
    valid_profiles = {"idle", "memory_burst", "memory_ramp", "cpu_burst", "mixed"}
    if profile not in valid_profiles:
        raise ValueError(f"Unsupported workload profile: {profile}")
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Workload duration must be a finite value greater than zero")
    if type(memory_mib) is not int or memory_mib < 0 or memory_mib > MAX_MEMORY_MIB_PER_VM:
        raise ValueError(
            f"memory-mib must be between 0 and {MAX_MEMORY_MIB_PER_VM}"
        )
    if profile in {"memory_burst", "memory_ramp", "mixed"} and memory_mib < 16:
        raise ValueError("Memory workload requires at least one 16 MiB allocation chunk")
    per_vm_memory = (
        memory_mib
        if profile in {"memory_burst", "memory_ramp", "mixed"}
        else 0
    )
    total_requested = len(vm_names) * per_vm_memory
    if total_requested > MAX_TOTAL_MEMORY_MIB:
        raise ValueError(
            f"Selected VMs would request {total_requested} MiB; "
            f"aggregate cap is {MAX_TOTAL_MEMORY_MIB} MiB"
        )
    if total_requested:
        if not math.isfinite(host_available_mib) or host_available_mib < 0:
            raise ValueError("Host MemAvailable must be a finite non-negative value")
        if host_available_mib - total_requested < MIN_HOST_AVAILABLE_RESERVE_MIB:
            raise ValueError(
                "Host MemAvailable is insufficient to preserve the 2 GiB safety reserve"
            )
    if per_vm_memory:
        for vm_name in vm_names:
            available = guest_available_mib.get(vm_name)
            if (
                available is None
                or not math.isfinite(available)
                or available < 0
                or available - per_vm_memory < MIN_GUEST_AVAILABLE_RESERVE_MIB
            ):
                raise ValueError(
                    f"{vm_name} cannot preserve the 1 GiB guest MemAvailable reserve "
                    "with a finite non-negative measurement"
                )


def launch_workload(collector: LiveTelemetryCollector, vm_name: str, profile: str,
                    duration: float, memory_mib: int) -> GuestWorkload:
    if profile not in {"memory_burst", "memory_ramp", "cpu_burst", "mixed"}:
        raise ValueError(f"Unsupported guest workload profile: {profile}")
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Workload duration must be a finite value greater than zero")
    if type(memory_mib) is not int or memory_mib < 0 or memory_mib > MAX_MEMORY_MIB_PER_VM:
        raise ValueError(
            f"memory-mib must be between 0 and {MAX_MEMORY_MIB_PER_VM}"
        )
    if profile in {"memory_burst", "memory_ramp", "mixed"} and memory_mib < 16:
        raise ValueError("Memory workload requires at least one 16 MiB allocation chunk")
    meminfo = collector.guest_meminfo(vm_name)
    validate_workload_request(
        [vm_name],
        profile,
        duration,
        memory_mib,
        host_available_memory_mib(),
        {vm_name: meminfo["MemAvailable"] / 1024.0},
    )
    pid = collector.start_guest_process(
        vm_name,
        "/usr/bin/python3",
        ["-c", _WORKER, profile, str(duration), str(memory_mib)],
        capture_output=False,
        timeout_seconds=5.0,
    )
    if pid <= 0:
        raise TelemetryError(f"{vm_name}: guest Python returned invalid PID {pid}")
    return GuestWorkload(vm_name, pid, profile)


def stop_workload(collector: LiveTelemetryCollector, workload: GuestWorkload,
                  timeout_seconds: float = 3.0) -> None:
    status = collector.guest_process_status(workload.vm_name, workload.pid)
    if status.get("exited"):
        if status.get("exitcode") != 0:
            raise TelemetryError(
                f"{workload.vm_name}: workload PID {workload.pid} exited "
                f"unexpectedly with code {status.get('exitcode')}"
            )
        return
    signal_errors = []
    for signal_name in ("TERM", "KILL"):
        try:
            code, _stdout, stderr = collector.guest_exec(
                workload.vm_name,
                "/bin/kill",
                [f"-{signal_name}", str(workload.pid)],
                timeout_seconds=timeout_seconds,
            )
            if code not in (0, 1):
                signal_errors.append(
                    f"SIG{signal_name} failed with exit code {code}: {stderr.strip()}"
                )
        except Exception as exc:
            signal_errors.append(f"SIG{signal_name} failed: {exc}")

        deadline = time.monotonic() + timeout_seconds
        while time.monotonic() < deadline:
            try:
                if collector.guest_process_status(
                    workload.vm_name, workload.pid
                ).get("exited"):
                    return
            except TelemetryError as exc:
                signal_errors.append(f"could not verify process exit: {exc}")
            time.sleep(0.05)

    raise TelemetryError(
        f"{workload.vm_name}: workload PID {workload.pid} did not exit after "
        f"SIGTERM and SIGKILL"
        + (f" ({'; '.join(signal_errors)})" if signal_errors else "")
    )


def host_available_memory_mib(path: str = "/proc/meminfo") -> float:
    from pathlib import Path

    for line in Path(path).read_text(encoding="ascii").splitlines():
        if line.startswith("MemAvailable:"):
            try:
                available_mib = float(line.split()[1]) / 1024.0
            except (IndexError, ValueError) as exc:
                raise TelemetryError("Could not parse host MemAvailable") from exc
            if not math.isfinite(available_mib) or available_mib < 0:
                raise TelemetryError("Host MemAvailable is invalid")
            return available_mib
    raise TelemetryError("Host /proc/meminfo does not contain MemAvailable")


if __name__ == "__main__":
    raise SystemExit(
        "workload_generator is a helper module; use "
        "phase3_system.run_live_experiment to run a workload."
    )

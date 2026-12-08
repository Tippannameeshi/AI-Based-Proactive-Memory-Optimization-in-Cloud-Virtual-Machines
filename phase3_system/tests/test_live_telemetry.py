import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from phase3_system.live_telemetry_collector import (
    TelemetryError,
    counter_rate,
    normalized_cpu_percent,
    parse_meminfo,
)
from phase3_system.workload_generator import (
    GuestWorkload,
    MAX_TOTAL_MEMORY_MIB,
    WORKLOAD_STATE_DIR,
    get_workload_state,
    set_workload_active,
    set_workload_phase,
    stop_workload,
    validate_workload_request,
    workload_is_active,
)
from phase3_system.run_live_experiment import _stop_all_workloads
from phase3_system.collect_live_dataset import (
    WORKLOAD_PROFILES,
    _next_vm_group,
    _workload_variant,
)
from collections import Counter


class TelemetryCalculationsTest(unittest.TestCase):
    def test_workload_activity_marker_is_removed_and_stale_pid_is_ignored(self):
        with tempfile.TemporaryDirectory() as directory:
            with mock.patch(
                "phase3_system.workload_generator.WORKLOAD_STATE_DIR",
                Path(directory),
            ):
                set_workload_active("testvm1", True)
                self.assertTrue(workload_is_active("testvm1"))
                set_workload_active("testvm1", False)
                self.assertFalse(workload_is_active("testvm1"))
                marker = Path(directory) / "testvm1.pid"
                marker.write_text("99999999\n", encoding="ascii")
                self.assertFalse(workload_is_active("testvm1"))
                self.assertTrue(marker.exists())
                state = get_workload_state("testvm1")
                self.assertIsNone(state)

    def test_workload_phase_marker_tracks_scheduled_and_active_reserve(self):
        with tempfile.TemporaryDirectory() as directory:
            with mock.patch(
                "phase3_system.workload_generator.WORKLOAD_STATE_DIR",
                Path(directory),
            ):
                set_workload_phase("testvm1", "baseline", "memory_ramp", 128)
                baseline = get_workload_state("testvm1")
                self.assertEqual(baseline["phase"], "baseline")
                self.assertEqual(baseline["memory_reserve_mib"], 128)
                self.assertFalse(baseline["active"])

                set_workload_phase("testvm1", "workload", "mixed", 256)
                workload = get_workload_state("testvm1")
                self.assertEqual(workload["phase"], "workload")
                self.assertEqual(workload["memory_reserve_mib"], 256)
                self.assertTrue(workload_is_active("testvm1"))

                set_workload_phase("testvm1", "recovery", "mixed", 0)
                recovery = get_workload_state("testvm1")
                self.assertEqual(recovery["phase"], "recovery")
                self.assertEqual(recovery["memory_reserve_mib"], 0)
                self.assertFalse(workload_is_active("testvm1"))

    def test_parse_meminfo_requires_and_reads_guest_memory_and_swap(self):
        parsed = parse_meminfo(
            "MemTotal:       4096000 kB\n"
            "MemAvailable:   2048000 kB\n"
            "SwapTotal:       512000 kB\n"
            "SwapFree:        256000 kB\n"
        )
        self.assertEqual(parsed["MemTotal"], 4096000)
        self.assertEqual(parsed["MemAvailable"], 2048000)

    def test_parse_meminfo_rejects_missing_required_fields(self):
        with self.assertRaises(TelemetryError):
            parse_meminfo("MemTotal: 1024 kB\n")

    def test_counter_rate_uses_observed_elapsed_time(self):
        self.assertEqual(counter_rate(100, 350, 5.5), 250 / 5.5)
        self.assertIsNone(counter_rate(350, 100, 5.0))
        self.assertIsNone(counter_rate(100, 200, None))

    def test_cpu_utilization_is_normalized_by_vcpu_count(self):
        self.assertAlmostEqual(
            normalized_cpu_percent(0, 2_000_000_000, 5.0, 2), 20.0
        )
        self.assertIsNone(normalized_cpu_percent(None, 2, 5.0, 2))

    def test_workload_request_enforces_global_memory_cap(self):
        with self.assertRaisesRegex(ValueError, str(MAX_TOTAL_MEMORY_MIB)):
            validate_workload_request(
                ["testvm1", "testvm2", "testvm3"],
                "memory_burst",
                10,
                512,
                10_000,
                {name: 4_000 for name in ("testvm1", "testvm2", "testvm3")},
            )

    def test_workload_request_enforces_host_and_guest_reserves(self):
        with self.assertRaisesRegex(ValueError, "Host MemAvailable"):
            validate_workload_request(
                ["testvm1"], "memory_burst", 10, 256, 2_100,
                {"testvm1": 4_000},
            )
        with self.assertRaisesRegex(ValueError, "guest MemAvailable"):
            validate_workload_request(
                ["testvm1"], "memory_burst", 10, 256, 10_000,
                {"testvm1": 1_100},
            )

    def test_workload_request_rejects_non_finite_durations_and_reserves(self):
        requests = (
            (float("nan"), 10_000, {"testvm1": 4_000}),
            (10, float("nan"), {"testvm1": 4_000}),
            (10, 10_000, {"testvm1": float("nan")}),
        )
        for duration, host_available, guest_available in requests:
            with self.subTest(
                duration=duration,
                host_available=host_available,
                guest_available=guest_available,
            ):
                with self.assertRaises(ValueError):
                    validate_workload_request(
                        ["testvm1"],
                        "memory_ramp",
                        duration,
                        128,
                        host_available,
                        guest_available,
                    )

    def test_workload_cleanup_accepts_normal_completion(self):
        collector = mock.Mock()
        collector.guest_process_status.return_value = {
            "exited": True,
            "exitcode": 0,
        }

        stop_workload(collector, GuestWorkload("testvm1", 42, "memory_ramp"))

        collector.guest_exec.assert_not_called()

    def test_workload_cleanup_sends_term_then_escalates_to_kill(self):
        class Collector:
            def __init__(self):
                self.signals = []
                self.killed = False

            def guest_process_status(self, _vm_name, _pid):
                if self.killed:
                    return {"exited": True, "exitcode": -9}
                return {"exited": False}

            def guest_exec(self, _vm_name, _path, args, **_kwargs):
                self.signals.append(args[0])
                if args[0] == "-KILL":
                    self.killed = True
                return 0, "", ""

        collector = Collector()
        stop_workload(
            collector,
            GuestWorkload("testvm1", 42, "memory_ramp"),
            timeout_seconds=0.05,
        )

        self.assertEqual(collector.signals, ["-TERM", "-KILL"])

    def test_workload_cleanup_reports_process_that_survives_kill(self):
        collector = mock.Mock()
        collector.guest_process_status.return_value = {"exited": False}
        collector.guest_exec.return_value = (0, "", "")

        with self.assertRaisesRegex(TelemetryError, "SIGTERM and SIGKILL"):
            stop_workload(
                collector,
                GuestWorkload("testvm1", 42, "memory_ramp"),
                timeout_seconds=0.01,
            )
        self.assertEqual(collector.guest_exec.call_count, 2)

    def test_all_workloads_are_cleaned_up_even_when_one_cleanup_fails(self):
        workloads = [
            GuestWorkload("testvm1", 42, "memory_ramp"),
            GuestWorkload("testvm2", 43, "memory_ramp"),
        ]
        with mock.patch(
            "phase3_system.run_live_experiment.stop_workload",
            side_effect=[TelemetryError("TERM failed"), None],
        ) as stop:
            with self.assertRaisesRegex(TelemetryError, "cleanup failed"):
                _stop_all_workloads(mock.Mock(), workloads)

        self.assertEqual(stop.call_count, 2)

    def test_workload_helper_module_does_not_silently_exit_as_a_cli(self):
        result = subprocess.run(
            [sys.executable, "-m", "phase3_system.workload_generator"],
            capture_output=True,
            text=True,
            check=False,
        )

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("run_live_experiment", result.stderr)

    def test_campaign_schedule_balances_each_vm_workload_pair(self):
        counts = Counter()
        initial_vms, initial_profile = _next_vm_group(counts)
        self.assertEqual(initial_vms, ["testvm1", "testvm2", "testvm3"])
        self.assertEqual(initial_profile, WORKLOAD_PROFILES[0])
        for vm_name in initial_vms:
            counts[(vm_name, initial_profile)] += 24
        next_vms, next_profile = _next_vm_group(counts)
        self.assertNotEqual((next_vms, next_profile), (initial_vms, initial_profile))
        self.assertEqual(counts[(next_vms[0], next_profile)], 0)

    def test_campaign_groups_only_equally_collected_vm_profile_pairs(self):
        counts = Counter({
            (vm_name, profile): 100
            for vm_name in ("testvm1", "testvm2", "testvm3")
            for profile in WORKLOAD_PROFILES
        })
        counts[("testvm1", "idle")] = 10
        counts[("testvm2", "idle")] = 10
        counts[("testvm3", "idle")] = 20
        selected_vms, profile = _next_vm_group(counts)
        self.assertEqual(profile, "idle")
        self.assertEqual(selected_vms, ["testvm1", "testvm2"])

    def test_campaign_varies_memory_and_duration_between_repetitions(self):
        first = _workload_variant("memory_ramp", 0, 60, 256)
        second = _workload_variant("memory_ramp", 1, 60, 256)
        third = _workload_variant("memory_ramp", 2, 60, 256)
        self.assertEqual(first, (45.0, 128))
        self.assertEqual(second, (60, 192))
        self.assertEqual(third, (90.0, 256))


if __name__ == "__main__":
    unittest.main()

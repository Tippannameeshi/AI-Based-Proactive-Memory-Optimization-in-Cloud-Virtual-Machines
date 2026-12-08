import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from phase3_system.dashboard.data_service import (
    DashboardDataService,
    allocation_summary,
    verified_successful_actions,
    verified_initial_allocations,
)


class _FeatureScaler:
    def __init__(self):
        self.columns = None

    def transform(self, frame):
        self.columns = list(frame.columns)
        return frame.to_numpy()


class _TargetScaler:
    def inverse_transform(self, values):
        return values + 1.0


class _Model:
    input_shape = (None, 6, 2)

    def __init__(self):
        self.calls = 0
        self.last_input = None

    def predict(self, values, verbose=0):
        self.calls += 1
        self.last_input = values
        return np.array([[10.0]], dtype=np.float32)


class DashboardDataServiceTests(unittest.TestCase):
    def test_empty_controller_logs_return_normalized_event_and_actuation_schemas(self):
        with tempfile.TemporaryDirectory() as directory:
            service = DashboardDataService(results_path=Path(directory))
            events, errors = service.controller_events()

        self.assertTrue(events.empty)
        self.assertIn("result", events.columns)
        self.assertIn("record_id", events.columns)
        self.assertTrue(errors)
        actuation = service.actuation_history(events)
        self.assertTrue(actuation.empty)
        self.assertIn("result", actuation.columns)
        self.assertIn("verification", actuation.columns)
        self.assertIn("record_id", actuation.columns)
        self.assertIn("forecast_driven_expansion", actuation.columns)
        self.assertIn("projected_reserve_deficit_mib", events.columns)

    def test_missing_result_and_verification_are_never_successful(self):
        events = pd.DataFrame(
            [
                {
                    "timestamp": "2026-01-01T00:00:00Z",
                    "event": "action",
                    "mode": "live",
                    "vm_id": "testvm1",
                    "action": "increase",
                    "current_kib": 2048 * 1024,
                    "requested_kib": 2112 * 1024,
                    "observed_kib": 2112 * 1024,
                },
                {
                    "timestamp": "2026-01-01T00:00:01Z",
                    "event": "action",
                    "mode": "live",
                    "result": "success",
                    "vm_id": "testvm1",
                    "action": "increase",
                    "current_kib": 2112 * 1024,
                    "requested_kib": 2176 * 1024,
                    "observed_kib": 2176 * 1024,
                },
                {
                    "timestamp": "2026-01-01T00:00:02Z",
                    "event": "action",
                    "mode": "live",
                    "result": "success",
                    "verification": "verified",
                    "vm_id": "testvm1",
                    "action": "increase",
                    "current_kib": 2176 * 1024,
                    "requested_kib": 2240 * 1024,
                },
            ]
        )

        records = DashboardDataService().actuation_history(events)

        self.assertEqual(
            set(records["status"]),
            {
                "Result unavailable (not verified)",
                "Unverified (result recorded; readback unavailable)",
            },
        )
        self.assertTrue(records["result"].isna().any())
        self.assertFalse(records["status"].str.contains("Succeeded").any())
        self.assertFalse(
            DashboardDataService()
            .allocation_history(events)["status"]
            .eq("Succeeded (verified)")
            .any()
        )

    def test_explicit_actuator_failure_is_never_classified_as_success(self):
        events = pd.DataFrame(
            [
                {
                    "timestamp": "2026-01-01T00:00:00Z",
                    "event": "action",
                    "mode": "live",
                    "result": "success",
                    "verification": "verified",
                    "actuator_success": False,
                    "vm_id": "testvm1",
                    "action": "increase",
                    "current_kib": 2048 * 1024,
                    "observed_kib": 2112 * 1024,
                }
            ]
        )

        service = DashboardDataService()
        history = service.actuation_history(events)
        allocation = service.allocation_history(events)

        self.assertEqual(
            history.iloc[0]["status"], "Failed (actuator reported failure)"
        )
        self.assertEqual(
            allocation.iloc[0]["status"], "Failed (actuator reported failure)"
        )
        self.assertTrue(verified_successful_actions(history).empty)

    def test_only_verified_live_expansion_is_counted_in_allocation_history(self):
        events = pd.DataFrame(
            [
                {
                    "timestamp": "2026-01-01T00:00:00Z",
                    "event": "decision",
                    "mode": "dry_run",
                    "result": "would_apply",
                    "vm_id": "testvm1",
                    "action": "increase",
                    "current_kib": 2048 * 1024,
                    "requested_kib": 2112 * 1024,
                    "forecast_driven_expansion": True,
                    "expansion_trigger": "forecast_guest_reserve",
                },
                {
                    "timestamp": "2026-01-01T00:00:01Z",
                    "event": "action_dispatch",
                    "mode": "live",
                    "result": "dispatching",
                    "vm_id": "testvm1",
                    "action": "increase",
                    "current_kib": 2048 * 1024,
                    "requested_kib": 2112 * 1024,
                    "forecast_driven_expansion": True,
                    "expansion_trigger": "forecast_guest_reserve",
                },
                {
                    "timestamp": "2026-01-01T00:00:02Z",
                    "event": "action",
                    "mode": "live",
                    "result": "success",
                    "verification": "verified",
                    "actuator_success": True,
                    "vm_id": "testvm1",
                    "action": "increase",
                    "current_kib": 2048 * 1024,
                    "requested_kib": 2112 * 1024,
                    "observed_kib": 2112 * 1024,
                    "predicted_growth_mib": 100,
                    "projected_guest_available_mib": 1000,
                    "required_guest_available_mib": 1024,
                    "projected_reserve_deficit_mib": 24,
                    "expansion_trigger": "forecast_guest_reserve",
                    "forecast_driven_expansion": True,
                    "safety_adjusted_target_mib": 2112,
                    "remaining_reserve_deficit_mib": 0,
                },
            ]
        )

        service = DashboardDataService()
        history = service.actuation_history(events)
        verified = verified_successful_actions(history)
        summary = allocation_summary(history)

        self.assertEqual(len(history), 3)
        self.assertEqual(len(verified), 1)
        self.assertEqual(verified.iloc[0]["expansion_trigger"], "forecast_guest_reserve")
        self.assertTrue(verified.iloc[0]["forecast_driven_expansion"])
        self.assertEqual(summary["increases"], 1)
        self.assertEqual(summary["gross_added_mib"], 64)

    def test_allocation_history_tolerates_missing_optional_columns(self):
        events = pd.DataFrame(
            [
                {
                    "timestamp": "2026-01-01T00:00:00Z",
                    "event": "action",
                    "vm_id": "testvm1",
                }
            ]
        )

        history = DashboardDataService().allocation_history(events)

        self.assertEqual(len(history), 1)
        self.assertEqual(
            history.iloc[0]["status"], "Result unavailable (not verified)"
        )
        self.assertTrue(pd.isna(history.iloc[0]["verification"]))

    def test_controller_event_normalization_preserves_mixed_old_new_records(self):
        with tempfile.TemporaryDirectory() as directory:
            result_path = Path(directory)
            (result_path / "old.jsonl").write_text(
                "\n".join(
                    [
                        json.dumps(
                            {
                                "timestamp": "2026-01-01T00:00:00Z",
                                "event": "decision",
                                "mode": "dry_run",
                                "result": "would_apply",
                                "vm_id": "testvm1",
                            }
                        ),
                        json.dumps(
                            {
                                "timestamp": "2026-01-01T00:00:01Z",
                                "event": "action",
                                "mode": "live",
                                "vm_id": "testvm1",
                                "action": "increase",
                            }
                        ),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            (result_path / "new.jsonl").write_text(
                json.dumps(
                    {
                        "timestamp": "2026-01-01T00:00:02Z",
                        "event": "action",
                        "mode": "live",
                        "result": "success",
                        "verification": "verified",
                        "vm_id": "testvm1",
                        "action": "decrease",
                        "current_kib": 2048 * 1024,
                        "requested_kib": 1984 * 1024,
                        "observed_kib": 1984 * 1024,
                        "prediction_id": "testvm1:9",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            service = DashboardDataService(results_path=result_path)
            events, errors = service.controller_events()
            actuation = service.actuation_history(events)

        self.assertFalse(errors)
        self.assertEqual(len(events), 3)
        self.assertTrue(events["record_id"].is_unique)
        self.assertIn("result", events.columns)
        self.assertTrue(events["result"].isna().any())
        self.assertEqual(len(actuation), 3)
        self.assertIn("Result unavailable (not verified)", set(actuation["status"]))
        self.assertIn("Proposed (dry-run)", set(actuation["status"]))
        self.assertIn("Succeeded (verified)", set(actuation["status"]))

    def test_multiple_startup_events_create_distinct_run_boundaries(self):
        with tempfile.TemporaryDirectory() as directory:
            log_path = Path(directory) / "combined.jsonl"
            records = [
                {"timestamp": "2026-01-01T00:00:00Z", "event": "startup", "mode": "live"},
                {"timestamp": "2026-01-01T00:00:01Z", "event": "decision", "vm_id": "testvm1"},
                {"timestamp": "2026-01-01T00:00:02Z", "event": "shutdown", "mode": "live"},
                {"timestamp": "2026-01-01T01:00:00Z", "event": "startup", "mode": "dry_run"},
                {"timestamp": "2026-01-01T01:00:01Z", "event": "decision", "vm_id": "testvm1"},
            ]
            log_path.write_text(
                "\n".join(json.dumps(record) for record in records) + "\n",
                encoding="utf-8",
            )
            events, errors = DashboardDataService(
                results_path=Path(directory)
            ).controller_events()

        self.assertFalse(errors)
        self.assertEqual(events["experiment_id"].nunique(), 2)
        self.assertNotEqual(events.iloc[1]["experiment_id"], events.iloc[4]["experiment_id"])
        self.assertEqual(events.iloc[1]["mode"], "live")
        self.assertEqual(events.iloc[4]["mode"], "dry_run")

    def test_forecast_evaluation_joins_missing_target_timestamp_by_run_vm_prediction(self):
        events = pd.DataFrame(
            [
                {
                    "timestamp": "2026-01-01T00:00:00Z",
                    "event": "prediction",
                    "experiment_id": "run-1",
                    "vm_id": "testvm1",
                    "prediction_id": "p1",
                    "target_timestamp": "2026-01-01T00:00:10Z",
                    "predicted_memory_mib": 500,
                },
                {
                    "timestamp": "2026-01-01T00:00:11Z",
                    "event": "forecast_evaluation",
                    "experiment_id": "run-1",
                    "vm_id": "testvm1",
                    "prediction_id": "p1",
                    "predicted_memory_mib": 500,
                    "actual_memory_mib": 510,
                    "target_timing_error_seconds": 1,
                },
                {
                    "timestamp": "2026-01-01T00:00:12Z",
                    "event": "forecast_evaluation",
                    "experiment_id": "other-run",
                    "vm_id": "testvm1",
                    "prediction_id": "p1",
                    "predicted_memory_mib": 999,
                    "actual_memory_mib": 1000,
                },
            ]
        )

        evaluations = DashboardDataService().forecast_evaluations(events)

        self.assertEqual(len(evaluations), 1)
        self.assertEqual(evaluations.iloc[0]["experiment_id"], "run-1")
        self.assertEqual(
            evaluations.iloc[0]["target_timestamp"],
            pd.Timestamp("2026-01-01T00:00:10Z"),
        )

    def test_latest_verified_live_run_allocation_totals_match_readback(self):
        actions = []
        timestamp = pd.Timestamp("2026-12-08T11:24:00+05:30")
        for step in range(2):
            for vm_index, vm_id in enumerate(("testvm1", "testvm2", "testvm3")):
                previous_mib = 2048 - step * 64
                observed_mib = previous_mib - 64
                actions.append(
                    {
                        "timestamp": timestamp + pd.Timedelta(seconds=step * 60 + vm_index),
                        "event": "action",
                        "record_type": "action",
                        "mode": "live",
                        "result": "success",
                        "verification": "verified",
                        "actuator_success": True,
                        "vm_id": vm_id,
                        "previous_mib": previous_mib,
                        "observed_mib": observed_mib,
                        "adjustment_mib": -64,
                    }
                )
        records = pd.DataFrame(actions)

        summary = allocation_summary(records)

        self.assertEqual(summary["verified_actions"], 6)
        self.assertEqual(summary["decreases"], 6)
        self.assertEqual(summary["increases"], 0)
        self.assertEqual(summary["gross_reclaimed_mib"], 384)
        self.assertEqual(summary["gross_added_mib"], 0)
        self.assertEqual(summary["initial_total_mib"], 6144)
        self.assertEqual(summary["final_total_mib"], 5760)
        self.assertEqual(summary["net_change_mib"], -384)
        self.assertEqual(summary["reduction_pct"], 6.25)

    def test_combined_run_summary_uses_verified_baseline_and_readbacks(self):
        sequence = [2048, 2112, 2048, 1984, 1920, 1856, 1792, 1728, 1664]
        events = [
            {
                "timestamp": "2026-12-08T10:32:02Z",
                "event": "baseline_captured",
                "mode": "live",
                "vm_id": "testvm1",
                "baseline_kib": sequence[0] * 1024,
            }
        ]
        start = pd.Timestamp("2026-12-08T10:32:02Z")
        for index, (previous_mib, observed_mib) in enumerate(
            zip(sequence, sequence[1:]), start=1
        ):
            events.append(
                {
                    "timestamp": (
                        start + pd.Timedelta(seconds=index * 65)
                    ).isoformat(),
                    "event": "action",
                    "mode": "live",
                    "result": "success",
                    "verification": "verified",
                    "actuator_success": True,
                    "vm_id": "testvm1",
                    "action": (
                        "increase"
                        if observed_mib > previous_mib
                        else "decrease"
                    ),
                    "current_kib": previous_mib * 1024,
                    "requested_kib": observed_mib * 1024,
                    "observed_kib": observed_mib * 1024,
                }
            )
        frame = pd.DataFrame(events)
        service = DashboardDataService()

        initial = verified_initial_allocations(frame)
        summary = allocation_summary(service.actuation_history(frame))

        self.assertEqual(initial.iloc[0]["initial_allocation_mib"], 2048)
        self.assertEqual(summary["verified_actions"], 8)
        self.assertEqual(summary["increases"], 1)
        self.assertEqual(summary["decreases"], 7)
        self.assertEqual(summary["gross_added_mib"], 64)
        self.assertEqual(summary["gross_reclaimed_mib"], 448)
        self.assertEqual(summary["initial_total_mib"], 2048)
        self.assertEqual(summary["final_total_mib"], 1664)
        self.assertEqual(summary["net_change_mib"], -384)
        self.assertEqual(summary["reduction_pct"], 18.75)

    def test_initial_allocation_requires_live_baseline_capture(self):
        events = pd.DataFrame(
            [
                {
                    "timestamp": "2026-01-01T00:00:00Z",
                    "event": "baseline_captured",
                    "mode": "dry_run",
                    "vm_id": "testvm1",
                    "baseline_kib": 2048 * 1024,
                },
                {
                    "timestamp": "2026-01-01T00:00:01Z",
                    "event": "baseline_captured",
                    "mode": "live",
                    "vm_id": "testvm2",
                    "baseline_kib": "invalid",
                },
            ]
        )

        self.assertTrue(verified_initial_allocations(events).empty)

    def test_identical_action_records_in_different_runs_remain_distinct(self):
        with tempfile.TemporaryDirectory() as directory:
            record = {
                "timestamp": "2026-01-01T00:00:00Z",
                "event": "action",
                "mode": "live",
                "result": "success",
                "verification": "verified",
                "vm_id": "testvm1",
                "current_kib": 2048 * 1024,
                "observed_kib": 1984 * 1024,
            }
            for name in ("run-a.jsonl", "run-b.jsonl"):
                (Path(directory) / name).write_text(
                    json.dumps(record) + "\n", encoding="utf-8"
                )
            service = DashboardDataService(results_path=Path(directory))
            events, _ = service.controller_events()
            actions = service.actuation_history(events)

        verified = actions.loc[actions["status"] == "Succeeded (verified)"]
        self.assertEqual(len(verified), 2)
        self.assertEqual(verified["experiment_id"].nunique(), 2)

    def test_exact_copies_of_same_started_log_run_are_counted_once(self):
        with tempfile.TemporaryDirectory() as directory:
            copied_run = [
                {
                    "timestamp": "2026-01-01T00:00:00Z",
                    "event": "startup",
                    "mode": "live",
                    "allocation_policy": "bidirectional",
                },
                {
                    "timestamp": "2026-01-01T00:00:01Z",
                    "event": "action",
                    "mode": "live",
                    "result": "success",
                    "verification": "verified",
                    "vm_id": "testvm1",
                    "current_kib": 2048 * 1024,
                    "observed_kib": 1984 * 1024,
                },
            ]
            contents = "\n".join(json.dumps(record) for record in copied_run) + "\n"
            for name in ("copy-a.jsonl", "copy-b.jsonl"):
                (Path(directory) / name).write_text(contents, encoding="utf-8")
            service = DashboardDataService(results_path=Path(directory))
            events, _ = service.controller_events()
            actions = service.actuation_history(events)

        self.assertEqual(len(events), 2)
        self.assertEqual(
            len(actions.loc[actions["status"] == "Succeeded (verified)"]), 1
        )

    def test_verified_bidirectional_actions_use_actual_readback_delta(self):
        events = pd.DataFrame(
            [
                {
                    "timestamp": "2026-01-01T00:00:00Z",
                    "event": "action",
                    "mode": "live",
                    "result": "success",
                    "verification": "verified",
                    "vm_id": "testvm1",
                    "action": "increase",
                    "current_kib": 2048 * 1024,
                    "requested_kib": 2304 * 1024,
                    "observed_kib": 2304 * 1024,
                    "record_id": "run.jsonl:10",
                },
                {
                    "timestamp": "2026-01-01T00:00:01Z",
                    "event": "action",
                    "mode": "live",
                    "result": "success",
                    "verification": "verified",
                    "vm_id": "testvm1",
                    "action": "decrease",
                    "current_kib": 2304 * 1024,
                    "requested_kib": 2240 * 1024,
                    "observed_kib": 2240 * 1024,
                    "record_id": "run.jsonl:11",
                },
            ]
        )

        records = DashboardDataService().actuation_history(events)
        verified = records.loc[
            (records["result"] == "success")
            & (records["verification"] == "verified")
        ]

        self.assertEqual(len(verified), 2)
        self.assertEqual(set(verified["action"]), {"increase", "decrease"})
        self.assertEqual(set(verified["adjustment_mib"]), {-64.0, 256.0})
        self.assertTrue((verified["status"] == "Succeeded (verified)").all())

    def test_safety_recovery_and_shutdown_events_remain_distinct(self):
        events = pd.DataFrame(
            [
                {
                    "timestamp": "2026-01-01T00:00:00Z",
                    "event": "safety_recovery",
                    "mode": "live",
                    "result": "verified",
                    "vm_id": "testvm1",
                    "requested_kib": 2048 * 1024,
                    "observed_kib": 2048 * 1024,
                    "record_id": "run.jsonl:20",
                },
                {
                    "timestamp": "2026-01-01T00:00:01Z",
                    "event": "action",
                    "mode": "live",
                    "result": "recovered",
                    "verification": "verified",
                    "vm_id": "testvm1",
                    "action": "decrease",
                    "current_kib": 2048 * 1024,
                    "requested_kib": 1984 * 1024,
                    "observed_kib": 2048 * 1024,
                    "record_id": "run.jsonl:21",
                },
                {
                    "timestamp": "2026-01-01T00:00:02Z",
                    "event": "shutdown",
                    "mode": "live",
                    "result": "connection_closed",
                    "record_id": "run.jsonl:22",
                },
            ]
        )

        service = DashboardDataService()
        actuation = service.actuation_history(events)

        self.assertEqual(
            set(actuation["status"]),
            {
                "Safety recovery verified",
                "Recovered (unsafe decrease rolled back)",
            },
        )
        self.assertEqual(len(events.loc[events["event"] == "shutdown"]), 1)

    def test_history_is_utc_sorted_deduplicated_and_keeps_vms_separate(self):
        with tempfile.TemporaryDirectory() as directory:
            csv_path = Path(directory) / "telemetry.csv"
            pd.DataFrame(
                [
                    {"timestamp": "2026-01-01T00:00:05+00:00", "vm_id": "testvm1", "guest_memory_used_mib": 11, "balloon_current_mib": 512},
                    {"timestamp": "2026-01-01T00:00:00Z", "vm_id": "testvm2", "guest_memory_used_mib": 22, "balloon_current_mib": 640},
                    {"timestamp": "2026-01-01T00:00:05Z", "vm_id": "testvm1", "guest_memory_used_mib": 12, "balloon_current_mib": 512},
                ]
            ).to_csv(csv_path, index=False)
            history = DashboardDataService(csv_path=csv_path).read_history()

        self.assertEqual(len(history), 2)
        self.assertTrue(history["timestamp"].is_monotonic_increasing)
        self.assertEqual(history.loc[history["vm_id"] == "testvm1", "guest_memory_used_mib"].iloc[0], 12)
        self.assertEqual(history.loc[history["vm_id"] == "testvm2", "balloon_current_mib"].iloc[0], 640)
        self.assertNotIn("current_allocation_mib", history)

    def test_csv_reload_preserves_experiment_runs_and_reads_appends(self):
        with tempfile.TemporaryDirectory() as directory:
            csv_path = Path(directory) / "telemetry.csv"
            pd.DataFrame(
                [
                    {
                        "timestamp": "2026-01-01T00:00:00Z",
                        "experiment_id": "run-a",
                        "vm_id": "testvm1",
                        "guest_memory_used_mib": 100,
                    },
                    {
                        "timestamp": "2026-01-01T00:00:00Z",
                        "experiment_id": "run-b",
                        "vm_id": "testvm1",
                        "guest_memory_used_mib": 200,
                    },
                ]
            ).to_csv(csv_path, index=False)
            service = DashboardDataService(csv_path=csv_path)
            first = service.read_history()
            with csv_path.open("a", encoding="utf-8") as history_file:
                history_file.write(
                    "2026-01-01T00:00:05Z,run-b,testvm1,300\n"
                )
            updated = service.read_history()

        self.assertEqual(set(first["experiment_id"]), {"run-a", "run-b"})
        self.assertEqual(len(updated), 3)
        self.assertEqual(updated.iloc[-1]["guest_memory_used_mib"], 300)

    def test_default_history_loads_experiment_csvs_but_custom_path_stays_isolated(self):
        with tempfile.TemporaryDirectory() as directory:
            data_dir = Path(directory)
            default_path = data_dir / "live_telemetry.csv"
            pd.DataFrame(
                [
                    {
                        "timestamp": "2026-01-01T00:00:00Z",
                        "experiment_id": "combined-run",
                        "vm_id": "testvm1",
                        "guest_memory_used_mib": 100,
                    }
                ]
            ).to_csv(default_path, index=False)
            pd.DataFrame(
                [
                    {
                        "timestamp": "2026-01-01T00:00:05Z",
                        "experiment_id": "combined-run",
                        "vm_id": "testvm1",
                        "guest_memory_used_mib": 200,
                    }
                ]
            ).to_csv(data_dir / "experiment_combined.csv", index=False)

            with patch(
                "phase3_system.dashboard.data_service.CSV_PATH", default_path
            ):
                history = DashboardDataService(csv_path=default_path).read_history()

            isolated_path = data_dir / "isolated.csv"
            pd.DataFrame(
                [
                    {
                        "timestamp": "2026-01-01T00:00:10Z",
                        "experiment_id": "isolated-run",
                        "vm_id": "testvm2",
                        "guest_memory_used_mib": 300,
                    }
                ]
            ).to_csv(isolated_path, index=False)
            isolated = DashboardDataService(
                csv_path=isolated_path
            ).read_history()

        self.assertEqual(len(history), 2)
        self.assertEqual(set(history["source_file"]), {
            "live_telemetry.csv",
            "experiment_combined.csv",
        })
        self.assertEqual(len(isolated), 1)
        self.assertEqual(set(isolated["experiment_id"]), {"isolated-run"})

    def test_csv_empty_missing_and_malformed_rows_are_reported_safely(self):
        with tempfile.TemporaryDirectory() as directory:
            csv_path = Path(directory) / "telemetry.csv"
            service = DashboardDataService(csv_path=csv_path)
            missing = service.read_history()
            self.assertTrue(missing.empty)
            self.assertIn("not found", service.history_warning)

            csv_path.write_text(
                "timestamp,vm_id,guest_memory_used_mib\n"
                "not-a-time,testvm1,100\n"
                "2026-01-01T00:00:00Z,testvm2,200,unexpected\n",
                encoding="utf-8",
            )
            malformed = service.read_history()
            self.assertTrue(malformed.empty)
            self.assertIn("invalid timestamps", service.history_warning)
            self.assertIn("malformed CSV", service.history_warning)

            csv_path.write_text("", encoding="utf-8")
            empty = service.read_history()
            self.assertTrue(empty.empty)
            self.assertIn("empty", service.history_warning)

    def test_controller_decision_is_not_reported_as_actuator_execution(self):
        with tempfile.TemporaryDirectory() as directory:
            result_path = Path(directory)
            log_path = result_path / "run.jsonl"
            log_path.write_text(
                "\n".join(
                    json.dumps(record)
                    for record in [
                        {
                            "timestamp": "2026-01-01T00:00:00+00:00",
                            "event": "decision",
                            "mode": "dry_run",
                            "result": "would_apply",
                            "vm_id": "testvm1",
                            "current_kib": 524288,
                            "recommended_mib": 640,
                            "delta_kib": 131072,
                        },
                        {
                            "timestamp": "2026-01-01T00:00:05+00:00",
                            "event": "telemetry",
                            "vm_id": "testvm1",
                            "guest_memory_used_mib": 400,
                        },
                        {
                            "timestamp": "2026-01-01T00:00:10+00:00",
                            "event": "telemetry",
                            "vm_id": "testvm1",
                            "guest_memory_used_mib": 410,
                        },
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            service = DashboardDataService(results_path=result_path)
            events, errors = service.controller_events()

        self.assertFalse(errors)
        self.assertEqual(len(service.decision_history(events)), 1)
        self.assertEqual(int((events["event"] == "telemetry").sum()), 2)
        self.assertTrue(service.allocation_history(events).empty)

        with tempfile.TemporaryDirectory() as directory:
            result_path = Path(directory)
            (result_path / "run.jsonl").write_text(
                json.dumps(
                    {
                        "timestamp": "2026-01-01T00:00:15+00:00",
                        "event": "action",
                        "mode": "live",
                        "result": "success",
                        "vm_id": "testvm1",
                        "current_kib": 524288,
                        "observed_kib": 655360,
                        "error": "",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            service = DashboardDataService(results_path=result_path)
            events, errors = service.controller_events()
            actions = service.allocation_history(events)

        self.assertFalse(errors)
        self.assertEqual(len(actions), 1)
        self.assertEqual(
            actions.iloc[0]["status"], "Unverified (readback unavailable)"
        )
        self.assertEqual(actions.iloc[0]["adjustment_mib"], 128)

    def test_controller_log_skips_incomplete_json_and_reloads_appends(self):
        with tempfile.TemporaryDirectory() as directory:
            result_path = Path(directory)
            log_path = result_path / "run.jsonl"
            log_path.write_text(
                '{"timestamp":"2026-01-01T00:00:00Z","event":"startup"}\n'
                '{"timestamp":"unfinished"\n',
                encoding="utf-8",
            )
            service = DashboardDataService(results_path=result_path)
            first, errors = service.controller_events()
            self.assertEqual(len(first), 1)
            self.assertTrue(any("invalid or malformed JSON" in error for error in errors))

            with log_path.open("a", encoding="utf-8") as log_file:
                log_file.write(
                    json.dumps(
                        {
                            "timestamp": "2026-01-01T00:00:05Z",
                            "event": "prediction",
                            "vm_id": "testvm1",
                            "predicted_memory_mib": 500,
                            "target_timestamp": "2026-01-01T00:00:10Z",
                        }
                    )
                    + "\n"
                )
            updated, errors = service.controller_events()

        self.assertEqual(len(updated), 2)
        self.assertEqual(len(service.prediction_history(updated)), 1)
        self.assertTrue(any("invalid or malformed JSON" in error for error in errors))

    def test_partial_jsonl_record_waits_for_newline_before_parsing(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "partial.jsonl"
            path.write_text(
                '{"timestamp":"2026-01-01T00:00:00Z","event":"startup"',
                encoding="utf-8",
            )
            service = DashboardDataService(results_path=Path(directory))
            first, errors = service.controller_events()
            self.assertTrue(first.empty)
            self.assertTrue(any("incomplete final" in error for error in errors))
            with path.open("a", encoding="utf-8") as log_file:
                log_file.write("}\n")
            completed, errors = service.controller_events()

        self.assertEqual(len(completed), 1)
        self.assertEqual(completed.iloc[0]["event"], "startup")
        self.assertFalse(any("incomplete final" in error for error in errors))

    def test_bidirectional_decisions_and_recovered_actions_are_distinguished(self):
        events = pd.DataFrame(
            [
                {
                    "timestamp": "2026-01-01T00:00:00Z",
                    "event": "decision",
                    "mode": "dry_run",
                    "result": "would_apply",
                    "vm_id": "testvm1",
                    "action": "decrease",
                    "current_kib": 2048 * 1024,
                    "requested_kib": 1984 * 1024,
                    "error": "",
                },
                {
                    "timestamp": "2026-01-01T00:00:05Z",
                    "event": "decision",
                    "mode": "live",
                    "result": "blocked_guest_swap_pressure",
                    "vm_id": "testvm1",
                    "action": "hold",
                    "current_kib": 2048 * 1024,
                    "requested_kib": 2048 * 1024,
                    "error": "guest swap usage exceeds limit",
                },
                {
                    "timestamp": "2026-01-01T00:00:10Z",
                    "event": "action",
                    "mode": "live",
                    "result": "recovered",
                    "verification": "verified",
                    "vm_id": "testvm1",
                    "action": "decrease",
                    "current_kib": 2048 * 1024,
                    "requested_kib": 1984 * 1024,
                    "observed_kib": 2048 * 1024,
                    "error": "unsafe guest pressure; prior allocation restored",
                },
            ]
        )

        records = DashboardDataService().actuation_history(events)

        self.assertIn("Proposed (dry-run)", set(records["status"]))
        self.assertIn("Blocked (not executed)", set(records["status"]))
        self.assertIn("Recovered (unsafe decrease rolled back)", set(records["status"]))
        recovered = records.loc[
            records["status"] == "Recovered (unsafe decrease rolled back)"
        ].iloc[0]
        self.assertEqual(recovered["observed_mib"], 2048)

    def test_actuation_history_distinguishes_proposals_dispatches_and_results(self):
        events = pd.DataFrame(
            [
                {
                    "timestamp": "2026-01-01T00:00:00Z",
                    "event": "decision",
                    "mode": "dry_run",
                    "result": "would_apply",
                    "vm_id": "testvm1",
                    "current_kib": 524288,
                    "recommended_mib": 640,
                    "delta_kib": 131072,
                    "reason": "predicted demand",
                },
                {
                    "timestamp": "2026-01-01T00:00:01Z",
                    "event": "action_dispatch",
                    "mode": "live",
                    "vm_id": "testvm1",
                    "current_kib": 524288,
                    "requested_kib": 655360,
                },
                {
                    "timestamp": "2026-01-01T00:00:02Z",
                    "event": "action",
                    "mode": "live",
                    "result": "success",
                    "verification": "verified",
                    "vm_id": "testvm1",
                    "current_kib": 524288,
                    "requested_kib": 655360,
                    "observed_kib": 655360,
                },
                {
                    "timestamp": "2026-01-01T00:00:03Z",
                    "event": "action",
                    "mode": "live",
                    "result": "success",
                    "vm_id": "testvm1",
                },
                {
                    "timestamp": "2026-01-01T00:00:04Z",
                    "event": "action",
                    "mode": "live",
                    "result": "error",
                    "vm_id": "testvm1",
                    "error": "actuation failed",
                },
                {
                    "timestamp": "2026-01-01T00:00:05Z",
                    "event": "action",
                    "mode": "live",
                    "result": "blocked",
                    "vm_id": "testvm1",
                    "error": "increase-only policy",
                },
            ]
        )

        history = DashboardDataService().actuation_history(events)

        self.assertEqual(
            set(history["status"]),
            {
                "Proposed (dry-run)",
                "Dispatched",
                "Succeeded (verified)",
                "Unverified (result recorded; readback unavailable)",
                "Failed (execution or verification)",
                "Blocked (not executed)",
            },
        )
        proposal = history.loc[history["record_type"] == "decision"].iloc[0]
        self.assertEqual(proposal["requested_mib"], 640)
        self.assertEqual(proposal["adjustment_mib"], 128)

    def test_prediction_uses_existing_feature_order_and_caches_identical_sequence(self):
        service = DashboardDataService()
        service.live_status["testvm1"] = "Running"
        service.libvirt_available = True
        features = ["guest_memory_used_mib", "cpu_utilization_pct"]
        scaler = _FeatureScaler()
        model = _Model()
        lstm = {
            "features": features,
            "sequence_length": 6,
            "forecast_horizon": 2,
            "poll_interval_seconds": 5,
            "feature_scaler": scaler,
            "target_scaler": _TargetScaler(),
            "model": model,
            "recommended_allocation": lambda value: value + 250,
        }
        timestamps = pd.date_range(
            end=pd.Timestamp.now(tz="UTC"), periods=6, freq="5s"
        )
        history = pd.DataFrame(
            {
                "timestamp": timestamps.astype(str),
                "vm_id": "testvm1",
                "source": "Live collector",
                "guest_memory_used_mib": np.arange(6, dtype=float),
                "cpu_utilization_pct": np.arange(10, 16, dtype=float),
            }
        )
        with patch("phase3_system.dashboard.data_service.load_lstm", return_value=lstm):
            first = service.predict(history, "testvm1")
            second = service.predict(history, "testvm1")

        self.assertEqual(scaler.columns, features)
        self.assertEqual(model.last_input.shape, (1, 6, 2))
        self.assertEqual(model.calls, 1)
        self.assertEqual(first["predicted_mib"], 11.0)
        self.assertEqual(first["recommended_mib"], 261.0)
        self.assertEqual(
            first["target_timestamp"],
            (timestamps[-1] + pd.Timedelta(seconds=10)).isoformat(),
        )
        self.assertEqual(second["predicted_mib"], first["predicted_mib"])
        self.assertGreaterEqual(second["stale_seconds"], first["stale_seconds"])

    def test_prediction_never_uses_historical_experiment_csv_samples(self):
        service = DashboardDataService()
        service.live_status["testvm1"] = "Running"
        service.libvirt_available = True
        history = pd.DataFrame(
            {
                "timestamp": pd.date_range(
                    end=pd.Timestamp.now(tz="UTC"), periods=6, freq="5s"
                ),
                "vm_id": "testvm1",
                "source": "Historical experiment CSV",
                "guest_memory_used_mib": np.arange(6, dtype=float),
                "cpu_utilization_pct": np.arange(10, 16, dtype=float),
            }
        )
        with patch("phase3_system.dashboard.data_service.load_lstm") as load_model:
            result = service.predict(history, "testvm1")

        self.assertEqual(result["status"], "Waiting for live collector samples")
        load_model.assert_not_called()

    def test_live_collection_is_not_repeated_before_five_second_poll(self):
        service = DashboardDataService()
        cached = pd.DataFrame([{"vm_id": "testvm1", "guest_memory_used_mib": 400}])
        service._last_live_sample_at = 100.0
        service._last_live_frame = cached
        service._last_live_errors = ["cached collector status"]
        with patch("phase3_system.dashboard.data_service.time.monotonic", return_value=102.0):
            rows, errors = service.collect_live()
        pd.testing.assert_frame_equal(rows, cached)
        self.assertEqual(errors, ["cached collector status"])


if __name__ == "__main__":
    unittest.main()

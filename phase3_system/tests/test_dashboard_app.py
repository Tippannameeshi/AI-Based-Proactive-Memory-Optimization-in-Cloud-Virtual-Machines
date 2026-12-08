import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import streamlit as st
from streamlit.testing.v1 import AppTest

from phase3_system.dashboard.app import (
    allocation_step_figures,
    calculate_metrics,
    memory_optimization_timeline,
)
from dashboard.data_service import DashboardDataService


ROOT = Path(__file__).resolve().parents[2]
APP_PATH = ROOT / "phase3_system" / "dashboard" / "app.py"


class DashboardAppTests(unittest.TestCase):
    def test_r_squared_preserves_valid_negative_values(self):
        evaluations = pd.DataFrame(
            {
                "actual_memory_mib": [1.0, 2.0, 3.0],
                "predicted_memory_mib": [3.0, 2.0, 1.0],
            }
        )

        self.assertAlmostEqual(calculate_metrics(evaluations)["r2"], -3.0)

    def test_unified_timeline_aligns_forecast_target_and_verified_allocation_steps(self):
        start = pd.Timestamp("2026-12-08T10:00:00Z")
        history = pd.DataFrame(
            [
                {
                    "timestamp": start + pd.Timedelta(seconds=offset),
                    "vm_id": "testvm1",
                    "guest_memory_used_mib": usage,
                    "elapsed_seconds_since_previous_sample": 5,
                    "phase": phase,
                    "source": "Historical experiment CSV",
                }
                for offset, usage, phase in (
                    (0, 500, "baseline"),
                    (5, 550, "baseline"),
                    (10, 620, "workload"),
                    (15, 700, "workload"),
                    (20, 650, "recovery"),
                )
            ]
        )
        evaluations = pd.DataFrame(
            [
                {
                    "timestamp": start + pd.Timedelta(seconds=10),
                    "target_timestamp": start + pd.Timedelta(seconds=20),
                    "vm_id": "testvm1",
                    "predicted_memory_mib": 640,
                }
            ]
        )
        actions = pd.DataFrame(
            [
                {
                    "timestamp": start + pd.Timedelta(seconds=5),
                    "vm_id": "testvm1",
                    "record_type": "action",
                    "mode": "live",
                    "result": "success",
                    "verification": "verified",
                    "observed_mib": 2112,
                    "previous_mib": 2048,
                    "requested_mib": 2112,
                    "action": "increase",
                    "status": "Succeeded (verified)",
                },
                {
                    "timestamp": start + pd.Timedelta(seconds=15),
                    "vm_id": "testvm1",
                    "record_type": "action",
                    "mode": "live",
                    "result": "success",
                    "verification": "verified",
                    "observed_mib": 2048,
                    "previous_mib": 2112,
                    "requested_mib": 2048,
                    "action": "decrease",
                    "status": "Succeeded (verified)",
                },
            ]
        )
        initial = pd.DataFrame(
            [
                {
                    "timestamp": start,
                    "vm_id": "testvm1",
                    "initial_allocation_mib": 2048,
                }
            ]
        )

        figure, error = memory_optimization_timeline(
            history, evaluations, actions, initial, "testvm1"
        )

        self.assertIsNone(error)
        traces = {trace.name: trace for trace in figure.data}
        forecast = traces["testvm1 · LSTM predicted usage"]
        expected_target = (
            (start + pd.Timedelta(seconds=20))
            .tz_convert("Asia/Kolkata")
            .tz_localize(None)
        )
        self.assertEqual(forecast.x[0], expected_target)
        allocation = traces["testvm1 · Verified VM allocation"]
        self.assertEqual(list(allocation.y), [2048.0, 2112.0, 2048.0, 2048.0])
        self.assertEqual(allocation.line.shape, "hv")
        self.assertEqual(allocation.line.color, "#42d6b3")
        self.assertEqual(forecast.line.color, "#ff9b54")
        self.assertEqual(len(figure.layout.shapes), 3)

    def test_unified_timeline_omits_allocation_when_verified_baseline_is_missing(self):
        start = pd.Timestamp("2026-12-08T10:00:00Z")
        history = pd.DataFrame(
            [
                {
                    "timestamp": start,
                    "vm_id": "testvm1",
                    "guest_memory_used_mib": 500,
                }
            ]
        )
        evaluations = pd.DataFrame(
            [
                {
                    "target_timestamp": start + pd.Timedelta(seconds=10),
                    "vm_id": "testvm1",
                    "predicted_memory_mib": 600,
                }
            ]
        )

        figure, message = memory_optimization_timeline(
            history,
            evaluations,
            pd.DataFrame(),
            pd.DataFrame(),
            "testvm1",
        )

        self.assertIsNone(figure)
        self.assertIn("verified initial allocation", message)

    def test_allocation_history_chart_uses_verified_baseline_and_step_changes(self):
        start = pd.Timestamp("2026-12-08T10:00:00Z")
        actions = pd.DataFrame(
            [
                {
                    "timestamp": start + pd.Timedelta(seconds=10),
                    "vm_id": "testvm1",
                    "previous_mib": 2048,
                    "observed_mib": 2112,
                },
                {
                    "timestamp": start + pd.Timedelta(seconds=20),
                    "vm_id": "testvm1",
                    "previous_mib": 2112,
                    "observed_mib": 2048,
                },
            ]
        )
        initial = pd.DataFrame(
            [
                {
                    "timestamp": start,
                    "vm_id": "testvm1",
                    "initial_allocation_mib": 2048,
                }
            ]
        )

        per_vm, total = allocation_step_figures(
            actions, initial, start + pd.Timedelta(seconds=30)
        )

        self.assertEqual(len(per_vm.data), 1)
        self.assertEqual(list(per_vm.data[0].y), [2048.0, 2112.0, 2048.0, 2048.0])
        self.assertEqual(per_vm.data[0].line.shape, "hv")
        self.assertEqual(per_vm.layout.yaxis.title.text, "Assigned memory (MiB)")
        self.assertEqual(len(total.data), 1)

    def test_tabs_and_global_experiment_vm_filters(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture_root = Path(directory)
            results_path = fixture_root / "results"
            results_path.mkdir()
            records = [
                {
                    "timestamp": "2026-12-08T08:00:00Z",
                    "event": "startup",
                    "mode": "live",
                    "allocation_policy": "bidirectional",
                    "host_available_reserve_mib": 4096,
                },
                {
                    "timestamp": "2026-12-08T08:00:00Z",
                    "event": "prediction",
                    "mode": "live",
                    "vm_id": "testvm1",
                    "prediction_id": "fixture-prediction-1",
                    "predicted_memory_mib": 100.0,
                    "target_timestamp": "2026-12-08T08:00:10Z",
                }
            ]
            record_index = 1
            for vm_index, vm_id in enumerate(
                ("testvm1", "testvm2", "testvm3")
            ):
                records.append(
                    {
                        "timestamp": "2026-12-08T08:00:00Z",
                        "event": "baseline_captured",
                        "mode": "live",
                        "vm_id": vm_id,
                        "baseline_kib": 2048 * 1024,
                    }
                )
            for vm_index, vm_id in enumerate(
                ("testvm1", "testvm2", "testvm3")
            ):
                for step in range(2):
                    previous_mib = 2048 - step * 64
                    observed_mib = previous_mib - 64
                    records.append(
                        {
                            "timestamp": (
                                f"2026-12-08T08:00:{record_index:02d}Z"
                            ),
                            "event": "action",
                            "mode": "live",
                            "result": "success",
                            "verification": "verified",
                            "actuator_success": True,
                            "vm_id": vm_id,
                            "action": "decrease",
                            "current_kib": previous_mib * 1024,
                            "requested_kib": observed_mib * 1024,
                            "observed_kib": observed_mib * 1024,
                        }
                    )
                    record_index += 1
            records.extend(
                [
                    {
                        "timestamp": "2026-12-08T08:01:00Z",
                        "event": "forecast_evaluation",
                        "mode": "live",
                        "vm_id": "testvm1",
                        "prediction_id": "fixture-prediction-1",
                        "target_timestamp": "2026-12-08T08:00:55Z",
                        "actual_memory_mib": 0.0,
                        "predicted_memory_mib": math.sqrt(9.0612),
                        "target_timing_error_seconds": 0.0,
                    },
                    {
                        "timestamp": "2026-12-08T08:01:01Z",
                        "event": "forecast_evaluation",
                        "mode": "live",
                        "vm_id": "testvm1",
                        "prediction_id": "fixture-prediction-2",
                        "target_timestamp": "2026-12-08T08:00:56Z",
                        "actual_memory_mib": 2.0,
                        "predicted_memory_mib": 2.0,
                        "target_timing_error_seconds": 0.0,
                    },
                    {
                        "timestamp": "2026-12-08T08:02:00Z",
                        "event": "shutdown",
                        "mode": "live",
                    },
                    {
                        "timestamp": "2026-12-08T08:03:00Z",
                        "event": "startup",
                        "mode": "dry_run",
                        "allocation_policy": "bidirectional",
                    },
                    {
                        "timestamp": "2026-12-08T08:03:00Z",
                        "event": "prediction",
                        "mode": "dry_run",
                        "vm_id": "testvm1",
                        "prediction_id": "fixture-dry-prediction",
                        "predicted_memory_mib": 100.0,
                        "target_timestamp": "2026-12-08T08:03:10Z",
                    },
                    {
                        "timestamp": "2026-12-08T08:03:01Z",
                        "event": "decision",
                        "mode": "dry_run",
                        "vm_id": "testvm1",
                        "action": "increase",
                        "result": "would_apply",
                        "current_kib": 2048 * 1024,
                        "requested_kib": 2112 * 1024,
                    },
                ]
            )
            (results_path / "dashboard-fixture.jsonl").write_text(
                "".join(json.dumps(record) + "\n" for record in records),
                encoding="utf-8",
            )
            pd.DataFrame(
                [
                    {
                        "timestamp": (
                            pd.Timestamp("2026-12-08T08:00:00Z")
                            + pd.Timedelta(seconds=offset)
                        ).isoformat(),
                        "experiment_id": "dashboard-fixture-workload",
                        "vm_id": "testvm1",
                        "workload_profile": "memory_ramp",
                        "phase": (
                            "baseline"
                            if offset < 30
                            else "workload"
                            if offset < 60
                            else "recovery"
                        ),
                        "elapsed_seconds_since_previous_sample": 5,
                        "guest_memory_used_mib": 100 + offset,
                        "guest_memory_available_mib": 1300 - offset,
                    }
                    for offset in range(0, 120, 5)
                ]
            ).to_csv(fixture_root / "telemetry.csv", index=False)

            original_init = DashboardDataService.__init__

            def initialize_fixture_service(service):
                original_init(
                    service,
                    csv_path=fixture_root / "telemetry.csv",
                    results_path=results_path,
                )

            original_actuation_history = DashboardDataService.actuation_history

            def legacy_actuation_history(service, events):
                records = original_actuation_history(service, events)
                return records.drop(
                    columns=[
                        "predicted_growth_mib",
                        "projected_guest_available_mib",
                        "required_guest_available_mib",
                        "projected_reserve_deficit_mib",
                        "expansion_trigger",
                        "forecast_driven_expansion",
                        "safety_adjusted_target_mib",
                        "remaining_reserve_deficit_mib",
                    ],
                    errors="ignore",
                )

            st.cache_resource.clear()
            try:
                with (
                    patch.object(
                        DashboardDataService,
                        "__init__",
                        initialize_fixture_service,
                    ),
                    patch.object(
                        DashboardDataService,
                        "collect_live",
                        return_value=(pd.DataFrame(), []),
                    ),
                    patch.object(
                        DashboardDataService,
                        "actuation_history",
                        legacy_actuation_history,
                    ),
                    patch.object(
                        DashboardDataService,
                        "host_memory",
                        return_value={
                            "total_mib": 8192.0,
                            "available_mib": 6144.0,
                            "used_mib": 2048.0,
                            "swap_total_mib": 0.0,
                            "swap_used_mib": 0.0,
                        },
                    ),
                ):
                    fixture_service = DashboardDataService()
                    fixture_events, fixture_errors = (
                        fixture_service.controller_events()
                    )
                    self.assertFalse(fixture_errors)
                    self.assertEqual(len(fixture_events), len(records))
                    self.assertEqual(
                        len(
                            fixture_service.prediction_history(
                                fixture_events
                            )
                        ),
                        2,
                    )
                    app = AppTest.from_file(
                        str(APP_PATH), default_timeout=120
                    ).run()
                    self._assert_dashboard_filters(app)
            finally:
                st.cache_resource.clear()

    def _assert_dashboard_filters(self, app):
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(
            [tab.label for tab in app.tabs],
            [
                "Overview",
                "VM Monitoring",
                "LSTM Predictions",
                "Memory Optimization",
                "Allocation History",
                "Model Performance",
                "System Event Logs",
            ],
        )
        experiment = next(box for box in app.selectbox if box.label == "Experiment")
        self.assertEqual(experiment.value, "__latest_live__")
        metric_values = {metric.label: metric.value for metric in app.metric}
        self.assertEqual(metric_values["Verified adjustments"], "6")
        self.assertEqual(metric_values["Gross memory added"], "0 MiB")
        self.assertEqual(metric_values["Gross memory reclaimed"], "384 MiB")
        self.assertEqual(metric_values["Net allocation reduction"], "384 MiB")
        self.assertEqual(metric_values["R²"], "-3.5306")

        experiment.select("__latest_dry__").run()
        self.assertEqual(len(app.exception), 0)
        metric_values = {metric.label: metric.value for metric in app.metric}
        self.assertEqual(metric_values["Verified adjustments"], "0")

        experiment = next(box for box in app.selectbox if box.label == "Experiment")
        experiment.select("__latest_live__").run()
        vm_selector = next(box for box in app.selectbox if box.label == "VM selection")
        vm_selector.select("testvm1").run()
        self.assertEqual(len(app.exception), 0)
        metric_values = {metric.label: metric.value for metric in app.metric}
        self.assertEqual(metric_values["Verified adjustments"], "2")
        self.assertEqual(metric_values["Gross memory reclaimed"], "128 MiB")


if __name__ == "__main__":
    unittest.main()

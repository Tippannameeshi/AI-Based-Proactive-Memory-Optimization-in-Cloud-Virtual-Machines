import contextlib
import base64
import io
import json
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from phase3_system import proactive_lstm_orchestrator as orchestrator
from phase3_system import actuator
from phase3_system.actuator import Actuator


class FakeDomain:
    def __init__(self, current=2048 * 1024, maximum=4096 * 1024):
        self.current = current
        self.maximum = maximum
        self.active = True
        self.set_memory_calls = []

    def isActive(self):
        return self.active

    def info(self):
        return (0, self.maximum, self.current, 2, 0)

    def setMemory(self, target):
        self.set_memory_calls.append(target)
        self.current = target


class FakeScaler:
    feature_names_in_ = np.array(orchestrator.FEATURE_NAMES)
    n_features_in_ = 2

    def transform(self, frame):
        self.columns = tuple(frame.columns)
        return frame.to_numpy()


class FakeTargetScaler:
    n_features_in_ = 1

    def inverse_transform(self, values):
        return np.asarray(values) * 100 + 500


class FakeModel:
    input_shape = (None, 6, 2)
    output_shape = (None, 1)

    def predict(self, values, verbose=0):
        self.seen_shape = values.shape
        return np.array([[1.0]], dtype=np.float32)


class FakeInference:
    LIBVIRT_URI = "qemu:///system"
    model_config = {
        "features": list(orchestrator.FEATURE_NAMES),
        "sequence_length": 6,
        "forecast_horizon": 2,
    }
    SAFETY_MARGIN_MIB = 250.0
    ALLOCATION_STEP_MIB = 64
    MIN_MEMORY_MIB = 512
    MAX_MEMORY_MIB = 4096

    def __init__(self):
        self.feature_scaler = FakeScaler()
        self.target_scaler = FakeTargetScaler()
        self.model = FakeModel()

    @staticmethod
    def recommended_allocation(predicted_mib):
        import math

        raw = predicted_mib + orchestrator.SAFETY_MARGIN_MIB
        rounded = math.ceil(raw / 64) * 64
        return float(min(4096, max(512, rounded)))

    @staticmethod
    def get_guest_memory_used_mib(_domain):
        return 1000.0

    def get_guest_memory_stats(self, domain):
        used_mib = self.get_guest_memory_used_mib(domain)
        total_mib = max(domain.info()[2] / 1024, used_mib + 1024)
        return {
            "total_mib": total_mib,
            "available_mib": total_mib - used_mib,
            "used_mib": used_mib,
            "swap_used_mib": 0.0,
        }


class ActuatorTest(unittest.TestCase):
    def test_dry_run_does_not_change_domain_memory(self):
        domain = FakeDomain()
        actuator = Actuator(domain, dry_run=True)

        success, target, _message = actuator.apply(
            "increase", 64 * 1024, 2048 * 1024
        )

        self.assertTrue(success)
        self.assertEqual(target, 2112 * 1024)
        self.assertEqual(domain.set_memory_calls, [])

    def test_live_actuation_uses_delta_and_checks_fresh_current_allocation(self):
        domain = FakeDomain()
        actuator = Actuator(domain, dry_run=False)

        success, target, _message = actuator.apply(
            "increase", 64 * 1024, 2048 * 1024
        )

        self.assertTrue(success)
        self.assertEqual(target, 2112 * 1024)
        self.assertEqual(domain.set_memory_calls, [2112 * 1024])

        stale_domain = FakeDomain(current=2200 * 1024)
        stale_actuator = Actuator(stale_domain, dry_run=False)
        success, _target, message = stale_actuator.apply(
            "increase", 64 * 1024, 2048 * 1024
        )
        self.assertFalse(success)
        self.assertIn("changed since", message)
        self.assertEqual(stale_domain.set_memory_calls, [])

    def test_actuator_rejects_wrong_sign_and_out_of_bounds_targets(self):
        domain = FakeDomain()
        actuator = Actuator(domain, dry_run=False)
        success, _target, _message = actuator.apply(
            "decrease", 64 * 1024, 2048 * 1024
        )
        self.assertFalse(success)
        self.assertEqual(domain.set_memory_calls, [])

        success, _target, _message = actuator.apply(
            "decrease", -1600 * 1024, 2048 * 1024
        )
        self.assertFalse(success)
        self.assertEqual(domain.set_memory_calls, [])

    def test_actuator_blocks_targets_above_domain_maximum(self):
        domain = FakeDomain(maximum=2048 * 1024)
        success, _target, message = Actuator(domain).apply(
            "increase", 64 * 1024, 2048 * 1024
        )
        self.assertFalse(success)
        self.assertIn("domain maximum", message)
        self.assertEqual(domain.set_memory_calls, [])

    def test_actuator_rejects_invalid_units_bounds_and_granularity(self):
        cases = (
            ("increase", 64, 2048 * 1024, "aligned to 64 MiB"),
            ("decrease", -64 * 1024, 512 * 1024, "below the configured minimum"),
            ("increase", 64 * 1024, 4096 * 1024, "maximum"),
            ("increase", 32 * 1024, 2048 * 1024, "aligned to 64 MiB"),
            ("increase", 64 * 1024.0, 2048 * 1024, "must be integers"),
            ("increase", 0, 2048 * 1024, "non-zero delta"),
            ("none", 64 * 1024, 2048 * 1024, "zero memory delta"),
        )
        for action, delta_kib, current_kib, expected_message in cases:
            with self.subTest(
                action=action,
                delta_kib=delta_kib,
                current_kib=current_kib,
            ):
                domain = FakeDomain(current=current_kib)
                success, _target, message = Actuator(domain).apply(
                    action, delta_kib, current_kib
                )
                self.assertFalse(success)
                self.assertIn(expected_message, message)
                self.assertEqual(domain.set_memory_calls, [])

    def test_actuator_reports_libvirt_failures_without_claiming_success(self):
        class FailingDomain(FakeDomain):
            def setMemory(self, target):
                self.set_memory_calls.append(target)
                raise actuator.libvirt.libvirtError("resize rejected")

        domain = FailingDomain()
        success, observed, message = Actuator(domain).apply(
            "increase", 64 * 1024, 2048 * 1024
        )

        self.assertFalse(success)
        self.assertEqual(observed, 2048 * 1024)
        self.assertIn("memory change failed", message)
        self.assertEqual(domain.set_memory_calls, [2112 * 1024])

    def test_actuator_does_not_claim_success_when_readback_mismatches(self):
        class NonApplyingDomain(FakeDomain):
            def setMemory(self, target):
                self.set_memory_calls.append(target)

        domain = NonApplyingDomain()
        with mock.patch.object(
            actuator, "ACTUATION_CONVERGENCE_TIMEOUT_SECONDS", 0.01
        ):
            success, observed, message = Actuator(domain).apply(
                "increase", 64 * 1024, 2048 * 1024
            )

        self.assertFalse(success)
        self.assertEqual(observed, 2048 * 1024)
        self.assertIn("verification mismatch", message)
        self.assertEqual(domain.set_memory_calls, [2112 * 1024])


class ProactiveControllerTest(unittest.TestCase):
    def test_increase_only_cli_requires_explicit_live_flag(self):
        stderr = io.StringIO()
        with (
            contextlib.redirect_stderr(stderr),
            mock.patch.object(orchestrator, "run") as run,
            self.assertRaises(SystemExit) as raised,
        ):
            orchestrator.main([
                "--increase-only",
                "--vm",
                "testvm1",
            ])

        self.assertEqual(raised.exception.code, 2)
        self.assertIn("--increase-only requires --live", stderr.getvalue())
        run.assert_not_called()

    def test_controller_jsonl_logging_preserves_stdout_and_structured_fields(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "controller.jsonl"
            with (
                mock.patch.object(
                    orchestrator,
                    "run",
                    side_effect=lambda **kwargs: orchestrator._log(
                        event="telemetry",
                        vm_id="testvm1",
                        guest_memory_used_mib=512,
                    ),
                ),
                contextlib.redirect_stdout(io.StringIO()) as stdout,
            ):
                result = orchestrator.main(["--log-file", str(path)])
            output = stdout.getvalue()
            record = json.loads(path.read_text(encoding="utf-8"))

        self.assertEqual(result, 0)
        self.assertIn("event=telemetry", output)
        self.assertEqual(record["event"], "telemetry")
        self.assertEqual(record["vm_id"], "testvm1")
        self.assertEqual(record["guest_memory_used_mib"], 512)
        self.assertTrue(record["timestamp"])

    def test_saved_model_and_scalers_match_inference_contract(self):
        with contextlib.redirect_stdout(io.StringIO()):
            inference = orchestrator._load_inference_module()
        orchestrator._validate_inference_contract(inference)

        self.assertEqual(tuple(inference.model.input_shape), (None, 6, 2))
        self.assertEqual(tuple(inference.model.output_shape), (None, 1))
        self.assertEqual(
            tuple(inference.feature_scaler.feature_names_in_),
            orchestrator.FEATURE_NAMES,
        )
        output = inference.model.predict(
            np.zeros((1, 6, 2), dtype=np.float32),
            verbose=0,
        )
        self.assertEqual(output.shape, (1, 1))
        self.assertTrue(np.isfinite(output).all())
        restored = inference.target_scaler.inverse_transform(output)
        self.assertEqual(restored.shape, (1, 1))
        self.assertTrue(np.isfinite(restored).all())

    def test_guest_memory_helper_reads_meminfo_through_qga(self):
        with contextlib.redirect_stdout(io.StringIO()):
            inference = orchestrator._load_inference_module()
        guest_output = base64.b64encode(
            b"MemTotal: 2097152 kB\nMemAvailable: 1048576 kB\n"
            b"SwapTotal: 524288 kB\nSwapFree: 524288 kB\n"
        ).decode("ascii")
        responses = [
            SimpleNamespace(
                stdout=json.dumps({"return": {"pid": 17}}),
                stderr="",
            ),
            SimpleNamespace(
                stdout=json.dumps({
                    "return": {
                        "exited": True,
                        "exitcode": 0,
                        "out-data": guest_output,
                    }
                }),
                stderr="",
            ),
        ]
        domain = SimpleNamespace(name=lambda: "testvm1")

        with mock.patch.object(inference.subprocess, "run", side_effect=responses) as run:
            guest_stats = inference.get_guest_memory_stats(domain)

        self.assertEqual(guest_stats["used_mib"], 1024.0)
        self.assertEqual(guest_stats["available_mib"], 1024.0)
        self.assertEqual(guest_stats["swap_used_mib"], 0.0)
        first_command = json.loads(run.call_args_list[0].args[0][-1])
        self.assertEqual(first_command["arguments"]["path"], "/bin/sh")
        self.assertEqual(
            first_command["arguments"]["arg"],
            [
                "-c",
                "awk '/^MemTotal:|^MemAvailable:|^SwapTotal:|^SwapFree:/ {print}' /proc/meminfo",
            ],
        )
        self.assertTrue(run.call_args_list[0].kwargs["check"])

    def test_prediction_scales_ordered_six_by_two_input_and_inverse_transforms(self):
        inference = FakeInference()
        state = orchestrator.VMState(name="testvm1")
        state.history.extend([[1000.0 + i, 20.0 + i] for i in range(6)])

        prediction, target = orchestrator._predict_memory(state, inference)

        self.assertEqual(inference.feature_scaler.columns, orchestrator.FEATURE_NAMES)
        self.assertEqual(inference.model.seen_shape, (1, 6, 2))
        self.assertEqual(prediction, 600.0)
        self.assertEqual(target, 896)

    def test_recommended_allocation_clamps_at_configured_limits(self):
        state = orchestrator.VMState(name="testvm1")
        state.history.extend([[1000.0 + i, 20.0] for i in range(6)])
        for model_output, expected_target in ((-5.0, 512), (100.0, 4096)):
            inference = FakeInference()
            inference.model.predict = (
                lambda *_args, value=model_output, **_kwargs:
                np.array([[value]], dtype=np.float32)
            )
            _predicted_mib, target = orchestrator._predict_memory(state, inference)
            self.assertEqual(target, expected_target)

    def test_predictions_around_415_to_417_mib_recommend_704_mib(self):
        with contextlib.redirect_stdout(io.StringIO()):
            production_inference = orchestrator._load_inference_module()

        for predicted_mib in (415.0, 416.0, 417.0):
            with self.subTest(predicted_mib=predicted_mib):
                self.assertEqual(
                    production_inference.recommended_allocation(predicted_mib),
                    704.0,
                )

    def test_non_finite_prediction_is_rejected(self):
        inference = FakeInference()
        inference.model.predict = lambda *_args, **_kwargs: np.array([[float("nan")]])
        state = orchestrator.VMState(name="testvm1")
        state.history.extend([[1000.0 + i, 20.0 + i] for i in range(6)])
        with self.assertRaisesRegex(RuntimeError, "invalid prediction"):
            orchestrator._predict_memory(state, inference)

    def test_invalid_guest_telemetry_does_not_enter_history(self):
        class Domain(FakeDomain):
            pass

        class Inference(FakeInference):
            @staticmethod
            def get_cpu_snapshot(_domain):
                return 2_000_000_000, 2

            @staticmethod
            def calculate_cpu_utilization(_previous, _current, _elapsed):
                return 10.0

            @staticmethod
            def get_guest_memory_used_mib(_domain):
                return float("nan")

        state = orchestrator.VMState(
            name="testvm1",
            domain=Domain(),
            previous_cpu_snapshot=(1_000_000_000, 2),
            previous_monotonic_timestamp=orchestrator.time.monotonic() - 5,
        )
        with self.assertRaisesRegex(RuntimeError, "guest memory telemetry"):
            orchestrator._collect_sample(state, Inference())
        self.assertEqual(len(state.history), 0)

    def test_allocation_plan_respects_minimum_and_domain_maximum(self):
        state = orchestrator.VMState(name="testvm1", domain=FakeDomain())
        minimum_plan = orchestrator._make_plan(state, 512, 30)
        self.assertEqual(minimum_plan["target_kib"], 512 * 1024)
        self.assertEqual(minimum_plan["action"], "decrease")
        self.assertEqual(
            minimum_plan["delta_kib"],
            512 * 1024 - 2048 * 1024,
        )

        state.domain.maximum = 1024 * 1024
        state.domain.current = 1024 * 1024
        maximum_plan = orchestrator._make_plan(state, 2048, 30)
        self.assertEqual(maximum_plan["result"], "blocked")

    def test_allocation_plan_rejects_kib_value_passed_as_mib(self):
        state = orchestrator.VMState(name="testvm1", domain=FakeDomain())
        with self.assertRaisesRegex(RuntimeError, "outside configured bounds"):
            orchestrator._make_plan(state, 704 * 1024, 30)

    def test_increase_only_plan_blocks_forecast_decreases(self):
        state = orchestrator.VMState(
            name="testvm1",
            domain=FakeDomain(current=2048 * 1024),
        )
        plan = orchestrator._make_plan(
            state,
            704,
            30,
            increase_only=True,
        )

        self.assertEqual(plan["action"], "decrease")
        self.assertEqual(plan["delta_kib"], -1344 * 1024)
        self.assertEqual(plan["result"], "blocked")
        self.assertIn("increase-only", plan["error"])

    def test_increase_only_equal_target_is_a_noop(self):
        domain = FakeDomain(current=2048 * 1024)
        state = orchestrator.VMState(name="testvm1", domain=domain)
        plan = orchestrator._make_plan(
            state, 2048, 30, increase_only=True
        )

        self.assertEqual(plan["action"], "none")
        self.assertEqual(plan["delta_kib"], 0)
        self.assertEqual(plan["result"], "would_skip")
        self.assertFalse(
            orchestrator._dispatch_action(
                True, state, plan, Actuator, FakeInference(), increase_only=True
            )
        )
        self.assertEqual(domain.set_memory_calls, [])

    def test_increase_only_dispatches_increases_but_not_decreases(self):
        state = orchestrator.VMState(name="testvm1")
        increase_plan = {
            "result": "would_apply",
            "action": "increase",
            "cooldown": "allowed",
        }
        decrease_plan = {
            "result": "blocked",
            "action": "decrease",
            "cooldown": "allowed",
        }

        with mock.patch.object(orchestrator, "_execute_live_action") as execute:
            self.assertTrue(
                orchestrator._dispatch_action(
                    True,
                    state,
                    increase_plan,
                    object,
                    FakeInference(),
                    increase_only=True,
                )
            )
            self.assertFalse(
                orchestrator._dispatch_action(
                    True,
                    state,
                    decrease_plan,
                    object,
                    FakeInference(),
                    increase_only=True,
                )
            )

        execute.assert_called_once_with(
            state,
            increase_plan,
            object,
            mock.ANY,
            increase_only=True,
        )

    def test_dry_run_plan_recommends_704_mib_from_2048_mib(self):
        domain = FakeDomain(current=2048 * 1024)
        state = orchestrator.VMState(
            name="testvm1",
            domain=domain,
            previous_monotonic_timestamp=orchestrator.time.monotonic(),
        )
        plan = orchestrator._make_plan(state, 704, 30)

        self.assertEqual(plan["target_kib"], 704 * 1024)
        self.assertEqual(plan["delta_kib"], -1344 * 1024)
        self.assertEqual(plan["delta_kib"] / 1024, -1344)
        self.assertEqual(plan["action"], "decrease")
        self.assertEqual(plan["result"], "would_apply")

        with mock.patch.object(orchestrator, "_execute_live_action") as execute:
            dispatched = orchestrator._dispatch_action(
                False, state, plan, object, FakeInference()
            )
        self.assertFalse(dispatched)
        execute.assert_not_called()
        self.assertEqual(domain.set_memory_calls, [])

    def test_action_cooldown_blocks_repeated_allocation(self):
        state = orchestrator.VMState(name="testvm1", domain=FakeDomain())
        state.last_real_action_timestamp = orchestrator.time.monotonic()
        plan = orchestrator._make_plan(
            state,
            2304,
            30,
            increase_only=True,
        )
        self.assertEqual(plan["cooldown"], "blocked")
        self.assertEqual(plan["result"], "blocked")

    def test_dry_run_dispatch_never_enters_live_actuation(self):
        state = orchestrator.VMState(name="testvm1")
        plan = {
            "result": "would_apply",
            "action": "increase",
            "cooldown": "allowed",
        }
        with mock.patch.object(orchestrator, "_execute_live_action") as execute:
            dispatched = orchestrator._dispatch_action(
                False, state, plan, object, FakeInference()
            )
        self.assertFalse(dispatched)
        execute.assert_not_called()

    def test_live_action_is_blocked_below_fresh_guest_headroom(self):
        domain = FakeDomain(current=1024 * 1024)
        state = orchestrator.VMState(
            name="testvm1",
            domain=domain,
            previous_monotonic_timestamp=orchestrator.time.monotonic(),
        )
        actuator = mock.Mock(dom=domain)
        state.actuator = actuator
        plan = {
            "target_kib": 1280 * 1024,
            "predicted_memory_mib": 1800.0,
            "recommended_mib": 1280,
            "prediction_id": "run:testvm1:6",
        }
        inference = FakeInference()
        inference.get_guest_memory_used_mib = lambda _domain: 1950.0

        with mock.patch.object(orchestrator, "_log") as log:
            orchestrator._execute_live_action(
                state,
                plan,
                mock.Mock(),
                inference,
                increase_only=True,
            )

        actuator.apply.assert_not_called()
        self.assertEqual(log.call_args.kwargs["result"], "blocked_guest_headroom")

    def test_invalid_or_unavailable_fresh_guest_telemetry_blocks_action(self):
        domain = FakeDomain()
        state = orchestrator.VMState(
            name="testvm1",
            domain=domain,
            previous_monotonic_timestamp=orchestrator.time.monotonic(),
        )
        actuator = mock.Mock(dom=domain)
        state.actuator = actuator
        plan = {
            "target_kib": 2304 * 1024,
            "prediction_id": "run:testvm1:6",
            "predicted_memory_mib": "1800.0",
            "recommended_mib": 2304,
        }

        for measurement in (None, float("nan"), -1.0, RuntimeError("QGA unavailable")):
            with self.subTest(measurement=measurement):
                inference = FakeInference()
                if isinstance(measurement, Exception):
                    inference.get_guest_memory_used_mib = mock.Mock(
                        side_effect=measurement
                    )
                else:
                    inference.get_guest_memory_used_mib = mock.Mock(
                        return_value=measurement
                    )
                with mock.patch.object(orchestrator, "_log") as log:
                    orchestrator._execute_live_action(
                        state,
                        plan,
                        mock.Mock(),
                        inference,
                        increase_only=True,
                    )
                actuator.apply.assert_not_called()
                self.assertEqual(
                    log.call_args.kwargs["result"],
                    "blocked_invalid_guest_memory",
                )

    def test_stale_cpu_telemetry_blocks_action(self):
        domain = FakeDomain()
        state = orchestrator.VMState(
            name="testvm1",
            domain=domain,
            previous_monotonic_timestamp=(
                orchestrator.time.monotonic()
                - orchestrator.MAX_TELEMETRY_AGE_SECONDS - 1
            ),
        )
        actuator = mock.Mock(dom=domain)
        state.actuator = actuator
        plan = {"target_kib": 2304 * 1024}

        with mock.patch.object(orchestrator, "_log") as log:
            orchestrator._execute_live_action(
                state,
                plan,
                mock.Mock(),
                FakeInference(),
                increase_only=True,
            )

        actuator.apply.assert_not_called()
        self.assertEqual(log.call_args.kwargs["result"], "blocked_stale_telemetry")

    def test_fresh_domain_maximum_blocks_out_of_range_target(self):
        domain = FakeDomain(maximum=2200 * 1024)
        state = orchestrator.VMState(name="testvm1", domain=domain)
        actuator = mock.Mock(dom=domain)
        state.actuator = actuator

        with mock.patch.object(orchestrator, "_log") as log:
            orchestrator._execute_live_action(
                state,
                {"target_kib": 2304 * 1024},
                mock.Mock(),
                FakeInference(),
                increase_only=True,
            )

        actuator.apply.assert_not_called()
        self.assertEqual(log.call_args.kwargs["result"], "blocked")

    def test_live_reduction_to_704_mib_is_blocked_by_fresh_guest_headroom(self):
        domain = FakeDomain(current=2048 * 1024)
        state = orchestrator.VMState(
            name="testvm1",
            domain=domain,
            previous_monotonic_timestamp=orchestrator.time.monotonic(),
        )
        actuator = mock.Mock(dom=domain)
        state.actuator = actuator
        inference = FakeInference()
        inference.get_guest_memory_used_mib = mock.Mock(return_value=600.0)
        plan = {
            "target_kib": 704 * 1024,
            "predicted_memory_mib": 416.0,
            "recommended_mib": 704,
            "prediction_id": "run:testvm1:6",
        }
        state.consecutive_low_demand_predictions = (
            orchestrator.LOW_DEMAND_PREDICTIONS_REQUIRED
        )

        with (
            mock.patch.object(orchestrator, "_log") as log,
            mock.patch.object(orchestrator, "_host_memory_check") as host_check,
        ):
            orchestrator._execute_live_action(
                state, plan, mock.Mock(), inference
            )

        self.assertEqual(log.call_args.kwargs["result"], "blocked_action_limit")
        actuator.apply.assert_not_called()
        host_check.assert_not_called()
        self.assertEqual(domain.set_memory_calls, [])

    def test_increase_only_blocks_decrease_after_fresh_allocation_read(self):
        domain = FakeDomain(current=512 * 1024)
        state = orchestrator.VMState(name="testvm1", domain=domain)
        actuator = mock.Mock(dom=domain)
        state.actuator = actuator
        inference = FakeInference()
        plan = orchestrator._make_plan(state, 704, 30, increase_only=True)
        self.assertEqual(plan["action"], "increase")
        domain.current = 2048 * 1024
        plan["prediction_id"] = "run:testvm1:6"

        with mock.patch.object(orchestrator, "_log") as log:
            orchestrator._execute_live_action(
                state,
                plan,
                mock.Mock(),
                inference,
                increase_only=True,
            )

        self.assertEqual(log.call_args.kwargs["result"], "blocked_decrease")
        self.assertEqual(log.call_args.kwargs["delta_kib"], -1344 * 1024)
        actuator.apply.assert_not_called()
        self.assertEqual(domain.set_memory_calls, [])

    def test_live_increase_is_blocked_when_host_reserve_would_be_violated(self):
        domain = FakeDomain(current=2048 * 1024)
        state = orchestrator.VMState(
            name="testvm1",
            domain=domain,
            previous_monotonic_timestamp=orchestrator.time.monotonic(),
        )
        actuator = mock.Mock(dom=domain)
        state.actuator = actuator
        plan = {
            "target_kib": 2304 * 1024,
            "predicted_memory_mib": 1800.0,
            "recommended_mib": 2304,
            "prediction_id": "run:testvm1:6",
        }

        with (
            mock.patch.object(orchestrator, "_host_memory_check",
                              return_value=(False, 2100.0, 2304.0)),
            mock.patch.object(orchestrator, "_log") as log,
        ):
            orchestrator._execute_live_action(
                state,
                plan,
                mock.Mock(),
                FakeInference(),
                increase_only=True,
            )

        actuator.apply.assert_not_called()
        self.assertEqual(log.call_args.kwargs["result"], "blocked_host_memory")

    def test_live_increase_is_blocked_when_cumulative_limit_would_be_exceeded(self):
        domain = FakeDomain(current=2432 * 1024)
        state = orchestrator.VMState(
            name="testvm1",
            domain=domain,
            previous_monotonic_timestamp=orchestrator.time.monotonic(),
            baseline=orchestrator.BaselineAllocation(2048 * 1024),
        )
        state.actuator = mock.Mock(dom=domain)

        with mock.patch.object(orchestrator, "_log") as log:
            orchestrator._execute_live_action(
                state,
                {
                    "target_kib": 2688 * 1024,
                    "predicted_memory_mib": 2200.0,
                    "recommended_mib": 2688,
                },
                mock.Mock(),
                FakeInference(),
                increase_only=True,
            )

        self.assertEqual(
            log.call_args.kwargs["result"], "blocked_run_increase_limit"
        )
        state.actuator.apply.assert_not_called()
        self.assertEqual(domain.set_memory_calls, [])

    def test_live_increase_is_blocked_by_active_cooldown(self):
        domain = FakeDomain(current=2048 * 1024)
        state = orchestrator.VMState(
            name="testvm1",
            domain=domain,
            previous_monotonic_timestamp=orchestrator.time.monotonic(),
            last_real_action_timestamp=orchestrator.time.monotonic(),
        )
        state.actuator = mock.Mock(dom=domain)

        with mock.patch.object(orchestrator, "_log") as log:
            orchestrator._execute_live_action(
                state,
                {
                    "target_kib": 2304 * 1024,
                    "predicted_memory_mib": 1800.0,
                    "recommended_mib": 2304,
                },
                mock.Mock(),
                FakeInference(),
                increase_only=True,
            )

        self.assertEqual(log.call_args.kwargs["result"], "blocked")
        self.assertIn("cooldown", log.call_args.kwargs["error"])
        state.actuator.apply.assert_not_called()
        self.assertEqual(domain.set_memory_calls, [])

    def test_host_reserve_includes_requested_increase(self):
        with mock.patch.object(
            orchestrator, "_host_available_memory_mib", return_value=4351.0
        ):
            allowed, available_mib, required_mib = (
                orchestrator._host_memory_check(256.0)
            )

        self.assertFalse(allowed)
        self.assertEqual(available_mib, 4351.0)
        self.assertEqual(required_mib, 4352.0)

    def test_multi_vm_host_reservation_accounts_for_prior_increases(self):
        states = {}
        for index, allocation_mib in enumerate((2304, 2176)):
            domain = FakeDomain(current=allocation_mib * 1024)
            name = f"testvm{index + 1}"
            states[name] = orchestrator.VMState(
                name=name,
                domain=domain,
                baseline=orchestrator.BaselineAllocation(2048 * 1024),
                verified_allocation_kib=allocation_mib * 1024,
            )
        reserved_mib = orchestrator._host_increase_reservation(states)
        self.assertEqual(reserved_mib, 384.0)
        with mock.patch.object(
            orchestrator, "_host_available_memory_mib", return_value=4600.0
        ):
            allowed, _, required = orchestrator._host_memory_check(
                256.0 + reserved_mib
            )
        self.assertFalse(allowed)
        self.assertEqual(required, 4096 + 256 + 384)

    def test_sustained_low_forecasts_propose_only_one_safe_decrease_step(self):
        state = orchestrator.VMState(
            name="testvm1",
            domain=FakeDomain(current=2048 * 1024),
            latest_guest_stats={
                "total_mib": 2048.0,
                "available_mib": 1618.0,
                "used_mib": 430.0,
                "swap_used_mib": 0.0,
            },
        )
        safety = orchestrator.SafetyConfig()

        first = orchestrator._make_safe_plan(state, 450.0, 704, safety)
        second = orchestrator._make_safe_plan(state, 450.0, 704, safety)
        third = orchestrator._make_safe_plan(state, 450.0, 704, safety)

        self.assertEqual(first["result"], "hold_low_demand_confirmation")
        self.assertEqual(second["result"], "hold_low_demand_confirmation")
        self.assertEqual(third["result"], "would_apply")
        self.assertEqual(third["action"], "decrease")
        self.assertEqual(third["safety_adjusted_target_mib"], 1984)
        self.assertEqual(third["delta_kib"], -64 * 1024)
        self.assertTrue(third["safety_checks"]["workload_reserve_preserved"])
        self.assertEqual(state.domain.set_memory_calls, [])

    def test_safe_decrease_is_verified_and_dry_run_never_actuates(self):
        domain = FakeDomain(current=2048 * 1024)
        state = orchestrator.VMState(
            name="testvm1",
            domain=domain,
            previous_monotonic_timestamp=orchestrator.time.monotonic(),
            baseline=orchestrator.BaselineAllocation(2048 * 1024),
            latest_guest_stats={
                "total_mib": 2048.0,
                "available_mib": 1618.0,
                "used_mib": 430.0,
                "swap_used_mib": 0.0,
            },
            consecutive_low_demand_predictions=3,
        )
        plan = orchestrator._make_safe_plan(
            state, 450.0, 704, orchestrator.SafetyConfig()
        )
        plan.update(prediction_id="testvm1:9", predicted_memory_mib=450.0)
        inference = FakeInference()
        inference.get_guest_memory_used_mib = mock.Mock(return_value=430.0)

        with mock.patch.object(orchestrator, "_log") as log:
            dispatched = orchestrator._dispatch_action(
                False, state, plan, Actuator, inference
            )
        self.assertFalse(dispatched)
        self.assertEqual(domain.set_memory_calls, [])

        with mock.patch.object(orchestrator, "_log") as log:
            orchestrator._execute_live_action(
                state, plan, Actuator, inference, safety=orchestrator.SafetyConfig()
            )

        self.assertEqual(domain.set_memory_calls, [1984 * 1024])
        self.assertEqual(log.call_args.kwargs["result"], "success")
        self.assertEqual(log.call_args.kwargs["verification"], "verified")
        self.assertEqual(
            log.call_args.kwargs["verified_actual_allocation_mib"], 1984
        )

    def test_guest_reserve_and_swap_pressure_prevent_decrease(self):
        safety = orchestrator.SafetyConfig()
        for stats, expected in (
            (
                {
                    "total_mib": 2048.0,
                    "available_mib": 1599.0,
                    "used_mib": 449.0,
                    "swap_used_mib": 0.0,
                },
                "hold_safety_floor",
            ),
            (
                {
                    "total_mib": 2048.0,
                    "available_mib": 1618.0,
                    "used_mib": 430.0,
                    "swap_used_mib": 65.0,
                },
                "blocked_guest_swap_pressure",
            ),
        ):
            state = orchestrator.VMState(
                name="testvm1",
                domain=FakeDomain(),
                latest_guest_stats=stats,
                consecutive_low_demand_predictions=1,
            )
            plan = orchestrator._make_safe_plan(
                state,
                450.0,
                704,
                safety,
                workload_state={
                    "active": False,
                    "phase": "baseline",
                    "profile": "memory_ramp",
                    "memory_reserve_mib": 512,
                },
            )
            self.assertEqual(plan["result"], "hold_low_demand_confirmation")
            plan = orchestrator._make_safe_plan(
                state,
                450.0,
                704,
                safety,
                workload_state={
                    "active": False,
                    "phase": "baseline",
                    "profile": "memory_ramp",
                    "memory_reserve_mib": 512,
                },
            )
            self.assertEqual(plan["result"], expected)

    def test_hysteresis_holds_nearby_recommendations_and_increase_is_bounded(self):
        state = orchestrator.VMState(
            name="testvm1",
            domain=FakeDomain(),
            latest_guest_stats={
                "total_mib": 3072.0,
                "available_mib": 2048.0,
                "used_mib": 1000.0,
                "swap_used_mib": 0.0,
            },
        )
        safety = orchestrator.SafetyConfig()
        hold = orchestrator._make_safe_plan(state, 1700.0, 1920, safety)
        self.assertEqual(hold["action"], "hold")
        self.assertEqual(hold["result"], "would_skip")
        self.assertEqual(state.consecutive_low_demand_predictions, 0)

        increase = orchestrator._make_safe_plan(state, 1950.0, 2240, safety)
        self.assertEqual(increase["action"], "increase")
        self.assertEqual(increase["target_kib"], 2240 * 1024)
        self.assertLessEqual(
            increase["delta_kib"], safety.maximum_increase_mib * 1024
        )

    def test_forecast_growth_triggers_expansion_before_guest_reserve_violation(self):
        state = orchestrator.VMState(
            name="testvm1",
            domain=FakeDomain(current=2048 * 1024),
            latest_guest_stats={
                "total_mib": 2048.0,
                "available_mib": 1100.0,
                "used_mib": 948.0,
                "swap_used_mib": 0.0,
            },
        )

        plan = orchestrator._make_safe_plan(
            state, 1048.0, 1280, orchestrator.SafetyConfig()
        )

        self.assertEqual(plan["action"], "increase")
        self.assertEqual(plan["result"], "would_apply")
        self.assertEqual(plan["recommended_mib"], 1280)
        self.assertEqual(plan["safety_adjusted_target_mib"], 2112)
        self.assertEqual(plan["predicted_growth_mib"], 100)
        self.assertEqual(plan["projected_guest_available_mib"], 1000)
        self.assertEqual(plan["required_guest_available_mib"], 1024)
        self.assertEqual(plan["projected_reserve_deficit_mib"], 24)
        self.assertEqual(plan["expansion_trigger"], "forecast_guest_reserve")
        self.assertTrue(plan["forecast_driven_expansion"])

    def test_no_reserve_expansion_when_projected_guest_available_is_healthy(self):
        state = orchestrator.VMState(
            name="testvm1",
            domain=FakeDomain(current=2048 * 1024),
            latest_guest_stats={
                "total_mib": 2048.0,
                "available_mib": 1500.0,
                "used_mib": 548.0,
                "swap_used_mib": 0.0,
            },
        )

        plan = orchestrator._make_safe_plan(
            state, 648.0, 1984, orchestrator.SafetyConfig()
        )

        self.assertEqual(plan["action"], "hold")
        self.assertEqual(plan["result"], "would_skip")
        self.assertEqual(plan["predicted_growth_mib"], 100)
        self.assertEqual(plan["projected_guest_available_mib"], 1400)
        self.assertEqual(plan["projected_reserve_deficit_mib"], 0)
        self.assertEqual(plan["expansion_trigger"], "none")
        self.assertFalse(plan["forecast_driven_expansion"])

    def test_active_memory_ramp_expansion_does_not_double_count_reservation(self):
        state = orchestrator.VMState(
            name="testvm1",
            domain=FakeDomain(current=2048 * 1024),
            latest_guest_stats={
                "total_mib": 2048.0,
                "available_mib": 1100.0,
                "used_mib": 948.0,
                "swap_used_mib": 0.0,
            },
        )

        plan = orchestrator._make_safe_plan(
            state,
            1048.0,
            1280,
            orchestrator.SafetyConfig(),
            workload_state={
                "active": True,
                "phase": "workload",
                "profile": "memory_ramp",
                "memory_reserve_mib": 256,
            },
        )

        self.assertEqual(plan["action"], "increase")
        self.assertEqual(plan["workload_reserve_mib"], 256)
        self.assertEqual(plan["required_guest_available_mib"], 1024)
        self.assertEqual(plan["safety_adjusted_target_mib"], 2112)
        self.assertEqual(plan["expansion_trigger"], "forecast_guest_reserve")
        self.assertTrue(plan["forecast_driven_expansion"])

    def test_already_violated_guest_reserve_is_reactive_not_proactive(self):
        state = orchestrator.VMState(
            name="testvm1",
            domain=FakeDomain(current=2048 * 1024),
            latest_guest_stats={
                "total_mib": 2048.0,
                "available_mib": 1000.0,
                "used_mib": 1048.0,
                "swap_used_mib": 0.0,
            },
        )

        plan = orchestrator._make_safe_plan(
            state, 1048.0, 1280, orchestrator.SafetyConfig()
        )

        self.assertEqual(plan["action"], "increase")
        self.assertEqual(plan["expansion_trigger"], "reactive_guest_reserve")
        self.assertFalse(plan["forecast_driven_expansion"])

    def test_fresh_reserve_breach_reclassifies_a_planned_forecast_increase(self):
        state = orchestrator.VMState(
            name="testvm1",
            domain=FakeDomain(current=2048 * 1024),
            previous_monotonic_timestamp=orchestrator.time.monotonic(),
            baseline=orchestrator.BaselineAllocation(2048 * 1024),
            latest_guest_stats={
                "total_mib": 2048.0,
                "available_mib": 1100.0,
                "used_mib": 948.0,
                "swap_used_mib": 0.0,
            },
        )
        safety = orchestrator.SafetyConfig()
        plan = orchestrator._make_safe_plan(state, 1048.0, 1280, safety)
        inference = FakeInference()
        inference.get_guest_memory_stats = mock.Mock(
            return_value={
                "total_mib": 2048.0,
                "available_mib": 1000.0,
                "used_mib": 1048.0,
                "swap_used_mib": 0.0,
            }
        )

        with (
            mock.patch(
                "phase3_system.workload_generator.get_workload_state",
                return_value=None,
            ),
            mock.patch.object(
                orchestrator,
                "_host_memory_check",
                return_value=(True, 8192.0, 4352.0),
            ),
            mock.patch.object(orchestrator, "_log") as log,
        ):
            orchestrator._execute_live_action(
                state, plan, Actuator, inference, safety=safety
            )

        action_record = log.call_args.kwargs
        self.assertEqual(action_record["result"], "success")
        self.assertEqual(
            action_record["expansion_trigger"], "reactive_guest_reserve"
        )
        self.assertFalse(action_record["forecast_driven_expansion"])

    def test_reserve_expansion_is_partial_at_action_maximum_domain_and_cumulative_limits(self):
        stats = {
            "total_mib": 4096.0,
            "available_mib": 600.0,
            "used_mib": 3496.0,
            "swap_used_mib": 0.0,
        }
        cases = (
            (
                FakeDomain(current=2048 * 1024),
                None,
                orchestrator.SafetyConfig(),
                2304,
                256,
            ),
            (
                FakeDomain(current=2048 * 1024, maximum=2112 * 1024),
                None,
                orchestrator.SafetyConfig(),
                2112,
                64,
            ),
            (
                FakeDomain(current=2496 * 1024),
                orchestrator.BaselineAllocation(2048 * 1024),
                orchestrator.SafetyConfig(),
                2560,
                64,
            ),
        )
        for domain, baseline, safety, target_mib, increase_mib in cases:
            with self.subTest(target_mib=target_mib):
                state = orchestrator.VMState(
                    name="testvm1",
                    domain=domain,
                    baseline=baseline,
                    latest_guest_stats=stats,
                )
                plan = orchestrator._make_safe_plan(
                    state, 3900.0, 1984, safety
                )
                self.assertEqual(
                    plan["safety_adjusted_target_mib"], target_mib
                )
                self.assertEqual(plan["delta_kib"] // 1024, increase_mib)
                self.assertLessEqual(
                    plan["delta_kib"],
                    safety.maximum_increase_mib * 1024,
                )
                self.assertGreater(
                    plan["remaining_reserve_deficit_mib"], 0
                )
                self.assertIn("partial expansion", plan["reason"])

    def test_reserve_expansion_obeys_cooldown_and_rejects_invalid_guest_telemetry(self):
        state = orchestrator.VMState(
            name="testvm1",
            domain=FakeDomain(current=2048 * 1024),
            latest_guest_stats={
                "total_mib": 2048.0,
                "available_mib": 1100.0,
                "used_mib": 948.0,
                "swap_used_mib": 0.0,
            },
            last_real_action_timestamp=orchestrator.time.monotonic(),
        )
        plan = orchestrator._make_safe_plan(
            state, 1048.0, 1280, orchestrator.SafetyConfig()
        )
        self.assertEqual(plan["action"], "increase")
        self.assertEqual(plan["result"], "blocked")
        self.assertEqual(plan["cooldown"], "blocked")

        state.latest_guest_stats = {
            "total_mib": 2048.0,
            "available_mib": float("nan"),
            "used_mib": 948.0,
            "swap_used_mib": 0.0,
        }
        state.consecutive_low_demand_predictions = (
            orchestrator.LOW_DEMAND_PREDICTIONS_REQUIRED
        )
        invalid = orchestrator._make_safe_plan(
            state, 1048.0, 1280, orchestrator.SafetyConfig()
        )
        self.assertEqual(invalid["action"], "hold")
        self.assertEqual(invalid["result"], "blocked_invalid_guest_memory")
        self.assertIsNone(invalid["predicted_growth_mib"])
        self.assertFalse(invalid["forecast_driven_expansion"])

    def test_safe_plan_blocks_configured_maximum_and_invalid_predictions(self):
        state = orchestrator.VMState(
            name="testvm1",
            domain=FakeDomain(),
            latest_guest_stats={
                "total_mib": 2048.0,
                "available_mib": 1048.0,
                "used_mib": 1000.0,
                "swap_used_mib": 0.0,
            },
        )
        restricted = orchestrator.SafetyConfig(maximum_memory_mib=2048)
        plan = orchestrator._make_safe_plan(state, 1950.0, 2240, restricted)
        self.assertEqual(plan["result"], "blocked_maximum_allocation")
        with self.assertRaisesRegex(RuntimeError, "prediction or recommendation"):
            orchestrator._make_safe_plan(
                state, float("nan"), 2176, orchestrator.SafetyConfig()
            )
        with self.assertRaisesRegex(ValueError, "more conservative"):
            orchestrator.SafetyConfig(
                guest_available_reserve_mib=512
            ).validate()

    def test_active_workload_blocks_decreases_only(self):
        state = orchestrator.VMState(
            name="testvm1",
            domain=FakeDomain(),
            latest_guest_stats={
                "total_mib": 2048.0,
                "available_mib": 1618.0,
                "used_mib": 430.0,
                "swap_used_mib": 0.0,
            },
            consecutive_low_demand_predictions=2,
        )
        plan = orchestrator._make_safe_plan(
            state,
            450.0,
            704,
            orchestrator.SafetyConfig(),
            workload_state={
                "active": True,
                "phase": "workload",
                "profile": "memory_ramp",
                "memory_reserve_mib": 128,
            },
        )
        self.assertEqual(plan["result"], "blocked_workload_active")
        self.assertEqual(plan["action"], "hold")
        self.assertEqual(state.consecutive_low_demand_predictions, 0)
        self.assertEqual(plan["workload_phase"], "workload")
        self.assertIn("decreases are suspended", plan["error"])
        plan = {
            "target_kib": 1984 * 1024,
            "predicted_memory_mib": 450.0,
            "recommended_mib": 704,
            "safety_adjusted_target_mib": 1984,
        }
        with (
            mock.patch(
                "phase3_system.workload_generator.get_workload_state",
                return_value={
                    "active": True,
                    "phase": "workload",
                    "profile": "memory_ramp",
                    "memory_reserve_mib": 128,
                },
            ),
            mock.patch.object(orchestrator, "_log") as log,
        ):
            orchestrator._execute_live_action(
                state, plan, Actuator, FakeInference()
            )
        self.assertEqual(
            log.call_args.kwargs["result"], "blocked_workload_active"
        )
        self.assertEqual(log.call_args.kwargs["workload_phase"], "workload")
        self.assertEqual(state.domain.set_memory_calls, [])

    def test_active_memory_ramp_and_mixed_workloads_allow_safe_increases(self):
        safety = orchestrator.SafetyConfig()
        guest_stats = {
            "total_mib": 2048.0,
            "available_mib": 1618.0,
            "used_mib": 430.0,
            "swap_used_mib": 0.0,
        }
        for profile in ("memory_ramp", "mixed"):
            with self.subTest(profile=profile):
                domain = FakeDomain(current=2048 * 1024)
                state = orchestrator.VMState(
                    name="testvm1",
                    domain=domain,
                    previous_monotonic_timestamp=orchestrator.time.monotonic(),
                    baseline=orchestrator.BaselineAllocation(2048 * 1024),
                    latest_guest_stats=guest_stats,
                )
                workload_state = {
                    "active": True,
                    "phase": "workload",
                    "profile": profile,
                    "memory_reserve_mib": 128,
                }
                plan = orchestrator._make_safe_plan(
                    state, 1950.0, 2240, safety,
                    workload_state=workload_state,
                )
                self.assertEqual(plan["action"], "increase")
                self.assertEqual(plan["result"], "would_apply")

                inference = FakeInference()
                inference.get_guest_memory_stats = mock.Mock(
                    return_value=guest_stats
                )
                with (
                    mock.patch(
                        "phase3_system.workload_generator.get_workload_state",
                        return_value=workload_state,
                    ),
                    mock.patch.object(
                        orchestrator, "_host_memory_check",
                        return_value=(True, 8192.0, 4352.0),
                    ),
                    mock.patch.object(orchestrator, "_log") as log,
                ):
                    orchestrator._execute_live_action(
                        state, plan, Actuator, inference, safety=safety
                    )

                self.assertEqual(domain.set_memory_calls, [2304 * 1024])
                self.assertEqual(log.call_args.kwargs["result"], "success")
                self.assertEqual(
                    log.call_args.kwargs["workload_phase"], "workload"
                )
                self.assertEqual(
                    log.call_args.kwargs["workload_profile"], profile
                )
                self.assertEqual(
                    log.call_args.kwargs["expansion_trigger"],
                    "forecast_guest_reserve",
                )
                self.assertTrue(
                    log.call_args.kwargs["forecast_driven_expansion"]
                )

    def test_recovery_phase_allows_safe_decrease(self):
        state = orchestrator.VMState(
            name="testvm1",
            domain=FakeDomain(current=2048 * 1024),
            latest_guest_stats={
                "total_mib": 2048.0,
                "available_mib": 1618.0,
                "used_mib": 430.0,
                "swap_used_mib": 0.0,
            },
            consecutive_low_demand_predictions=2,
        )
        plan = orchestrator._make_safe_plan(
            state, 450.0, 704, orchestrator.SafetyConfig(),
            workload_state={
                "active": False,
                "phase": "recovery",
                "profile": "memory_ramp",
                "memory_reserve_mib": 0,
            },
        )
        self.assertEqual(plan["action"], "decrease")
        self.assertEqual(plan["result"], "would_apply")
        self.assertEqual(plan["safety_adjusted_target_mib"], 1984)
        self.assertEqual(plan["workload_reserve_mib"], 0)

    def test_scheduled_workload_reserve_blocks_unsafe_decrease(self):
        state = orchestrator.VMState(
            name="testvm1",
            domain=FakeDomain(current=2048 * 1024),
            latest_guest_stats={
                "total_mib": 2048.0,
                "available_mib": 1535.0,
                "used_mib": 513.0,
                "swap_used_mib": 0.0,
            },
            consecutive_low_demand_predictions=2,
        )
        plan = orchestrator._make_safe_plan(
            state, 450.0, 704, orchestrator.SafetyConfig(),
            workload_state={
                "active": False,
                "phase": "baseline",
                "profile": "memory_ramp",
                "memory_reserve_mib": 512,
            },
        )
        self.assertEqual(plan["action"], "increase")
        self.assertEqual(plan["result"], "would_apply")
        self.assertEqual(plan["workload_reserve_mib"], 512)
        self.assertEqual(plan["expansion_trigger"], "scheduled_workload_reserve")
        self.assertFalse(plan["forecast_driven_expansion"])
        self.assertEqual(
            plan["safety_checks"]["required_guest_available_mib"], 1536
        )

    def test_hysteresis_gate_and_maximum_decrease_step_are_independent(self):
        state = orchestrator.VMState(
            name="testvm1",
            domain=FakeDomain(current=2048 * 1024),
            latest_guest_stats={
                "total_mib": 2048.0,
                "available_mib": 1618.0,
                "used_mib": 430.0,
                "swap_used_mib": 0.0,
            },
            consecutive_low_demand_predictions=2,
        )
        safety = orchestrator.SafetyConfig()
        inside_hysteresis = orchestrator._make_safe_plan(
            state, 450.0, 1920, safety,
            workload_state={"active": False, "phase": "idle"},
        )
        self.assertEqual(inside_hysteresis["action"], "hold")
        self.assertEqual(inside_hysteresis["result"], "would_skip")
        self.assertEqual(state.consecutive_low_demand_predictions, 0)

        outside_hysteresis = None
        for _ in range(safety.low_demand_predictions):
            outside_hysteresis = orchestrator._make_safe_plan(
                state, 450.0, 704, safety,
                workload_state={"active": False, "phase": "idle"},
            )
        self.assertEqual(outside_hysteresis["action"], "decrease")
        self.assertEqual(
            outside_hysteresis["delta_kib"], -64 * 1024
        )
        self.assertEqual(
            outside_hysteresis["safety_adjusted_target_mib"], 1984
        )

    def test_post_decrease_pressure_triggers_verified_recovery_and_disables_decreases(self):
        domain = FakeDomain(current=2048 * 1024)
        state = orchestrator.VMState(
            name="testvm1",
            domain=domain,
            previous_monotonic_timestamp=orchestrator.time.monotonic(),
            baseline=orchestrator.BaselineAllocation(2048 * 1024),
            latest_guest_stats={
                "total_mib": 2048.0,
                "available_mib": 1618.0,
                "used_mib": 430.0,
                "swap_used_mib": 0.0,
            },
            consecutive_low_demand_predictions=3,
        )
        plan = orchestrator._make_safe_plan(
            state, 450.0, 704, orchestrator.SafetyConfig()
        )
        plan.update(prediction_id="testvm1:10", predicted_memory_mib=450.0)

        class PressureInference(FakeInference):
            def __init__(self):
                super().__init__()
                self.stats_calls = 0

            def get_guest_memory_stats(self, _domain):
                self.stats_calls += 1
                available = 1618.0 if self.stats_calls == 1 else 1000.0
                total = 2048.0 if self.stats_calls == 1 else 1984.0
                return {
                    "total_mib": total,
                    "available_mib": available,
                    "used_mib": total - available,
                    "swap_used_mib": 0.0,
                }

        with (
            mock.patch.object(
                orchestrator, "VERIFICATION_TIMEOUT_SECONDS", 0.02
            ),
            mock.patch.object(
                orchestrator, "VERIFICATION_POLL_SECONDS", 0.005
            ),
            mock.patch.object(orchestrator, "_log") as log,
        ):
            orchestrator._execute_live_action(
                state,
                plan,
                Actuator,
                PressureInference(),
                safety=orchestrator.SafetyConfig(),
            )

        self.assertEqual(
            domain.set_memory_calls, [1984 * 1024, 2048 * 1024]
        )
        self.assertEqual(state.decreases_disabled_reason,
                         "further decreases disabled after post-decrease guest pressure")
        self.assertEqual(log.call_args.kwargs["result"], "recovered")

    def test_concurrent_vm_increases_are_serialized(self):
        domains = [
            FakeDomain(current=2048 * 1024),
            FakeDomain(current=2048 * 1024),
        ]
        states = [
            orchestrator.VMState(
                name=f"testvm{index + 1}",
                domain=domain,
                previous_monotonic_timestamp=orchestrator.time.monotonic(),
                baseline=orchestrator.BaselineAllocation(2048 * 1024),
            )
            for index, domain in enumerate(domains)
        ]
        active = 0
        max_active = 0
        active_lock = threading.Lock()

        class ConcurrentActuator:
            def __init__(self, domain, dry_run):
                self.dom = domain
                self.dry_run = dry_run

            def apply(self, action, delta_kib, current_kib):
                nonlocal active, max_active
                with active_lock:
                    active += 1
                    max_active = max(max_active, active)
                time.sleep(0.02)
                self.dom.setMemory(current_kib + delta_kib)
                with active_lock:
                    active -= 1
                return True, self.dom.current, "verified fake operation"

        def execute(state):
            orchestrator._execute_live_action(
                state,
                {
                    "target_kib": 2304 * 1024,
                    "predicted_memory_mib": 1800.0,
                    "recommended_mib": 2304,
                },
                ConcurrentActuator,
                FakeInference(),
                increase_only=True,
            )

        with (
            mock.patch.object(
                orchestrator, "_host_memory_check",
                return_value=(True, 10_000.0, 4352.0),
            ),
            mock.patch.object(orchestrator, "_log"),
        ):
            threads = [threading.Thread(target=execute, args=(state,)) for state in states]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=3)

        self.assertTrue(all(not thread.is_alive() for thread in threads))
        self.assertEqual(max_active, 1)
        self.assertTrue(all(domain.current == 2304 * 1024 for domain in domains))

    def test_valid_live_increase_reaches_actuator_with_kib_delta(self):
        domain = FakeDomain(current=2048 * 1024)
        state = orchestrator.VMState(
            name="testvm1",
            domain=domain,
            previous_monotonic_timestamp=orchestrator.time.monotonic(),
            baseline=orchestrator.BaselineAllocation(2048 * 1024),
        )
        state.actuator = mock.Mock(dom=domain)
        inference = FakeInference()
        inference.get_guest_memory_used_mib = mock.Mock(return_value=1000.0)

        with (
            mock.patch.object(
                orchestrator,
                "_host_memory_check",
                return_value=(True, 10_000.0, 4_352.0),
            ),
            mock.patch.object(
                orchestrator,
                "_verify_allocation",
                return_value=("verified", 2304 * 1024, None),
            ),
            mock.patch.object(orchestrator, "_log") as log,
        ):
            orchestrator._execute_live_action(
                state,
                {
                    "target_kib": 2304 * 1024,
                    "predicted_memory_mib": 1800.0,
                    "recommended_mib": 2304,
                },
                mock.Mock(),
                inference,
                increase_only=True,
            )

        state.actuator.apply.assert_called_once_with(
            "increase", 256 * 1024, 2048 * 1024
        )
        self.assertEqual(log.call_args_list[0].kwargs["event"], "action_dispatch")
        self.assertEqual(log.call_args_list[0].kwargs["current_kib"], 2048 * 1024)
        self.assertEqual(log.call_args_list[0].kwargs["requested_kib"], 2304 * 1024)
        self.assertEqual(log.call_args_list[0].kwargs["delta_kib"], 256 * 1024)
        self.assertEqual(log.call_args_list[0].kwargs["action"], "increase")

    def test_live_increase_is_verified_before_success_is_logged(self):
        domain = FakeDomain()
        state = orchestrator.VMState(
            name="testvm1",
            domain=domain,
            previous_monotonic_timestamp=orchestrator.time.monotonic(),
            baseline=orchestrator.BaselineAllocation(2048 * 1024),
        )

        class ApplyingActuator:
            def __init__(self, selected_domain, dry_run):
                self.dom = selected_domain
                self.dry_run = dry_run

            def apply(self, action, delta_kib, current_kib):
                self.dom.setMemory(current_kib + delta_kib)
                return True, self.dom.current, "fake allocation"

        inference = FakeInference()
        with (
            mock.patch.object(
                orchestrator,
                "_host_memory_check",
                return_value=(True, 10_000.0, 4352.0),
            ),
            mock.patch.object(orchestrator, "_log") as log,
        ):
            orchestrator._execute_live_action(
                state,
                {
                    "target_kib": 2304 * 1024,
                    "prediction_id": "run:testvm1:6",
                    "predicted_memory_mib": "1800.0",
                    "recommended_mib": 2304,
                },
                ApplyingActuator,
                inference,
                increase_only=True,
            )

        self.assertEqual(domain.set_memory_calls, [2304 * 1024])
        fields = log.call_args.kwargs
        self.assertEqual(fields["event"], "action")
        self.assertEqual(fields["result"], "success")
        self.assertEqual(fields["verification"], "verified")
        self.assertEqual(fields["observed_kib"], 2304 * 1024)
        self.assertEqual(fields["prediction_id"], "run:testvm1:6")

    def test_failed_allocation_verification_is_not_logged_as_success(self):
        domain = FakeDomain()
        state = orchestrator.VMState(
            name="testvm1",
            domain=domain,
            previous_monotonic_timestamp=orchestrator.time.monotonic(),
        )
        actuator = mock.Mock(dom=domain)
        actuator.apply.return_value = (True, 2304 * 1024, "requested")
        state.actuator = actuator

        with (
            mock.patch.object(
                orchestrator,
                "_host_memory_check",
                return_value=(True, 10_000.0, 4352.0),
            ),
            mock.patch.object(
                orchestrator,
                "_verify_allocation",
                return_value=("timeout", 2048 * 1024, None),
            ),
            mock.patch.object(orchestrator, "_log") as log,
        ):
            orchestrator._execute_live_action(
                state,
                {
                    "target_kib": 2304 * 1024,
                    "predicted_memory_mib": 1800.0,
                    "recommended_mib": 2304,
                },
                mock.Mock(),
                FakeInference(),
                increase_only=True,
            )

        self.assertEqual(log.call_args.kwargs["result"], "error")
        self.assertEqual(log.call_args.kwargs["verification"], "timeout")

    def test_forecast_records_a_future_evaluation_with_observed_memory(self):
        state = orchestrator.VMState(name="testvm1", sample_index=6)
        state.history.extend([[1000.0 + i, 20.0] for i in range(6)])
        state.last_sample_timestamp = "2026-01-01T00:00:00.000+00:00"
        forecast = orchestrator._register_forecast(state, 1200.0)
        self.assertEqual(forecast["target_sample_index"], 8)

        state.sample_index = 8
        state.last_sample_timestamp = "2026-01-01T00:00:09.980+00:00"
        with mock.patch.object(orchestrator, "_log") as log:
            orchestrator._evaluate_pending_forecasts(state, [1250.0, 30.0])
        log.assert_called_once()
        fields = log.call_args.kwargs
        self.assertEqual(fields["event"], "forecast_evaluation")
        self.assertEqual(fields["actual_memory_mib"], 1250.0)
        self.assertEqual(fields["error_mib"], 50.0)
        self.assertAlmostEqual(fields["horizon_elapsed_seconds"], 9.98)
        self.assertAlmostEqual(fields["target_timing_error_seconds"], -0.02)

    def test_shutdown_retains_current_allocation_without_actuation(self):
        domain = FakeDomain(current=2048 * 1024)
        connection = mock.Mock()
        connection.lookupByName.return_value = domain
        inference = FakeInference()
        inference.get_cpu_snapshot = mock.Mock(return_value=(1_000_000_000, 2))
        inference.calculate_cpu_utilization = mock.Mock(return_value=0.0)

        def interrupt_after_fake_increase(_seconds):
            domain.current = 2304 * 1024
            raise KeyboardInterrupt

        logs = []
        with (
            mock.patch.object(orchestrator, "_load_inference_module",
                              return_value=inference),
            mock.patch.object(orchestrator, "_validate_inference_contract"),
            mock.patch("libvirt.open", return_value=connection),
            mock.patch.object(orchestrator.time, "sleep",
                              side_effect=interrupt_after_fake_increase),
            mock.patch.object(
                orchestrator,
                "_log",
                side_effect=lambda **fields: logs.append(fields),
            ),
        ):
            orchestrator.run(live=True, vm_name="testvm1", increase_only=True)

        self.assertEqual(domain.current, 2304 * 1024)
        self.assertEqual(domain.set_memory_calls, [])
        shutdown = next(
            record for record in logs
            if record.get("event") == "shutdown_allocation"
        )
        self.assertEqual(shutdown["result"], "allocation_retained")
        self.assertEqual(shutdown["current_kib"], 2304 * 1024)
        connection.close.assert_called_once()

    def test_inactive_vm_is_reported_and_connection_is_closed(self):
        domain = FakeDomain()
        domain.active = False
        connection = mock.Mock()
        connection.lookupByName.return_value = domain

        with (
            mock.patch.object(orchestrator, "_load_inference_module",
                              return_value=FakeInference()),
            mock.patch.object(orchestrator, "_validate_inference_contract"),
            mock.patch("libvirt.open", return_value=connection),
            self.assertRaisesRegex(RuntimeError, "None of the configured VMs"),
        ):
            orchestrator.run(vm_name="testvm1")

        self.assertEqual(domain.set_memory_calls, [])
        connection.close.assert_called_once()

    def test_missing_libvirt_dependency_has_clear_error(self):
        with (
            mock.patch.dict("sys.modules", {"libvirt": None}),
            self.assertRaisesRegex(RuntimeError, "libvirt Python bindings"),
        ):
            orchestrator.run()

    def test_cli_defaults_to_dry_run_and_single_testvm1(self):
        with mock.patch.object(orchestrator, "run") as run:
            orchestrator.main([])
        run.assert_called_once()
        self.assertFalse(run.call_args.kwargs["live"])
        self.assertIsNone(run.call_args.kwargs["vm_name"])
        self.assertFalse(run.call_args.kwargs["all_vms"])


if __name__ == "__main__":
    unittest.main()

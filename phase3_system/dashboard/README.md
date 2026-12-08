# Streamlit VM Memory Dashboard

The dashboard is a read-only view over the existing Phase 3 KVM/libvirt workflow. It does not start the controller, create or alter telemetry records, or call the actuator.

## Data flow and scope

- **Current VM state and telemetry:** the existing `LiveTelemetryCollector` through a read-only `qemu:///system` libvirt connection and QEMU Guest Agent. VM allocation, guest memory consumption, guest-available memory, and CPU utilization remain distinct metrics. Live collector samples are cached for the existing five-second collection interval.
- **Historical telemetry:** `phase3_system/data/live_telemetry.csv`. It is only read, reloaded when the file changes, and never used as input to current model inference. Historical rows retain VM and experiment identifiers.
- **Controller events:** JSONL files matching `results/phase3/*.jsonl`. They are read incrementally as appended logs; incomplete final lines are held until complete, malformed lines are reported, and run boundaries are derived from startup/shutdown events. Recommendations, dry-run proposals, dispatches, and verified results are identified separately.
- **LSTM preview:** uses the existing model, feature order, scalers, inverse transform, and configured prediction horizon. It only uses fresh contiguous live collector samples and caches repeated inference for an identical input sequence. It does not retrain the model or replace the controller's inference.

The sidebar supports latest live, latest dry-run, an individual controller/CSV run, or all history; VM selection; a time range in IST; auto-refresh; refresh interval; and manual refresh. The default is the latest live controller run when available. Scope applies to historical predictions, decisions, evaluations, action summaries, charts, and event records. Current VM and host status always comes from live telemetry and is not replaced with historical measurements.

Controller runs with identical copied JSONL content are collapsed across source files only when their startup signature and event payloads match. Distinct actions in one run or across different experiment identities remain distinct. A successful adjustment is counted only for a live `action` record with `result=success`, `verification=verified`, an observed allocation, and no explicit actuator failure.

CSV files are reloaded when their modification time or size changes. Controller files are read incrementally and reloaded when file identity, size, or modification time changes. The dashboard refresh interval is selectable in the sidebar. Missing files, stopped VMs, unavailable libvirt/QGA, and absent predictions are shown as unavailable rather than as fabricated zero values.

Chart and table display timestamps use Asia/Kolkata (IST); source JSONL values are retained as UTC-aware timestamps for filtering and comparison. Forecast evaluation records are joined to predictions using experiment, VM, and prediction identity when the evaluation omitted its target timestamp.

## Dashboard sections

1. **Overview:** VM counts, host RAM, fresh VM allocation, guest utilization, model state, latest controller mode/prediction, and recorded actuator outcomes.
2. **VM Monitoring:** per-VM state, allocation, actual guest memory, available guest memory, utilization, CPU, telemetry time, and experiment history.
3. **LSTM Predictions:** controller-recorded prediction history, live preview from the existing model, and timestamp-matched forecast evaluations where available.
4. **Memory Optimization:** bidirectional increase/decrease/hold decisions, forecast and safety-adjusted targets, reserve-check reasons, and policy, kept separate from actuator execution.
5. **Allocation History:** dry-run proposals, live dispatches, verified increases/decreases, per-VM and total step charts, initial/final allocation, gross added/reclaimed memory, and net allocation reduction. VM allocation changes are not presented as host physical-memory savings.
6. **Model Performance:** MAE, RMSE, MAPE (non-zero actual values only), R² (when meaningful), signed error, pending forecasts, prediction timing deviation, and error visualizations from valid controller evaluations. Timing deviations are reported rather than silently filtering evaluations. Negative R² is retained and explained: it means the selected forecasts have greater squared error than a constant prediction of the actual-value mean. Saved test metrics are labeled separately.
7. **System Event Logs:** searchable/filterable controller events with experiment, VM, timestamp, mode, action, result, and severity filters plus raw JSONL details. Safety blocks are warnings, not actuator failures.

## Latest verified live run in the inspected workspace

The run in `results/phase3/controller-bidirectional-20261208-112335.jsonl` is calculated from its verified action/readback records:

- Initial allocation: 6,144 MiB total (2,048 MiB per VM)
- Final allocation: 5,760 MiB total (1,920 MiB per VM)
- Verified decreases: 6 (two per VM)
- Gross reclaimed allocation: 384 MiB
- Verified increases: 0 MiB
- Net VM allocation reduction: 6.25%

These are experiment values from the JSONL records, not hardcoded dashboard metrics. They do not imply that the host gained 384 MiB of physical RAM.

## Run the dashboard

From the repository root:

```bash
phase3_system/venv/bin/python -m streamlit run phase3_system/dashboard/app.py
```

The machine needs the project dependencies, Python libvirt bindings, and read access to `qemu:///system`. Streamlit prints the local URL, normally `http://localhost:8501`.

For a concise demonstration, start on Overview to explain current host/VM status and the selected-run totals; show VM Monitoring for live guest-versus-allocation metrics; explain the forecast horizon and prediction/evaluation pairing on LSTM Predictions; walk through the recorded safety checks and workload phase on Memory Optimization; demonstrate verified per-VM before/after changes on Allocation History; report regression metrics and timing deviations on Model Performance; and finish with searchable raw events on System Event Logs.

## Run the existing controller with dashboard-visible logs

Run the controller separately from Streamlit. The default is dry-run; this records proposals but does not change VM memory:

```bash
phase3_system/venv/bin/python -m phase3_system.proactive_lstm_orchestrator --vm testvm1 --log-file results/phase3/controller-dry-run.jsonl
```

Bidirectional live actuation requires `--live`. This can increase or decrease the selected VM's assigned memory; use it only after reviewing the controller safety settings and preparing the host:

```bash
phase3_system/venv/bin/python -m phase3_system.proactive_lstm_orchestrator --vm testvm1 --live --log-file results/phase3/controller-live.jsonl
```

Use `--live --increase-only` to retain the previous policy. Use `--all-vms` in place of `--vm testvm1` to monitor all configured VMs. The controller appends to the specified log, and the dashboard discovers it automatically. Dry-run `would_apply` events are proposals, not successful actuator actions. A live result is counted as successful only when the controller records success and verified readback; recovered decreases are shown separately.

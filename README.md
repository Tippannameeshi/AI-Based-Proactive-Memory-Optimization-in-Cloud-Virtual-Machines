# AI-Based Proactive Memory Optimization in Cloud Virtual Machines

Forecast guest memory demand with an existing LSTM, then use guarded KVM/libvirt
ballooning to adjust VM allocations. Phase 3 includes a read-only live dashboard,
historical experiment analysis, and verified controller action logs.

> **Live safety notice:** the controller defaults to dry-run. `--live` can
> change the memory allocation of real VMs. Review the reserve checks, host
> headroom, workload state, and current VM allocation before using it. The
> Streamlit dashboard is read-only and never resizes a VM.

## Project overview

Static VM allocations can leave memory unused during low-demand periods while
leaving too little headroom when demand rises. This project combines guest
telemetry and an already-trained LSTM forecast with a safety-aware decision
engine and hypervisor-level memory ballooning. The controller can propose
expansion ahead of forecast pressure, reclaim memory when demand stays low, or
hold the current allocation when safety conditions are not met.

The LSTM predicts **guest memory use**, not a VM allocation. Its prediction is
only one input to the controller: reserve checks, workload reservations,
allocation bounds and granularity, host headroom, cooldowns, and action limits
determine the safety-adjusted target. The controller verifies allocation
readback after an attempted change. Historical recommendations and dry-run
proposals are not treated as actual memory changes.

The project also contains earlier offline model-development material. Those
experiments are distinct from the deployed Phase 3 model and its live inference
contract; the trained model and scalers are loaded as existing artifacts, not
retrained by the dashboard or controller.

## Key features

- Live telemetry collection for `testvm1`, `testvm2`, and `testvm3`
- LSTM prediction of future guest memory use
- Forecast-driven proactive expansion and reactive guest-reserve protection
- Bidirectional allocation management, including guarded reclamation
- Workload-aware capacity reservations and protection during active workloads
- KVM/QEMU memory ballooning through libvirt
- Allocation convergence and readback verification
- Host and guest reserve, telemetry freshness, cooldown, swap, and action-size
  protections
- Read-only Streamlit monitoring and experiment dashboard
- Historical experiment and controller JSONL analysis
- Forecast regression metrics with target-time matching

## System architecture

```mermaid
flowchart LR
    subgraph HOST["Ubuntu physical host"]
        HV["KVM / QEMU hypervisor"]
        LV["libvirt · qemu:///system"]
        VM1["testvm1 · QEMU Guest Agent"]
        VM2["testvm2 · QEMU Guest Agent"]
        VM3["testvm3 · QEMU Guest Agent"]
        COL["Live telemetry collector"]
        PRE["Feature preprocessing<br/>6-sample sequence"]
        LSTM["Existing trained LSTM"]
        PRED["Predicted guest memory use"]
        SAFE["Safety-aware decision engine"]
        ACT["Hypervisor actuator"]
        READ["Allocation convergence<br/>and readback verification"]
        CSV["Experiment telemetry CSV files"]
        LOG["Controller JSONL logs"]
        DASH["Streamlit dashboard<br/>read-only visualization"]
    end
    HV --- LV
    LV --- VM1
    LV --- VM2
    LV --- VM3
    VM1 -- "Guest Agent telemetry" --> COL
    VM2 -- "Guest Agent telemetry" --> COL
    VM3 -- "Guest Agent telemetry" --> COL
    COL --> PRE --> LSTM --> PRED --> SAFE --> ACT
    ACT --> LV
    LV --> READ --> SAFE
    LV -. "subsequent allocation and guest state" .-> COL
    COL --> CSV
    SAFE --> LOG
    READ --> LOG
    CSV --> DASH
    LOG --> DASH
    COL -. "read-only current status" .-> DASH
```

The dashboard visualizes live collector data and recorded experiment/controller
data. It does not start the controller or invoke the actuator.

## Technology stack

| Technology | Role |
|---|---|
| Python | Controller, data collection, experiment runner, tests, and dashboard |
| TensorFlow/Keras | Loads and runs the existing LSTM model |
| scikit-learn and joblib | Feature/target scaling and saved scaler loading |
| NumPy and Pandas | Inference inputs, telemetry processing, and metric calculation |
| KVM and QEMU | Linux virtualization and VM execution |
| libvirt / `libvirt-python` | VM state, memory allocation, and actuator readback |
| QEMU Guest Agent | Guest `/proc/meminfo` and controlled guest workloads |
| Streamlit | Read-only dashboard application |
| Plotly | Interactive time-series and allocation charts |
| Matplotlib | Offline/experiment plotting utilities |

## LSTM forecasting pipeline

The deployed live model configuration in
[`phase3_system/artifacts/model_config.json`](./phase3_system/artifacts/model_config.json)
and controller startup/monitoring records specifies:

| Setting | Live value |
|---|---|
| Input features | Guest memory used (MiB), CPU utilization (%) |
| Historical input sequence | 6 samples |
| Sampling interval | 5 seconds |
| Forecast horizon | 2 samples (10 seconds) |
| Prediction output | Predicted future guest memory use (MiB) |
| Runtime feature and target scalers | Saved `RobustScaler` artifacts |

The controller calculates a raw recommendation from predicted guest use plus
the configured 250 MiB safety margin, rounded to the configured 64 MiB
allocation granularity and bounded by the configured allocation range. A
separate safety-adjusted target is then subject to the live reserve and action
checks. Neither value is the same thing as the LSTM's predicted memory use.
Dashboard live previews are separate from historical controller-recorded
forecasts and do not imply that a controller is running.

## Safety-aware decision engine

The Phase 3 defaults preserve these safeguards:

- **Guest reserve:** at least 1,024 MiB of guest `MemAvailable`.
- **Host reserve:** at least 4,096 MiB of host `MemAvailable`.
- **Allocation bounds:** 512–4,096 MiB, also limited by the VM's current
  libvirt maximum.
- **Action bounds:** at most 256 MiB increase or 64 MiB decrease per action;
  allocation changes use 64 MiB steps.
- **Cumulative increases:** at most 512 MiB above the controller's captured
  starting allocation per VM/run.
- **Cooldown:** at least 60 seconds between live actions for a VM.
- **Reclamation confirmation:** three consecutive low-demand forecasts and a
  128 MiB hysteresis gap are required before a decrease is considered.
- **Swap and guest-use protections:** reclamation checks fresh guest telemetry,
  guest-usage headroom, swap use (64 MiB configured maximum), and projected
  guest available memory.
- **Telemetry and concurrency:** stale/invalid telemetry blocks actuation;
  live actuation is serialized by the host-wide lock.
- **Actuator handling:** libvirt allocation convergence and readback are
  verified; failures and unsafe decreases retain the existing recovery and
  rollback handling.
- **Workload reservations:** scheduled workload memory is reserved before the
  workload starts. During active workload execution, already-consumed memory
  is represented in guest telemetry and is not reserved twice. Increases can
  remain possible when safe; decreases are blocked during active memory
  workloads.
- **Forecast protection:** projected guest reserve violations can trigger
  bounded, 64 MiB-aligned increases even if the raw recommendation is below
  the current allocation. A breach already present in fresh guest telemetry is
  classified as reactive, not proactive.

The compatibility `--live --increase-only` policy still never decreases
memory. Its forecast- and reserve-driven increases retain the same safety
checks. No live action is forced merely because a forecast or experiment is
present.

## Experimental environment

The validation environment is Ubuntu with approximately 15 GiB of host RAM;
the current workspace host reports 15.32 GiB `MemTotal`, while the combined
experiment log itself does not snapshot host total memory. Three KVM/QEMU
guests are configured as `testvm1`, `testvm2`, and `testvm3`, with QEMU Guest
Agent integration and libvirt URI `qemu:///system`.

The final combined experiment used `testvm1`, which began at a 2,048 MiB
allocation and had a 4,096 MiB configured maximum. The corresponding Phase 3
VM setup uses a 2,048 MiB initial allocation per VM and a 4,096 MiB maximum.
Configured/hypervisor-assigned memory is distinct from guest memory consumed
inside a VM and from physical host memory use. Reducing a VM allocation does
not by itself prove an equal physical host RAM saving.

## Final combined experiment

The final combined live bidirectional run is recorded in
[`phase3_system/data/experiment_combined_20261208-160157.csv`](./phase3_system/data/experiment_combined_20261208-160157.csv)
and
[`results/phase3/combined-20261208-160159.jsonl`](./results/phase3/combined-20261208-160159.jsonl).
The CSV experiment ID is `14de9caf278f4af08bc456d4e2eef266`; the controller
log begins at 16:02:02 IST and the CSV at 16:01:57 IST. Both identify
`testvm1`, overlap for the same approximately 15-minute run, and agree on the
workload phases and allocation sequence.

| Setting / result | Verified value |
|---|---:|
| Target VM and profile | `testvm1` · `memory_ramp` |
| Workload size | 400 MiB |
| Configured baseline / active / recovery | 120 / 300 / 480 seconds |
| Sampling interval / total configured duration | 5 seconds / 900 seconds |
| Controller mode | Live bidirectional |
| Initial / peak / final allocation | 2,048 / 2,112 / 1,664 MiB |
| Verified expansion / reclamation actions | 1 / 7 |
| Total verified adjustments / failed actions | 8 / 0 |
| Gross added / gross reclaimed | 64 / 448 MiB |
| Net allocation reduction | 384 MiB (18.75%) |
| Peak actual guest memory use | 812.05 MiB |
| Minimum observed guest available memory | 1,051.77 MiB |
| Observed guest swap use | 0 MiB |

The reduction is calculated as:

```text
Net reduction percentage
  = ((Initial allocation − Final allocation) / Initial allocation) × 100
  = ((2,048 − 1,664) / 2,048) × 100
  = 18.75%
```

The verified allocation sequence was:

```text
2,048 → 2,112 → 2,048 → 1,984 → 1,920 → 1,856 → 1,792 → 1,728 → 1,664 MiB
```

The 64 MiB expansion occurred during the baseline, before the active workload,
and was recorded as `forecast_guest_reserve` with
`forecast_driven_expansion=true`. It was reversed before the workload began;
the remaining six decreases occurred during recovery. The experiment therefore
shows a forecast-driven baseline expansion followed by reclamation, **not**
expansion during peak workload use. Minimum observed guest available memory
remained above the configured 1,024 MiB reserve, so the data does not
demonstrate prevention of an actual memory shortage.

### Forecast performance from the combined run

The 175 controller-recorded forecast evaluations in the combined JSONL log
produce the following live-run metrics:

| Metric | Value | Interpretation |
|---|---:|---|
| Evaluated forecasts | 175 | Forecast/actual pairs matched to recorded targets |
| R² | 0.8668 | Regression fit relative to the actual-value mean baseline; not classification accuracy |
| MAE | 32.85 MiB | Mean absolute prediction error |
| RMSE | 52.31 MiB | Root mean squared error, more sensitive to larger errors |
| MAPE | 5.59% | Mean absolute percentage error for non-zero actual values |
| Mean prediction bias | −12.48 MiB | Predicted minus actual; average underprediction |
| Pending forecasts | 2 | Predictions without a matching actual evaluation at report time |

The LSTM tracks the overall workload trend, but its negative mean bias and the
observed high-demand samples indicate underprediction near peaks. These live
deployment metrics are not the earlier offline model-development test metrics.

### Earlier experiments

| Experiment evidence | Scope | Recorded result | Comparability |
|---|---|---|---|
| [`experiment_idle.csv`](./phase3_system/data/experiment_idle.csv) and [`experiment-idle-20261208-131310.jsonl`](./results/phase3/experiment-idle-20261208-131310.jsonl) | Three VMs, idle profile | 13 verified 64 MiB decreases | Different run and duration; not a controlled comparison with the final run |
| [`experiment_memory_burst.csv`](./phase3_system/data/experiment_memory_burst.csv) and [`experiment-memory-burst-20261208-133051.jsonl`](./results/phase3/experiment-memory-burst-20261208-133051.jsonl) | Three VMs, memory burst | 9 verified 64 MiB decreases | Different run and workload phase/timing; not a controlled comparison |
| [`experiment_proactive_expansion.csv`](./phase3_system/data/experiment_proactive_expansion.csv) and [`proactive-expansion-20261208-151117.jsonl`](./results/phase3/proactive-expansion-20261208-151117.jsonl) | One VM, `memory_ramp` | 1 verified 64 MiB increase | Separate proactive expansion run |
| [`experiment_bidirectional.csv`](./phase3_system/data/experiment_bidirectional.csv) and [`bidirectional-20261208-153053.jsonl`](./results/phase3/bidirectional-20261208-153053.jsonl) | One VM, `memory_ramp` | 6 verified 64 MiB decreases | Separate bidirectional ramp run |
| Final combined run above | One VM, `memory_ramp` | 1 verified increase and 7 verified decreases | Final 900-second configured combined experiment |

The earlier experiments have different starting states, durations, workload
timings, and action policies; the table is an evidence inventory, not a
controlled benchmark ranking. The repository has workload-generator support
for CPU burst and mixed profiles, but the inspected experiment evidence does
not establish completed CPU-burst or mixed-workload runs.

## Dashboard

Launch the dashboard with
[`phase3_system/dashboard/app.py`](./phase3_system/dashboard/app.py). Its
seven tabs are:

1. **Overview** — current host/VM status and a run-scoped memory optimization
   timeline when telemetry, target-time forecasts, and verified allocations
   can be aligned.
2. **VM Monitoring** — libvirt-assigned memory versus guest used/available
   memory, guest utilization, freshness, and historical telemetry.
3. **LSTM Predictions** — controller-recorded forecasts, separate live
   previews, forecast targets, and safety-adjusted allocation targets.
4. **Memory Optimization** — recorded controller decisions and their logged
   safety context, distinct from actual actuator outcomes.
5. **Allocation History** — verified increase/decrease counts, gross and net
   allocation changes, and readback-based action history.
6. **Model Performance** — evaluated/pending forecast counts, regression
   metrics, prediction errors, and timing diagnostics.
7. **System Event Logs** — filterable controller events with full JSONL
   payloads available for inspection.

Live VM telemetry is collected separately from historical experiment CSVs and
controller JSONL logs. Historical records are never presented as current live
VM state; controller decisions are historical when the controller is stopped.
The dashboard only counts a live change when a successful action has a
verified actuator readback.

## Setup and execution

Run commands from the repository root on the Ubuntu KVM/libvirt host. Ensure
KVM/QEMU, libvirt, access to `qemu:///system`, and a responsive QEMU Guest Agent
are configured for the VMs.

### Environment and VM connectivity

```bash
python3 -m venv phase3_system/venv
phase3_system/venv/bin/python -m pip install --upgrade pip
phase3_system/venv/bin/python -m pip install -r phase3_system/requirements.txt
virsh -c qemu:///system list --all
virsh -c qemu:///system qemu-agent-command testvm1 '{"execute":"guest-ping"}'
```

### Dashboard

```bash
phase3_system/venv/bin/python -m streamlit run phase3_system/dashboard/app.py
```

Open the local URL printed by Streamlit (normally `http://localhost:8501`).
Restart it with the same command after stopping the existing Streamlit process.

### Controller modes

Default mode is dry-run and does not change VM memory:

```bash
phase3_system/venv/bin/python -m phase3_system.proactive_lstm_orchestrator --all-vms --log-file results/phase3/controller-dry-run.jsonl
```

Live bidirectional mode can increase or decrease actual VM memory allocations:

```bash
phase3_system/venv/bin/python -m phase3_system.proactive_lstm_orchestrator --live --all-vms --log-file results/phase3/controller-live.jsonl
```

Optional live increase-only mode never decreases allocations:

```bash
phase3_system/venv/bin/python -m phase3_system.proactive_lstm_orchestrator --live --increase-only --all-vms --log-file results/phase3/controller-increase-only.jsonl
```

### Final combined experiment command (reproducibility reference only)

The following is documentation only; **it was not run as part of this
documentation/dashboard task**. It starts a live controller that may resize a
real VM. Use separate terminals and review host/guest reserve status before
any future execution. The output paths below avoid overwriting the checked-in
evidence.

```bash
phase3_system/venv/bin/python -m phase3_system.proactive_lstm_orchestrator --live --vm testvm1 --log-file /tmp/controller-combined-reference.jsonl
```

```bash
phase3_system/venv/bin/python -m phase3_system.run_live_experiment --vm testvm1 --profile memory_ramp --duration 300 --memory-mib 400 --interval 5 --baseline-seconds 120 --recovery-seconds 480 --output /tmp/experiment-combined-reference.csv
```

To verify a future proactive expansion, compare its timestamp with the
recorded workload phase start, confirm
`expansion_trigger=forecast_guest_reserve` and
`forecast_driven_expansion=true` for a forecast-driven action, and require a
successful live action plus verified observed-allocation readback. The
allocation must change before the active workload/pressure point; a
recommendation, dry-run, blocked request, or unverified actuator dispatch is
not evidence of an expansion.

### Tests

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 phase3_system/venv/bin/python -m pytest phase3_system/tests -v
```

The tests use mocked VM operations and deterministic local fixtures. They do
not execute live VM memory changes.

## Limitations and future scope

- Peak guest memory demand can be underpredicted; adaptive margins or improved
  forecasting require separate research and validation.
- Evidence comes from a small local VM environment and is not a cloud-scale
  scalability evaluation.
- There is no controlled reactive-allocation benchmark in the inspected
  evidence.
- The shared per-VM cooldown can delay another otherwise-safe expansion.
- No experiment demonstrates prevention of an actual guest memory shortage.
- VM allocation reductions are not equivalent to physical host RAM savings.
- Some historical forecast records may not include reliable workload-phase
  labels, so phase-specific model metrics are not inferred.
- Larger and more varied workloads, more VMs, and cloud-host environments
  remain future scalability work.

## Repository structure

```text
.
├── README.md
├── phase3_system/
│   ├── artifacts/                 # Existing LSTM, scalers, and model config
│   ├── dashboard/                 # Read-only Streamlit app and data service
│   ├── data/                      # Telemetry and experiment evidence
│   ├── tests/                     # Phase 3 and dashboard tests
│   ├── actuator.py
│   ├── live_lstm_inference.py
│   ├── live_telemetry_collector.py
│   ├── proactive_lstm_orchestrator.py
│   ├── run_live_experiment.py
│   ├── workload_generator.py
│   └── requirements.txt
└── results/
    └── phase3/                    # Controller JSONL experiment logs
```

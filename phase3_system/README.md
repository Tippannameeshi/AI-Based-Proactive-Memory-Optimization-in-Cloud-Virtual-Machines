# Phase 3: Proactive LSTM VM Memory Controller

Phase 3 connects the saved Keras LSTM to live guest telemetry and libvirt
memory allocation. The controller defaults to dry-run and monitors `testvm1`
unless another configured VM is selected. It does not require a web server.

## Verified inference and allocation path

```text
QEMU Guest Agent: guest /proc/meminfo + libvirt CPU-time deltas
        ↓ approximately every 5 seconds
6 × [guest_memory_used_mib, cpu_utilization_pct]
        ↓ saved feature scaler, trained Keras LSTM, inverse target scaler
one forecast for guest memory 2 samples ahead, in MiB
        ↓ +250 MiB, round upward to 64 MiB, clamp to 512–4096 MiB
prediction-driven increase / decrease / hold plan
        ↓ default dry-run; explicit --live for actuation
fresh allocation/max + guest pressure + host reserve + workload guards
        ↓ existing Actuator and libvirt setMemory()
convergence polling + independent allocation readback
```

The feature order, sequence length, horizon, model, scalers, and configured
limits are validated before monitoring. Invalid or unavailable inference,
telemetry, VM allocation, or safety-check data blocks actuation. An inactive
VM is reported and never receives a memory request.

The controller supports default dry-run, explicit bidirectional `--live`, and
the compatibility policy `--live --increase-only`. Decreases require three
consecutive low forecasts, fresh guest memory/swap telemetry, a forecast and
guest-usage floor, no excessive swap use, and enough remaining guest
`MemAvailable` for the 1 GiB guest reserve plus the memory required by the
active experiment's scheduled workload. The runner publishes baseline,
workload, idle, and recovery phases under the actuation lock. Baseline reserves
the requested workload size; active workloads block decreases but allow
forecast-driven and reserve-driven increases; actual memory already consumed
by an active workload is not added a second time as a reservation. Recovery
and idle phases reserve no future workload memory. The runner still
independently requires 1 GiB guest
`MemAvailable` after the requested workload and caps each workload at 512 MiB.
Decreases are limited to one 64 MiB allocation step. Increases are limited to
256 MiB per action and the existing 512 MiB cumulative increase from startup.
Both directions use a 60-second per-VM cooldown, 128 MiB hysteresis, current
allocation/max readback, and the 4096 MiB host reserve. These defaults may only
be tightened through CLI options.

The controller serializes live actuation through a host lock and reserves
already-requested per-VM increases against the host reserve, so its own
multi-VM increase decisions cannot race or collectively consume the reserve.
During a controlled non-idle workload, the experiment runner writes per-VM
phase markers; the controller permits safety-checked forecast increases while
blocking decreases until the workload exits.
Before hysteresis or reclamation, it also compares forecast memory growth
(`max(0, predicted - current guest used)`) with validated guest
`MemAvailable`. A projected reserve shortfall can trigger a 64 MiB-aligned
increase even when the raw LSTM recommendation is below the current allocation.
If the current guest reserve is already violated, the action is tagged
`reactive_guest_reserve`, not proactive. Planned workload capacity is included
while the experiment is scheduled but excluded while its active process is
already reflected in guest telemetry. A partial reserve-driven increase is
bounded by the per-action, domain/configured maximum, and remaining cumulative
limits; the remaining projected deficit is logged. The legacy
`--live --increase-only` policy still never decreases memory, and retains its
forecast- and reserve-driven increase behavior with the same safety checks.
After a decrease, it checks guest reserve and swap telemetry; unsafe or
unavailable post-change telemetry stops future decreases and requests a
verified restoration to the previous allocation.

Actuation success requires the existing Libvirt/Virtio Balloon actuator to
wait for allocation convergence and an independent controller readback. A
failed or recovered action is never reported as a successful requested
change. Ctrl+C does not restore the startup allocation unless a safety
recovery is required; the final allocation is logged as `shutdown_allocation`.

## Local setup

Run commands from the repository root on the Ubuntu KVM/libvirt host. The
Python environment must already have the packages in
[`requirements.txt`](./requirements.txt); libvirt bindings and access to
`qemu:///system` are also required.

```bash
cd ~/AI-Based-Proactive-Memory-Optimization-in-Cloud-Virtual-Machines
source .venv/bin/activate
```

Check whether `testvm1` is running:

```bash
virsh -c qemu:///system list --all
```

If it is shut off and you intend to start it, run:

```bash
virsh -c qemu:///system start testvm1
```

The controller does not start or stop VMs. Confirm that the guest agent is
responsive and inspect the current allocation and guest memory statistics:

```bash
virsh -c qemu:///system qemu-agent-command testvm1 '{"execute":"guest-ping"}'
virsh -c qemu:///system dominfo testvm1
virsh -c qemu:///system dommemstat testvm1
```

## Demonstration

### 1. Dry-run monitoring

This reads live guest telemetry and emits predictions and allocation
recommendations. It never calls the actuator and cannot change VM memory:

```bash
phase3_system/venv/bin/python -m phase3_system.proactive_lstm_orchestrator --all-vms --log-file results/phase3/controller-dry-run.jsonl
```

Wait until the six-sample history is full. Review `prediction` and `decision`
records. The safe proposed target uses the same prediction, reserve, hysteresis,
and per-action limits as live mode. `--log-file` appends structured JSONL events
while preserving console output.

To collect a bounded live memory-ramp workload while the dry-run controller
observes it, use a second terminal:

```bash
phase3_system/venv/bin/python -m phase3_system.run_live_experiment --vm testvm1 --profile memory_ramp --duration 60 --memory-mib 256 --interval 5 --baseline-seconds 30 --recovery-seconds 30 --output /tmp/testvm1-dry-run.csv
```

This command launches a guest workload only after checking host and guest
memory reserves. It does not change the VM's libvirt memory allocation. The
workload generator allows at most 512 MiB per VM, requires at least 2 GiB host
`MemAvailable` and 1 GiB guest `MemAvailable` after the request, and stops the
guest process on completion or interruption. Choose 512 MiB only if those
guards permit it; no workload size guarantees that the LSTM will recommend an
increase.

### 2. Bidirectional live monitoring

After confirming the VM state, guest agent, host headroom, and dry-run log,
start the explicit bidirectional controller:

```bash
phase3_system/venv/bin/python -m phase3_system.proactive_lstm_orchestrator --live --all-vms --log-file results/phase3/controller-live.jsonl
```

This can increase or decrease VM allocations, but only through the checks
listed above. Press Ctrl+C once to stop. It does not reset a VM to its startup
allocation on shutdown.

### 3. Compatibility live increase-only monitoring

Use this mode when decreases are not approved for a particular demonstration:

```bash
phase3_system/venv/bin/python -m phase3_system.proactive_lstm_orchestrator --live --increase-only --all-vms --log-file results/phase3/controller-increase-only.jsonl
```

This mode never lowers memory. It still uses the same host, guest, workload,
cooldown, action-size, and verification protections.

For a bounded single-VM proactive memory-ramp experiment, start the controller
in one terminal and the workload runner in another. These commands can change
the allocation only through the live controller's guardrails; they do not
force or guarantee an increase. Review the current host/guest reserves and dry
run before executing:

```bash
phase3_system/venv/bin/python -m phase3_system.proactive_lstm_orchestrator --live --increase-only --vm testvm1 --log-file results/phase3/controller-testvm1-proactive-ramp.jsonl
```

```bash
phase3_system/venv/bin/python -m phase3_system.run_live_experiment --vm testvm1 --profile memory_ramp --duration 180 --memory-mib 256 --interval 5 --baseline-seconds 30 --recovery-seconds 60 --output /tmp/testvm1-proactive-ramp.csv
```

### Run the five workload profiles

Run each command separately from the repository root, and only after the
runner's reserve checks pass. These exercise the existing workload generator
and append CSV telemetry; they do not resize VM memory. During each non-idle
workload the controller suppresses allocation changes for that VM.

```bash
phase3_system/venv/bin/python -m phase3_system.run_live_experiment --vm testvm1 --profile idle --duration 60 --memory-mib 256 --interval 5 --baseline-seconds 30 --recovery-seconds 30
phase3_system/venv/bin/python -m phase3_system.run_live_experiment --vm testvm1 --profile memory_burst --duration 60 --memory-mib 128 --interval 5 --baseline-seconds 30 --recovery-seconds 30
phase3_system/venv/bin/python -m phase3_system.run_live_experiment --vm testvm1 --profile memory_ramp --duration 60 --memory-mib 128 --interval 5 --baseline-seconds 30 --recovery-seconds 30
phase3_system/venv/bin/python -m phase3_system.run_live_experiment --vm testvm1 --profile cpu_burst --duration 60 --memory-mib 0 --interval 5 --baseline-seconds 30 --recovery-seconds 30
phase3_system/venv/bin/python -m phase3_system.run_live_experiment --vm testvm1 --profile mixed --duration 60 --memory-mib 128 --interval 5 --baseline-seconds 30 --recovery-seconds 30
```

### Launch the dashboard

```bash
phase3_system/venv/bin/python -m streamlit run phase3_system/dashboard/app.py
```

The dashboard is read-only. It consumes live Libvirt/QGA telemetry, the
historical `phase3_system/data/live_telemetry.csv`, and controller JSONL logs
under `results/phase3`.

Check libvirt's current allocation after stopping:

```bash
virsh -c qemu:///system dominfo testvm1
virsh -c qemu:///system dommemstat testvm1
```

## Evidence and test coverage

Only an `action` record with `mode=live`, `result=success`,
`actuator_success=True`, `verification=verified`, and `observed_kib` equal to
`requested_kib` proves that the controller performed and verified a live
change. A `decision` record, an actuator request without matching readback, or
a manual allocation is not proof. At shutdown, `shutdown_allocation` records
the current allocation and confirms that it was retained; it does not imply
restoration to the startup baseline.

Run the Phase 3 tests with mocked VM operations; they do not resize a real VM
or launch a guest workload:

```bash
.venv/bin/python -m unittest discover -s phase3_system/tests -v
```

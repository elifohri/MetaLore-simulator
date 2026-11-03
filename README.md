# MetaLore — Load-aware radio and MEC scheduling

MetaLore with per-device load-aware radio and MEC resource allocation. The PPO-defined UE/sensor class splits are preserved, while each class pool is distributed between individual devices according to current workload.

## What stays unchanged

- the trained PPO checkpoint;
- the 8-value observation and 2-value action spaces;
- `rho_C`: PPO UE-vs-sensor **communication** split;
- `rho_P`: PPO UE-vs-sensor **MEC compute** split;
- physical BS bandwidth and MEC capacity;
- traffic generation, channel model and KPI definitions;
- completion, throughput, AoRI and AoSI acceptance targets.

## Runtime order

The scheduler must know what is waiting before it assigns radio bandwidth. The
runtime order is therefore:

```text
1. update associations
2. PPO action -> rho_C, rho_P
3. generate current-step UE/sensor jobs
4. inspect current TX queues
5. split radio bandwidth per device
6. transmit jobs
7. move transmitted jobs to MEC queues
8. inspect ready MEC work
9. split computation per device and process jobs
```

New jobs were already eligible for same-step transmission in the original
simulator. The change is that the load-aware scheduler now sees those arrivals
before deciding the per-device shares.

## Radio scheduler

PPO first defines the two class pools:

```text
UE bandwidth     = rho_C * BS bandwidth
Sensor bandwidth = (1-rho_C) * BS bandwidth
```

Inside each class, only devices with data waiting are active in the scheduler.
For device `i`:

```text
radio_score_i = 1.00 * normalized(queued_bits_i)
                + 0.25 * normalized(oldest_TX_job_age_i)
```

- **queued bits are the main signal**;
- the smaller age term protects old requests/updates from starvation;
- 10% of the active-device equal share is used as a fairness floor;
- devices with empty TX queues receive zero bandwidth for that step;
- the rest of the class pool is distributed in proportion to the scores.

This is more accurate than counting jobs because two jobs can have very
different data sizes.

## MEC scheduler

PPO first defines:

```text
UE compute     = rho_P * MEC capacity
Sensor compute = (1-rho_P) * MEC capacity
```

Only **ready** jobs are considered. For every source device:

```text
mec_score_i = 1.00 * normalized(ready_CPU_cycles_i)
              + 0.25 * normalized(oldest_ready_job_age_i)
```

- **ready CPU-cycle backlog is the main signal**;
- the age term is only a delay/freshness safeguard;
- a 10% fairness floor is kept among devices that have ready work;
- inside one device, ready jobs are served oldest-first;
- an unready UE request waiting for its sensor context is skipped, so it cannot
  head-of-line block ready work from other devices;
- unused compute from a device with too little work is redistributed once.

## Dynamic experiment

The default configuration runs 20 independent UE/sensor loads, with at most 100
combined devices. Each load is evaluated in a fresh environment, matching the
original evaluation style; backlog from one load does not contaminate the next.

Main outputs:

- `phase_summary.csv`
- `window_metrics.csv`
- `final_report.md`
- `plots/dynamic_load.png`
- `plots/kpis.png`
- `plots/ppo_splits.png`
- `plots/queue_backlog.png`

## Run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python run.py
```

## Baseline comparison

`run_config_baseline.json` uses the same PPO, loads and physical resources but
restores:

```text
radio = resource_fair
MEC   = fifo
```

That gives the clean comparison needed for the report: only the intra-class
scheduler changes.

## Report / thesis plots

A separate script, `plot_report_figures.py`, creates report-ready figures in the
same style as the earlier MetaLore evaluation figures without changing the
simulator.

For the newest completed run:

```powershell
python plot_report_figures.py
```

Or select a run explicitly:

```powershell
python plot_report_figures.py --run-dir runs\dynamic_load_aware_YYYYMMDD_HHMMSS
```

To compare the original `ResourceFair + FIFO` baseline with the proposed
load-aware schedulers, first run the baseline using `run_config_baseline.json`,
then provide both run directories:

```powershell
python plot_report_figures.py `
  --run-dir runs\dynamic_load_aware_YYYYMMDD_HHMMSS `
  --baseline-run-dir runs\dynamic_baseline_YYYYMMDD_HHMMSS
```

Generated figures include:

- `01_dynamic_overview.png`: dynamic UE/sensor load plus normalized KPI compliance;
- `02_dynamic_kpis.png`: completion, throughput, AoRI and AoSI with target lines;
- `03_ppo_resource_actions.png`: original PPO `rho_C` and `rho_P` decisions;
- `04_queue_backlog.png`: UE/sensor TX and MEC queues;
- `05_phase_XX_validation.png`: detailed report panel for one selected phase;
- `06_phase_summary_and_bottleneck.png`: load, pass/fail outcome and TX-vs-MEC backlog;
- `07_baseline_vs_loadaware_kpis.png`: created when a baseline run is supplied;
- `08_baseline_vs_loadaware_queues.png`: baseline/proposed queue comparison;
- `09_per_device_scheduler_validation.png`: created automatically if a compatible
  `device_trace.csv` or `per_device_trace.csv` exists.

Use `--phase N` to choose the phase displayed in the detailed validation figure.
Without it, the script automatically selects a representative phase near the
median total load.

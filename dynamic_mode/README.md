# Independent dynamic mode

Set `"mode": "dynamic"` in `run_config.json`, then run:

```powershell
python run.py
```

Dynamic mode ignores the operational `num_ues` and `num_sensors` values. Sensors
remain fixed at 20. Every group of three phases contains one random low,
one random medium, and one random high UE load between 45 and 55. The
configured 100-phase experiment uses seed `20260918` for reproduction. UEs
plus sensors never exceed 80.

For every phase it evaluates the active PPO. If the targets fail, the existing
Qwen-guided candidate and fine-tuning procedure runs for that phase. Checkpoints
are ranked by the normalized unmet gaps in configured operator-priority order.
Once a higher-priority target is satisfied, its gap is zero and selection moves
to the next KPI. Worst-gap and weighted scores break complete priority ties.

After recovery, a fine-tuned checkpoint replaces the active PPO only when its
normalized threshold-gap vector is lexicographically smaller at that same load.
If one priority is already satisfied, its gap is zero and comparison moves to
the next priority. A lower-priority change cannot overturn an improvement in an
earlier unmet priority. A retained checkpoint can continue to the next phase
even if some targets remain unmet; reports keep `accepted` false until all
targets pass. Ties and worse priority vectors keep the active PPO. Candidate
retries inside that phase start from the best retained PPO; if no candidate
improves, the phase leaves the base/current PPO in place.
When a retry fails to improve its training source, the next proposal is moved
to another eta band by at least retrieval.qwen_stalled_eta_delta (default 0.1)
instead of repeating the same eta with only small C2 changes. If a retry does
improve the retained policy, local refinement remains allowed.
`dynamic.carry_forward_selected_policy` controls
carry-forward and defaults to true. The older `carry_forward_accepted_policy`
name remains a supported alias.
Failed KPI phases and execution
failures are recorded, and the manager continues when
`dynamic.continue_after_failure` is true.

Outputs are written under one `intent_runs/dynamic_...` directory:

- `dynamic_timeline.csv`: one row per load phase
- `dynamic_report.json` and `dynamic_report.md`: complete run result
- `dynamic_progress.json`: recoverable progress after every phase
- `plots/dynamic_overview.png`: load and normalized KPI compliance
- `plots/dynamic_kpis.png`: original clean actual-value KPI timeline
- `plots/dynamic_fine_tuning.png`: up to two genuinely accepted and one
  non-accepted measured adaptation examples
- `run_config.json`: exact configuration used by this run
- `data/experiments.jsonl`: run-local dataset and newly generated evidence
- `phases/`: full operational report and `phase.log` for every load

Switching `mode` back to `operational` bypasses this package completely.

Every completed fine-tuning candidate is appended idempotently to both the
run-local dataset and the main `data/experiments.jsonl`. The main dataset is
therefore reused by later dynamic runs. At phase startup, missing run-local
records are synchronized to the main dataset so interrupted or already-running
dynamic managers catch up on their next phase.
Before a new dynamic run copies the main dataset, it also scans prior dynamic
run datasets and backfills any missing record IDs. The audit is saved as
`main_dataset_sync_audit.json` in the new run directory.

The KPI timeline shows phase and UE count on its X-axis, uses the useful
observed range on each Y-axis, and labels the global contract as `Target`.
The overview and fine-tuning figures state `Sensors fixed = 20` once at the
top. The fine-tuning figure shows two accepted adaptations and one failed
adaptation only when the run actually contains those measurements. Each example
shows the before/base result, after fine-tuning result, target, and acceptance.

After an unsuccessful candidate, `feasibility_analysis.json` compares the
selected PPO with legal fixed bandwidth and compute allocations. The shared
`feasibility_cache/` saves per-allocation and per-episode AoRI, AoSI, completion,
throughput, and resource shares so repeated loads use the same evidence. A
passing fixed allocation shows the intent was attainable by a simple policy
and the PPO failed to learn it. If none passes, the report gives the best
measured allocation and the required infeasibility message, while clearly
noting that a finite fixed-action grid cannot rule out every adaptive policy.

The timeline includes before/candidate/selected KPI values, model versions,
selected checkpoint training steps, and which policy is used next. Plots display
measured improvements and regressions, including targets that remain unmet.
Each phase receives an immutable `incoming_policy.zip`, so later carry-forward
cannot change the checkpoint referenced by an earlier phase report. Fine-tuning
adds dense penalties for pending UE age and pending request-to-sensor snapshot
offset; these use the same AoRI and AoSI definitions as evaluation. New
evaluations also record per-step action spread, boundary frequency, and mean
pending UE/sensor jobs so similar action means do not hide different policies.
Historical acceptance used for feedback is recomputed from measured KPIs and
the current global targets; the original run-time label remains an audit field.

## Global KPI targets

The same operator contract applies to every dynamic phase:

| Completion >= | Throughput >= | AoRI <= | AoSI <= |
|---:|---:|---:|---:|
| 0.98 | 20.0 | 1.8 | 2.5 |

The AoRI threshold is 1.8 because prior base PPO evaluations at 48 UEs
measured about 1.82-1.84, while selected fine-tuned checkpoints reached about
1.78 on the same five-episode protocol. The 2.5 AoSI target leaves those
measured recoveries eligible, subject to the unchanged completion and
throughput checks. Higher-load phases remain challenging and are reported
FALSE until every target is measured as satisfied.

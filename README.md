# MetaLore intent-driven PPO adaptation — v4

`run_intent_adaptation.py` is the advanced event-gated orchestrator. Normal
users should edit the root `run_config.json` and run `python run.py`.

## Runtime modules

- `dynamic_env.py`: checkpoint-compatible dynamic-load environment.
- `ppo_runtime.py`: base inspection, independent PPO copies, fine-tuning and
  fresh fixed-load evaluation.
- `core.py`: single-dataset validation, empirical candidate ranking,
  Ollama/Qwen shortlist selection, guardrails, KPI verification and reports.
- `run_intent_adaptation.py`: baseline gate and iterative feedback loop.
- `default_intent.json`: advanced base-station, reward, training and evaluation
  settings.

## Operational gate

The unchanged PPO is always evaluated first. If it passes, no Ollama request,
candidate training or dataset append occurs. If it fails, Python reads all of
`data/experiments.jsonl`, evaluates every available reward pair using static and
dynamic evidence separately, applies reward semantics and conservative distance
penalties, and builds a ranked shortlist. Qwen chooses one candidate ID from
that shortlist; it can no longer invent arbitrary eta/C2 values.

Every completed non-smoke candidate is appended immediately to the same JSONL.
The next round re-ranks the full dataset using the measured KPIs and rejection
reasons. The loop stops on the first validated candidate or at the configured
budget (maximum five).

Acceptance uses the four aggregate operator targets: completion, throughput in
processed jobs/step, AoRI and AoSI. Baseline comparisons are retained as
diagnostics and ranking signals.
only when the baseline already satisfies the intent.

## Run

Activate the existing virtual environment, edit `run_config.json`, then run:

```powershell
python run.py
```

The exact shortlist sent to Qwen is saved in each run under:

```text
qwen_rounds\round_01_candidate_shortlist.csv
qwen_rounds\round_01_prompt.txt
qwen_rounds\round_01_trace.json
```

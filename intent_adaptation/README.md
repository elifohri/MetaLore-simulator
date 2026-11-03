# Intent-adaptation runtime — v4

`run_intent_adaptation.py` is the advanced event-gated orchestrator. Normal
users should edit the root `run_config.json` and run `python run.py`.

## Runtime modules

- `dynamic_env.py`: checkpoint-compatible dynamic-load environment.
- `ppo_runtime.py`: base inspection, independent PPO copies, fine-tuning and
  fresh fixed-load evaluation.
- `core.py`: intent and single-dataset validation, empirical reward-pair
  shortlist ranking, bounded Qwen selection, guardrails, verification and reports.
- `run_intent_adaptation.py`: baseline gate and iterative feedback loop.
- `default_intent.json`: advanced base-station, reward, training and evaluation
  settings.

## Operational gate

The unchanged PPO is always evaluated first. If it passes, no Ollama request,
candidate training or dataset append occurs. If it fails, the empirical ranker
scores every eligible eta/C2 pair in `data/experiments.jsonl`. It separates the
100k static-grid protocol from copied-general-PPO fine-tuning results, uses
nearby dynamic failures as negative evidence, respects the meaning of eta and
C2, and favors conservative changes from the general PPO reward.

Qwen receives the ranked shortlist as a hint *and* the complete experimental
fields for all 45 eta/C2 combinations at the nearest complete static load grid,
plus the nearest dynamic fine-tuning rows. Qwen may choose an exact observed
reward pair or make a bounded local interpolation (including decimals) around
an observed pair. The simulator guardrails still reject out-of-range, repeated
or unsupported jumps. Up to three format/guardrail repair conversations are
allowed before the explicitly configured empirical-ranker fallback is used or
strict mode stops.

Each completed non-smoke candidate appends one row immediately to the same
dataset. There is no second history dataset and no final rebuild/replace step.
The measured row changes the next round's ranking at once.

Acceptance uses completion, throughput in processed jobs/step, AoRI and AoSI,
using the four configured aggregate operator KPI targets. Baseline comparisons
are reported as diagnostics only when the baseline already satisfies the intent.

The default operational fine-tuning budget is 100,000 added timesteps per independent candidate copy; checkpoints remain saved every 10,000 timesteps.

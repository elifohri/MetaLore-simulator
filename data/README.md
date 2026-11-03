# Experiment data

`experiments.jsonl` is the only authoritative dataset. It currently contains:

- the original 2,209 static reward-grid experiments;
- every completed operational or forced-comparison fine-tune evaluation;
- successful and failed candidates, with their KPIs and provenance.

Every completed non-smoke candidate adds exactly one JSON line immediately
after evaluation. The next empirical shortlist is rebuilt directly from this
file, so failed candidates become negative evidence without waiting for final
report generation. Smoke tests remain isolated in their run folders and never
change the production dataset.

`experiments_manifest.json` is metadata, not a second dataset. It reports the
current counts and SHA256 of `experiments.jsonl`.

Static-grid and copied-PPO fine-tuning results use different experiment
protocols. `record_type`, `experiment_protocol`, `run_mode`, and provenance
fields keep those protocols explicit so the candidate ranker does not treat one
nearest static row as if it were a measured fine-tuning result.

"""Finish a MetaLore run that failed only during final file replacement.

This recovery command never invokes Ollama, evaluates PPO, or trains a model.
It reuses candidate models, evaluations and comparison tables already persisted
by the interrupted run, repairs any missing row in the single experiment
dataset, and generates the final reports.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Mapping

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from intent_adaptation.core import (  # noqa: E402
    append_experiment,
    candidate_experiment_record,
    json_safe,
    load_experiment_dataset,
    load_intent,
    utc_now,
    write_experiment_manifest,
)
from intent_adaptation.run_intent_adaptation import finalize_run  # noqa: E402


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {path} at line {line_number}"
                ) from exc
            if isinstance(value, dict):
                rows.append(value)
    return rows


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, float) and math.isnan(value):
        return False
    return str(value).strip().lower() in {"true", "1", "yes"}


def _table_records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    rows = json_safe(frame.to_dict(orient="records"))
    for row in rows:
        for key in (
            "accepted",
            "aggregate_targets_satisfied",
            "comparison_guardrails_satisfied",
        ):
            if key in row:
                row[key] = _as_bool(row[key])
        if row.get("evaluation_order") is not None:
            row["evaluation_order"] = int(row["evaluation_order"])
    return rows


def _latest_recoverable_run() -> Path:
    root = PROJECT_ROOT / "intent_runs"
    candidates = sorted(
        (path for path in root.iterdir() if path.is_dir()),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    for path in candidates:
        if (
            (path / "policy_comparison.csv").exists()
            and (path / "all_evaluation_episodes.csv").exists()
            and not (path / "final_report.md").exists()
        ):
            return path.resolve()
    raise FileNotFoundError(
        "No incomplete run with saved comparison artifacts was found."
    )


def _resolve_run_dir(value: str | None) -> Path:
    if not value:
        return _latest_recoverable_run()
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = (Path.cwd() / path).resolve()
    if not path.is_dir():
        raise FileNotFoundError(f"Run directory not found: {path}")
    return path


def _find_row(
    rows: list[dict[str, Any]], evaluation_id: str | None
) -> dict[str, Any] | None:
    if not evaluation_id:
        return None
    for row in rows:
        if str(row.get("evaluation_id") or "") == str(evaluation_id):
            return row
    return None


def _model_path(row: Mapping[str, Any]) -> Path:
    value = row.get("model_path")
    if not value:
        raise ValueError(f"Model path is missing for {row.get('label')}")
    path = Path(str(value)).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Saved model not found: {path}")
    return path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Recover final reports after a Windows experiments.jsonl lock. "
            "No PPO training or Qwen invocation is performed."
        )
    )
    parser.add_argument(
        "--run-dir",
        default=None,
        help="Incomplete run directory. Defaults to the newest recoverable run.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    run_dir = _resolve_run_dir(args.run_dir)
    run_id = run_dir.name
    if (run_dir / "final_report.md").exists():
        print("Run is already finalized:", run_dir / "final_report.md")
        return 0

    intent_path = (
        run_dir / "resolved_intent.json"
        if (run_dir / "resolved_intent.json").exists()
        else run_dir / "requested_intent.json"
    )
    intent = load_intent(intent_path)

    unified_path = PROJECT_ROOT / "data" / "experiments.jsonl"
    history_path = unified_path  # compatibility argument: the same one dataset
    base_model_info = _read_json(run_dir / "base_model_info.json")
    llm_info = _read_json(run_dir / "llm_model_info.json")
    run_name = run_id.lower()
    run_mode = (
        "smoke_test"
        if "smoke" in run_name
        else "forced_comparison"
        if "forced" in run_name or "comparison" in run_name
        else "operational"
    )

    dataset_frame, unified_audit = load_experiment_dataset(unified_path, intent)
    existing_ids = set(dataset_frame["record_id"].astype(str))
    # A candidate can finish evaluation just before a file-lock interruption.
    # Reconstruct only missing rows from authoritative per-candidate artifacts.
    for result_path in sorted((run_dir / "candidates").glob("*/candidate_result.json")):
        result = _read_json(result_path)
        candidate = result.get("candidate", {})
        fine_tuning = result.get("fine_tuning", {})
        evaluation = result.get("evaluation", {})
        verification = result.get("verification", {})
        if not all(
            isinstance(value, Mapping)
            for value in (candidate, fine_tuning, evaluation, verification)
        ):
            continue
        try:
            rank = int(candidate.get("rank"))
            model_sha = str(evaluation["model_sha256"])
        except (KeyError, TypeError, ValueError):
            continue
        evaluation_id = f"{run_id}:candidate:{rank}:{model_sha[:16]}"
        if evaluation_id in existing_ids or run_mode == "smoke_test":
            continue
        record = candidate_experiment_record(
            evaluation_id=evaluation_id,
            run_id=run_id,
            run_mode=run_mode,
            intent=intent,
            candidate=candidate,
            fine_tuning=fine_tuning,
            evaluation=evaluation,
            verification=verification,
            base_model_info=base_model_info,
            llm_info=llm_info,
            dataset_source_sha256=unified_audit["source_sha256"],
        )
        append_experiment(unified_path, record)
        existing_ids.add(evaluation_id)
    dataset_frame, unified_audit = load_experiment_dataset(unified_path, intent)
    write_experiment_manifest(unified_path, unified_audit)
    evaluations = dataset_frame[
        dataset_frame["record_type"].astype(str).eq("intent_fine_tune_evaluation")
        & dataset_frame["run_id"].fillna("").astype(str).eq(run_id)
    ].to_dict(orient="records")
    if not evaluations and run_mode != "smoke_test":
        raise ValueError(f"No saved candidate evaluations found for {run_id}")

    summary_frame = pd.read_csv(run_dir / "policy_comparison.csv")
    episode_frame = pd.read_csv(run_dir / "all_evaluation_episodes.csv")
    # Older or partially written comparison tables may omit action columns.
    # They are useful for plotting but do not affect policy selection.
    for action_column in (
        "mean_bw_split_to_ues",
        "mean_comp_split_to_ues",
    ):
        if action_column not in summary_frame.columns:
            summary_frame[action_column] = 0.5
    summary_rows = _table_records(summary_frame)
    baseline_rows = [row for row in summary_rows if row.get("kind") == "baseline"]
    candidate_rows = [
        row for row in summary_rows if row.get("kind") == "candidate"
    ]
    if len(baseline_rows) != 1 or not candidate_rows:
        raise ValueError("The saved policy comparison is incomplete.")
    baseline_row = baseline_rows[0]

    accepted_candidates = sorted(
        (row for row in candidate_rows if _as_bool(row.get("accepted"))),
        key=lambda row: int(row["evaluation_order"]),
    )
    selected_row = accepted_candidates[0] if accepted_candidates else baseline_row

    best_attempt_row: dict[str, Any] | None = None
    if not accepted_candidates:
        best_attempt_row = min(
            candidate_rows,
            key=lambda row: (
                float(row.get("weighted_violation_score", math.inf)),
                int(row["evaluation_order"]),
            ),
        )

    baseline_accepted = _as_bool(baseline_row.get("accepted"))
    if accepted_candidates:
        status = "operator_intent_satisfied_by_adapted_policy"
        decision = (
            f"{selected_row['label']} was the first candidate to meet the "
            "complete verifier. This finalization was recovered without "
            "retraining after a Windows file-lock error."
        )
    elif baseline_accepted:
        status = "baseline_retained_after_forced_comparison"
        decision = (
            "The general PPO already satisfied the intent. No adapted copy "
            "passed all comparison guardrails, so the base policy is retained. "
            f"Best attempt: {best_attempt_row['label']}. Finalization was "
            "recovered without retraining."
        )
    else:
        status = "candidate_budget_exhausted_intent_not_satisfied"
        decision = (
            f"No candidate passed the complete verifier after "
            f"{len(candidate_rows)} evaluations. The general PPO is retained "
            "as the fallback, but the operator intent remains unsatisfied. "
            f"Best attempt: {best_attempt_row['label']}. Finalization was "
            "recovered without retraining after a Windows file-lock error."
        )
    dataset_audit = dict(unified_audit)
    static_frame = dataset_frame[
        dataset_frame["record_type"].astype(str).eq("static_reward_grid")
    ].copy()

    retrieval_info = _read_json(run_dir / "retrieval_info.json")
    dynamic_evidence_path = run_dir / "retrieved_dynamic_evidence.json"
    if not dynamic_evidence_path.exists():
        dynamic_evidence_path = run_dir / "retrieved_adaptation_history.json"
    history_retrieval_file = (
        _read_json(dynamic_evidence_path)
        if dynamic_evidence_path.exists()
        else {"audit": {}}
    )
    history_retrieval_info = history_retrieval_file.get("audit", {})
    candidates = json.loads(
        (run_dir / "validated_candidates.json").read_text(encoding="utf-8")
    )
    if not isinstance(candidates, list):
        raise ValueError("validated_candidates.json must contain a list")

    created_times = sorted(
        str(row.get("created_at_utc"))
        for row in evaluations
        if row.get("created_at_utc")
    )
    started_at = created_times[0] if created_times else utc_now()
    forced = run_mode != "operational"
    gate_reason = (
        "force_adaptation_experiment"
        if baseline_accepted
        else "baseline_failed_operator_targets"
    )

    print("Recovering run:", run_dir)
    print("Saved candidate evaluations:", len(candidate_rows))
    print("No Qwen invocation or PPO training will run.")
    result = finalize_run(
        output_dir=run_dir,
        status_path=run_dir / "run_status.json",
        run_id=run_id,
        status=status,
        started_at_utc=started_at,
        intent=intent,
        dataset_audit=dataset_audit,
        retrieval_info=retrieval_info,
        history_retrieval_info=history_retrieval_info,
        base_model_info=base_model_info,
        llm_info=llm_info,
        candidate_budget=int(intent["candidate_budget"]),
        candidates=[dict(item) for item in candidates],
        evaluated_candidates=len(candidate_rows),
        summary_rows=summary_rows,
        episode_frames=[episode_frame],
        selected_row=selected_row,
        selected_source=_model_path(selected_row),
        decision=decision,
        history_path=history_path,
        adaptation_gate={
            "baseline_satisfied": baseline_accepted,
            "forced": forced,
            "qwen_invoked": str(llm_info.get("status")) == "invoked",
            "reason": gate_reason,
        },
        static_frame=static_frame,
        unified_dataset_path=unified_path,
        unified_dataset_audit=unified_audit,
        best_attempt_row=best_attempt_row,
        best_attempt_source=(
            _model_path(best_attempt_row) if best_attempt_row is not None else None
        ),
    )
    print("Recovery completed without retraining.")
    return result


if __name__ == "__main__":
    raise SystemExit(main())

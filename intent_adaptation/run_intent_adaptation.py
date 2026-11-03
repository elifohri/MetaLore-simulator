from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import traceback
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
ACTIVE_OUTPUT_DIR: Path | None = None

from intent_adaptation.core import (
    OllamaClient,
    append_experiment,
    atomic_write_text,
    build_candidate_shortlist,
    build_llm_prompt,
    build_qwen_evidence,
    candidate_experiment_record,
    deterministic_candidates,
    file_sha256,
    inspect_qwen,
    json_safe,
    load_experiment_dataset,
    load_intent,
    make_comparison_plots,
    metric_checks,
    operator_priority_key,
    operator_priority_order,
    operator_selection_key,
    priority_gap_improvement,
    priority_gap_improves,
    prefer_eta_diversity_after_stall,
    markdown_report,
    mirror_missing_experiments,
    propose_candidates,
    retrieve_adaptation_history,
    retrieve_similar_rows,
    slugify,
    utc_now,
    verify_result,
    write_dataframe,
    write_experiment_manifest,
    write_json,
)


def _resolve_explicit(path_text: str | None) -> Path | None:
    if path_text is None:
        return None
    path = Path(path_text).expanduser()
    return (Path.cwd() / path).resolve() if not path.is_absolute() else path.resolve()


def find_dataset(explicit: str | None) -> Path:
    selected = _resolve_explicit(explicit)
    if selected is not None:
        if not selected.exists():
            raise FileNotFoundError(f"Dataset not found: {selected}")
        return selected
    candidates = [PROJECT_ROOT / "data" / "experiments.jsonl"]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    raise FileNotFoundError(
        "The canonical data/experiments.jsonl dataset was not found. "
        "Pass --dataset explicitly."
    )


def find_base_model(explicit: str | None) -> Path:
    selected = _resolve_explicit(explicit)
    if selected is not None:
        if not selected.exists():
            raise FileNotFoundError(f"Base PPO checkpoint not found: {selected}")
        return selected
    candidates = [
        PROJECT_ROOT / "models" / "main_dynamic_ppo_best_199968_steps.zip",
        PROJECT_ROOT / "models" / "main_dynamic_ppo_best.zip",
        PROJECT_ROOT / "models" / "main_dynamic_ppo_199968_steps.zip",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    raise FileNotFoundError(
        "The selected 199,968-timestep PPO was not found under models. "
        "Pass --base-model explicitly."
    )


def resolve_output_dir(explicit: str | None, intent_name: str) -> Path:
    if explicit:
        path = _resolve_explicit(explicit)
        assert path is not None
        return path
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return (
        PROJECT_ROOT / "intent_runs" / f"{slugify(intent_name)}_{timestamp}"
    ).resolve()


def reward_tag(value: float) -> str:
    text = f"{float(value):.4f}".rstrip("0").rstrip(".")
    return text.replace("-", "m").replace(".", "p")


def candidate_label(rank: int, eta: float, c2: float) -> str:
    return f"eta={eta:g}, C2={c2:g}"


def row_from_result(
    *,
    kind: str,
    label: str,
    evaluation_order: int,
    eta: float,
    c2: float,
    aggregate: Mapping[str, Any],
    verification: Mapping[str, Any],
    model_path: Path,
    candidate: Mapping[str, Any] | None = None,
    fine_tuning: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    row = {
        "kind": kind,
        "label": label,
        "evaluation_order": evaluation_order,
        "eta": float(eta),
        "c2": float(c2),
        "model_path": str(model_path.resolve()),
        "model_sha256": aggregate.get("model_sha256"),
        "accepted": bool(verification["accepted"]),
        "aggregate_targets_satisfied": bool(
            verification["aggregate_targets_satisfied"]
        ),
        "operationally_valid": verification.get("operationally_valid"),
        "operational_validity_failed_metrics": ";".join(
            verification.get("operational_validity_failed_metrics", [])
        ),
        "operator_selection_key": verification.get("operator_selection_key"),
        "comparison_guardrails_satisfied": bool(
            verification["comparison_guardrails_satisfied"]
        ),
        "weighted_violation_score": float(
            verification["weighted_violation_score"]
        ),
        "rejection_reasons": " | ".join(
            str(reason) for reason in verification["rejection_reasons"]
        ),
    }
    for key, value in aggregate.items():
        if isinstance(value, (str, bool, int, float)) or value is None:
            row[key] = value
    if candidate is not None:
        row["candidate_rank"] = int(candidate["rank"])
        row["candidate_source"] = str(candidate.get("source", "qwen"))
        row["candidate_reason"] = str(candidate.get("reason", ""))
    if fine_tuning is not None:
        row["selected_checkpoint_added_timesteps"] = fine_tuning.get(
            "selected_checkpoint_added_timesteps"
        )
    return row


def best_measured_candidate(
    summary_rows: list[dict[str, Any]], intent: Mapping[str, Any]
) -> dict[str, Any] | None:
    """Prefer complete KPI measurements, then priority gaps; keep the first tie."""
    candidates = [row for row in summary_rows if row["kind"] == "candidate"]

    def measured_key(row: Mapping[str, Any]) -> tuple[float, ...]:
        selection_key = operator_selection_key(row, intent)
        invalid = not all(math.isfinite(value) for value in selection_key)
        return (float(invalid), *selection_key)

    return min(candidates, key=measured_key, default=None)


def priority_improves(
    candidate: Mapping[str, Any],
    baseline: Mapping[str, Any],
    intent: Mapping[str, Any],
) -> bool:
    """Return whether the first different priority gap is better."""

    return priority_gap_improves(candidate, baseline, intent)


def best_improving_candidate(
    summary_rows: list[dict[str, Any]],
    incumbent: Mapping[str, Any],
    intent: Mapping[str, Any],
) -> dict[str, Any] | None:
    candidates = [
        row
        for row in summary_rows
        if row["kind"] == "candidate" and priority_improves(row, incumbent, intent)
    ]
    return min(candidates, key=lambda row: operator_selection_key(row, intent), default=None)


def select_failed_recovery(
    baseline_row: dict[str, Any],
    candidate_row: dict[str, Any] | None,
    intent: Mapping[str, Any],
) -> dict[str, Any]:
    """Allow a dynamic run to carry an improving, still-unsatisfied checkpoint."""
    if (
        intent.get("selection", {}).get("use_best_candidate_after_failure", False)
        and not bool(baseline_row["accepted"])
        and candidate_row is not None
        and priority_improves(candidate_row, baseline_row, intent)
    ):
        return candidate_row
    return baseline_row


def load_or_evaluate(
    *,
    output_prefix: Path,
    model_path: Path,
    eta: float,
    c2: float,
    intent: Mapping[str, Any],
    resume: bool,
    show_progress: bool = False,
    progress_label: str = "PPO evaluation",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    episode_path = output_prefix.with_name(output_prefix.name + "_episodes.csv")
    aggregate_path = output_prefix.with_name(output_prefix.name + "_aggregate.json")
    if resume and episode_path.exists() and aggregate_path.exists():
        episodes = pd.read_csv(episode_path)
        aggregate = json.loads(aggregate_path.read_text(encoding="utf-8"))
        expected = {
            "model_sha256": file_sha256(model_path),
            "eta": float(eta),
            "c2": float(c2),
            "num_ues": int(intent["load"]["num_ues"]),
            "num_sensors": int(intent["load"]["num_sensors"]),
            "evaluation_seed": int(intent["evaluation"]["seed"]),
            "episode_steps": int(intent["evaluation"]["episode_steps"]),
            "load_hold_steps": int(intent["evaluation"]["load_hold_steps"]),
            "metric_schema_version": 4,
        }
        matches = True
        for key, value in expected.items():
            actual = aggregate.get(key)
            if isinstance(value, float):
                try:
                    matches = matches and math.isclose(
                        float(actual), value, rel_tol=1e-12, abs_tol=1e-12
                    )
                except (TypeError, ValueError):
                    matches = False
            else:
                matches = matches and actual == value
        expected_episodes = int(intent["evaluation"]["episodes"])
        expected_steps = int(intent["evaluation"]["episode_steps"])
        complete_episode_rows = (
            len(episodes) == expected_episodes
            and {"episode", "steps"}.issubset(episodes.columns)
            and episodes["episode"].tolist() == list(range(1, expected_episodes + 1))
            and pd.to_numeric(episodes["steps"], errors="coerce")
            .between(1, expected_steps)
            .all()
        )
        if (
            matches
            and int(aggregate.get("episodes", -1)) == expected_episodes
            and complete_episode_rows
        ):
            return episodes, aggregate

    from intent_adaptation.ppo_runtime import evaluate_model

    episodes, aggregate = evaluate_model(
        model_path=model_path,
        eta=eta,
        c2=c2,
        intent=intent,
        show_progress=show_progress,
        progress_label=progress_label,
    )
    write_dataframe(episode_path, episodes)
    write_json(aggregate_path, aggregate)
    return episodes, aggregate


def apply_overrides(
    intent: dict[str, Any], args: argparse.Namespace
) -> dict[str, Any]:
    resolved = deepcopy(intent)
    if args.candidate_budget is not None:
        if args.candidate_budget < 1:
            raise ValueError("--candidate-budget must be at least 1")
        resolved["candidate_budget"] = int(args.candidate_budget)
    if args.fine_tune_timesteps is not None:
        if args.fine_tune_timesteps < 1:
            raise ValueError("--fine-tune-timesteps must be at least 1")
        resolved["fine_tuning"]["timesteps"] = int(args.fine_tune_timesteps)
    if args.num_envs is not None:
        if args.num_envs < 1:
            raise ValueError("--num-envs must be at least 1")
        resolved["fine_tuning"]["num_envs"] = int(args.num_envs)
    if args.eval_episodes is not None:
        if args.eval_episodes < 1:
            raise ValueError("--eval-episodes must be at least 1")
        resolved["evaluation"]["episodes"] = int(args.eval_episodes)
    if args.device is not None:
        resolved["fine_tuning"]["device"] = str(args.device)

    if args.smoke_test:
        resolved["candidate_budget"] = 1
        resolved["fine_tuning"]["timesteps"] = 1_024
        resolved["fine_tuning"]["num_envs"] = min(
            2, int(resolved["fine_tuning"]["num_envs"])
        )
        resolved["fine_tuning"]["episode_steps"] = 100
        resolved["fine_tuning"]["load_hold_steps"] = 25
        resolved["fine_tuning"]["checkpoint_every"] = 512
        resolved["evaluation"]["episodes"] = 1
        resolved["evaluation"]["episode_steps"] = 100
        resolved["evaluation"]["load_hold_steps"] = 25
    return resolved


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate the general PPO first. When the intent fails, query local "
            "Qwen one candidate at a time, fine-tune independent PPO copies and "
            "return each measured result to the next feedback round."
        )
    )
    parser.add_argument(
        "--dataset",
        default=None,
        help=(
            "One authoritative growing JSONL dataset. Defaults to "
            "data/experiments.jsonl."
        ),
    )
    parser.add_argument(
        "--mirror-dataset",
        default=None,
        help=(
            "Optional persistent JSONL dataset that receives every completed "
            "candidate in addition to --dataset."
        ),
    )
    parser.add_argument("--base-model", default=None)
    parser.add_argument(
        "--intent", default=str(SCRIPT_DIR / "default_intent.json")
    )
    parser.add_argument("--output-dir", default=None)
    parser.add_argument(
        "--history",
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--unified-dataset",
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--ollama-model", default="auto")
    parser.add_argument("--candidate-budget", type=int, default=None)
    parser.add_argument("--fine-tune-timesteps", type=int, default=None)
    parser.add_argument("--num-envs", type=int, default=None)
    parser.add_argument("--eval-episodes", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--start-method",
        choices=["auto", "spawn", "fork", "forkserver"],
        default="auto",
    )
    parser.add_argument("--progress-bar", action="store_true")
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="Check dataset, PPO compatibility, Ollama and Qwen; do not evaluate.",
    )
    parser.add_argument(
        "--baseline-only",
        action="store_true",
        help="Evaluate and report the unchanged PPO without contacting Ollama.",
    )
    parser.add_argument(
        "--force-adaptation",
        action="store_true",
        help=(
            "Experimental mode: query Qwen and test candidates even if the "
            "unchanged PPO already meets the intent."
        ),
    )
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument(
        "--allow-deterministic-fallback",
        action="store_true",
        help=(
            "If Qwen is unavailable or invalid, explicitly use retrieved "
            "historical pairs and record that candidates were not from Qwen."
        ),
    )
    parser.add_argument("--no-resume", action="store_true")
    return parser.parse_args()


def finalize_run(
    *,
    output_dir: Path,
    status_path: Path,
    run_id: str,
    status: str,
    started_at_utc: str,
    intent: Mapping[str, Any],
    dataset_audit: Mapping[str, Any],
    retrieval_info: Mapping[str, Any],
    history_retrieval_info: Mapping[str, Any],
    base_model_info: Mapping[str, Any],
    llm_info: Mapping[str, Any],
    candidate_budget: int,
    candidates: list[dict[str, Any]],
    evaluated_candidates: int,
    summary_rows: list[dict[str, Any]],
    episode_frames: list[pd.DataFrame],
    selected_row: Mapping[str, Any],
    selected_source: Path,
    decision: str,
    history_path: Path,
    adaptation_gate: Mapping[str, Any],
    static_frame: pd.DataFrame,
    unified_dataset_path: Path,
    unified_dataset_audit: Mapping[str, Any],
    best_attempt_row: Mapping[str, Any] | None = None,
    best_attempt_source: Path | None = None,
    feasibility_analysis: Mapping[str, Any] | None = None,
) -> int:
    summary = pd.DataFrame(summary_rows).sort_values("evaluation_order")
    baseline_row = next(row for row in summary_rows if row["kind"] == "baseline")
    best_candidate_row = best_measured_candidate(summary_rows, intent)
    selection_improved = selected_row.get("kind") == "candidate" and priority_improves(
        selected_row, baseline_row, intent
    )
    all_episodes = pd.concat(episode_frames, ignore_index=True)
    write_dataframe(output_dir / "policy_comparison.csv", summary)
    write_dataframe(output_dir / "all_evaluation_episodes.csv", all_episodes)

    selected_policy = output_dir / "selected_policy.zip"
    if selected_policy.exists():
        selected_policy.unlink()
    shutil.copy2(selected_source, selected_policy)
    selected_manifest = {
        "status": status,
        "selected_label": selected_row["label"],
        "selected_source_model": str(selected_source.resolve()),
        "selected_policy_copy": str(selected_policy),
        "selected_policy_sha256": file_sha256(selected_policy),
        "operator_intent_satisfied": bool(selected_row["accepted"]),
        "selection_improved": selection_improved,
        "selected_checkpoint_added_timesteps": selected_row.get(
            "selected_checkpoint_added_timesteps"
        ),
        "decision": decision,
    }
    write_json(output_dir / "selected_policy_manifest.json", selected_manifest)

    best_attempt_manifest: dict[str, Any] | None = None
    if best_attempt_row is not None and best_attempt_source is not None:
        if not bool(best_attempt_row.get("accepted", False)):
            best_attempt_policy = output_dir / "best_attempt_policy.zip"
            if best_attempt_policy.exists():
                best_attempt_policy.unlink()
            shutil.copy2(best_attempt_source, best_attempt_policy)
            priority_order = operator_priority_order(intent)
            attempt_checks = metric_checks(best_attempt_row, intent)
            best_attempt_manifest = {
                "alert": "ALL_FINE_TUNING_CANDIDATES_FAILED",
                "label": best_attempt_row.get("label"),
                "evaluation_id": best_attempt_row.get("evaluation_id"),
                "policy_copy": str(best_attempt_policy),
                "policy_sha256": file_sha256(best_attempt_policy),
                "operator_intent_satisfied": False,
                "selected_for_next_run": selected_row is best_attempt_row,
                "selection_basis": "normalized unmet threshold gaps in operator KPI priority order",
                "operator_priority_highest_to_lowest": priority_order,
                "metrics": {
                    metric: float(best_attempt_row[metric])
                    for metric in attempt_checks
                },
                "metric_checks": attempt_checks,
                "failed_kpis": [
                    metric
                    for metric, check in attempt_checks.items()
                    if not bool(check["passed"])
                ],
                "weighted_violation_score": best_attempt_row.get(
                    "weighted_violation_score"
                ),
                "warning": (
                    "All fine-tuned candidates failed the complete verifier. "
                    + (
                        "The best checkpoint improved the operator priority gaps and "
                        "was selected for the next dynamic run; the intent remains unsatisfied."
                        if selected_row is best_attempt_row
                        else "This best measured attempt was not selected for deployment."
                    )
                ),
            }
            write_json(
                output_dir / "best_attempt_policy_manifest.json",
                best_attempt_manifest,
            )
            write_json(output_dir / "operator_alert.json", best_attempt_manifest)

    # Candidate rows were appended immediately after each completed evaluation.
    # Finalization only refreshes the one-dataset audit; it never rebuilds one
    # JSONL file from another, which also removes the former Windows replace-lock
    # failure point.
    _, unified_dataset_audit = load_experiment_dataset(
        unified_dataset_path, intent
    )
    write_experiment_manifest(unified_dataset_path, unified_dataset_audit)
    write_json(output_dir / "experiment_dataset_audit.json", unified_dataset_audit)

    plots = make_comparison_plots(summary, intent, output_dir)
    final_report = {
        "schema_version": 3,
        "run_id": run_id,
        "status": status,
        "started_at_utc": started_at_utc,
        "completed_at_utc": utc_now(),
        "intent": intent,
        "adaptation_gate": adaptation_gate,
        "experiment_dataset": unified_dataset_audit,
        "retrieval": retrieval_info,
        "prior_dynamic_evidence": history_retrieval_info,
        "base_model": base_model_info,
        "llm": llm_info,
        "candidate_budget": candidate_budget,
        "validated_candidates": candidates,
        "candidates_evaluated": evaluated_candidates,
        "baseline_outcome": json_safe(dict(baseline_row)),
        "candidate_outcomes": [
            json_safe(dict(row))
            for row in summary_rows
            if row.get("kind") == "candidate"
        ],
        "best_candidate_outcome": (
            json_safe(dict(best_candidate_row)) if best_candidate_row is not None else None
        ),
        "selected_outcome": json_safe(dict(selected_row)),
        "selection_improved": selection_improved,
        "selected_policy": selected_manifest,
        "best_attempt_policy": best_attempt_manifest,
        "feasibility_analysis": json_safe(feasibility_analysis) if feasibility_analysis else None,
        "decision_explanation": decision,
        "output_files": {
            "comparison_csv": str(output_dir / "policy_comparison.csv"),
            "episode_csv": str(output_dir / "all_evaluation_episodes.csv"),
            "plots": [str(path) for path in plots],
            "experiment_dataset": str(unified_dataset_path),
        },
    }
    write_json(output_dir / "final_report.json", final_report)
    atomic_write_text(
        output_dir / "final_report.md", markdown_report(final_report, summary)
    )
    write_json(
        status_path,
        {
            "status": status,
            "run_id": run_id,
            "selected_policy": str(selected_policy),
            "operator_intent_satisfied": bool(selected_row["accepted"]),
            "qwen_invoked": bool(adaptation_gate.get("qwen_invoked", False)),
            "candidates_evaluated": evaluated_candidates,
            "completed_at_utc": utc_now(),
        },
    )

    print("\n=== FINAL OUTCOME ===")
    print("Status:", status)
    print("Selected policy:", selected_policy)
    print("Selected label:", selected_row["label"])
    print("Operator intent satisfied:", bool(selected_row["accepted"]))
    print("Qwen invoked:", bool(adaptation_gate.get("qwen_invoked", False)))
    print("Candidates evaluated:", evaluated_candidates)
    print("Final report:", output_dir / "final_report.md")
    print("Plots:", output_dir / "plots")
    print(
        "Experiment dataset:",
        unified_dataset_path,
        f"({unified_dataset_audit['total_records']} rows)",
    )
    if best_attempt_manifest is not None:
        print("\n=== OPERATOR ALERT: ALL FINE-TUNED CANDIDATES FAILED ===")
        print("No candidate passed the complete verifier.")
        print(
            "Best available candidate:",
            best_attempt_manifest["label"],
        )
        print(
            "Chosen by operational validity, then KPI priority (highest -> lowest):",
            " -> ".join(
                best_attempt_manifest["operator_priority_highest_to_lowest"]
            ),
        )
        for metric, check in best_attempt_manifest["metric_checks"].items():
            comparison = ">=" if check["direction"] == "min" else "<="
            status_text = "PASS" if check["passed"] else "FAIL"
            print(
                f"- {metric}: {float(check['value']):.6g} "
                f"(required {comparison} {float(check['threshold']):.6g}) "
                f"[{status_text}]"
            )
        print("Best unsatisfied policy:", best_attempt_manifest["policy_copy"])
        if best_attempt_manifest["selected_for_next_run"]:
            print("Official selected_policy.zip is the improved checkpoint for the next dynamic run.")
        else:
            print("Official selected_policy.zip retains the incoming PPO fallback.")
        print("Operator alert file:", output_dir / "operator_alert.json")
    return 0


def main() -> int:
    global ACTIVE_OUTPUT_DIR
    args = parse_args()
    intent_path = _resolve_explicit(args.intent)
    assert intent_path is not None
    if not intent_path.exists():
        raise FileNotFoundError(f"Intent file not found: {intent_path}")
    intent = apply_overrides(load_intent(intent_path), args)
    output_dir = resolve_output_dir(args.output_dir, intent["name"])
    output_dir.mkdir(parents=True, exist_ok=True)
    ACTIVE_OUTPUT_DIR = output_dir
    run_id = output_dir.name
    resume = not args.no_resume
    started_at_utc = utc_now()
    status_path = output_dir / "run_status.json"
    write_json(
        status_path,
        {
            "status": "preparing",
            "run_id": run_id,
            "started_at_utc": started_at_utc,
            "command": " ".join(sys.argv),
        },
    )

    dataset_path = find_dataset(args.dataset)
    mirror_dataset_path = _resolve_explicit(args.mirror_dataset)
    if mirror_dataset_path is None:
        dynamic_runs_root = (PROJECT_ROOT / "intent_runs").resolve()
        try:
            relative_dataset = dataset_path.relative_to(dynamic_runs_root)
        except ValueError:
            relative_dataset = None
        if (
            relative_dataset is not None
            and len(relative_dataset.parts) >= 3
            and relative_dataset.parts[0].startswith("dynamic_")
            and relative_dataset.parts[-2:] == ("data", "experiments.jsonl")
        ):
            mirror_dataset_path = (
                PROJECT_ROOT / "data" / "experiments.jsonl"
            ).resolve()
    if mirror_dataset_path == dataset_path:
        mirror_dataset_path = None
    if mirror_dataset_path is not None and not mirror_dataset_path.exists():
        raise FileNotFoundError(
            f"Mirror experiment dataset not found: {mirror_dataset_path}"
        )
    base_model_path = find_base_model(args.base_model)
    for legacy_name, legacy_value in (
        ("--history", args.history),
        ("--unified-dataset", args.unified_dataset),
    ):
        legacy_path = _resolve_explicit(legacy_value)
        if legacy_path is not None and legacy_path != dataset_path:
            raise ValueError(
                f"{legacy_name} can no longer point to a second dataset. "
                f"Use the one --dataset path: {dataset_path}"
            )
    # Compatibility aliases used by the report/finalizer. They intentionally
    # resolve to the exact same authoritative JSONL file.
    history_path = dataset_path
    unified_dataset_path = dataset_path

    mirror_dataset_audit: dict[str, Any] = {
        "enabled": mirror_dataset_path is not None,
        "dataset": str(mirror_dataset_path) if mirror_dataset_path else None,
    }
    if mirror_dataset_path is not None:
        mirror_dataset_audit.update(
            mirror_missing_experiments(dataset_path, mirror_dataset_path)
        )
        _, startup_mirror_audit = load_experiment_dataset(
            mirror_dataset_path, intent
        )
        write_experiment_manifest(mirror_dataset_path, startup_mirror_audit)
        mirror_dataset_audit["startup_dataset_audit"] = startup_mirror_audit
        write_json(output_dir / "mirror_dataset_audit.json", mirror_dataset_audit)

    unified, dataset_audit = load_experiment_dataset(dataset_path, intent)
    unified_dataset_audit = dict(dataset_audit)
    write_experiment_manifest(dataset_path, dataset_audit)
    clean = unified[
        unified["record_type"].astype(str).eq("static_reward_grid")
    ].copy()
    retrieved, retrieval_info = retrieve_similar_rows(unified, intent)
    prior_adaptations, history_retrieval_info = retrieve_adaptation_history(
        unified, intent, limit=1000
    )
    eligible_prior_adaptations = [
        item
        for item in prior_adaptations
        if str(item.get("run_mode")) == "operational"
    ]
    history_retrieval_info = dict(history_retrieval_info)
    history_retrieval_info["eligible_operational_records"] = len(
        eligible_prior_adaptations
    )
    write_json(output_dir / "resolved_intent.json", intent)
    write_json(output_dir / "dataset_audit.json", dataset_audit)
    write_json(
        output_dir / "experiment_dataset_audit.json", unified_dataset_audit
    )
    write_json(output_dir / "retrieval_info.json", retrieval_info)
    write_dataframe(output_dir / "retrieved_historical_rows.csv", retrieved)
    write_json(
        output_dir / "retrieved_dynamic_evidence.json",
        {"audit": history_retrieval_info, "records": prior_adaptations},
    )

    from intent_adaptation.ppo_runtime import inspect_base_model

    base_model_info = inspect_base_model(
        base_model_path,
        device=str(intent["fine_tuning"]["device"]),
        intent=intent,
    )
    write_json(output_dir / "base_model_info.json", base_model_info)

    print("\n=== INPUT VALIDATION ===")
    print("Experiment dataset:", dataset_path)
    print(
        "Dataset rows:",
        dataset_audit["total_records"],
        f"({dataset_audit['static_records']} historical + "
        f"{dataset_audit['dynamic_evaluation_records']} generated)",
    )
    print(
        f"Exact {intent['load']['num_ues']} UE / "
        f"{intent['load']['num_sensors']} sensor evidence rows:",
        dataset_audit["exact_target_rows"],
        f"({dataset_audit['exact_target_static_rows']} historical + "
        f"{dataset_audit['exact_target_dynamic_rows']} generated)",
    )


    if args.preflight:
        llm_info = inspect_qwen(
            OllamaClient(args.ollama_url), args.ollama_model
        )
        llm_info["status"] = "verified_not_inferred"
        write_json(output_dir / "llm_model_info.json", llm_info)
        write_json(
            status_path,
            {
                "status": "preflight_completed",
                "run_id": run_id,
                "dataset": dataset_audit,
                "experiment_dataset": unified_dataset_audit,
                "base_model": base_model_info,
                "llm": llm_info,
                "completed_at_utc": utc_now(),
            },
        )
        print(
            "Qwen:",
            llm_info["selected_model"],
            "| parameters:",
            llm_info.get("parameter_size_reported"),
        )
        print("Preflight completed; no PPO evaluation or training was run.")
        return 0

    write_json(
        status_path,
        {
            "status": "evaluating_unchanged_base",
            "run_id": run_id,
            "updated_at_utc": utc_now(),
        },
    )
    base_eta = float(intent["base_reward"]["eta"])
    base_c2 = float(intent["base_reward"]["c2"])
    baseline_episodes, baseline_aggregate = load_or_evaluate(
        output_prefix=output_dir / "baseline",
        model_path=base_model_path,
        eta=base_eta,
        c2=base_c2,
        intent=intent,
        resume=resume,
        show_progress=bool(args.progress_bar),
        progress_label="Base PPO evaluation",
    )
    baseline_verification = verify_result(
        baseline_aggregate, baseline_episodes, intent, is_baseline=True
    )
    write_json(output_dir / "baseline_verification.json", baseline_verification)
    baseline_row = row_from_result(
        kind="baseline",
        label="General PPO",
        evaluation_order=0,
        eta=base_eta,
        c2=base_c2,
        aggregate=baseline_aggregate,
        verification=baseline_verification,
        model_path=base_model_path,
    )
    summary_rows: list[dict[str, Any]] = [baseline_row]
    baseline_episode_copy = baseline_episodes.copy()
    baseline_episode_copy.insert(0, "policy_label", "General PPO")
    baseline_episode_copy.insert(0, "evaluation_order", 0)
    episode_frames = [baseline_episode_copy]

    print("\n=== UNCHANGED GENERAL PPO ===")
    print(
        f"completion={baseline_aggregate['job_completion_rate']:.4f}, "
        f"throughput={baseline_aggregate['throughput_jobs_per_step']:.3f} jobs/step, "
        f"AoRI={baseline_aggregate['mean_aori']:.3f} steps, "
        f"AoSI={baseline_aggregate['mean_aosi']:.3f} steps"
    )
    print("Intent satisfied:", baseline_verification["accepted"])
    if baseline_verification["rejection_reasons"]:
        for reason in baseline_verification["rejection_reasons"]:
            print("-", reason)

    configured_force = bool(
        intent["selection"].get(
            "evaluate_candidates_if_baseline_satisfies", False
        )
    )
    forced = bool(args.force_adaptation or args.smoke_test or configured_force)
    candidate_budget = int(intent["candidate_budget"])
    no_llm = {
        "status": "not_invoked",
        "selected_model": None,
        "reason": None,
    }

    if args.baseline_only:
        no_llm["reason"] = "--baseline-only was requested"
        status = (
            "baseline_only_intent_satisfied"
            if baseline_verification["accepted"]
            else "baseline_only_intent_not_satisfied"
        )
        decision = (
            "Only the unchanged general PPO was evaluated. Ollama/Qwen was not "
            "contacted because --baseline-only was explicitly requested."
        )
        return finalize_run(
            output_dir=output_dir,
            status_path=status_path,
            run_id=run_id,
            status=status,
            started_at_utc=started_at_utc,
            intent=intent,
            dataset_audit=dataset_audit,
            retrieval_info=retrieval_info,
            history_retrieval_info=history_retrieval_info,
            base_model_info=base_model_info,
            llm_info=no_llm,
            candidate_budget=candidate_budget,
            candidates=[],
            evaluated_candidates=0,
            summary_rows=summary_rows,
            episode_frames=episode_frames,
            selected_row=baseline_row,
            selected_source=base_model_path,
            decision=decision,
            history_path=history_path,
            static_frame=clean,
            unified_dataset_path=unified_dataset_path,
            unified_dataset_audit=unified_dataset_audit,
            adaptation_gate={
                "baseline_satisfied": bool(baseline_verification["accepted"]),
                "forced": False,
                "qwen_invoked": False,
                "reason": "baseline_only",
            },
        )

    if baseline_verification["accepted"] and not forced:
        no_llm["reason"] = "all operator targets passed"
        decision = (
            "The unchanged general PPO satisfied every aggregate KPI target and "
            "the four aggregate operator KPI targets. The event gate therefore "
            "stopped the outer loop before any Ollama/Qwen request."
        )
        return finalize_run(
            output_dir=output_dir,
            status_path=status_path,
            run_id=run_id,
            status="baseline_satisfied_no_adaptation",
            started_at_utc=started_at_utc,
            intent=intent,
            dataset_audit=dataset_audit,
            retrieval_info=retrieval_info,
            history_retrieval_info=history_retrieval_info,
            base_model_info=base_model_info,
            llm_info=no_llm,
            candidate_budget=candidate_budget,
            candidates=[],
            evaluated_candidates=0,
            summary_rows=summary_rows,
            episode_frames=episode_frames,
            selected_row=baseline_row,
            selected_source=base_model_path,
            decision=decision,
            history_path=history_path,
            static_frame=clean,
            unified_dataset_path=unified_dataset_path,
            unified_dataset_audit=unified_dataset_audit,
            adaptation_gate={
                "baseline_satisfied": True,
                "forced": False,
                "qwen_invoked": False,
                "reason": "baseline_passed_all_targets",
            },
        )

    print("\n=== DATASET EVIDENCE RETRIEVAL ===")
    exact_rows = int(dataset_audit["exact_target_rows"])
    if exact_rows > 0:
        print(
            f"Found {exact_rows} exact-load rows. Python prioritizes these "
            "records when ranking evidence for eta/C2 selection."
        )
    else:
        print(
            "No exact-load rows found. Python retrieved "
            f"{len(retrieved)} closest rows by UE/sensor distance for Qwen analysis."
        )
    print("Retrieved evidence saved to:", output_dir / "retrieved_historical_rows.csv")
    print(
        "Operator KPI priority (highest -> lowest):",
        " -> ".join(operator_priority_order(intent)),
    )
    print("Base PPO:", base_model_path)
    print("Base PPO timesteps:", base_model_info["ppo_num_timesteps"])

    gate_reason = (
        "force_adaptation_experiment"
        if baseline_verification["accepted"]
        else "baseline_failed_operator_targets"
    )
    print("\n=== ADAPTATION GATE OPEN ===")
    print("Reason:", gate_reason)
    run_mode = (
        "smoke_test"
        if args.smoke_test
        else "forced_comparison"
        if forced
        else "operational"
    )

    client: OllamaClient | None = None
    initial_llm_error: Exception | None = None
    try:
        client = OllamaClient(args.ollama_url)
        llm_info = inspect_qwen(client, args.ollama_model)
        llm_info["status"] = "invoked"
        llm_info["proposal_mode"] = "full_neighborhood_evidence_then_qwen_choice"
        llm_info["calls_completed"] = 0
    except Exception as exc:
        initial_llm_error = exc
        if not args.allow_deterministic_fallback:
            raise
        client = None
        llm_info = {
            "status": "unavailable_deterministic_fallback",
            "selected_model": None,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "proposal_mode": "full_neighborhood_evidence_then_qwen_choice",
            "calls_completed": 0,
        }

    write_json(output_dir / "llm_model_info.json", llm_info)
    print("Qwen status:", llm_info["status"])
    if llm_info.get("selected_model"):
        print(
            "Qwen model:",
            llm_info["selected_model"],
            "| parameters:",
            llm_info.get("parameter_size_reported"),
        )
    if initial_llm_error is not None:
        print(
            "Qwen inspection failed; using explicit deterministic fallback:",
            initial_llm_error,
        )

    accepted_row: dict[str, Any] | None = None
    accepted_model: Path | None = None
    evaluated_candidates = 0
    candidates: list[dict[str, Any]] = []
    qwen_round_traces: list[dict[str, Any]] = []
    current_attempts: list[dict[str, Any]] = []
    candidate_models: dict[str, Path] = {}
    dynamic_recovery_enabled = bool(
        intent.get("selection", {}).get("use_best_candidate_after_failure", False)
    ) and not bool(baseline_verification["accepted"])
    retained_row: dict[str, Any] = baseline_row
    retained_model: Path = base_model_path
    excluded_candidates: list[dict[str, Any]] = [
        {"eta": item["eta"], "c2": item["c2"]}
        for item in eligible_prior_adaptations
        if item.get("eta") is not None and item.get("c2") is not None
    ]
    qwen_round_dir = output_dir / "qwen_rounds"
    qwen_round_dir.mkdir(parents=True, exist_ok=True)
    pending_candidates: list[dict[str, Any]] = []

    for rank in range(1, candidate_budget + 1):
        candidate_shortlist, shortlist_info = build_candidate_shortlist(
            unified,
            intent,
            retained_row if dynamic_recovery_enabled else baseline_aggregate,
            excluded_candidates=excluded_candidates,
        )
        qwen_evidence, qwen_evidence_info = build_qwen_evidence(unified, intent)
        round_prefix = qwen_round_dir / f"round_{rank:02d}"
        shortlist_csv = round_prefix.with_name(
            round_prefix.name + "_candidate_shortlist.csv"
        )
        shortlist_json = round_prefix.with_name(
            round_prefix.name + "_candidate_shortlist.json"
        )
        write_dataframe(shortlist_csv, candidate_shortlist)
        write_json(
            shortlist_json,
            {
                "audit": shortlist_info,
                "candidates": json_safe(
                    candidate_shortlist.to_dict(orient="records")
                ),
            },
        )
        evidence_csv = round_prefix.with_name(
            round_prefix.name + "_qwen_full_evidence.csv"
        )
        evidence_json = round_prefix.with_name(
            round_prefix.name + "_qwen_full_evidence.json"
        )
        write_dataframe(evidence_csv, qwen_evidence)
        write_json(
            evidence_json,
            {
                "audit": qwen_evidence_info,
                "rows": json_safe(qwen_evidence.to_dict(orient="records")),
            },
        )
        write_dataframe(output_dir / "qwen_full_evidence_latest.csv", qwen_evidence)
        write_json(
            output_dir / "qwen_full_evidence_latest.json",
            {
                "round": rank,
                "audit": qwen_evidence_info,
                "rows": json_safe(qwen_evidence.to_dict(orient="records")),
            },
        )
        write_dataframe(output_dir / "candidate_shortlist_latest.csv", candidate_shortlist)
        write_json(
            output_dir / "candidate_shortlist_latest.json",
            {
                "round": rank,
                "audit": shortlist_info,
                "candidates": json_safe(
                    candidate_shortlist.to_dict(orient="records")
                ),
            },
        )
        if pending_candidates:
            round_candidates = [pending_candidates.pop(0)]
            round_trace = {
                "proposal_source": "previous_qwen_batch",
                "validated_candidates": round_candidates,
                "attempts": [],
            }
            round_error = None
        else:
            prompt = build_llm_prompt(
                intent,
                retrieved,
                retained_row if dynamic_recovery_enabled else baseline_aggregate,
                candidate_budget - rank + 1,
                candidate_shortlist=candidate_shortlist,
                shortlist_info=shortlist_info,
                qwen_evidence=qwen_evidence,
                qwen_evidence_info=qwen_evidence_info,
                prior_adaptations=eligible_prior_adaptations[:20],
                current_attempts=current_attempts,
                excluded_candidates=excluded_candidates,
                round_number=rank,
                total_candidate_budget=candidate_budget,
            )
            atomic_write_text(
                round_prefix.with_name(round_prefix.name + "_prompt.txt"),
                prompt + "\n",
            )
            if rank == 1:
                atomic_write_text(output_dir / "qwen_prompt.txt", prompt + "\n")

            print(f"\n=== QWEN REWARD SELECTION {rank}/{candidate_budget} ===")
            round_error: Exception | None = None
            fallback_records, fallback_diversity = prefer_eta_diversity_after_stall(
                candidate_shortlist.to_dict(orient="records"),
                current_attempts,
                float(intent.get("retrieval", {}).get("qwen_stalled_eta_delta", 0.10)),
            )
            fallback_shortlist = (
                pd.DataFrame(fallback_records)
                if fallback_records
                else candidate_shortlist
            )
            if client is not None:
                try:
                    round_candidates, round_trace = propose_candidates(
                        client=client,
                        model_info=llm_info,
                        prompt=prompt,
                        intent=intent,
                        candidate_budget=candidate_budget - rank + 1,
                        retrieved=retrieved,
                        allow_deterministic_fallback=bool(
                            args.allow_deterministic_fallback
                        ),
                        excluded_candidates=excluded_candidates,
                        candidate_shortlist=candidate_shortlist,
                        qwen_evidence=qwen_evidence,
                        attempt_feedback=current_attempts,
                    )
                    llm_info["calls_completed"] = int(
                        llm_info.get("calls_completed", 0)
                    ) + max(1, len(round_trace.get("attempts", [])))
                except Exception as exc:
                    round_error = exc
                    if not args.allow_deterministic_fallback:
                        error_trace = getattr(exc, "trace", None)
                        if isinstance(error_trace, Mapping):
                            persisted_trace = dict(error_trace)
                            persisted_trace["round"] = rank
                            persisted_trace["fatal_error_type"] = type(exc).__name__
                            persisted_trace["fatal_error"] = str(exc)
                            persisted_trace["attempt_feedback_before_round"] = json_safe(
                                current_attempts
                            )
                            write_json(
                                round_prefix.with_name(
                                    round_prefix.name + "_trace.json"
                                ),
                                persisted_trace,
                            )
                            write_json(
                                output_dir / "qwen_trace.json",
                                {
                                    "proposal_mode": (
                                        "full_neighborhood_evidence_then_qwen_choice"
                                    ),
                                    "rounds": qwen_round_traces + [persisted_trace],
                                    "attempt_results": current_attempts,
                                    "fatal_error": str(exc),
                                    "generated_at_utc": utc_now(),
                                },
                            )
                        raise
                    round_candidates = deterministic_candidates(
                        fallback_shortlist,
                        intent,
                        existing=[],
                        candidate_budget=candidate_budget - rank + 1,
                        excluded_candidates=excluded_candidates,
                    )
                    round_trace = {
                        "qwen_invocation_failed": True,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                        "validated_candidates": round_candidates,
                        "deterministic_fallback_allowed": True,
                        "stalled_candidate_diversity": fallback_diversity,
                        "generated_at_utc": utc_now(),
                    }
            else:
                round_candidates = deterministic_candidates(
                    fallback_shortlist,
                    intent,
                    existing=[],
                    candidate_budget=candidate_budget - rank + 1,
                    excluded_candidates=excluded_candidates,
                )
                round_trace = {
                    "qwen_invocation_failed": True,
                    "error_type": (
                        type(initial_llm_error).__name__
                        if initial_llm_error is not None
                        else "QwenUnavailable"
                    ),
                    "error": str(initial_llm_error or "Qwen unavailable"),
                    "validated_candidates": round_candidates,
                    "deterministic_fallback_allowed": True,
                    "stalled_candidate_diversity": fallback_diversity,
                    "generated_at_utc": utc_now(),
                }

            pending_candidates.extend(
                {**dict(item), "proposal_source_round": rank}
                for item in round_candidates[1:]
            )
        if not round_candidates:
            raise RuntimeError(
                f"No safe unique candidate was available for feedback round {rank}."
            )
        candidate = dict(round_candidates[0])
        candidate["rank"] = rank
        candidate["qwen_round"] = candidate.get("proposal_source_round", rank)
        candidates.append(candidate)
        excluded_candidates.append({"eta": candidate["eta"], "c2": candidate["c2"]})
        round_trace = dict(round_trace)
        round_trace["round"] = rank
        round_trace["selected_candidate_for_evaluation"] = candidate
        round_trace["attempt_feedback_before_round"] = json_safe(current_attempts)
        if round_error is not None:
            round_trace["fallback_error"] = str(round_error)
        qwen_round_traces.append(round_trace)
        write_json(
            round_prefix.with_name(round_prefix.name + "_trace.json"), round_trace
        )
        write_json(
            round_prefix.with_name(round_prefix.name + "_candidate.json"), candidate
        )
        write_json(
            output_dir / "qwen_trace.json",
            {
                "proposal_mode": "full_neighborhood_evidence_then_qwen_choice",
                "rounds": qwen_round_traces,
                "generated_at_utc": utc_now(),
            },
        )
        write_json(output_dir / "validated_candidates.json", candidates)
        write_json(output_dir / "llm_model_info.json", llm_info)

        print(f"\n=== QWEN FEEDBACK ROUND {rank}/{candidate_budget} ===")
        print(
            f"Proposed eta={candidate['eta']}, C2={candidate['c2']} "
            f"[{candidate['source']}]"
        )

        if args.prepare_only:
            decision = (
                "The unchanged PPO was evaluated and the first candidate of the "
                "sequential feedback loop was prepared. No PPO copy was fine-tuned "
                "because --prepare-only was requested."
            )
            return finalize_run(
                output_dir=output_dir,
                status_path=status_path,
                run_id=run_id,
                status="first_candidate_prepared_no_fine_tuning",
                started_at_utc=started_at_utc,
                intent=intent,
                dataset_audit=dataset_audit,
                retrieval_info=retrieval_info,
                history_retrieval_info=history_retrieval_info,
                base_model_info=base_model_info,
                llm_info=llm_info,
                candidate_budget=candidate_budget,
                candidates=candidates,
                evaluated_candidates=0,
                summary_rows=summary_rows,
                episode_frames=episode_frames,
                selected_row=baseline_row,
                selected_source=base_model_path,
                decision=decision,
                history_path=history_path,
                static_frame=clean,
                unified_dataset_path=unified_dataset_path,
                unified_dataset_audit=unified_dataset_audit,
                adaptation_gate={
                    "baseline_satisfied": bool(
                        baseline_verification["accepted"]
                    ),
                    "forced": forced,
                    "qwen_invoked": llm_info["status"] == "invoked",
                    "reason": gate_reason,
                },
            )

        eta = float(candidate["eta"])
        c2 = float(candidate["c2"])
        candidate_dir = (
            output_dir
            / "candidates"
            / f"{rank:02d}_eta{reward_tag(eta)}_c2{reward_tag(c2)}"
        )
        write_json(
            status_path,
            {
                "status": "fine_tuning_candidate",
                "run_id": run_id,
                "candidate_rank": rank,
                "eta": eta,
                "c2": c2,
                "updated_at_utc": utc_now(),
            },
        )
        print(
            f"\n=== CANDIDATE {rank}/{candidate_budget}: "
            f"eta={eta}, C2={c2} ==="
        )
        from intent_adaptation.ppo_runtime import fine_tune_candidate

        training_source_model = base_model_path
        training_source_row = baseline_row
        fine_tune_metadata = fine_tune_candidate(
            base_model_path=training_source_model,
            candidate=candidate,
            intent=intent,
            candidate_dir=candidate_dir,
            start_method=args.start_method,
            progress_bar=bool(args.progress_bar),
            resume=resume,
            checkpoint_anchor_metrics=training_source_row,
        )
        adapted_model = Path(fine_tune_metadata["adapted_model_path"])
        candidate_episodes, candidate_aggregate = load_or_evaluate(
            output_prefix=candidate_dir / "evaluation",
            model_path=adapted_model,
            eta=eta,
            c2=c2,
            intent=intent,
            resume=resume,
            show_progress=bool(args.progress_bar),
            progress_label=f"Candidate {rank} evaluation",
        )
        verification = verify_result(
            candidate_aggregate,
            candidate_episodes,
            intent,
            baseline=baseline_aggregate,
        )
        write_json(candidate_dir / "verification.json", verification)
        write_json(
            candidate_dir / "candidate_result.json",
            {
                "candidate": candidate,
                "fine_tuning": fine_tune_metadata,
                "evaluation": candidate_aggregate,
                "verification": verification,
            },
        )

        label = candidate_label(rank, eta, c2)
        row = row_from_result(
            kind="candidate",
            label=label,
            evaluation_order=rank,
            eta=eta,
            c2=c2,
            aggregate=candidate_aggregate,
            verification=verification,
            model_path=adapted_model,
            candidate=candidate,
            fine_tuning=fine_tune_metadata,
        )
        improvement_report = priority_gap_improvement(row, training_source_row, intent)
        selection_improvement = priority_gap_improvement(row, retained_row, intent)
        promoted_for_next_candidate = bool(
            dynamic_recovery_enabled and selection_improvement["improved"]
        )
        row["training_source_label"] = training_source_row.get("label")
        row["training_source_model_path"] = str(training_source_model)
        row["improves_training_source"] = bool(improvement_report["improved"])
        row["retained_for_next_candidate"] = promoted_for_next_candidate
        row["recovery_selection_rule"] = selection_improvement["selection_rule"]
        write_json(candidate_dir / "recovery_improvement.json", improvement_report)
        summary_rows.append(row)
        episode_copy = candidate_episodes.copy()
        episode_copy.insert(0, "policy_label", label)
        episode_copy.insert(0, "evaluation_order", rank)
        episode_frames.append(episode_copy)
        evaluated_candidates += 1

        evaluation_id = (
            f"{run_id}:candidate:{rank}:"
            f"{candidate_aggregate['model_sha256'][:16]}"
        )
        row["evaluation_id"] = evaluation_id
        row["qwen_round"] = candidate["qwen_round"]
        candidate_models[evaluation_id] = adapted_model
        experiment_record = candidate_experiment_record(
            evaluation_id=evaluation_id,
            run_id=run_id,
            run_mode=run_mode,
            intent=intent,
            candidate=candidate,
            fine_tuning=fine_tune_metadata,
            evaluation=candidate_aggregate,
            verification=verification,
            base_model_info=base_model_info,
            llm_info=llm_info,
            dataset_source_sha256=unified_dataset_audit["source_sha256"],
        )
        dataset_appended = False
        mirror_dataset_appended = False
        if run_mode != "smoke_test":
            dataset_appended = append_experiment(
                unified_dataset_path, experiment_record
            )
            if mirror_dataset_path is not None:
                mirror_dataset_appended = append_experiment(
                    mirror_dataset_path, experiment_record
                )
                _, latest_mirror_audit = load_experiment_dataset(
                    mirror_dataset_path, intent
                )
                write_experiment_manifest(
                    mirror_dataset_path, latest_mirror_audit
                )
                mirror_dataset_audit.update(
                    {
                        "latest_record_id": experiment_record["record_id"],
                        "latest_record_appended": mirror_dataset_appended,
                        "latest_dataset_audit": latest_mirror_audit,
                    }
                )
                write_json(
                    output_dir / "mirror_dataset_audit.json",
                    mirror_dataset_audit,
                )
            unified, unified_dataset_audit = load_experiment_dataset(
                unified_dataset_path, intent
            )
            write_experiment_manifest(
                unified_dataset_path, unified_dataset_audit
            )
        retrieved, retrieval_info = retrieve_similar_rows(unified, intent)
        row["experiment_dataset_appended"] = dataset_appended
        row["mirror_experiment_dataset_appended"] = mirror_dataset_appended
        write_json(
            output_dir / "experiment_dataset_audit.json",
            unified_dataset_audit,
        )
        write_json(output_dir / "retrieval_info.json", retrieval_info)
        write_dataframe(output_dir / "retrieved_historical_rows.csv", retrieved)
        feedback = {
            "round": rank,
            "eta": eta,
            "c2": c2,
            "job_completion_rate": candidate_aggregate["job_completion_rate"],
            "throughput_jobs_per_step": candidate_aggregate[
                "throughput_jobs_per_step"
            ],
            "mean_aori": candidate_aggregate["mean_aori"],
            "mean_aosi": candidate_aggregate["mean_aosi"],
            "accepted": bool(verification["accepted"]),
            "weighted_violation_score": verification[
                "weighted_violation_score"
            ],
            "improves_training_source": bool(improvement_report["improved"]),
            "retained_for_next_candidate": promoted_for_next_candidate,
            "training_source_label": training_source_row.get("label"),
            "mirror_experiment_dataset_appended": mirror_dataset_appended,
            "rejection_reasons": verification["rejection_reasons"],
        }
        current_attempts.append(feedback)
        write_json(
            round_prefix.with_name(round_prefix.name + "_result.json"), feedback
        )
        write_json(
            output_dir / "qwen_trace.json",
            {
                "proposal_mode": "full_neighborhood_evidence_then_qwen_choice",
                "rounds": qwen_round_traces,
                "attempt_results": current_attempts,
                "generated_at_utc": utc_now(),
            },
        )
        print(
            "Measured:",
            f"completion={candidate_aggregate['job_completion_rate']:.4f},",
            f"throughput={candidate_aggregate['throughput_jobs_per_step']:.3f} jobs/step,",
            f"AoRI={candidate_aggregate['mean_aori']:.3f},",
            f"AoSI={candidate_aggregate['mean_aosi']:.3f}",
        )
        print("Accepted:", verification["accepted"])
        if run_mode == "smoke_test":
            print("Experiment dataset: unchanged (smoke test)")
        else:
            print(
                "Experiment dataset:",
                "appended" if dataset_appended else "already contained this evaluation",
                f"({unified_dataset_audit['total_records']} rows)",
            )
            if mirror_dataset_path is not None:
                print(
                    "Main experiment dataset:",
                    (
                        "appended"
                        if mirror_dataset_appended
                        else "already contained this evaluation"
                    ),
                    f"({mirror_dataset_path})",
                )
        if promoted_for_next_candidate:
            retained_row = row
            retained_model = adapted_model
            print(
                "Best result updated: the operational-validity/priority selection key improved."
            )
        elif dynamic_recovery_enabled:
            print(
                "Best result unchanged: the candidate did not improve the operational-validity/priority selection key."
            )
        if verification["accepted"]:
            accepted_row = row
            accepted_model = adapted_model
            break

    best_attempt_row: dict[str, Any] | None = None
    best_attempt_source: Path | None = None
    if accepted_row is not None and accepted_model is not None:
        status = "operator_intent_satisfied_by_adapted_policy"
        selected_row = accepted_row
        selected_source = accepted_model
        if baseline_verification["accepted"]:
            decision = (
                f"{accepted_row['label']} was the first candidate to meet all "
                "four aggregate KPI targets. The "
                "forced-comparison loop stopped early."
            )
        else:
            decision = (
                f"{accepted_row['label']} was the first candidate to meet all "
                "four aggregate operator KPI targets. "
                "The operational adaptation loop stopped early."
            )
    else:
        selected_row = baseline_row
        selected_source = base_model_path
        best_attempt_row = best_measured_candidate(summary_rows, intent)
        if best_attempt_row is not None:
            best_attempt_source = candidate_models.get(
                str(best_attempt_row.get("evaluation_id"))
            )
        if dynamic_recovery_enabled and retained_row is not baseline_row:
            selected_row = retained_row
            selected_source = retained_model
        else:
            improving_row = best_improving_candidate(summary_rows, baseline_row, intent)
            if improving_row is not None:
                improving_source = candidate_models.get(
                    str(improving_row.get("evaluation_id"))
                )
                selected_row = select_failed_recovery(
                    baseline_row, improving_row, intent
                )
                if selected_row is improving_row and improving_source is not None:
                    selected_source = improving_source
        best_attempt_label = (
            str(best_attempt_row["label"]) if best_attempt_row else "none"
        )
        if selected_row is not baseline_row:
            status = "best_priority_checkpoint_selected_intent_not_satisfied"
            decision = (
                f"No candidate passed the complete verifier after {evaluated_candidates} "
                f"evaluation(s). {selected_row['label']} improved at least one "
                "operational-validity/priority selection key, "
                "so that retained checkpoint is selected for the next dynamic phase. "
                "A satisfied priority contributes zero gap; the next priority decides. "
                "The operator intent remains unsatisfied."
            )
        elif baseline_verification["accepted"]:
            status = "baseline_retained_after_forced_comparison"
            decision = (
                "The general PPO already satisfied the intent. No adapted copy "
                "also passed the improvement and regression guardrails, so the "
                f"base policy is retained. Best attempt: {best_attempt_label}."
            )
        else:
            status = "candidate_budget_exhausted_intent_not_satisfied"
            decision = (
                f"No candidate passed the complete verifier after "
                f"{evaluated_candidates} evaluation(s). No checkpoint improved the "
                "operational-validity/priority selection key, so "
                "the incoming PPO is kept as the fallback. The report explicitly "
                f"marks that the operator intent remains unsatisfied. Best measured "
                f"attempt: {best_attempt_label}."
            )

    feasibility_analysis = None
    if (
        evaluated_candidates > 0
        and not bool(selected_row["accepted"])
        and bool(intent.get("feasibility", {}).get("enabled", False))
    ):
        from intent_adaptation.feasibility import analyze_feasibility

        feasibility_analysis = analyze_feasibility(intent, selected_row, output_dir)
        if feasibility_analysis["feasible_allocation_found"]:
            decision += (
                " A legal fixed allocation met every target on the confirmation "
                "episodes; the PPO has not learned a satisfying allocation."
            )
        else:
            status = "operator_intent_infeasible_under_tested_resource_allocations"
            decision += (
                " Operator intent infeasible under current resource constraints "
                "for the tested fixed allocation grid. The selected PPO remains "
                "unaccepted; the allocation audit reports the best measured split "
                "and its distance from the PPO. A state-dependent policy may "
                "still outperform this grid."
            )

    return finalize_run(
        output_dir=output_dir,
        status_path=status_path,
        run_id=run_id,
        status=status,
        started_at_utc=started_at_utc,
        intent=intent,
        dataset_audit=dataset_audit,
        retrieval_info=retrieval_info,
        history_retrieval_info=history_retrieval_info,
        base_model_info=base_model_info,
        llm_info=llm_info,
        candidate_budget=candidate_budget,
        candidates=candidates,
        evaluated_candidates=evaluated_candidates,
        summary_rows=summary_rows,
        episode_frames=episode_frames,
        selected_row=selected_row,
        selected_source=selected_source,
        decision=decision,
        history_path=history_path,
        static_frame=clean,
        unified_dataset_path=unified_dataset_path,
        unified_dataset_audit=unified_dataset_audit,
        best_attempt_row=best_attempt_row,
        best_attempt_source=best_attempt_source,
        feasibility_analysis=feasibility_analysis,
        adaptation_gate={
            "baseline_satisfied": bool(baseline_verification["accepted"]),
            "forced": forced,
            "qwen_invoked": llm_info["status"] == "invoked",
            "reason": gate_reason,
        },
    )


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except Exception as exc:
        traceback.print_exc()
        try:
            failed_args = parse_args()
            failed_intent_path = _resolve_explicit(failed_args.intent)
            failed_name = "intent"
            if failed_intent_path and failed_intent_path.exists():
                failed_name = json.loads(
                    failed_intent_path.read_text(encoding="utf-8")
                ).get("name", "intent")
            failed_output = ACTIVE_OUTPUT_DIR or resolve_output_dir(
                failed_args.output_dir, failed_name
            )
            failed_output.mkdir(parents=True, exist_ok=True)
            write_json(
                failed_output / "run_status.json",
                {
                    "status": "failed",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                    "failed_at_utc": utc_now(),
                },
            )
        except Exception:
            pass
        raise

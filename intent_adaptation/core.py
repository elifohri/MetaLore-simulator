from __future__ import annotations

import hashlib
import json
import math
import os
import re
import stat
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd


STATIC_REQUIRED_COLUMNS = [
    "num_ues",
    "num_sensors",
    "eta",
    "c2",
    "job_completion_rate",
    "throughput_jobs_per_step",
    "mean_aori",
    "mean_aosi",
]

UNIFIED_SCHEMA_VERSION = 2

TARGET_SPECS = {
    "job_completion_rate": ("job_completion_rate_min", "min"),
    "throughput_jobs_per_step": ("throughput_jobs_per_step_min", "min"),
    "mean_aori": ("mean_aori_max", "max"),
    "mean_aosi": ("mean_aosi_max", "max"),
}
OPERATOR_PRIORITY_KPIS = (
    "job_completion_rate",
    "throughput_jobs_per_step",
    "mean_aori",
    "mean_aosi",
)


def normalize_operator_priority(value: Any) -> list[str]:
    """Return KPI priorities ordered from highest to lowest."""

    if isinstance(value, str):
        key = value.strip().lower()
        aliases = {
            "all_kpis": list(OPERATOR_PRIORITY_KPIS),
            "balanced": list(OPERATOR_PRIORITY_KPIS),
            "user_delay": ["mean_aori"],
            "sensor_freshness": ["mean_aosi"],
        }
        if key not in aliases:
            raise ValueError(
                "operator_priority must be 'all_kpis', a legacy priority, or "
                "an ordered vector containing the four KPI names"
            )
        return aliases[key]
    if not isinstance(value, Sequence) or isinstance(value, (bytes, bytearray)):
        raise ValueError("operator_priority must be a string or ordered KPI vector")
    priorities = [str(item).strip().lower() for item in value]
    if not priorities or len(priorities) > len(OPERATOR_PRIORITY_KPIS):
        raise ValueError("operator_priority vector must contain 1 to 4 KPIs")
    invalid = [item for item in priorities if item not in OPERATOR_PRIORITY_KPIS]
    if invalid:
        raise ValueError(f"Unknown operator_priority KPIs: {invalid}")
    if len(set(priorities)) != len(priorities):
        raise ValueError("operator_priority vector cannot contain duplicates")
    return priorities


class QwenCandidateError(RuntimeError):
    """Raised when Qwen cannot produce any candidate accepted by guardrails.

    The structured trace is attached so the orchestrator can persist the raw
    response and rejection reasons before terminating.
    """

    def __init__(self, message: str, trace: Mapping[str, Any]):
        super().__init__(message)
        self.trace = dict(trace)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def atomic_write_text(path: Path, text: str) -> None:
    """Atomically replace a text file, tolerating brief Windows file locks.

    Antivirus scanners, editor previews and indexers can momentarily open a
    JSONL file without delete sharing on Windows.  ``os.replace`` then raises
    ``PermissionError`` even though the file is writable.  Candidate results
    are already persisted in the append-only history, so retry the final view
    replacement for a bounded period instead of losing finalization.
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    if path.exists():
        try:
            path.chmod(path.stat().st_mode | stat.S_IWRITE)
        except OSError:
            # A retry below will still give the authoritative error if the
            # target cannot be replaced.
            pass
    attempts = 20
    for attempt in range(attempts):
        try:
            os.replace(temporary, path)
            return
        except PermissionError as exc:
            if attempt + 1 >= attempts:
                raise PermissionError(
                    f"Could not replace {path} after {attempts} attempts. "
                    "Close any editor, preview, spreadsheet or antivirus "
                    "scan holding the file, then run recover_failed_run.py."
                ) from exc
            time.sleep(min(0.25 * (attempt + 1), 1.0))


def write_json(path: Path, value: Any) -> None:
    atomic_write_text(
        path,
        json.dumps(json_safe(value), indent=2, sort_keys=True, ensure_ascii=False) + "\n",
    )


def write_dataframe(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def slugify(value: str) -> str:
    text = re.sub(r"[^a-zA-Z0-9]+", "_", value.strip().lower()).strip("_")
    return text or "intent"


def file_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            chunk = stream.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def load_intent(path: Path) -> dict[str, Any]:
    intent = json.loads(path.read_text(encoding="utf-8"))
    required_top = {
        "name",
        "description",
        "operator_priority",
        "base_station",
        "load",
        "targets",
        "metric_weights",
        "base_reward",
        "allowed_reward",
        "candidate_budget",
        "fine_tuning",
        "evaluation",
        "selection",
    }
    missing = sorted(required_top.difference(intent))
    if missing:
        raise ValueError(f"Intent file is missing fields: {missing}")

    intent["operator_priority"] = normalize_operator_priority(
        intent["operator_priority"]
    )
    operational_validity_metrics(intent)

    load = intent["load"]
    if int(load["num_ues"]) < 4 or int(load["num_sensors"]) < 4:
        raise ValueError("The dynamic PPO supports at least 4 UEs and 4 sensors.")

    base_station = intent["base_station"]
    if int(load["num_ues"]) > int(base_station["pool_max_ues"]):
        raise ValueError("Intent num_ues exceeds the simulator UE pool.")
    if int(load["num_sensors"]) > int(base_station["pool_max_sensors"]):
        raise ValueError("Intent num_sensors exceeds the simulator sensor pool.")

    targets = intent["targets"]
    missing_targets = sorted(
        threshold_name
        for threshold_name, _ in TARGET_SPECS.values()
        if threshold_name not in targets
    )
    if missing_targets:
        raise ValueError(f"Intent targets are missing: {missing_targets}")

    weights = intent["metric_weights"]
    needed_weights = {
        "job_completion_rate",
        "throughput_jobs_per_step",
        "mean_aori",
        "mean_aosi",
    }
    missing_weights = sorted(needed_weights.difference(weights))
    if missing_weights:
        raise ValueError(f"Intent metric_weights are missing: {missing_weights}")
    weight_sum = sum(float(weights[name]) for name in needed_weights)
    if not math.isclose(weight_sum, 1.0, rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError(f"metric_weights must sum to 1.0, found {weight_sum:.6f}")

    if int(intent["candidate_budget"]) < 1:
        raise ValueError("candidate_budget must be at least 1.")
    if int(intent["candidate_budget"]) > 5:
        raise ValueError("candidate_budget must be at most 5 for the final loop.")

    reward = intent["allowed_reward"]
    if float(reward["eta_min"]) >= float(reward["eta_max"]):
        raise ValueError("eta_min must be smaller than eta_max.")
    if float(reward["c2_min"]) >= float(reward["c2_max"]):
        raise ValueError("c2_min must be smaller than c2_max.")
    if float(reward["max_eta_delta_from_base"]) < 0.0:
        raise ValueError("max_eta_delta_from_base must be non-negative.")
    if float(reward["max_c2_delta_from_base"]) < 0.0:
        raise ValueError("max_c2_delta_from_base must be non-negative.")
    # Fail early if the absolute bounds and delta guardrails cannot overlap.
    effective_reward_bounds(intent)

    retrieval = intent.get("retrieval", {})
    if int(retrieval.get("candidate_shortlist_size", 10)) < 3:
        raise ValueError("retrieval.candidate_shortlist_size must be at least 3.")
    if int(retrieval.get("static_neighbors_per_pair", 5)) < 1:
        raise ValueError("retrieval.static_neighbors_per_pair must be at least 1.")
    if float(retrieval.get("static_load_bandwidth", 0.75)) <= 0.0:
        raise ValueError("retrieval.static_load_bandwidth must be positive.")
    if float(retrieval.get("dynamic_load_bandwidth", 0.35)) <= 0.0:
        raise ValueError("retrieval.dynamic_load_bandwidth must be positive.")
    if int(retrieval.get("qwen_repair_attempts", 3)) < 0:
        raise ValueError("retrieval.qwen_repair_attempts cannot be negative.")
    if int(retrieval.get("qwen_static_loads_for_llm", 2)) < 1:
        raise ValueError("retrieval.qwen_static_loads_for_llm must be at least 1.")
    if int(retrieval.get("qwen_dynamic_rows_for_llm", 20)) < 0:
        raise ValueError("retrieval.qwen_dynamic_rows_for_llm cannot be negative.")
    if float(retrieval.get("qwen_local_eta_delta", 0.10)) < 0.0:
        raise ValueError("retrieval.qwen_local_eta_delta cannot be negative.")
    if float(retrieval.get("qwen_local_c2_delta", 0.50)) < 0.0:
        raise ValueError("retrieval.qwen_local_c2_delta cannot be negative.")
    if float(retrieval.get("qwen_stalled_eta_delta", 0.10)) < 0.0:
        raise ValueError("retrieval.qwen_stalled_eta_delta cannot be negative.")

    evaluation = intent["evaluation"]
    if int(evaluation["episodes"]) < 1:
        raise ValueError("evaluation.episodes must be at least 1.")
    fine_tuning = intent["fine_tuning"]
    target_fraction = float(fine_tuning.get("target_phase_fraction", 1.0))
    if not 0.0 < target_fraction <= 1.0:
        raise ValueError("fine_tuning.target_phase_fraction must be in (0, 1].")
    if int(fine_tuning.get("checkpoint_every", 1)) < 1:
        raise ValueError("fine_tuning.checkpoint_every must be at least 1.")
    if int(
        fine_tuning.get("checkpoint_eval_episodes", evaluation["episodes"])
    ) < 1:
        raise ValueError(
            "fine_tuning.checkpoint_eval_episodes must be at least 1."
        )
    # Acceptance is based on the aggregate operator KPIs.  Keep accepting older
    # intent files that still contain minimum_episode_pass_rate, but do not turn
    # that reporting statistic into a second, hidden acceptance threshold.
    return intent


def _read_dataset(path: Path) -> pd.DataFrame:
    suffixes = [suffix.lower() for suffix in path.suffixes]
    if suffixes[-1:] == [".csv"]:
        return pd.read_csv(path)
    if suffixes[-1:] in ([".jsonl"], [".ndjson"]):
        rows: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                try:
                    value = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid JSONL at {path}:{line_number}: {exc}"
                    ) from exc
                if not isinstance(value, dict):
                    raise ValueError(
                        f"Expected one JSON object at {path}:{line_number}."
                    )
                rows.append(value)
        return pd.DataFrame(rows)
    if suffixes[-1:] == [".json"]:
        value = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(value, dict):
            for key in ("results", "rows", "data"):
                if isinstance(value.get(key), list):
                    value = value[key]
                    break
        if not isinstance(value, list):
            raise ValueError("JSON dataset must be a list or contain results/rows/data.")
        return pd.DataFrame(value)
    raise ValueError(
        f"Unsupported dataset format for {path.name}; use CSV, JSON, or JSONL."
    )


def _finite_float_or_none(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, float) and math.isnan(value):
        return False
    return str(value).strip().lower() in {"true", "1", "yes"}


def load_experiment_dataset(
    dataset_path: Path,
    intent: Mapping[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load and validate the one authoritative growing experiment dataset.

    ``data/experiments.jsonl`` contains both the original static reward-grid
    experiments and every completed operational/forced fine-tune evaluation.
    It is read directly and is never rebuilt from a second history dataset.
    """

    dataset_path = dataset_path.expanduser().resolve()
    if not dataset_path.exists():
        raise FileNotFoundError(f"Experiment dataset not found: {dataset_path}")
    raw = _read_dataset(dataset_path)
    original_rows = int(len(raw))
    missing = sorted(set(STATIC_REQUIRED_COLUMNS).difference(raw.columns))
    if missing:
        raise ValueError(
            f"Experiment dataset is missing required columns: {missing}"
        )

    frame = raw.copy()
    if "record_type" not in frame.columns:
        frame["record_type"] = "static_reward_grid"
    if "record_id" not in frame.columns:
        raise ValueError("Experiment dataset requires a unique record_id column.")
    for column in STATIC_REQUIRED_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    invalid_numeric = frame[STATIC_REQUIRED_COLUMNS].isna().any(axis=1)
    invalid_numeric_rows = int(invalid_numeric.sum())
    if invalid_numeric_rows:
        bad_ids = frame.loc[invalid_numeric, "record_id"].astype(str).head(5).tolist()
        raise ValueError(
            f"Experiment dataset contains {invalid_numeric_rows} rows with invalid "
            f"required numeric fields; examples: {bad_ids}"
        )

    allowed = intent["allowed_reward"]
    valid_ranges = (
        frame["eta"].between(
            float(allowed["eta_min"]), float(allowed["eta_max"]), inclusive="both"
        )
        & frame["c2"].between(
            float(allowed["c2_min"]), float(allowed["c2_max"]), inclusive="both"
        )
        & frame["job_completion_rate"].between(0.0, 1.0, inclusive="both")
        & (frame["throughput_jobs_per_step"] >= 0.0)
        & (frame["mean_aori"] >= 0.0)
        & (frame["mean_aosi"] >= 0.0)
    )
    invalid_range_rows = int((~valid_ranges).sum())
    if invalid_range_rows:
        bad_ids = frame.loc[~valid_ranges, "record_id"].astype(str).head(5).tolist()
        raise ValueError(
            f"Experiment dataset contains {invalid_range_rows} rows outside valid "
            f"metric/reward ranges; examples: {bad_ids}"
        )

    duplicated = frame["record_id"].astype(str).duplicated(keep=False)
    duplicate_record_ids = sorted(
        frame.loc[duplicated, "record_id"].astype(str).unique().tolist()
    )
    if duplicate_record_ids:
        raise ValueError(
            "Experiment dataset contains duplicate record_id values: "
            f"{duplicate_record_ids[:5]}"
        )

    frame["num_ues"] = frame["num_ues"].astype(int)
    frame["num_sensors"] = frame["num_sensors"].astype(int)
    if "run_mode" not in frame.columns:
        frame["run_mode"] = np.where(
            frame["record_type"].eq("static_reward_grid"),
            "static_grid",
            "operational",
        )
    if "eligible_for_retrieval" not in frame.columns:
        frame["eligible_for_retrieval"] = ~frame["run_mode"].eq("smoke_test")
    else:
        frame["eligible_for_retrieval"] = frame["eligible_for_retrieval"].map(
            _truthy
        )
    if "eligible_for_candidate_evidence" not in frame.columns:
        frame["eligible_for_candidate_evidence"] = ~frame["run_mode"].eq(
            "smoke_test"
        )
    else:
        frame["eligible_for_candidate_evidence"] = frame[
            "eligible_for_candidate_evidence"
        ].map(_truthy)

    target_u = int(intent["load"]["num_ues"])
    target_s = int(intent["load"]["num_sensors"])
    exact = (frame["num_ues"] == target_u) & (frame["num_sensors"] == target_s)
    static_mask = frame["record_type"].eq("static_reward_grid")
    dynamic_mask = frame["record_type"].eq("intent_fine_tune_evaluation")
    audit = {
        "schema_version": UNIFIED_SCHEMA_VERSION,
        "source_path": str(dataset_path),
        "source_sha256": file_sha256(dataset_path),
        "original_rows": original_rows,
        "clean_rows": int(len(frame)),
        "invalid_numeric_rows": invalid_numeric_rows,
        "invalid_range_rows": invalid_range_rows,
        "duplicate_record_ids": 0,
        "static_records": int(static_mask.sum()),
        "dynamic_evaluation_records": int(dynamic_mask.sum()),
        "historical_records": int(static_mask.sum()),
        "generated_records": int(dynamic_mask.sum()),
        "total_records": int(len(frame)),
        "eligible_for_retrieval_records": int(
            frame["eligible_for_retrieval"].map(_truthy).sum()
        ),
        "eligible_for_candidate_evidence_records": int(
            frame["eligible_for_candidate_evidence"].map(_truthy).sum()
        ),
        "exact_target_rows": int(exact.sum()),
        "exact_target_static_rows": int((exact & static_mask).sum()),
        "exact_target_dynamic_rows": int((exact & dynamic_mask).sum()),
        "exact_target_historical_rows": int((exact & static_mask).sum()),
        "exact_target_generated_rows": int((exact & dynamic_mask).sum()),
        "target_load": {"num_ues": target_u, "num_sensors": target_s},
        "record_type_counts": {
            str(key): int(value)
            for key, value in frame["record_type"].astype(str).value_counts().items()
        },
        "run_mode_counts": {
            str(key): int(value)
            for key, value in frame["run_mode"].fillna("unknown").astype(str).value_counts().items()
        },
        "loaded_at_utc": utc_now(),
    }
    return frame.reset_index(drop=True), audit


def write_experiment_manifest(
    dataset_path: Path,
    audit: Mapping[str, Any],
) -> Path:
    manifest_path = dataset_path.with_name(f"{dataset_path.stem}_manifest.json")
    manifest = dict(audit)
    resolved_dataset = dataset_path.expanduser().resolve()
    try:
        portable_dataset = str(resolved_dataset.relative_to(Path.cwd().resolve()))
    except ValueError:
        portable_dataset = str(resolved_dataset)
    manifest["source_path"] = portable_dataset
    manifest["authoritative_dataset"] = portable_dataset
    manifest["storage_model"] = "single_growing_jsonl"
    manifest["updated_at_utc"] = utc_now()
    write_json(manifest_path, manifest)
    return manifest_path


def candidate_experiment_record(
    *,
    evaluation_id: str,
    run_id: str,
    run_mode: str,
    intent: Mapping[str, Any],
    candidate: Mapping[str, Any],
    fine_tuning: Mapping[str, Any],
    evaluation: Mapping[str, Any],
    verification: Mapping[str, Any],
    base_model_info: Mapping[str, Any],
    llm_info: Mapping[str, Any],
    dataset_source_sha256: str,
) -> dict[str, Any]:
    """Flatten one completed candidate into the canonical JSONL schema."""

    rejection_reasons = verification.get("rejection_reasons", [])
    if not isinstance(rejection_reasons, list):
        rejection_reasons = [str(rejection_reasons)]
    accepted = bool(verification.get("accepted", False))
    model_path = fine_tuning.get("adapted_model_path") or evaluation.get("model_path")
    portable_model_path: str | None = None
    if model_path:
        resolved_model = Path(str(model_path)).expanduser().resolve()
        try:
            portable_model_path = str(resolved_model.relative_to(Path.cwd().resolve()))
        except ValueError:
            portable_model_path = str(resolved_model)
    return {
        "schema_version": UNIFIED_SCHEMA_VERSION,
        "record_id": str(evaluation_id),
        "record_type": "intent_fine_tune_evaluation",
        "experiment_source": "dynamic_fine_tune",
        "run_mode": str(run_mode),
        "status": str(fine_tuning.get("status") or "completed"),
        "eligible_for_retrieval": str(run_mode) != "smoke_test",
        "eligible_for_candidate_evidence": str(run_mode) != "smoke_test",
        "num_ues": int(evaluation.get("num_ues", intent["load"]["num_ues"])),
        "num_sensors": int(
            evaluation.get("num_sensors", intent["load"]["num_sensors"])
        ),
        "eta": float(candidate["eta"]),
        "c2": float(candidate["c2"]),
        "job_completion_rate": float(evaluation["job_completion_rate"]),
        "throughput_jobs_per_step": float(
            evaluation["throughput_jobs_per_step"]
        ),
        "mean_aori": float(evaluation["mean_aori"]),
        "mean_aosi": float(evaluation["mean_aosi"]),
        "action_bw_split": _finite_float_or_none(
            evaluation.get("mean_bw_split_to_ues")
        ),
        "action_comp_split": _finite_float_or_none(
            evaluation.get("mean_comp_split_to_ues")
        ),
        "action_bw_step_std": _finite_float_or_none(
            evaluation.get("bw_action_step_std")
        ),
        "action_comp_step_std": _finite_float_or_none(
            evaluation.get("comp_action_step_std")
        ),
        "action_bw_at_boundary_fraction": _finite_float_or_none(
            evaluation.get("bw_action_at_boundary_fraction")
        ),
        "action_comp_at_boundary_fraction": _finite_float_or_none(
            evaluation.get("comp_action_at_boundary_fraction")
        ),
        "mean_ue_pending_jobs": _finite_float_or_none(
            evaluation.get("mean_ue_pending_jobs")
        ),
        "mean_sensor_pending_jobs": _finite_float_or_none(
            evaluation.get("mean_sensor_pending_jobs")
        ),
        "jobs_generated": _finite_float_or_none(evaluation.get("jobs_generated")),
        "jobs_processed": _finite_float_or_none(evaluation.get("jobs_processed")),
        "total_reward": _finite_float_or_none(evaluation.get("total_reward")),
        "eval_episodes": _finite_float_or_none(evaluation.get("episodes")),
        "train_timesteps": _finite_float_or_none(
            fine_tuning.get("final_ppo_timesteps")
        ),
        "fine_tune_timesteps": _finite_float_or_none(
            fine_tuning.get("actual_added_timesteps")
        ),
        "evaluation_seed": _finite_float_or_none(
            evaluation.get("evaluation_seed")
        ),
        "episode_steps": _finite_float_or_none(evaluation.get("episode_steps")),
        "accepted": accepted,
        "aggregate_targets_satisfied": bool(
            verification.get("aggregate_targets_satisfied", False)
        ),
        # The first accepted candidate is selected immediately because the loop
        # stops at that point. Failed candidates remain negative evidence.
        "selected": accepted,
        "best_attempt": False,
        "weighted_violation_score": _finite_float_or_none(
            verification.get("weighted_violation_score")
        ),
        "rejection_reasons": [str(reason) for reason in rejection_reasons],
        "run_id": str(run_id),
        "evaluation_id": str(evaluation_id),
        "candidate_rank": int(candidate.get("rank", 0)),
        "qwen_round": int(candidate.get("qwen_round", candidate.get("rank", 0))),
        "candidate_id": candidate.get("candidate_id"),
        "candidate_source": candidate.get("source"),
        "candidate_reason": candidate.get("reason"),
        "ranker_score": _finite_float_or_none(candidate.get("ranker_score")),
        "llm_model": llm_info.get("selected_model"),
        "base_model_sha256": base_model_info.get("sha256"),
        "model_path": portable_model_path,
        "model_sha256": evaluation.get("model_sha256")
        or fine_tuning.get("adapted_model_sha256"),
        "operator_priority": intent.get("operator_priority"),
        "operator_targets": json_safe(intent.get("targets", {})),
        "fine_tuning_protocol": {
            "requested_timesteps": fine_tuning.get("requested_fine_tune_timesteps"),
            "actual_added_timesteps": fine_tuning.get("actual_added_timesteps"),
            "num_envs": fine_tuning.get("effective_num_envs"),
            "episode_steps": fine_tuning.get("episode_steps"),
            "load_hold_steps": fine_tuning.get("load_hold_steps"),
            "seed": intent.get("fine_tuning", {}).get("seed"),
            "reward_shaping": json_safe(
                intent.get("fine_tuning", {}).get("reward_shaping", {})
            ),
            "delay_threshold": intent.get("targets", {}).get("mean_aori_max"),
            "checkpoint_selection_policy": fine_tuning.get(
                "checkpoint_selection_policy"
            ),
            "trainer_mode": fine_tuning.get("trainer_mode"),
        },
        "created_at_utc": utc_now(),
        "dataset_source_sha256": str(dataset_source_sha256),
    }


def append_experiment(
    dataset_path: Path,
    record: Mapping[str, Any],
) -> bool:
    """Append one complete experiment row idempotently with Windows retries."""

    dataset_path = dataset_path.expanduser().resolve()
    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    record_id = str(record.get("record_id") or record.get("evaluation_id") or "")
    if not record_id:
        raise ValueError("Experiment record requires record_id or evaluation_id.")
    if dataset_path.exists():
        with dataset_path.open("r", encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                try:
                    existing = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if str(existing.get("record_id") or existing.get("evaluation_id")) == record_id:
                    return False

    text = json.dumps(
        json_safe(dict(record)), sort_keys=True, ensure_ascii=False
    ) + "\n"
    attempts = 20
    for attempt in range(attempts):
        try:
            with dataset_path.open("a", encoding="utf-8") as stream:
                stream.write(text)
                stream.flush()
                os.fsync(stream.fileno())
            return True
        except PermissionError as exc:
            if attempt + 1 >= attempts:
                raise PermissionError(
                    f"Could not append to {dataset_path} after {attempts} attempts. "
                    "Close any editor, preview or spreadsheet holding the file. "
                    "The completed candidate remains recoverable in its run folder."
                ) from exc
            time.sleep(min(0.25 * (attempt + 1), 1.0))
    return False


def mirror_missing_experiments(
    source_path: Path,
    destination_path: Path,
) -> dict[str, Any]:
    """Copy missing JSONL experiment records by stable record ID."""

    source = source_path.expanduser().resolve()
    destination = destination_path.expanduser().resolve()
    if source == destination:
        return {
            "source": str(source),
            "destination": str(destination),
            "source_records": 0,
            "destination_records_before": 0,
            "appended_records": 0,
            "already_same_file": True,
        }
    if not source.exists():
        raise FileNotFoundError(f"Mirror source dataset not found: {source}")
    if not destination.exists():
        raise FileNotFoundError(
            f"Mirror destination dataset not found: {destination}"
        )

    destination_ids: set[str] = set()
    destination_records_before = 0
    with destination.open("r", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            destination_records_before += 1
            try:
                existing = json.loads(line)
            except json.JSONDecodeError:
                continue
            record_id = str(
                existing.get("record_id") or existing.get("evaluation_id") or ""
            )
            if record_id:
                destination_ids.add(record_id)

    source_records = 0
    appended_ids: list[str] = []
    with source.open("r", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            source_records += 1
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            record_id = str(
                record.get("record_id") or record.get("evaluation_id") or ""
            )
            if not record_id or record_id in destination_ids:
                continue
            if append_experiment(destination, record):
                appended_ids.append(record_id)
            destination_ids.add(record_id)

    return {
        "source": str(source),
        "destination": str(destination),
        "source_records": source_records,
        "destination_records_before": destination_records_before,
        "appended_records": len(appended_ids),
        "appended_record_ids": appended_ids,
        "already_same_file": False,
    }


def _normalized_violation(value: float, threshold: float, direction: str) -> float:
    denominator = max(abs(float(threshold)), 1e-9)
    if direction == "min":
        return max(0.0, float(threshold) - float(value)) / denominator
    return max(0.0, float(value) - float(threshold)) / denominator


def metric_checks(
    metrics: Mapping[str, Any],
    intent: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    checks: dict[str, dict[str, Any]] = {}
    targets = intent["targets"]
    for metric, (threshold_name, direction) in TARGET_SPECS.items():
        threshold = float(targets[threshold_name])
        value_raw = metrics.get(metric)
        try:
            value = float(value_raw)
        except (TypeError, ValueError):
            value = math.nan
        if not math.isfinite(value):
            passed = False
            violation = math.inf
        elif direction == "min":
            passed = value >= threshold
            violation = _normalized_violation(value, threshold, direction)
        else:
            passed = value <= threshold
            violation = _normalized_violation(value, threshold, direction)
        checks[metric] = {
            "value": value,
            "threshold": threshold,
            "direction": direction,
            "passed": bool(passed),
            "normalized_violation": violation,
        }
    return checks


def operator_priority_order(intent: Mapping[str, Any]) -> list[str]:
    """Order configured priorities first, followed by the other required KPIs."""

    priorities = normalize_operator_priority(intent.get("operator_priority", "all_kpis"))
    return priorities + [metric for metric in TARGET_SPECS if metric not in priorities]


def operator_priority_key(
    metrics: Mapping[str, Any],
    intent: Mapping[str, Any],
) -> tuple[float, ...]:
    """Unmet threshold gaps ordered from highest to lowest KPI priority.

    Lower tuples are better. Every satisfied KPI contributes zero, so extra
    performance beyond its threshold cannot outweigh progress on the next KPI.
    A failed KPI contributes its normalized distance to the required threshold;
    missing or nonfinite metrics contribute infinity. Unspecified required KPIs
    follow explicitly configured priorities, including legacy single-KPI modes.
    """

    checks = metric_checks(metrics, intent)
    return tuple(
        float(checks[metric]["normalized_violation"])
        for metric in operator_priority_order(intent)
    )


def operational_validity_metrics(intent: Mapping[str, Any]) -> list[str]:
    """Return the configured hard-gate KPIs evaluated before operator priority."""

    configured = intent.get("selection", {}).get(
        "operational_validity_metrics", ["job_completion_rate"]
    )
    if isinstance(configured, str):
        configured = [configured]
    if not isinstance(configured, Sequence) or isinstance(configured, (bytes, bytearray)):
        raise ValueError("selection.operational_validity_metrics must be a KPI list")
    metrics = [str(metric).strip().lower() for metric in configured]
    invalid = [metric for metric in metrics if metric not in TARGET_SPECS]
    if invalid:
        raise ValueError(f"Unknown operational-validity KPIs: {invalid}")
    if len(set(metrics)) != len(metrics):
        raise ValueError("operational-validity KPI list cannot contain duplicates")
    return metrics


def operational_validity_status(
    metrics: Mapping[str, Any], intent: Mapping[str, Any]
) -> dict[str, Any]:
    """Evaluate essential KPI targets without changing complete-intent acceptance."""

    checks = metric_checks(metrics, intent)
    gate_metrics = operational_validity_metrics(intent)
    gaps = tuple(
        float(checks[metric]["normalized_violation"]) for metric in gate_metrics
    )
    failed = [metric for metric in gate_metrics if not bool(checks[metric]["passed"])]
    return {
        "operationally_valid": not failed,
        "operational_validity_metrics": gate_metrics,
        "operational_validity_violation_vector": list(gaps),
        "operational_validity_failed_metrics": failed,
    }


def operator_selection_key(
    metrics: Mapping[str, Any], intent: Mapping[str, Any]
) -> tuple[float, ...]:
    """Rank validity first, then target-aware KPIs in configured priority order."""

    status = operational_validity_status(metrics, intent)
    validity_flag = 0.0 if status["operationally_valid"] else 1.0
    validity_gaps = tuple(status["operational_validity_violation_vector"])
    return (validity_flag, *validity_gaps, *operator_priority_key(metrics, intent))


def priority_gap_improvement(
    candidate: Mapping[str, Any],
    incumbent: Mapping[str, Any],
    intent: Mapping[str, Any],
    *,
    tolerance: float = 1e-12,
) -> dict[str, Any]:
    """Compare validity first, then target-aware operator priorities."""

    order = operator_priority_order(intent)
    gate_metrics = operational_validity_metrics(intent)
    candidate_priority_key = operator_priority_key(candidate, intent)
    incumbent_priority_key = operator_priority_key(incumbent, intent)
    candidate_key = operator_selection_key(candidate, intent)
    incumbent_key = operator_selection_key(incumbent, intent)
    candidate_status = operational_validity_status(candidate, intent)
    incumbent_status = operational_validity_status(incumbent, intent)
    finite = all(
        math.isfinite(value) for value in (*candidate_key, *incumbent_key)
    )

    improved_metrics: list[str] = []
    worsened_metrics: list[str] = []
    unchanged_metrics: list[str] = []
    deltas: list[float | None] = []
    for metric, candidate_gap, incumbent_gap in zip(
        order, candidate_priority_key, incumbent_priority_key
    ):
        if math.isfinite(candidate_gap) and math.isfinite(incumbent_gap):
            delta = float(candidate_gap - incumbent_gap)
            deltas.append(delta)
            if candidate_gap < incumbent_gap - tolerance:
                improved_metrics.append(metric)
            elif candidate_gap > incumbent_gap + tolerance:
                worsened_metrics.append(metric)
            else:
                unchanged_metrics.append(metric)
        else:
            deltas.append(None)

    selection_labels = (
        ["operational_validity"]
        + [f"operational_validity:{metric}" for metric in gate_metrics]
        + order
    )
    deciding_metric: str | None = None
    deciding_index: int | None = None
    priority_decision = "invalid" if not finite else "tie"
    if finite:
        for index, (label, candidate_value, incumbent_value) in enumerate(
            zip(selection_labels, candidate_key, incumbent_key)
        ):
            if candidate_value < incumbent_value - tolerance:
                deciding_metric = label
                deciding_index = index
                priority_decision = "improved"
                break
            if candidate_value > incumbent_value + tolerance:
                deciding_metric = label
                deciding_index = index
                priority_decision = "worse"
                break

    return {
        "operator_priority_highest_to_lowest": order,
        "operational_validity_metrics": gate_metrics,
        "candidate_operationally_valid": candidate_status["operationally_valid"],
        "incumbent_operationally_valid": incumbent_status["operationally_valid"],
        "candidate_operational_validity_failed_metrics": candidate_status[
            "operational_validity_failed_metrics"
        ],
        "incumbent_operational_validity_failed_metrics": incumbent_status[
            "operational_validity_failed_metrics"
        ],
        "candidate_priority_gaps": list(candidate_priority_key),
        "incumbent_priority_gaps": list(incumbent_priority_key),
        "candidate_operator_selection_key": list(candidate_key),
        "incumbent_operator_selection_key": list(incumbent_key),
        "priority_gap_deltas": deltas,
        "finite": bool(finite),
        "improved_metrics": improved_metrics,
        "worsened_metrics": worsened_metrics,
        "unchanged_metrics": unchanged_metrics,
        "has_improvement": bool(improved_metrics),
        "has_regression": bool(worsened_metrics),
        "priority_deciding_metric": deciding_metric,
        "priority_deciding_index": deciding_index,
        "priority_decision": priority_decision,
        "improved": bool(finite and priority_decision == "improved"),
        "selection_rule": (
            "operational_validity_then_lexicographic_normalized_unmet_threshold_gaps"
        ),
    }

def priority_gap_improves(
    candidate: Mapping[str, Any],
    incumbent: Mapping[str, Any],
    intent: Mapping[str, Any],
    *,
    tolerance: float = 1e-12,
) -> bool:
    """Return whether a policy improves the first different priority gap."""

    return bool(
        priority_gap_improvement(
            candidate, incumbent, intent, tolerance=tolerance
        )["improved"]
    )


def weighted_violation_score(
    metrics: Mapping[str, Any],
    intent: Mapping[str, Any],
) -> float:
    checks = metric_checks(metrics, intent)
    total = 0.0
    for metric, weight in intent["metric_weights"].items():
        violation = float(checks[metric]["normalized_violation"])
        if not math.isfinite(violation):
            return math.inf
        total += float(weight) * violation
    return float(total)


def retrieve_similar_rows(
    frame: pd.DataFrame,
    intent: Mapping[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    target_u = int(intent["load"]["num_ues"])
    target_s = int(intent["load"]["num_sensors"])
    work = frame.copy()
    records_before_eligibility_filter = int(len(work))
    if "eligible_for_retrieval" in work.columns:
        eligible = work["eligible_for_retrieval"].map(
            lambda value: value is True
            or str(value).strip().lower() in {"true", "1", "yes"}
        )
        work = work[eligible].copy()
    if work.empty:
        raise ValueError("No dataset records are eligible for retrieval.")
    work["load_distance"] = (
        (work["num_ues"] - target_u).abs() / 10.0
        + (work["num_sensors"] - target_s).abs() / 10.0
    )

    exact = work[np.isclose(work["load_distance"], 0.0)].copy()
    minimum_rows = int(intent["retrieval"].get("minimum_rows", 12))
    if len(exact) >= minimum_rows:
        pool = exact
        retrieval_mode = "exact_load"
        maximum_distance = 0.0
    else:
        distances = sorted(float(value) for value in work["load_distance"].unique())
        maximum_distance = distances[-1]
        pool = work.iloc[0:0].copy()
        for distance in distances:
            pool = work[work["load_distance"] <= distance + 1e-12].copy()
            maximum_distance = distance
            if len(pool) >= minimum_rows:
                break
        retrieval_mode = "bounded_nearest_loads"

    targets = intent["targets"]
    weights = intent["metric_weights"]
    pool["violation_completion"] = pool["job_completion_rate"].map(
        lambda value: _normalized_violation(
            float(value), float(targets["job_completion_rate_min"]), "min"
        )
    )
    pool["violation_throughput"] = pool["throughput_jobs_per_step"].map(
        lambda value: _normalized_violation(
            float(value), float(targets["throughput_jobs_per_step_min"]), "min"
        )
    )
    pool["violation_aori"] = pool["mean_aori"].map(
        lambda value: _normalized_violation(
            float(value), float(targets["mean_aori_max"]), "max"
        )
    )
    pool["violation_aosi"] = pool["mean_aosi"].map(
        lambda value: _normalized_violation(
            float(value), float(targets["mean_aosi_max"]), "max"
        )
    )
    pool["target_violation_score"] = (
        float(weights["job_completion_rate"]) * pool["violation_completion"]
        + float(weights["throughput_jobs_per_step"]) * pool["violation_throughput"]
        + float(weights["mean_aori"]) * pool["violation_aori"]
        + float(weights["mean_aosi"]) * pool["violation_aosi"]
        + 0.01 * pool["load_distance"]
    )

    def scale(series: pd.Series, higher_is_better: bool) -> pd.Series:
        values = pd.to_numeric(series, errors="coerce")
        lo = float(values.min())
        hi = float(values.max())
        if not math.isfinite(lo) or not math.isfinite(hi) or abs(hi - lo) < 1e-12:
            return pd.Series(0.0, index=series.index)
        if higher_is_better:
            return (hi - values) / (hi - lo)
        return (values - lo) / (hi - lo)

    pool["tie_break_score"] = (
        float(weights["job_completion_rate"]) * scale(pool["job_completion_rate"], True)
        + float(weights["throughput_jobs_per_step"])
        * scale(pool["throughput_jobs_per_step"], True)
        + float(weights["mean_aori"]) * scale(pool["mean_aori"], False)
        + float(weights["mean_aosi"]) * scale(pool["mean_aosi"], False)
    )
    pool["four_kpi_targets_satisfied"] = (
        (pool["job_completion_rate"] >= float(targets["job_completion_rate_min"]))
        & (
            pool["throughput_jobs_per_step"]
            >= float(targets["throughput_jobs_per_step_min"])
        )
        & (pool["mean_aori"] <= float(targets["mean_aori_max"]))
        & (pool["mean_aosi"] <= float(targets["mean_aosi_max"]))
    )
    pool = pool.sort_values(
        [
            "target_violation_score",
            "tie_break_score",
            "load_distance",
            "mean_aori",
            "mean_aosi",
        ],
        ascending=[True, True, True, True, True],
    ).reset_index(drop=True)
    pool.insert(0, "retrieval_rank", np.arange(1, len(pool) + 1))

    info = {
        "mode": retrieval_mode,
        "target_num_ues": target_u,
        "target_num_sensors": target_s,
        "records_before_eligibility_filter": records_before_eligibility_filter,
        "eligible_records": int(len(work)),
        "rows_considered": int(len(pool)),
        "maximum_load_distance": float(maximum_distance),
        "rows_satisfying_all_four_targets": int(
            pool["four_kpi_targets_satisfied"].sum()
        ),
        "record_type_counts": {
            str(key): int(value)
            for key, value in pool.get(
                "record_type", pd.Series(["unknown"] * len(pool))
            )
            .fillna("unknown")
            .astype(str)
            .value_counts()
            .items()
        },
    }
    return pool, info


def _preferred_reward_pair(
    intent: Mapping[str, Any],
    baseline_metrics: Mapping[str, Any],
) -> tuple[dict[str, float], str]:
    """Translate the highest currently relevant KPI priority into a reward move."""

    bounds = effective_reward_bounds(intent)
    base_eta = float(intent["base_reward"]["eta"])
    base_c2 = float(intent["base_reward"]["c2"])
    priorities = operator_priority_order(intent)
    checks = metric_checks(baseline_metrics, intent)
    failing = [metric for metric in priorities if not bool(checks[metric]["passed"])]
    active_metric = failing[0] if failing else priorities[0]

    if active_metric == "mean_aori":
        mode = "user_delay"
    elif active_metric == "mean_aosi":
        mode = "sensor_freshness"
    else:
        mode = "balanced"

    if mode == "user_delay":
        preferred_eta = bounds["eta_max"]
        preferred_c2 = bounds["c2_min"]
        reason = (
            f"{active_metric} is the highest-priority relevant KPI: relax the "
            "sensor-age tradeoff with high eta and apply the strongest allowed "
            "late-UE-job penalty C2."
        )
    elif mode == "sensor_freshness":
        preferred_eta = bounds["eta_min"]
        preferred_c2 = bounds["c2_max"]
        reason = (
            "mean_aosi is the highest-priority relevant KPI: make stale sensor "
            "data lose value quickly with low eta and keep C2 at its least "
            "aggressive allowed value."
        )
    else:
        preferred_eta = min(bounds["eta_max"], base_eta + 0.1)
        preferred_c2 = max(bounds["c2_min"], base_c2 - 1.0)
        reason = (
            f"{active_metric} is the highest-priority relevant KPI: apply a "
            "conservative balanced move because completion and throughput "
            "depend on both traffic classes."
        )

    return (
        {
            "eta": round(min(bounds["eta_max"], preferred_eta), 4),
            "c2": round(min(bounds["c2_max"], preferred_c2), 4),
        },
        reason,
    )

def _weighted_metric_prediction(
    rows: pd.DataFrame,
    distances: pd.Series,
    *,
    bandwidth: float,
) -> tuple[dict[str, float], float]:
    if rows.empty:
        return {}, 0.0
    distance_values = pd.to_numeric(distances, errors="coerce").to_numpy(dtype=float)
    weights = np.exp(-distance_values / max(float(bandwidth), 1e-9))
    total = float(weights.sum())
    if total <= 1e-12:
        return {}, 0.0
    weights = weights / total
    metrics = {
        metric: float(
            np.dot(
                pd.to_numeric(rows[metric], errors="coerce").to_numpy(dtype=float),
                weights,
            )
        )
        for metric in TARGET_SPECS
    }
    return metrics, total


def build_candidate_shortlist(
    frame: pd.DataFrame,
    intent: Mapping[str, Any],
    baseline_metrics: Mapping[str, Any],
    excluded_candidates: Sequence[Mapping[str, Any]] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Rank all empirical reward pairs before Qwen makes a bounded choice.

    The ranker deliberately separates the 100k static reward-grid protocol from
    copied-PPO fine-tuning evidence. Static rows provide a smooth prior;
    nearby dynamic rows provide high-value positive or negative evidence. A
    conservative distance-to-base term and reward-semantics term prevent a tiny
    model from jumping to extreme pairs merely because one static row ranks first.
    """

    target_u = int(intent["load"]["num_ues"])
    target_s = int(intent["load"]["num_sensors"])
    bounds = effective_reward_bounds(intent)
    base_eta = float(intent["base_reward"]["eta"])
    base_c2 = float(intent["base_reward"]["c2"])
    preferred, preferred_reason = _preferred_reward_pair(intent, baseline_metrics)
    priority_order = operator_priority_order(intent)
    baseline_checks = metric_checks(baseline_metrics, intent)
    failing_priorities = [
        metric
        for metric in priority_order
        if not bool(baseline_checks[metric]["passed"])
    ]
    active_priority = failing_priorities[0] if failing_priorities else priority_order[0]
    settings = intent.get("retrieval", {})
    shortlist_size = max(3, int(settings.get("candidate_shortlist_size", 10)))
    static_neighbors = max(1, int(settings.get("static_neighbors_per_pair", 5)))
    static_bandwidth = float(settings.get("static_load_bandwidth", 0.75))
    dynamic_bandwidth = float(settings.get("dynamic_load_bandwidth", 0.35))

    work = frame.copy()
    for column in STATIC_REQUIRED_COLUMNS:
        work[column] = pd.to_numeric(work[column], errors="coerce")
    work = work.dropna(subset=STATIC_REQUIRED_COLUMNS).copy()
    static = work[work["record_type"].astype(str).eq("static_reward_grid")].copy()
    if static.empty:
        raise ValueError(
            "The experiment dataset has no static reward-grid rows from which "
            "to build the candidate universe."
        )
    dynamic = work[
        work["record_type"].astype(str).eq("intent_fine_tune_evaluation")
    ].copy()
    if "run_mode" in dynamic.columns:
        dynamic = dynamic[
            ~dynamic["run_mode"].fillna("operational").astype(str).eq("smoke_test")
        ].copy()

    excluded_pairs: set[tuple[float, float]] = set()
    for item in excluded_candidates or []:
        try:
            excluded_pairs.add(
                (round(float(item.get("eta")), 4), round(float(item.get("c2")), 4))
            )
        except (AttributeError, TypeError, ValueError):
            continue
    base_pair = (round(base_eta, 4), round(base_c2, 4))

    eta_span = max(float(bounds["eta_max"] - bounds["eta_min"]), 1e-9)
    c2_span = max(float(bounds["c2_max"] - bounds["c2_min"]), 1e-9)
    pair_universe = sorted(
        {
            (round(float(row.eta), 4), round(float(row.c2), 4))
            for row in static[["eta", "c2"]].itertuples(index=False)
            if bounds["eta_min"] <= float(row.eta) <= bounds["eta_max"]
            and bounds["c2_min"] <= float(row.c2) <= bounds["c2_max"]
        }
    )
    scored: list[dict[str, Any]] = []
    for eta, c2 in pair_universe:
        pair = (eta, c2)
        if pair == base_pair or pair in excluded_pairs:
            continue

        static_pair = static[
            np.isclose(static["eta"], eta) & np.isclose(static["c2"], c2)
        ].copy()
        static_pair["candidate_load_distance"] = (
            (static_pair["num_ues"] - target_u).abs() / 10.0
            + (static_pair["num_sensors"] - target_s).abs() / 10.0
        )
        static_nearest = static_pair.sort_values(
            ["candidate_load_distance", "num_ues", "num_sensors"]
        ).head(static_neighbors)
        static_prediction, _ = _weighted_metric_prediction(
            static_nearest,
            static_nearest["candidate_load_distance"],
            bandwidth=static_bandwidth,
        )
        if not static_prediction:
            continue
        static_violation = weighted_violation_score(static_prediction, intent)

        dynamic_pair = dynamic[
            np.isclose(dynamic["eta"], eta) & np.isclose(dynamic["c2"], c2)
        ].copy()
        dynamic_prediction: dict[str, float] = {}
        dynamic_violation = 0.0
        dynamic_local_weight = 0.0
        dynamic_nearest_distance: float | None = None
        if not dynamic_pair.empty:
            dynamic_pair["candidate_load_distance"] = (
                (dynamic_pair["num_ues"] - target_u).abs() / 10.0
                + (dynamic_pair["num_sensors"] - target_s).abs() / 10.0
            )
            dynamic_nearest_distance = float(
                dynamic_pair["candidate_load_distance"].min()
            )
            distance_values = dynamic_pair["candidate_load_distance"].to_numpy(
                dtype=float
            )
            protocol_weight = np.where(
                dynamic_pair.get(
                    "run_mode", pd.Series("operational", index=dynamic_pair.index)
                )
                .fillna("operational")
                .astype(str)
                .eq("operational"),
                1.0,
                0.5,
            )
            local_weights = np.exp(
                -np.square(distance_values / max(dynamic_bandwidth, 1e-9))
            ) * protocol_weight
            dynamic_local_weight = float(local_weights.sum())
            if dynamic_local_weight > 1e-12:
                normalized = local_weights / dynamic_local_weight
                dynamic_prediction = {
                    metric: float(
                        np.dot(
                            pd.to_numeric(
                                dynamic_pair[metric], errors="coerce"
                            ).to_numpy(dtype=float),
                            normalized,
                        )
                    )
                    for metric in TARGET_SPECS
                }
                dynamic_violation = weighted_violation_score(
                    dynamic_prediction, intent
                )

        dynamic_reliability = min(1.0, dynamic_local_weight)
        dynamic_local_penalty = min(dynamic_violation, 3.0) * dynamic_reliability
        base_distance = (
            abs(eta - base_eta) / eta_span + abs(c2 - base_c2) / c2_span
        ) / 2.0
        preferred_distance = (
            abs(eta - preferred["eta"]) / eta_span
            + abs(c2 - preferred["c2"]) / c2_span
        ) / 2.0
        if active_priority == "mean_aori":
            priority_direction_match = (
                eta >= base_eta - 1e-12 and c2 < base_c2 - 1e-12
            )
        elif active_priority == "mean_aosi":
            priority_direction_match = (
                eta < base_eta - 1e-12 and c2 >= base_c2 - 1e-12
            )
        else:
            priority_direction_match = True
        nearest_static_distance = float(
            static_nearest["candidate_load_distance"].min()
        )
        novelty_bonus = 0.006 * (1.0 - dynamic_reliability)
        ranker_score = (
            static_violation
            + 0.05 * base_distance
            + 0.08 * preferred_distance
            + 0.20 * dynamic_local_penalty
            + 0.005 * min(nearest_static_distance, 3.0)
            - novelty_bonus
        )

        priority_prediction = dict(static_prediction)
        if dynamic_prediction:
            blend = min(0.8, dynamic_reliability)
            priority_prediction = {
                metric: (1.0 - blend) * static_prediction[metric]
                + blend * dynamic_prediction[metric]
                for metric in TARGET_SPECS
            }
        strict_priority_values = operator_priority_key(priority_prediction, intent)
        selection_values = operator_selection_key(priority_prediction, intent)
        validity = operational_validity_status(priority_prediction, intent)
        row: dict[str, Any] = {
            "eta": eta,
            "c2": c2,
            "ranker_score": float(ranker_score),
            "static_target_violation": float(static_violation),
            "base_reward_distance": float(base_distance),
            "priority_reward_distance": float(preferred_distance),
            "priority_direction_match": bool(priority_direction_match),
            "dynamic_local_penalty": float(dynamic_local_penalty),
            "static_support_rows": int(len(static_pair)),
            "static_neighbors_used": int(len(static_nearest)),
            "nearest_static_load_distance": nearest_static_distance,
            "dynamic_observations": int(len(dynamic_pair)),
            "dynamic_local_weight": float(dynamic_local_weight),
            "nearest_dynamic_load_distance": dynamic_nearest_distance,
            "predicted_job_completion_rate": static_prediction[
                "job_completion_rate"
            ],
            "predicted_throughput_jobs_per_step": static_prediction[
                "throughput_jobs_per_step"
            ],
            "predicted_mean_aori": static_prediction["mean_aori"],
            "predicted_mean_aosi": static_prediction["mean_aosi"],
            "predicted_operationally_valid": bool(validity["operationally_valid"]),
            "predicted_operational_validity_failed_metrics": ";".join(
                validity["operational_validity_failed_metrics"]
            ),
            **{
                f"operator_selection_{index:02d}": float(value)
                for index, value in enumerate(selection_values)
            },
            **{
                f"strict_priority_{index + 1:02d}_{metric}": float(value)
                for index, (metric, value) in enumerate(
                    zip(priority_order, strict_priority_values)
                )
            },
            "static_prediction_meets_targets": math.isclose(
                static_violation, 0.0, abs_tol=1e-12
            ),
        }
        for metric in TARGET_SPECS:
            row[f"nearby_dynamic_{metric}"] = dynamic_prediction.get(metric)
        scored.append(row)

    if not scored:
        raise ValueError(
            "No safe, unique reward pair remains after applying guardrails and "
            "excluding previously evaluated candidates."
        )
    priority_columns = [
        f"strict_priority_{index + 1:02d}_{metric}"
        for index, metric in enumerate(priority_order)
    ]
    selection_columns = [
        f"operator_selection_{index:02d}"
        for index in range(len(operator_selection_key(baseline_metrics, intent)))
    ]
    ranked = pd.DataFrame(scored).sort_values(
        selection_columns
        + [
            "priority_direction_match",
            "ranker_score",
            "priority_reward_distance",
            "base_reward_distance",
            "static_target_violation",
            "eta",
            "c2",
        ],
        ascending=[True] * len(selection_columns)
        + [False, True, True, True, True, False, False],
    ).reset_index(drop=True)
    ranked["overall_violation_score"] = ranked["ranker_score"]
    ranked["ranker_score"] = np.arange(1, len(ranked) + 1, dtype=float)
    ranked.insert(0, "ranker_rank", np.arange(1, len(ranked) + 1))
    ranked.insert(
        0,
        "candidate_id",
        [f"P{rank:02d}" for rank in range(1, len(ranked) + 1)],
    )
    shortlist = ranked.head(shortlist_size).copy().reset_index(drop=True)
    predicted_feasible = int(ranked["static_prediction_meets_targets"].sum())
    info = {
        "selection_mode": "operational_validity_then_threshold_operator_priority_ranker_then_qwen",
        "priority_value_semantics": "operational_validity_gate_then_normalized_unmet_threshold_gaps",
        "operator_priority_highest_to_lowest": priority_order,
        "target_load": {"num_ues": target_u, "num_sensors": target_s},
        "reward_pair_universe": int(len(pair_universe)),
        "excluded_reward_pairs": [
            {"eta": eta, "c2": c2} for eta, c2 in sorted(excluded_pairs)
        ],
        "remaining_ranked_pairs": int(len(ranked)),
        "shortlist_size": int(len(shortlist)),
        "preferred_reward_pair": preferred,
        "preferred_reward_reason": preferred_reason,
        "active_unsatisfied_priority": active_priority,
        "static_protocol": "100k independent reward-grid prior",
        "dynamic_protocol": "copied general PPO fine-tuning evidence; historical rows may use different training budgets",
        "static_predictions_meeting_all_targets": predicted_feasible,
        "feasibility_warning": (
            None
            if predicted_feasible
            else "No reward pair is predicted by the static neighborhood to meet all current targets simultaneously; candidates are exploratory and simulator evaluation remains authoritative."
        ),
        "ranker_formula": {
            "static_target_violation": 1.0,
            "base_reward_distance": 0.05,
            "priority_reward_distance": 0.08,
            "nearby_dynamic_failure_or_success": 0.20,
            "nearest_static_load_uncertainty": 0.005,
            "novelty_bonus_max": -0.006,
        },
        "created_at_utc": utc_now(),
    }
    return shortlist, info


def retrieve_adaptation_history(
    history_path: Path | pd.DataFrame,
    intent: Mapping[str, Any],
    limit: int = 10,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if isinstance(history_path, pd.DataFrame):
        dataset_frame = history_path.copy()
        source_name = "in_memory_single_experiment_dataset"
        exists = True
    else:
        resolved = history_path.expanduser().resolve()
        dataset_frame = _read_dataset(resolved) if resolved.exists() else pd.DataFrame()
        source_name = str(resolved)
        exists = resolved.exists()
    audit = {
        "path": source_name,
        "exists": exists,
        "total_records": int(len(dataset_frame)),
        "invalid_json_lines": 0,
        "matching_load_records": 0,
        "returned_records": 0,
        "acceptance_semantics": "recomputed_against_current_targets",
    }
    if not exists or dataset_frame.empty:
        return [], audit

    target_u = int(intent["load"]["num_ues"])
    target_s = int(intent["load"]["num_sensors"])
    rows: list[dict[str, Any]] = []
    candidates = dataset_frame[
        dataset_frame.get("record_type", pd.Series(index=dataset_frame.index, dtype=object))
        .fillna("")
        .astype(str)
        .eq("intent_fine_tune_evaluation")
    ].copy()
    for record in candidates.to_dict(orient="records"):
        try:
            same_load = (
                int(record.get("num_ues")) == target_u
                and int(record.get("num_sensors")) == target_s
            )
            eta = float(record.get("eta"))
            c2 = float(record.get("c2"))
        except (TypeError, ValueError):
            continue
        if not same_load:
            continue
        metrics = {
            "job_completion_rate": _compact_float(
                record.get("job_completion_rate")
            ),
            "throughput_jobs_per_step": _compact_float(
                record.get("throughput_jobs_per_step")
            ),
            "mean_aori": _compact_float(record.get("mean_aori")),
            "mean_aosi": _compact_float(record.get("mean_aosi")),
        }
        current_checks = metric_checks(metrics, intent)
        current_accepted = all(
            bool(check["passed"]) for check in current_checks.values()
        )
        current_violation = weighted_violation_score(metrics, intent)
        rows.append(
            {
                "evaluation_id": record.get("evaluation_id")
                or record.get("record_id"),
                "run_id": record.get("run_id"),
                "run_mode": str(record.get("run_mode") or "operational"),
                "created_at_utc": record.get("created_at_utc"),
                "eta": eta,
                "c2": c2,
                # Historical acceptance belongs to the targets used by that
                # run. Candidate feedback must use the current operator target.
                "accepted": bool(current_accepted),
                "accepted_at_evaluation": _truthy(record.get("accepted")),
                "weighted_violation_score": float(current_violation),
                "weighted_violation_score_at_evaluation": _compact_float(
                    record.get("weighted_violation_score")
                ),
                **metrics,
                "candidate_source": record.get("candidate_source"),
            }
        )

    audit["matching_load_records"] = len(rows)
    rows.sort(
        key=lambda row: (
            0 if row["accepted"] else 1,
            (
                float(row["weighted_violation_score"])
                if row["weighted_violation_score"] is not None
                else math.inf
            ),
            str(row.get("created_at_utc") or ""),
        )
    )
    selected = rows[: max(0, int(limit))]
    audit["returned_records"] = len(selected)
    return selected, audit


class OllamaClient:
    def __init__(self, base_url: str, timeout_seconds: int = 300):
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = int(timeout_seconds)

    def _request(
        self,
        method: str,
        endpoint: str,
        payload: Mapping[str, Any] | None = None,
        timeout_seconds: int | None = None,
    ) -> Any:
        data = None
        headers: dict[str, str] = {}
        if payload is not None:
            data = json.dumps(json_safe(payload)).encode("utf-8")
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(
            self.base_url + endpoint,
            data=data,
            headers=headers,
            method=method,
        )
        try:
            with urllib.request.urlopen(
                request,
                timeout=timeout_seconds or self.timeout_seconds,
            ) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"Cannot reach Ollama at {self.base_url}. Start Ollama and retry. "
                f"Original error: {exc}"
            ) from exc

    def version(self) -> dict[str, Any]:
        value = self._request("GET", "/api/version", timeout_seconds=20)
        return value if isinstance(value, dict) else {"raw": value}

    def models(self) -> list[dict[str, Any]]:
        value = self._request("GET", "/api/tags", timeout_seconds=20)
        models = value.get("models", []) if isinstance(value, dict) else []
        return [model for model in models if isinstance(model, dict)]

    def show(self, model: str) -> dict[str, Any]:
        value = self._request(
            "POST", "/api/show", {"model": model}, timeout_seconds=60
        )
        return value if isinstance(value, dict) else {"raw": value}

    def chat(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        value = self._request("POST", "/api/chat", payload)
        if not isinstance(value, dict):
            raise RuntimeError("Ollama returned a non-object chat response.")
        return value


def _parameter_billions(model: Mapping[str, Any]) -> float | None:
    details = model.get("details") if isinstance(model.get("details"), Mapping) else {}
    parameter_text = str(details.get("parameter_size", ""))
    match = re.search(r"(\d+(?:\.\d+)?)\s*[bB]", parameter_text)
    if match:
        return float(match.group(1))
    name = str(model.get("name") or model.get("model") or "")
    match = re.search(r"(?:^|[:_-])(\d+(?:\.\d+)?)\s*[bB](?:$|[_-])", name)
    if match:
        return float(match.group(1))
    return None


def inspect_qwen(
    client: OllamaClient,
    requested_model: str,
) -> dict[str, Any]:
    ollama_version = client.version()
    installed = client.models()
    qwen_models = []
    for model in installed:
        details = model.get("details") if isinstance(model.get("details"), Mapping) else {}
        searchable = " ".join(
            [
                str(model.get("name", "")),
                str(model.get("model", "")),
                str(details.get("family", "")),
                " ".join(str(value) for value in details.get("families", []) or []),
            ]
        ).lower()
        if "qwen" in searchable:
            qwen_models.append(model)

    installed_names = [
        str(model.get("name") or model.get("model"))
        for model in installed
        if model.get("name") or model.get("model")
    ]
    if requested_model != "auto":
        matching = [
            model
            for model in installed
            if requested_model
            in {str(model.get("name", "")), str(model.get("model", ""))}
        ]
        if not matching:
            raise RuntimeError(
                f"Ollama model '{requested_model}' is not installed. "
                f"Installed models: {installed_names}"
            )
        selected = matching[0]
        searchable = json.dumps(selected).lower()
        if "qwen" not in searchable:
            raise RuntimeError(
                f"Selected model '{requested_model}' is not identified as Qwen."
            )
    else:
        if not qwen_models:
            raise RuntimeError(
                "No installed Qwen model was found in Ollama. "
                f"Installed models: {installed_names}"
            )

        def rank(model: Mapping[str, Any]) -> tuple[float, int, str]:
            billions = _parameter_billions(model)
            distance_from_3b = abs(billions - 3.0) if billions is not None else 999.0
            name = str(model.get("name") or model.get("model") or "")
            instruct_penalty = 0 if "instruct" in name.lower() else 1
            return distance_from_3b, instruct_penalty, name

        selected = sorted(qwen_models, key=rank)[0]

    selected_name = str(selected.get("name") or selected.get("model"))
    shown = client.show(selected_name)
    details = shown.get("details") if isinstance(shown.get("details"), Mapping) else {}
    if not details:
        details = (
            selected.get("details")
            if isinstance(selected.get("details"), Mapping)
            else {}
        )
    merged_for_size = {"name": selected_name, "details": details}
    parameter_billions = _parameter_billions(merged_for_size)
    info = {
        "ollama_version": ollama_version.get("version"),
        "selected_model": selected_name,
        "digest": selected.get("digest"),
        "modified_at": selected.get("modified_at"),
        "size_bytes": selected.get("size"),
        "format": details.get("format"),
        "family": details.get("family"),
        "families": details.get("families"),
        "parameter_size_reported": details.get("parameter_size"),
        "parameter_billions_parsed": parameter_billions,
        "quantization_level": details.get("quantization_level"),
        "capabilities": shown.get("capabilities"),
        "model_info": shown.get("model_info"),
        "installed_qwen_models": [
            str(model.get("name") or model.get("model")) for model in qwen_models
        ],
        "verified_at_utc": utc_now(),
    }
    return info


def _compact_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return round(number, 6) if math.isfinite(number) else None


def effective_reward_bounds(intent: Mapping[str, Any]) -> dict[str, float]:
    """Return the actual candidate bounds after base-delta guardrails.

    ``allowed_reward`` contains both absolute limits and maximum movement from
    the unchanged PPO reward.  Qwen must see the intersection, because values
    inside the absolute range can still be rejected by the delta rule.
    """

    allowed = intent["allowed_reward"]
    base = intent["base_reward"]
    base_eta = float(base["eta"])
    base_c2 = float(base["c2"])
    eta_delta = float(allowed["max_eta_delta_from_base"])
    c2_delta = float(allowed["max_c2_delta_from_base"])
    bounds = {
        "eta_min": round(
            max(float(allowed["eta_min"]), base_eta - eta_delta), 12
        ),
        "eta_max": round(
            min(float(allowed["eta_max"]), base_eta + eta_delta), 12
        ),
        "c2_min": round(
            max(float(allowed["c2_min"]), base_c2 - c2_delta), 12
        ),
        "c2_max": round(
            min(float(allowed["c2_max"]), base_c2 + c2_delta), 12
        ),
    }
    if bounds["eta_min"] > bounds["eta_max"] or bounds["c2_min"] > bounds["c2_max"]:
        raise ValueError(
            "Reward guardrails leave no valid candidate region after applying "
            "the maximum deltas from the base reward."
        )
    return bounds


def build_qwen_evidence(
    retrieved: pd.DataFrame,
    intent: Mapping[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Prepare full nearby empirical rows for Qwen without reducing them to top-K KPIs.

    The retrieval stage already bounds the neighborhood around the requested load.
    This helper keeps *complete reward-grid rows* for a configurable number of the
    nearest static load configurations, plus nearby dynamic fine-tuning rows.  It
    therefore exposes all observed eta/C2 choices at those neighboring loads while
    keeping the prompt small enough for the local 4B model.
    """

    if retrieved.empty:
        return retrieved.copy(), {
            "rows": 0,
            "static_rows": 0,
            "dynamic_rows": 0,
            "static_loads": [],
            "observed_eta_values": [],
            "observed_c2_values": [],
        }

    target_u = int(intent["load"]["num_ues"])
    target_s = int(intent["load"]["num_sensors"])
    settings = intent.get("retrieval", {})
    static_load_limit = max(1, int(settings.get("qwen_static_loads_for_llm", 2)))
    dynamic_row_limit = max(0, int(settings.get("qwen_dynamic_rows_for_llm", 20)))

    work = retrieved.copy()
    eligibility_column = (
        "eligible_for_candidate_evidence"
        if "eligible_for_candidate_evidence" in work.columns
        else "eligible_for_retrieval"
        if "eligible_for_retrieval" in work.columns
        else None
    )
    if eligibility_column is not None:
        eligible = work[eligibility_column].map(
            lambda value: value is True
            or str(value).strip().lower() in {"true", "1", "yes"}
        )
        work = work[eligible].copy()
    if "load_distance" not in work.columns:
        work["load_distance"] = (
            (pd.to_numeric(work["num_ues"], errors="coerce") - target_u).abs() / 10.0
            + (pd.to_numeric(work["num_sensors"], errors="coerce") - target_s).abs() / 10.0
        )
    if "record_type" in work.columns:
        record_type = work["record_type"].fillna("unknown").astype(str)
    else:
        record_type = pd.Series("unknown", index=work.index)

    static = work[record_type.eq("static_reward_grid")].copy()
    dynamic = work[record_type.eq("intent_fine_tune_evaluation")].copy()
    other = work[~record_type.isin(["static_reward_grid", "intent_fine_tune_evaluation"])].copy()

    selected_static_loads: list[dict[str, Any]] = []
    static_evidence = static.iloc[0:0].copy()
    if not static.empty:
        load_table = (
            static.groupby(["num_ues", "num_sensors"], as_index=False)
            .agg(
                load_distance=("load_distance", "min"),
                rows=("eta", "size"),
                reward_pairs=("eta", "size"),
            )
            .sort_values(["load_distance", "num_ues", "num_sensors"])
            .reset_index(drop=True)
        )
        # Prefer a complete static reward grid. The source dataset normally has
        # 45 eta/C2 combinations per load; a partial tail load must not deprive
        # Qwen of the complete local reward landscape when a complete nearby load
        # exists.
        maximum_grid_rows = int(load_table["rows"].max())
        complete_loads = load_table[load_table["rows"] >= maximum_grid_rows].copy()
        candidate_loads = complete_loads if not complete_loads.empty else load_table
        selected_table = candidate_loads.head(static_load_limit)
        selected_pairs = {
            (int(row.num_ues), int(row.num_sensors))
            for row in selected_table.itertuples(index=False)
        }
        static_evidence = static[
            [
                (int(u), int(s)) in selected_pairs
                for u, s in zip(static["num_ues"], static["num_sensors"])
            ]
        ].copy()
        static_evidence = static_evidence.sort_values(
            ["load_distance", "num_ues", "num_sensors", "eta", "c2"]
        )
        selected_static_loads = [
            {
                "num_ues": int(row.num_ues),
                "num_sensors": int(row.num_sensors),
                "load_distance": float(row.load_distance),
                "rows": int(row.rows),
            }
            for row in selected_table.itertuples(index=False)
        ]

    if dynamic_row_limit:
        dynamic_sort_columns = ["load_distance"]
        if not dynamic.empty:
            dynamic_selection_keys = [
                operator_selection_key(row, intent)
                for row in dynamic.to_dict(orient="records")
            ]
            selection_width = len(dynamic_selection_keys[0])
            for index in range(selection_width):
                column = f"_operator_selection_{index:02d}"
                dynamic[column] = [key[index] for key in dynamic_selection_keys]
                dynamic_sort_columns.append(column)
        dynamic_evidence = dynamic.sort_values(dynamic_sort_columns).head(dynamic_row_limit).copy()
        dynamic_evidence = dynamic_evidence.drop(
            columns=[
                column for column in dynamic_evidence.columns
                if column.startswith("_operator_selection_")
            ]
        )
    else:
        dynamic_evidence = dynamic.iloc[0:0].copy()

    # Preserve unusual/legacy rows if the bounded retrieval pool contains no
    # canonical static or dynamic records.
    if static_evidence.empty and dynamic_evidence.empty and not other.empty:
        other_evidence = other.sort_values(["load_distance"]).copy()
    else:
        other_evidence = other.iloc[0:0].copy()

    # Fine-tuned PPO measurements are more representative than static priors.
    # Put them first so they remain visible even under a constrained context.
    evidence = pd.concat(
        [dynamic_evidence, static_evidence, other_evidence],
        ignore_index=True,
        sort=False,
    )
    if "record_id" in evidence.columns:
        evidence = evidence.drop_duplicates(subset=["record_id"], keep="first")
    else:
        evidence = evidence.drop_duplicates()
    evidence = evidence.reset_index(drop=True)

    eta_values = sorted(
        {
            round(float(value), 4)
            for value in pd.to_numeric(evidence.get("eta"), errors="coerce").dropna()
        }
    )
    c2_values = sorted(
        {
            round(float(value), 4)
            for value in pd.to_numeric(evidence.get("c2"), errors="coerce").dropna()
        }
    )
    info = {
        "target_load": {"num_ues": target_u, "num_sensors": target_s},
        "rows": int(len(evidence)),
        "static_rows": int(len(static_evidence)),
        "dynamic_rows": int(len(dynamic_evidence)),
        "other_rows": int(len(other_evidence)),
        "static_loads": selected_static_loads,
        "observed_eta_values": eta_values,
        "observed_c2_values": c2_values,
        "local_adjustment_limits": {
            "eta": float(settings.get("qwen_local_eta_delta", 0.10)),
            "c2": float(settings.get("qwen_local_c2_delta", 0.50)),
        },
        "created_at_utc": utc_now(),
    }
    return evidence, info


def _qwen_full_row_payload(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """Serialize a compact KPI-only view of every empirical evidence row.

    Full rows remain in the audit files. Whitelisting prevents stale candidate
    explanations and bookkeeping metadata from displacing measurements in a
    local model's context window.
    """

    decision_fields = (
        "record_type",
        "eta",
        "c2",
        "load_distance",
        "job_completion_rate",
        "throughput_jobs_per_step",
        "mean_aori",
        "mean_aosi",
        "weighted_violation_score",
        "aggregate_targets_satisfied",
        "accepted",
        "action_bw_split",
        "action_comp_split",
        "train_timesteps",
        "eval_episodes",
    )
    rows: list[dict[str, Any]] = []
    for raw in frame.to_dict(orient="records"):
        compact: dict[str, Any] = {}
        for key in decision_fields:
            if key not in raw:
                continue
            value = raw[key]
            try:
                missing = bool(pd.isna(value))
            except (TypeError, ValueError):
                missing = False
            if missing:
                continue
            compact[key] = json_safe(value)
        rows.append(compact)
    return rows


def build_llm_prompt(
    intent: Mapping[str, Any],
    retrieved: pd.DataFrame,
    baseline_metrics: Mapping[str, Any],
    candidate_budget: int,
    candidate_shortlist: pd.DataFrame | None = None,
    shortlist_info: Mapping[str, Any] | None = None,
    qwen_evidence: pd.DataFrame | None = None,
    qwen_evidence_info: Mapping[str, Any] | None = None,
    prior_adaptations: Sequence[Mapping[str, Any]] | None = None,
    current_attempts: Sequence[Mapping[str, Any]] | None = None,
    excluded_candidates: Sequence[Mapping[str, Any]] | None = None,
    round_number: int = 1,
    total_candidate_budget: int | None = None,
) -> str:
    effective_bounds = effective_reward_bounds(intent)
    if qwen_evidence is None:
        qwen_evidence, generated_evidence_info = build_qwen_evidence(retrieved, intent)
        if qwen_evidence_info is None:
            qwen_evidence_info = generated_evidence_info
    if qwen_evidence_info is None:
        qwen_evidence_info = {}
    if candidate_shortlist is None:
        # Compatibility path for direct callers. The operational orchestrator
        # always supplies the full empirical shortlist.
        fallback = retrieved.head(
            int(intent.get("retrieval", {}).get("candidate_shortlist_size", 10))
        ).copy()
        if "candidate_id" not in fallback.columns:
            fallback.insert(
                0,
                "candidate_id",
                [f"P{rank:02d}" for rank in range(1, len(fallback) + 1)],
            )
        candidate_shortlist = fallback

    shortlist_columns = [
        "candidate_id",
        "ranker_rank",
        "eta",
        "c2",
        "ranker_score",
        "static_target_violation",
        "base_reward_distance",
        "priority_reward_distance",
        "priority_direction_match",
        "dynamic_local_penalty",
        "static_support_rows",
        "static_neighbors_used",
        "nearest_static_load_distance",
        "dynamic_observations",
        "dynamic_local_weight",
        "nearest_dynamic_load_distance",
        "predicted_job_completion_rate",
        "predicted_throughput_jobs_per_step",
        "predicted_mean_aori",
        "predicted_mean_aosi",
        "static_prediction_meets_targets",
        "nearby_dynamic_job_completion_rate",
        "nearby_dynamic_throughput_jobs_per_step",
        "nearby_dynamic_mean_aori",
        "nearby_dynamic_mean_aosi",
    ]
    shortlist_columns = [
        column for column in shortlist_columns if column in candidate_shortlist.columns
    ]
    rows: list[dict[str, Any]] = []
    for row in candidate_shortlist[shortlist_columns].to_dict(orient="records"):
        compact: dict[str, Any] = {}
        for key, value in row.items():
            if key == "candidate_id":
                compact[key] = str(value)
            elif key == "static_prediction_meets_targets":
                compact[key] = bool(value)
            else:
                compact[key] = _compact_float(value)
        rows.append(compact)

    base = intent["base_reward"]
    allowed = intent["allowed_reward"]
    selection = intent["selection"]
    target_u = int(intent["load"]["num_ues"])
    target_s = int(intent["load"]["num_sensors"])
    total_budget = int(total_candidate_budget or candidate_budget)
    local_eta_delta = float(intent.get("retrieval", {}).get("qwen_local_eta_delta", 0.10))
    local_c2_delta = float(intent.get("retrieval", {}).get("qwen_local_c2_delta", 0.50))
    excluded_pairs = [
        {
            "eta": _compact_float(item.get("eta")),
            "c2": _compact_float(item.get("c2")),
            "reason": "already_evaluated_in_this_run",
        }
        for item in (excluded_candidates or [])
        if isinstance(item, Mapping)
    ]
    excluded_pairs.insert(
        0,
        {
            "eta": _compact_float(base.get("eta")),
            "c2": _compact_float(base.get("c2")),
            "reason": "unchanged_base_reward_is_not_an_adaptation",
        },
    )
    baseline_checks = metric_checks(baseline_metrics, intent)
    payload = {
        "role": "bounded outer-loop reward advisor; the simulator is the final judge",
        "feedback_loop": {
            "round": int(round_number),
            "maximum_candidate_evaluations": total_budget,
            "choices_requested_this_round": int(candidate_budget),
        },
        "operator_intent": {
            "name": intent["name"],
            "description": intent["description"],
            "priority": operator_priority_order(intent),
            "priority_order": "highest_to_lowest",
            "priority_value_semantics": "operational_validity_gate_then_normalized_unmet_threshold_gaps",
            "operational_validity_metrics": operational_validity_metrics(intent),
            "load": {"num_ues": target_u, "num_sensors": target_s},
            "targets": intent["targets"],
            "minimum_primary_improvement_vs_base": selection[
                "minimum_primary_improvement_fraction"
            ],
        },
        "base_policy": {
            "reward": base,
            "fresh_evaluation_metrics": {
                key: _compact_float(value)
                for key, value in baseline_metrics.items()
                if key in TARGET_SPECS
            },
            "target_checks": {
                key: {
                    "passed": bool(check["passed"]),
                    "value": _compact_float(check["value"]),
                    "required_comparison": (
                        ">=" if check["direction"] == "min" else "<="
                    ),
                    "threshold": _compact_float(check["threshold"]),
                }
                for key, check in baseline_checks.items()
            },
            "failing_metrics": [
                key for key, check in baseline_checks.items() if not check["passed"]
            ],
        },
        "reward_guardrails": allowed,
        "effective_candidate_bounds": effective_bounds,
        "excluded_reward_pairs": excluded_pairs,
        "reward_parameter_semantics": {
            "eta": (
                "The sensor synchronization term is sync_base_reward * eta^AoSI. "
                "Lower eta makes stale sensor information lose value faster and "
                "therefore applies stronger freshness pressure. Higher eta relaxes "
                "that pressure and gives the UE-delay objective more room."
            ),
            "c2": (
                "C2 is added once for every completed UE job whose AoRI exceeds "
                "the delay threshold. More-negative C2 strengthens UE-delay pressure."
            ),
        },
        "full_neighborhood_evidence_audit": {
            "rows": int((qwen_evidence_info or {}).get("rows", len(qwen_evidence))),
            "historical_rows": int((qwen_evidence_info or {}).get("static_rows", 0)),
            "generated_rows": int((qwen_evidence_info or {}).get("dynamic_rows", 0)),
        },
        "full_neighborhood_evidence": _qwen_full_row_payload(qwen_evidence),
        "qwen_choice_rules": {
            "unchanged_base_reward_pair_is_forbidden": True,
            "may_choose_any_exact_observed_reward_pair": True,
            "may_locally_interpolate": True,
            "max_eta_change_from_an_observed_pair": local_eta_delta,
            "max_c2_change_from_an_observed_pair": local_c2_delta,
            "must_stay_inside_effective_candidate_bounds": True,
            "already_evaluated_exact_pairs_are_forbidden": True,
        },
        "failed_or_completed_attempts_in_this_run": json_safe(
            list(current_attempts or [])
        ),
    }
    return (
        "You select the next reward experiment for a MetaLore PPO policy. "
        "PPO controls the UE communication share and UE computation share; "
        "sensor shares are the complements. Python has already read the complete "
        "single experiment dataset and gives you FULL nearby empirical rows, not "
        "only a top-K summary. Use the measured KPI columns in those rows and the "
        "failed_or_completed_attempts_in_this_run to infer which direction helps "
        "the currently failing operator targets. First reject predictions that fail "
        "the configured operational-validity targets. Among operationally valid "
        "options, follow operator priority lexicographically: improve the first unmet priority, and once its gap is "
        "zero compare the next one. Never break a satisfied higher-priority target; "
        "a lower-priority tradeoff is allowed only when an earlier unmet gap gets "
        "smaller. After a failed local trial, move away from its neighborhood in "
        "the reward-semantics direction instead of repeating a tiny variation. "
        "Never return a pair listed in "
        "excluded_reward_pairs. Do your own comparison across "
        f"the complete empirical evidence and choose up to {candidate_budget} distinct eta/C2 "
        "pairs. You may (a) reuse any exact observed eta/C2 pair in the full evidence, "
        "or (b) make a small local interpolation around an observed pair, including "
        "decimals, within qwen_choice_rules and effective_candidate_bounds. Do not "
        "repeat an excluded exact pair. Prefer evidence from copied-PPO dynamic rows "
        "when it directly contradicts a static prior. Predicted/static KPIs are "
        "evidence, not a promise; simulator evaluation is final. Return valid JSON "
        f"only as an object with one `candidates` array containing up to {candidate_budget} distinct "
        "objects with numeric `eta`, numeric `c2`, and a `reason` of at most 20 words. "
        "Do not return markdown, hidden reasoning, PPO hyperparameters, resource "
        "actions, loads, or invented KPI values.\n\n"
        + json.dumps(payload, indent=2, ensure_ascii=False)
    )


def _extract_json_value(text: str) -> Any:
    cleaned = re.sub(
        r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE
    )
    fence = chr(96) * 3
    cleaned = cleaned.replace(fence + "json", "").replace(fence, "").strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        decoder = json.JSONDecoder()
        for start, character in enumerate(cleaned):
            if character not in "[{":
                continue
            try:
                value, _ = decoder.raw_decode(cleaned[start:])
                return value
            except json.JSONDecodeError:
                continue
    raise ValueError("Qwen response did not contain valid JSON.")


def _candidate_objects(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, Mapping):
        if isinstance(value.get("candidates"), list):
            return [
                dict(item)
                for item in value["candidates"]
                if isinstance(item, Mapping)
            ]
        if ("eta" in value and "c2" in value) or "candidate_id" in value:
            return [dict(value)]
        objects: list[dict[str, Any]] = []
        for item in value.values():
            objects.extend(_candidate_objects(item))
        return objects
    if isinstance(value, list):
        objects = []
        for item in value:
            if isinstance(item, Mapping):
                objects.extend(_candidate_objects(item))
            elif isinstance(item, list) and len(item) >= 2:
                objects.append({"eta": item[0], "c2": item[1]})
        return objects
    return []


def validate_candidates(
    raw_candidates: Sequence[Mapping[str, Any]],
    intent: Mapping[str, Any],
    candidate_budget: int,
    excluded_candidates: Sequence[Mapping[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    allowed = intent["allowed_reward"]
    base_eta = float(intent["base_reward"]["eta"])
    base_c2 = float(intent["base_reward"]["c2"])
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    seen: set[tuple[float, float]] = set()
    excluded_pairs: set[tuple[float, float]] = set()
    for item in excluded_candidates or []:
        try:
            excluded_pairs.add(
                (round(float(item.get("eta")), 4), round(float(item.get("c2")), 4))
            )
        except (AttributeError, TypeError, ValueError):
            continue

    for index, raw in enumerate(raw_candidates, start=1):
        rejection: str | None = None
        try:
            eta = round(float(raw.get("eta")), 4)
            c2 = round(float(raw.get("c2")), 4)
        except (TypeError, ValueError):
            eta = math.nan
            c2 = math.nan
            rejection = "eta/c2 are not numeric"

        if rejection is None and not (
            float(allowed["eta_min"]) <= eta <= float(allowed["eta_max"])
        ):
            rejection = "eta outside allowed range"
        if rejection is None and not (
            float(allowed["c2_min"]) <= c2 <= float(allowed["c2_max"])
        ):
            rejection = "c2 outside allowed range"
        if rejection is None and abs(eta - base_eta) > float(
            allowed["max_eta_delta_from_base"]
        ) + 1e-12:
            rejection = "eta jump from base is too large"
        if rejection is None and abs(c2 - base_c2) > float(
            allowed["max_c2_delta_from_base"]
        ) + 1e-12:
            rejection = "c2 jump from base is too large"
        pair = (eta, c2)
        if rejection is None and math.isclose(eta, base_eta) and math.isclose(c2, base_c2):
            rejection = "unchanged base reward pair"
        if rejection is None and pair in excluded_pairs:
            rejection = "reward pair was already evaluated dynamically"
        if rejection is None and pair in seen:
            rejection = "duplicate reward pair"

        if rejection is not None:
            rejected.append(
                {
                    "raw_index": index,
                    "raw": json_safe(dict(raw)),
                    "rejection": rejection,
                }
            )
            continue

        seen.add(pair)
        accepted.append(
            {
                "eta": eta,
                "c2": c2,
                "reason": str(raw.get("reason", "")).strip()[:500],
                "source": str(raw.get("source", "qwen")),
            }
        )
        if len(accepted) >= candidate_budget:
            break

    return accepted, rejected


def validate_evidence_guided_choices(
    raw_candidates: Sequence[Mapping[str, Any]],
    evidence: pd.DataFrame,
    shortlist: pd.DataFrame,
    intent: Mapping[str, Any],
    candidate_budget: int,
    excluded_candidates: Sequence[Mapping[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Accept exact empirical pairs or bounded local interpolations around them."""

    settings = intent.get("retrieval", {})
    max_eta_delta = float(settings.get("qwen_local_eta_delta", 0.10))
    max_c2_delta = float(settings.get("qwen_local_c2_delta", 0.50))
    evidence_rows = evidence.to_dict(orient="records") if not evidence.empty else []

    anchors: list[dict[str, Any]] = []
    for row in evidence_rows:
        try:
            eta = round(float(row.get("eta")), 4)
            c2 = round(float(row.get("c2")), 4)
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(eta) and math.isfinite(c2)):
            continue
        anchors.append({"eta": eta, "c2": c2, "row": row})

    if not anchors:
        return [], [
            {
                "raw_index": 0,
                "raw": {},
                "rejection": "no empirical reward anchors were available to Qwen",
            }
        ]

    shortlist_by_pair = {
        (round(float(row["eta"]), 4), round(float(row["c2"]), 4)): row
        for row in shortlist.to_dict(orient="records")
        if row.get("eta") is not None and row.get("c2") is not None
    }
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    seen: set[tuple[float, float]] = set()

    for index, raw in enumerate(raw_candidates, start=1):
        basic, basic_rejections = validate_candidates(
            [raw],
            intent,
            1,
            excluded_candidates=excluded_candidates,
        )
        if not basic:
            rejected.extend(
                {
                    "raw_index": index,
                    "raw": json_safe(dict(raw)),
                    "rejection": item.get("rejection", "reward guardrail rejection"),
                }
                for item in basic_rejections
            )
            continue

        candidate = basic[0]
        pair = (round(float(candidate["eta"]), 4), round(float(candidate["c2"]), 4))
        if pair in seen:
            rejected.append(
                {
                    "raw_index": index,
                    "raw": json_safe(dict(raw)),
                    "rejection": "duplicate reward pair",
                }
            )
            continue

        # Pick the closest observed reward pair; normalized distance only breaks
        # ties, while each dimension is independently bounded below.
        anchor = min(
            anchors,
            key=lambda item: (
                abs(pair[0] - item["eta"]) / max(max_eta_delta, 1e-9)
                + abs(pair[1] - item["c2"]) / max(max_c2_delta, 1e-9)
            ),
        )
        eta_gap = abs(pair[0] - anchor["eta"])
        c2_gap = abs(pair[1] - anchor["c2"])
        if eta_gap > max_eta_delta + 1e-12 or c2_gap > max_c2_delta + 1e-12:
            rejected.append(
                {
                    "raw_index": index,
                    "raw": json_safe(dict(raw)),
                    "rejection": (
                        "proposal is too far from every observed empirical reward pair; "
                        f"nearest anchor=({anchor['eta']}, {anchor['c2']}), "
                        f"allowed local deltas=(eta {max_eta_delta}, C2 {max_c2_delta})"
                    ),
                }
            )
            continue

        exact_observed = eta_gap <= 1e-12 and c2_gap <= 1e-12
        shortlist_row = shortlist_by_pair.get(pair)
        candidate["source"] = (
            "qwen_evidence_exact" if exact_observed else "qwen_local_interpolation"
        )
        candidate["choice_mode"] = (
            "exact_observed_pair" if exact_observed else "local_interpolation"
        )
        candidate["evidence_anchor_eta"] = anchor["eta"]
        candidate["evidence_anchor_c2"] = anchor["c2"]
        candidate["evidence_anchor_record_id"] = anchor["row"].get("record_id")
        candidate["evidence_anchor_record_type"] = anchor["row"].get("record_type")
        candidate["evidence_anchor_num_ues"] = _compact_float(
            anchor["row"].get("num_ues")
        )
        candidate["evidence_anchor_num_sensors"] = _compact_float(
            anchor["row"].get("num_sensors")
        )
        if shortlist_row is not None:
            candidate["candidate_id"] = str(shortlist_row.get("candidate_id"))
            candidate["shortlist_rank"] = int(
                shortlist_row.get("ranker_rank")
                or str(shortlist_row.get("candidate_id", "P0"))[1:]
            )
            candidate["ranker_score"] = _compact_float(
                shortlist_row.get("ranker_score")
            )
            candidate["static_target_violation"] = _compact_float(
                shortlist_row.get("static_target_violation")
            )
            candidate["base_reward_distance"] = _compact_float(
                shortlist_row.get("base_reward_distance")
            )
            candidate["priority_reward_distance"] = _compact_float(
                shortlist_row.get("priority_reward_distance")
            )
        else:
            candidate["candidate_id"] = None
            candidate["shortlist_rank"] = None
            candidate["ranker_score"] = None

        seen.add(pair)
        accepted.append(candidate)
        if len(accepted) >= candidate_budget:
            break

    return accepted, rejected


def validate_shortlist_choices(
    raw_candidates: Sequence[Mapping[str, Any]],
    shortlist: pd.DataFrame,
    intent: Mapping[str, Any],
    candidate_budget: int,
    excluded_candidates: Sequence[Mapping[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Resolve Qwen IDs to authoritative ranker rows and reapply guardrails."""

    if shortlist.empty:
        return [], [
            {
                "raw_index": 0,
                "raw": {},
                "rejection": "candidate shortlist is empty",
            }
        ]
    rows = shortlist.to_dict(orient="records")
    by_id = {
        str(row.get("candidate_id", "")).strip().upper(): row
        for row in rows
        if str(row.get("candidate_id", "")).strip()
    }
    by_pair = {
        (round(float(row["eta"]), 4), round(float(row["c2"]), 4)): row
        for row in rows
    }
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for index, raw in enumerate(raw_candidates, start=1):
        candidate_id = str(raw.get("candidate_id") or "").strip().upper()
        authoritative: Mapping[str, Any] | None = by_id.get(candidate_id)
        if authoritative is None and raw.get("eta") is not None and raw.get("c2") is not None:
            try:
                pair = (
                    round(float(raw.get("eta")), 4),
                    round(float(raw.get("c2")), 4),
                )
                authoritative = by_pair.get(pair)
                if authoritative is not None:
                    candidate_id = str(authoritative["candidate_id"]).upper()
            except (TypeError, ValueError):
                authoritative = None
        if authoritative is None:
            rejected.append(
                {
                    "raw_index": index,
                    "raw": json_safe(dict(raw)),
                    "rejection": (
                        "candidate_id is not in the empirical shortlist; valid IDs: "
                        + ", ".join(by_id)
                    ),
                }
            )
            continue
        if candidate_id in seen_ids:
            rejected.append(
                {
                    "raw_index": index,
                    "raw": json_safe(dict(raw)),
                    "rejection": "duplicate candidate_id",
                }
            )
            continue
        if raw.get("eta") is not None or raw.get("c2") is not None:
            try:
                raw_eta = round(float(raw.get("eta")), 4)
                raw_c2 = round(float(raw.get("c2")), 4)
                if (raw_eta, raw_c2) != (
                    round(float(authoritative["eta"]), 4),
                    round(float(authoritative["c2"]), 4),
                ):
                    raise ValueError("mismatch")
            except (TypeError, ValueError):
                rejected.append(
                    {
                        "raw_index": index,
                        "raw": json_safe(dict(raw)),
                        "rejection": "eta/c2 do not match the selected shortlist ID",
                    }
                )
                continue

        authoritative_raw = {
            "eta": authoritative["eta"],
            "c2": authoritative["c2"],
            "reason": str(raw.get("reason") or "").strip(),
            "source": "qwen_shortlist_choice",
        }
        validated, guardrail_rejections = validate_candidates(
            [authoritative_raw],
            intent,
            1,
            excluded_candidates=excluded_candidates,
        )
        if not validated:
            rejected.extend(
                {
                    "raw_index": index,
                    "raw": json_safe(dict(raw)),
                    "rejection": item.get("rejection", "guardrail rejection"),
                }
                for item in guardrail_rejections
            )
            continue
        candidate = validated[0]
        candidate.update(
            {
                "candidate_id": str(authoritative["candidate_id"]),
                "shortlist_rank": int(
                    authoritative.get("ranker_rank")
                    or str(authoritative["candidate_id"])[1:]
                ),
                "ranker_score": _compact_float(authoritative.get("ranker_score")),
                "static_target_violation": _compact_float(
                    authoritative.get("static_target_violation")
                ),
                "base_reward_distance": _compact_float(
                    authoritative.get("base_reward_distance")
                ),
                "priority_reward_distance": _compact_float(
                    authoritative.get("priority_reward_distance")
                ),
            }
        )
        seen_ids.add(candidate_id)
        accepted.append(candidate)
        if len(accepted) >= candidate_budget:
            break
    return accepted, rejected


def deterministic_candidates(
    retrieved: pd.DataFrame,
    intent: Mapping[str, Any],
    existing: Sequence[Mapping[str, Any]],
    candidate_budget: int,
    excluded_candidates: Sequence[Mapping[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    raw: list[dict[str, Any]] = [dict(item) for item in existing]
    pairs = {
        (round(float(item["eta"]), 4), round(float(item["c2"]), 4))
        for item in raw
    }
    authoritative_by_pair: dict[tuple[float, float], Mapping[str, Any]] = {}
    for _, row in retrieved.iterrows():
        pair = (round(float(row["eta"]), 4), round(float(row["c2"]), 4))
        authoritative_by_pair[pair] = row
        if pair in pairs:
            continue
        rank_value = row.get("ranker_rank", row.get("retrieval_rank", len(raw) + 1))
        raw.append(
            {
                "eta": pair[0],
                "c2": pair[1],
                "reason": (
                    "Empirical-ranker fallback from shortlist rank "
                    f"{int(rank_value)} after Qwen was unavailable or invalid."
                ),
                "source": "empirical_ranker_fallback",
            }
        )
        pairs.add(pair)
        if len(raw) >= candidate_budget * 3:
            break
    accepted, _ = validate_candidates(
        raw,
        intent,
        candidate_budget,
        excluded_candidates=excluded_candidates,
    )
    for candidate in accepted:
        pair = (round(float(candidate["eta"]), 4), round(float(candidate["c2"]), 4))
        row = authoritative_by_pair.get(pair)
        if row is not None:
            candidate["candidate_id"] = row.get("candidate_id")
            candidate["shortlist_rank"] = int(
                row.get("ranker_rank", row.get("retrieval_rank", 0))
            )
            candidate["ranker_score"] = _compact_float(row.get("ranker_score"))
    return accepted


def prefer_eta_diversity_after_stall(
    candidates: Sequence[Mapping[str, Any]],
    attempt_feedback: Sequence[Mapping[str, Any]] | None,
    minimum_eta_delta: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Move to a different eta band after the previous reward pair regressed."""

    ordered = [dict(candidate) for candidate in candidates]
    audit: dict[str, Any] = {
        "applied": False,
        "minimum_eta_delta": float(minimum_eta_delta),
        "candidate_count_before": len(ordered),
        "candidate_count_after": len(ordered),
        "reason": "no_previous_attempt",
    }
    attempts = list(attempt_feedback or [])
    if not attempts:
        return ordered, audit
    last_attempt = attempts[-1]
    audit["previous_attempt"] = json_safe(last_attempt)
    if bool(last_attempt.get("improves_training_source")):
        audit["reason"] = "previous_attempt_improved_training_source"
        return ordered, audit
    try:
        previous_eta = float(last_attempt["eta"])
    except (KeyError, TypeError, ValueError):
        audit["reason"] = "previous_attempt_eta_unavailable"
        return ordered, audit
    audit["previous_eta"] = previous_eta
    if minimum_eta_delta <= 0.0:
        audit["reason"] = "minimum_eta_delta_disabled"
        return ordered, audit
    alternatives: list[dict[str, Any]] = []
    for candidate in ordered:
        try:
            candidate_eta = float(candidate["eta"])
        except (KeyError, TypeError, ValueError):
            continue
        if abs(candidate_eta - previous_eta) + 1e-12 >= minimum_eta_delta:
            alternatives.append(candidate)
    if not alternatives:
        audit["reason"] = "no_candidate_in_different_eta_band"
        return ordered, audit
    audit.update(
        {
            "applied": True,
            "candidate_count_after": len(alternatives),
            "reason": "previous_attempt_did_not_improve_training_source",
        }
    )
    return alternatives, audit


def propose_candidates(
    client: OllamaClient,
    model_info: Mapping[str, Any],
    prompt: str,
    intent: Mapping[str, Any],
    candidate_budget: int,
    retrieved: pd.DataFrame,
    allow_deterministic_fallback: bool,
    excluded_candidates: Sequence[Mapping[str, Any]] | None = None,
    candidate_shortlist: pd.DataFrame | None = None,
    qwen_evidence: pd.DataFrame | None = None,
    attempt_feedback: Sequence[Mapping[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    model = str(model_info["selected_model"])
    shortlist = candidate_shortlist if candidate_shortlist is not None else retrieved
    evidence = qwen_evidence if qwen_evidence is not None else retrieved
    priority_order = operator_priority_order(intent)
    evidence_rows = evidence.to_dict(orient="records")
    empirical_rows: list[dict[str, Any]] = []
    observed_pairs: set[tuple[float, float]] = set()
    for row in evidence_rows:
        try:
            pair = (round(float(row.get("eta")), 4), round(float(row.get("c2")), 4))
        except (TypeError, ValueError):
            continue
        try:
            metrics = {
                key: float(row[key])
                for key in TARGET_SPECS
            }
        except (KeyError, TypeError, ValueError):
            continue
        if not all(math.isfinite(value) for value in metrics.values()):
            continue
        observed_pairs.add(pair)
        empirical_rows.append(
            {
                "eta": pair[0],
                "c2": pair[1],
                "load_distance": float(row.get("load_distance") or 0.0),
                "dynamic": str(row.get("record_type")) == "intent_fine_tune_evaluation",
                **metrics,
            }
        )

    bounds = effective_reward_bounds(intent)
    eta_values = np.round(
        np.arange(bounds["eta_min"], bounds["eta_max"] + 0.001, 0.05), 2
    )
    c2_values = np.round(
        np.arange(bounds["c2_min"], bounds["c2_max"] + 0.001, 0.1), 1
    )
    catalog_shortlist = shortlist
    if "priority_direction_match" in shortlist.columns:
        direction_matches = shortlist["priority_direction_match"].map(
            lambda value: value is True
            or str(value).strip().lower() in {"true", "1", "yes"}
        )
        if bool(direction_matches.any()):
            catalog_shortlist = shortlist.loc[direction_matches].copy()
    shortlist_pairs = [
        (round(float(row["eta"]), 4), round(float(row["c2"]), 4))
        for row in catalog_shortlist.to_dict(orient="records")
        if row.get("eta") is not None and row.get("c2") is not None
    ]
    excluded_pairs_for_search = [
        (round(float(item["eta"]), 4), round(float(item["c2"]), 4))
        for item in (excluded_candidates or [])
        if isinstance(item, Mapping)
        and item.get("eta") is not None
        and item.get("c2") is not None
    ]
    interpolated: list[dict[str, Any]] = []
    for eta in eta_values:
        for c2 in c2_values:
            pair = (round(float(eta), 4), round(float(c2), 4))
            # Static experiments already cover integer C2 values. Reserve this
            # catalog for genuinely new decimal interpolations between them.
            if math.isclose(pair[1], round(pair[1]), abs_tol=1e-9):
                continue
            if pair in observed_pairs:
                continue
            if shortlist_pairs and not any(
                abs(pair[0] - anchor_eta) <= 0.1000001
                and abs(pair[1] - anchor_c2) <= 0.5000001
                for anchor_eta, anchor_c2 in shortlist_pairs
            ):
                continue
            if any(
                abs(pair[0] - old_eta) <= 0.05 + 1e-12
                and abs(pair[1] - old_c2) <= 0.20 + 1e-12
                for old_eta, old_c2 in excluded_pairs_for_search
            ):
                continue
            neighbors: list[tuple[float, dict[str, Any]]] = []
            for row in empirical_rows:
                eta_gap = abs(pair[0] - row["eta"])
                c2_gap = abs(pair[1] - row["c2"])
                if eta_gap > 0.1000001 or c2_gap > 0.5000001:
                    continue
                reward_distance = math.sqrt(
                    (eta_gap / 0.10) ** 2 + (c2_gap / 0.50) ** 2
                )
                load_weight = math.exp(-2.0 * max(0.0, row["load_distance"]))
                protocol_weight = 3.0 if row["dynamic"] else 1.0
                weight = protocol_weight * load_weight / (0.20 + reward_distance) ** 2
                neighbors.append((weight, row))
            if not neighbors:
                continue
            neighbors.sort(key=lambda item: item[0], reverse=True)
            neighbors = neighbors[:8]
            weight_sum = sum(weight for weight, _ in neighbors)
            predicted = {
                metric: sum(weight * row[metric] for weight, row in neighbors) / weight_sum
                for metric in TARGET_SPECS
            }
            uncertainty = sum(
                weight
                * sum(
                    abs(row[metric] - predicted[metric])
                    / max(abs(predicted[metric]), 1e-9)
                    for metric in TARGET_SPECS
                )
                for weight, row in neighbors
            ) / weight_sum
            priority_values = list(operator_priority_key(predicted, intent))
            selection_values = list(operator_selection_key(predicted, intent))
            score = weighted_violation_score(predicted, intent) + 0.02 * uncertainty
            interpolated.append(
                {
                    "eta": pair[0],
                    "c2": pair[1],
                    "reason": "evidence_interpolation",
                    "catalog_kind": "local_decimal_interpolation",
                    "expected_job_completion_rate": predicted["job_completion_rate"],
                    "expected_throughput_jobs_per_step": predicted["throughput_jobs_per_step"],
                    "expected_mean_aori": predicted["mean_aori"],
                    "expected_mean_aosi": predicted["mean_aosi"],
                    "expected_target_violation": score,
                    "strict_priority_value_vector": priority_values,
                    "operator_selection_key": selection_values,
                    "evidence_neighbors": len(neighbors),
                    "prediction_uncertainty": uncertainty,
                }
            )
    interpolated.sort(
        key=lambda item: (
            *item["operator_selection_key"],
            item["expected_target_violation"],
            item["prediction_uncertainty"],
            abs(item["eta"] - float(intent["base_reward"]["eta"])),
            abs(item["c2"] - float(intent["base_reward"]["c2"])),
        )
    )
    stalled_eta_delta = float(
        intent.get("retrieval", {}).get("qwen_stalled_eta_delta", 0.10)
    )
    interpolated, stalled_candidate_diversity = prefer_eta_diversity_after_stall(
        interpolated,
        attempt_feedback,
        stalled_eta_delta,
    )
    # A bounded catalog keeps the local model focused while still providing a
    # broad set of evidence-supported decimal alternatives.
    raw_catalog = interpolated[:20]
    safe_catalog_candidates, _ = validate_candidates(
        raw_catalog,
        intent,
        max(1, len(raw_catalog)),
        excluded_candidates=excluded_candidates,
    )
    interpolation_by_pair = {
        (round(float(item["eta"]), 4), round(float(item["c2"]), 4)): item
        for item in raw_catalog
    }
    pair_catalog = []
    for index, candidate in enumerate(safe_catalog_candidates, start=1):
        pair = (round(float(candidate["eta"]), 4), round(float(candidate["c2"]), 4))
        prediction = interpolation_by_pair[pair]
        pair_catalog.append({
            "candidate_id": f"E{index:02d}",
            "eta": float(candidate["eta"]),
            "c2": float(candidate["c2"]),
            "kind": prediction["catalog_kind"],
            "expected_job_completion_rate": _compact_float(
                prediction["expected_job_completion_rate"]
            ),
            "expected_throughput_jobs_per_step": _compact_float(
                prediction["expected_throughput_jobs_per_step"]
            ),
            "expected_mean_aori": _compact_float(prediction["expected_mean_aori"]),
            "expected_mean_aosi": _compact_float(prediction["expected_mean_aosi"]),
            "expected_target_violation": _compact_float(
                prediction["expected_target_violation"]
            ),
            "operator_priority_highest_to_lowest": priority_order,
            "strict_priority_value_vector": [
                _compact_float(value)
                for value in prediction["strict_priority_value_vector"]
            ],
            "operator_selection_key": [
                _compact_float(value)
                for value in prediction["operator_selection_key"]
            ],
            "prediction_uncertainty": _compact_float(
                prediction["prediction_uncertainty"]
            ),
            "evidence_neighbors": int(prediction["evidence_neighbors"]),
        })
    if not pair_catalog:
        raise QwenCandidateError(
            "No safe, untried evidence-grounded decimal candidates remain for Qwen.",
            {"excluded_candidates": json_safe(list(excluded_candidates or []))},
        )
    catalog_by_id = {item["candidate_id"]: item for item in pair_catalog}
    schema = {
        "type": "object",
        "properties": {
            "candidates": {
                "type": "array",
                "minItems": 1,
                "maxItems": candidate_budget,
                "items": {
                    "type": "object",
                    "properties": {
                        "candidate_id": {
                            "type": "string",
                            "enum": list(catalog_by_id),
                        },
                        "reason": {"type": "string", "maxLength": 240},
                    },
                    "required": ["candidate_id", "reason"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["candidates"],
        "additionalProperties": False,
    }
    system_message = {
        "role": "system",
        "content": (
            "Return only valid JSON. Do not use markdown or hidden reasoning. "
            "The simulator and deterministic guardrails, not your wording, "
            "validate every proposal. Select up to the requested number of distinct candidate_ids from the supplied "
            "safe evidence-grounded decimal interpolation catalog. The operational-validity "
            "gate is mandatory and comes first. Then minimize the KPI threshold-gap vector "
            "lexicographically from the first KPI to the last. A zero gap means "
            "the target is satisfied; do not optimize beyond it. Compare the next "
            "priority while preserving satisfaction of higher priorities."
        ),
    }
    options = {
        "temperature": 0.0,
        "top_p": 0.8,
        "seed": 5555,
        "num_ctx": int(intent.get("retrieval", {}).get("llm_context_tokens", 16384)),
        "num_predict": 400,
    }
    format_attempts = [
        (schema, True),
        ("json", True),
        ("json", False),
    ]

    def invoke(messages: list[dict[str, str]]) -> tuple[
        dict[str, Any] | None, str, list[str]
    ]:
        request_errors: list[str] = []
        response: dict[str, Any] | None = None
        raw_text = ""
        for response_format, include_think_control in format_attempts:
            payload: dict[str, Any] = {
                "model": model,
                "messages": messages,
                "stream": False,
                "options": options,
                # Unload Qwen after this bounded outer-loop call so PPO
                # fine-tuning has the machine's RAM/VRAM available.
                "keep_alive": 0,
                "format": response_format,
            }
            if include_think_control:
                payload["think"] = False
            try:
                response = client.chat(payload)
                raw_text = str(
                    response.get("message", {}).get("content", "")
                ).strip()
                if raw_text:
                    break
                request_errors.append("Ollama returned empty message content.")
            except Exception as exc:
                request_errors.append(f"{type(exc).__name__}: {exc}")
        return response, raw_text, request_errors

    def parse_and_validate(raw_text: str) -> tuple[
        list[dict[str, Any]], str | None, list[dict[str, Any]], list[dict[str, Any]]
    ]:
        parsed_objects: list[dict[str, Any]] = []
        parse_error: str | None = None
        if raw_text:
            try:
                parsed_objects = _candidate_objects(_extract_json_value(raw_text))
            except Exception as exc:
                parse_error = f"{type(exc).__name__}: {exc}"
        if parse_error is None and not (1 <= len(parsed_objects) <= candidate_budget):
            parse_error = (
                f"Qwen must return between 1 and {candidate_budget} candidates; "
                f"received {len(parsed_objects)}."
            )
            return parsed_objects, parse_error, [], [
                {
                    "reason": "candidate_count_outside_budget",
                    "received_candidates": len(parsed_objects),
                }
            ]
        expanded_objects: list[dict[str, Any]] = []
        for item in parsed_objects:
            candidate_id = str(item.get("candidate_id", ""))
            catalog_item = catalog_by_id.get(candidate_id)
            # Compatibility for callers/tests that still provide a numeric pair.
            if catalog_item is None and item.get("eta") is not None and item.get("c2") is not None:
                try:
                    numeric_pair = (
                        round(float(item["eta"]), 4),
                        round(float(item["c2"]), 4),
                    )
                except (TypeError, ValueError):
                    numeric_pair = (math.nan, math.nan)
                catalog_item = next(
                    (
                        entry
                        for entry in pair_catalog
                        if (round(entry["eta"], 4), round(entry["c2"], 4))
                        == numeric_pair
                    ),
                    None,
                )
                if catalog_item is not None:
                    candidate_id = str(catalog_item["candidate_id"])
                else:
                    expanded_objects.append(dict(item))
                    continue
            if catalog_item is None:
                return parsed_objects, None, [], [
                    {
                        "raw": json_safe(item),
                        "rejection": "candidate_id is not in the safe catalog",
                    }
                ]
            expanded_objects.append(
                {
                    "eta": catalog_item["eta"],
                    "c2": catalog_item["c2"],
                    "reason": str(item.get("reason", "")),
                    "catalog_candidate_id": candidate_id,
                }
            )
        accepted, rejected = validate_evidence_guided_choices(
            expanded_objects,
            evidence,
            shortlist,
            intent,
            candidate_budget,
            excluded_candidates=excluded_candidates,
        )
        for candidate in accepted:
            pair = (round(float(candidate["eta"]), 4), round(float(candidate["c2"]), 4))
            catalog_id = next(
                (
                    item["candidate_id"]
                    for item in pair_catalog
                    if (round(item["eta"], 4), round(item["c2"], 4)) == pair
                ),
                None,
            )
            if catalog_id is not None:
                candidate["catalog_candidate_id"] = catalog_id
        return parsed_objects, parse_error, accepted, rejected

    def response_metadata(value: Mapping[str, Any] | None) -> dict[str, Any]:
        if value is None:
            return {}
        return {
            key: value.get(key)
            for key in (
                "created_at",
                "done",
                "done_reason",
                "total_duration",
                "load_duration",
                "prompt_eval_count",
                "prompt_eval_duration",
                "eval_count",
                "eval_duration",
            )
            if key in value
        }

    catalog_message = (
        f"Choose up to {candidate_budget} distinct candidate_ids from this safe decimal interpolation "
        "catalog. operator_priority_highest_to_lowest is mandatory. The "
        "operator_selection_key contains the operational-validity flag and gaps "
        "before normalized KPI threshold gaps. Compare it lexicographically: minimize the first "
        "gap before the second, and so on. Once a KPI is satisfied, compare the "
        "next priority instead of rewarding extra performance beyond the threshold. "
        "Never sacrifice a higher-priority target for a lower-priority KPI. Use "
        "expected_target_violation only as a tie-breaker. For each choice, return "
        "only candidate_id and a reason naming the highest-priority unmet KPI, "
        "at most 20 words.\n\n"
        + json.dumps({"safe_reward_pair_catalog": pair_catalog}, ensure_ascii=False)
    )
    base_messages = [
        system_message,
        {"role": "user", "content": prompt + "\n\n" + catalog_message},
    ]
    maximum_repairs = max(
        0, int(intent.get("retrieval", {}).get("qwen_repair_attempts", 3))
    )
    attempts: list[dict[str, Any]] = []
    accepted: list[dict[str, Any]] = []
    messages = list(base_messages)
    selected_raw_text = ""
    selected_response: dict[str, Any] | None = None
    selected_errors: list[str] = []
    selected_parse_error: str | None = None
    selected_parsed_objects: list[dict[str, Any]] = []
    selected_rejected: list[dict[str, Any]] = []

    observed_pairs = sorted(
        {
            (round(float(row["eta"]), 4), round(float(row["c2"]), 4))
            for row in evidence.to_dict(orient="records")
            if row.get("eta") is not None and row.get("c2") is not None
        }
    )
    local_rules = {
        "eta_delta": float(intent.get("retrieval", {}).get("qwen_local_eta_delta", 0.10)),
        "c2_delta": float(intent.get("retrieval", {}).get("qwen_local_c2_delta", 0.50)),
        "effective_bounds": effective_reward_bounds(intent),
    }
    for attempt_number in range(1, maximum_repairs + 2):
        response, raw_text, errors = invoke(messages)
        parsed_objects, parse_error, accepted, rejected = parse_and_validate(
            raw_text
        )
        if attempt_number > 1:
            for candidate in accepted:
                candidate["repaired_by_qwen"] = True
        attempt_record = {
            "attempt": attempt_number,
            "kind": "initial" if attempt_number == 1 else "guardrail_repair",
            "raw_response": raw_text,
            "response_metadata": response_metadata(response),
            "request_errors": errors,
            "parse_error": parse_error,
            "parsed_objects": parsed_objects,
            "rejected_candidates": rejected,
            "validated_candidates": accepted,
        }
        attempts.append(attempt_record)
        selected_raw_text = raw_text
        selected_response = response
        selected_errors = errors
        selected_parse_error = parse_error
        selected_parsed_objects = parsed_objects
        selected_rejected = rejected
        if accepted:
            break
        if attempt_number > maximum_repairs:
            break
        repair_message = (
            f"Your previous response was rejected. Choose up to {candidate_budget} distinct candidate_ids "
            "from safe_reward_pair_catalog. Return only the JSON candidates object "
            "with candidate_id and a reason of at most 20 words.\n\n"
            + json.dumps(
                {
                    "safe_reward_pair_catalog": pair_catalog,
                    "previous_parse_error": parse_error,
                    "previous_rejections": rejected,
                    "required_output_fields": {
                        "root": ["candidates"],
                        "candidate": ["candidate_id", "reason"],
                        "candidate_count_maximum": candidate_budget,
                    },
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        messages = base_messages + [
            {"role": "assistant", "content": raw_text[:8000]},
            {"role": "user", "content": repair_message},
        ]

    if len(accepted) < candidate_budget and allow_deterministic_fallback:
        fallback_records, fallback_diversity = prefer_eta_diversity_after_stall(
            shortlist.to_dict(orient="records"),
            attempt_feedback,
            stalled_eta_delta,
        )
        fallback_shortlist = (
            pd.DataFrame(fallback_records)
            if fallback_records
            else shortlist
        )
        accepted = deterministic_candidates(
            fallback_shortlist,
            intent,
            accepted,
            candidate_budget,
            excluded_candidates=excluded_candidates,
        )
    else:
        fallback_diversity = {
            "applied": False,
            "reason": "deterministic_fallback_not_used",
        }

    for rank, candidate in enumerate(accepted, start=1):
        candidate["rank"] = rank

    trace = {
        "model": model,
        "requested_candidate_budget": candidate_budget,
        # Backward-compatible top-level fields describe the final Qwen attempt.
        "raw_response": selected_raw_text,
        "response_metadata": response_metadata(selected_response),
        "request_errors": selected_errors,
        "parse_error": selected_parse_error,
        "parsed_objects": selected_parsed_objects,
        "rejected_candidates": selected_rejected,
        "validated_candidates": accepted,
        "attempts": attempts,
        "initial_attempt": attempts[0] if attempts else None,
        "repair_attempt": attempts[-1] if len(attempts) > 1 else None,
        "repair_attempts_allowed": maximum_repairs,
        "candidate_shortlist": json_safe(shortlist.to_dict(orient="records")),
        "safe_decimal_candidate_catalog": json_safe(pair_catalog),
        "full_neighborhood_evidence": json_safe(evidence.to_dict(orient="records")),
        "local_interpolation_rules": local_rules,
        "stalled_candidate_diversity": {
            "interpolation_catalog": stalled_candidate_diversity,
            "deterministic_fallback": fallback_diversity,
        },
        "excluded_candidates": json_safe(list(excluded_candidates or [])),
        "effective_candidate_bounds": effective_reward_bounds(intent),
        "deterministic_fallback_allowed": bool(allow_deterministic_fallback),
        "generated_at_utc": utc_now(),
    }

    if not accepted and not allow_deterministic_fallback:
        reason_parts: list[str] = []
        if selected_parse_error:
            reason_parts.append(selected_parse_error)
        reason_parts.extend(selected_errors)
        reason_parts.extend(
            sorted(
                {
                    str(item.get("rejection"))
                    for item in selected_rejected
                    if item.get("rejection")
                }
            )
        )
        detail = "; ".join(reason_parts) or "all Qwen candidates were rejected"
        raise QwenCandidateError(
            "Qwen did not produce a valid evidence-guided reward candidate after "
            f"{maximum_repairs} repair attempt(s): {detail}.",
            trace,
        )

    return accepted, trace

def summarize_episode_metrics(episodes: pd.DataFrame) -> dict[str, Any]:
    metric_names = list(TARGET_SPECS)
    metric_names += [
        "mean_bw_split_to_ues",
        "mean_comp_split_to_ues",
        "bw_action_step_std",
        "comp_action_step_std",
        "bw_action_at_boundary_fraction",
        "comp_action_at_boundary_fraction",
        "mean_ue_pending_jobs",
        "mean_sensor_pending_jobs",
        "jobs_generated",
        "jobs_transmitted",
        "jobs_processed",
        "total_reward",
    ]
    summary: dict[str, Any] = {"episodes": int(len(episodes))}
    for metric in metric_names:
        if metric not in episodes.columns:
            continue
        values = pd.to_numeric(episodes[metric], errors="coerce").dropna()
        if values.empty:
            summary[metric] = None
            summary[f"{metric}_std"] = None
            summary[f"{metric}_ci95"] = None
            continue
        mean = float(values.mean())
        std = float(values.std(ddof=1)) if len(values) >= 2 else 0.0
        t_critical = {
            1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
            6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
            11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
            16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
            25: 2.060, 30: 2.042,
        }
        if len(values) <= 1:
            half_width = 0.0
        else:
            degrees = len(values) - 1
            nearest = min(t_critical, key=lambda key: abs(key - degrees))
            critical = t_critical[nearest] if degrees <= 30 else 1.96
            half_width = critical * std / math.sqrt(len(values))
        summary[metric] = mean
        summary[f"{metric}_std"] = std
        summary[f"{metric}_ci95"] = half_width
    return summary


def verify_result(
    aggregate: Mapping[str, Any],
    episodes: pd.DataFrame,
    intent: Mapping[str, Any],
    baseline: Mapping[str, Any] | None = None,
    is_baseline: bool = False,
) -> dict[str, Any]:
    checks = metric_checks(aggregate, intent)
    validity = operational_validity_status(aggregate, intent)
    aggregate_targets_satisfied = all(
        bool(check["passed"]) for check in checks.values()
    )
    comparison: dict[str, Any] = {}
    comparison_satisfied = True
    baseline_already_satisfies_targets = False
    if baseline is not None:
        baseline_already_satisfies_targets = all(
            check["passed"]
            for check in metric_checks(baseline, intent).values()
        )
    if (
        baseline is not None
        and not is_baseline
        and baseline_already_satisfies_targets
    ):
        selection = intent["selection"]
        primary = str(selection["primary_metric"])
        baseline_primary = float(baseline[primary])
        candidate_primary = float(aggregate[primary])
        if primary in {"job_completion_rate", "throughput_jobs_per_step"}:
            improvement = (
                candidate_primary - baseline_primary
            ) / max(abs(baseline_primary), 1e-9)
        else:
            improvement = (
                baseline_primary - candidate_primary
            ) / max(abs(baseline_primary), 1e-9)
        required_improvement = float(
            selection["minimum_primary_improvement_fraction"]
        )
        completion_floor = float(baseline["job_completion_rate"]) - float(
            selection["maximum_completion_drop_from_baseline"]
        )
        throughput_floor = float(baseline["throughput_jobs_per_step"]) * (
            1.0
            - float(
                selection["maximum_throughput_drop_fraction_from_baseline"]
            )
        )
        comparison = {
            "applied": True,
            "reason": "baseline_already_satisfied_operator_targets",
            "primary_metric": primary,
            "primary_improvement_fraction": improvement,
            "minimum_primary_improvement_fraction": required_improvement,
            "primary_improvement_satisfied": improvement >= required_improvement,
            "completion_floor_from_baseline": completion_floor,
            "completion_guardrail_satisfied": float(
                aggregate["job_completion_rate"]
            )
            >= completion_floor,
            "throughput_floor_from_baseline": throughput_floor,
            "throughput_guardrail_satisfied": float(
                aggregate["throughput_jobs_per_step"]
            )
            >= throughput_floor,
        }
        comparison_satisfied = all(
            [
                bool(comparison["primary_improvement_satisfied"]),
                bool(comparison["completion_guardrail_satisfied"]),
                bool(comparison["throughput_guardrail_satisfied"]),
            ]
        )
    elif baseline is not None and not is_baseline:
        comparison = {
            "applied": False,
            "reason": (
                "baseline_failed_operator_targets; candidate acceptance uses "
                "the four aggregate operator targets"
            ),
        }

    # The user's four configured KPIs are the acceptance contract.  Baseline
    # comparisons remain useful diagnostics/ranking signals, but must not reject
    # a policy that already meets every requested target.
    accepted = aggregate_targets_satisfied
    reasons: list[str] = []
    for metric, check in checks.items():
        if not check["passed"]:
            direction_text = ">=" if check["direction"] == "min" else "<="
            reasons.append(
                f"{metric}={check['value']:.6g} does not meet "
                f"{direction_text} {check['threshold']:.6g}"
            )
    if (
        not aggregate_targets_satisfied
        and comparison.get("applied")
        and not comparison_satisfied
    ):
        if not comparison["primary_improvement_satisfied"]:
            reasons.append(
                f"{comparison['primary_metric']} improvement "
                f"{comparison['primary_improvement_fraction']:.3%} is below "
                f"{comparison['minimum_primary_improvement_fraction']:.3%}"
            )
        if not comparison["completion_guardrail_satisfied"]:
            reasons.append("completion regressed beyond the baseline guardrail")
        if not comparison["throughput_guardrail_satisfied"]:
            reasons.append("throughput regressed beyond the baseline guardrail")

    return {
        "accepted": bool(accepted),
        "aggregate_targets_satisfied": bool(aggregate_targets_satisfied),
        **validity,
        "operator_selection_key": list(operator_selection_key(aggregate, intent)),
        "comparison_to_baseline": comparison,
        "comparison_guardrails_satisfied": bool(comparison_satisfied),
        "metric_checks": checks,
        "weighted_violation_score": weighted_violation_score(aggregate, intent),
        "rejection_reasons": reasons,
    }


def make_comparison_plots(
    summary: pd.DataFrame,
    intent: Mapping[str, Any],
    output_dir: Path,
) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    plot_dir = output_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    ordered = summary.sort_values("evaluation_order").reset_index(drop=True)
    labels = [
        (
            f"eta={float(row['eta']):g}, C2={float(row['c2']):g}"
            if str(row.get("kind")) == "candidate"
            else str(row["label"])
        )
        for _, row in ordered.iterrows()
    ]
    x = np.arange(len(ordered))
    target_map = {
        "job_completion_rate": float(intent["targets"]["job_completion_rate_min"]),
        "throughput_jobs_per_step": float(
            intent["targets"]["throughput_jobs_per_step_min"]
        ),
        "mean_aori": float(intent["targets"]["mean_aori_max"]),
        "mean_aosi": float(intent["targets"]["mean_aosi_max"]),
    }
    directions = {
        "job_completion_rate": "min",
        "throughput_jobs_per_step": "min",
        "mean_aori": "max",
        "mean_aosi": "max",
    }
    titles = {
        "job_completion_rate": "Completion rate",
        "throughput_jobs_per_step": "Throughput (jobs/step)",
        "mean_aori": "Mean AoRI (steps)",
        "mean_aosi": "Mean AoSI (steps)",
    }
    pass_color = "#2f7d4a"
    fail_color = "#b84a3a"
    accepted_zone = "#dcefe3"
    rejected_zone = "#f5dfdc"
    scenario_label = (
        f"Scenario: {int(intent['load']['num_ues'])} UEs · "
        f"{int(intent['load']['num_sensors'])} sensors"
    )
    created: list[Path] = []

    fig, axes = plt.subplots(2, 3, figsize=(16, 9.5))
    for axis, metric in zip(axes.flat, target_map):
        values = pd.to_numeric(ordered[metric], errors="coerce")
        target = target_map[metric]
        direction = directions[metric]
        finite_values = values[np.isfinite(values)]
        combined = list(finite_values.astype(float)) + [target]
        data_min, data_max = min(combined), max(combined)
        span = max(data_max - data_min, abs(target) * 0.08, 0.02)
        lower = max(0.0, data_min - span * 0.45)
        upper = data_max + span * 0.55
        if metric == "job_completion_rate":
            lower = max(0.0, min(data_min, target) - 0.025)
            upper = min(1.01, max(data_max, target) + 0.015)
        axis.set_ylim(lower, upper)

        metric_passed = values.ge(target) if direction == "min" else values.le(target)
        colors = [pass_color if passed else fail_color for passed in metric_passed]
        if direction == "min":
            axis.axhspan(lower, target, color=rejected_zone, alpha=0.65, zorder=0)
            axis.axhspan(target, upper, color=accepted_zone, alpha=0.70, zorder=0)
            threshold_label = f"Accepted >= {target:g}"
        else:
            axis.axhspan(lower, target, color=accepted_zone, alpha=0.70, zorder=0)
            axis.axhspan(target, upper, color=rejected_zone, alpha=0.65, zorder=0)
            threshold_label = f"Accepted <= {target:g}"

        bars = axis.bar(x, values, color=colors, alpha=0.92, zorder=2)
        axis.axhline(
            target,
            color="#202020",
            linestyle="--",
            linewidth=1.6,
            zorder=3,
        )
        axis.text(
            0.99,
            target,
            threshold_label,
            transform=axis.get_yaxis_transform(),
            ha="right",
            va="bottom",
            fontsize=8,
            fontweight="bold",
            color="#202020",
        )
        for bar, value, passed in zip(bars, values, metric_passed):
            axis.annotate(
                f"{float(value):.3g}  {'PASS' if passed else 'FAIL'}",
                (bar.get_x() + bar.get_width() / 2, float(value)),
                xytext=(0, 4 if direction == "min" else -13),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
            )
        axis.set_title(titles[metric])
        axis.set_xticks(x)
        axis.set_xticklabels(labels, rotation=30, ha="right")
        axis.grid(axis="y", alpha=0.22, zorder=1)
        axis.set_axisbelow(True)

    action_axis = axes.flat[4]
    width = 0.38
    action_axis.bar(
        x - width / 2,
        ordered["mean_bw_split_to_ues"],
        width,
        label="Bandwidth to UEs",
        color="#4778a8",
    )
    action_axis.bar(
        x + width / 2,
        ordered["mean_comp_split_to_ues"],
        width,
        label="Compute to UEs",
        color="#8c6bb1",
    )
    action_axis.set_ylim(0.0, 1.0)
    action_axis.set_title("Mean PPO resource actions")
    action_axis.set_xticks(x)
    action_axis.set_xticklabels(labels, rotation=30, ha="right")
    action_axis.grid(axis="y", alpha=0.22)
    action_axis.legend(fontsize=8, loc="best")

    legend_axis = axes.flat[5]
    legend_axis.axis("off")
    legend_axis.legend(
        handles=[
            Patch(facecolor=pass_color, label="Metric passes its own threshold"),
            Patch(facecolor=fail_color, label="Metric fails its own threshold"),
            Patch(facecolor=accepted_zone, label="Acceptable KPI region"),
            Patch(facecolor=rejected_zone, label="Unacceptable KPI region"),
        ],
        loc="center",
        frameon=False,
        title="How to read the KPI panels",
    )
    fig.suptitle(
        "Policy KPI validation — green region shows the required side of each threshold"
        f"\n{scenario_label}",
        fontsize=14,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    comparison_path = plot_dir / "kpi_comparison.png"
    fig.savefig(comparison_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    created.append(comparison_path)

    candidates = ordered[ordered["kind"] == "candidate"].copy()
    if not candidates.empty:
        fig, axis = plt.subplots(figsize=(8, 6))
        scatter = axis.scatter(
            candidates["eta"],
            candidates["c2"],
            c=candidates["weighted_violation_score"],
            cmap="viridis_r",
            s=120,
            edgecolor="#222222",
        )
        for _, row in candidates.iterrows():
            axis.annotate(
                f"eta={float(row['eta']):g}, C2={float(row['c2']):g}",
                (float(row["eta"]), float(row["c2"])),
                xytext=(5, 5),
                textcoords="offset points",
            )
        axis.scatter(
            [float(intent["base_reward"]["eta"])],
            [float(intent["base_reward"]["c2"])],
            marker="*",
            s=220,
            color="#d62728",
            label="Unchanged base reward",
        )
        axis.set_xlabel("eta")
        axis.set_ylabel("C2")
        axis.set_title(
            f"Reward candidates and measured KPI violation\n{scenario_label}"
        )
        axis.grid(True, alpha=0.3)
        axis.legend()
        fig.colorbar(scatter, ax=axis, label="Weighted violation (lower is better)")
        fig.tight_layout()
        search_path = plot_dir / "candidate_search.png"
        fig.savefig(search_path, dpi=180, bbox_inches="tight")
        plt.close(fig)
        created.append(search_path)

    return created

def markdown_report(
    report: Mapping[str, Any],
    summary: pd.DataFrame,
) -> str:
    selected = report["selected_outcome"]
    llm = report.get("llm", {})
    llm_status = str(llm.get("status", "invoked"))
    if llm_status == "not_invoked":
        llm_text = "not invoked (baseline passed the operator gate)"
    elif llm.get("selected_model"):
        llm_text = (
            f"{llm['selected_model']} "
            f"({llm.get('parameter_size_reported') or 'parameter size not reported'})"
        )
    else:
        llm_text = llm_status
    lines = [
        f"# Intent adaptation result: {report['intent']['name']}",
        "",
        f"- Status: **{report['status']}**",
        f"- Run ID: {report['run_id']}",
        f"- Qwen: {llm_text}",
        f"- Candidates evaluated: {report['candidates_evaluated']} / "
        f"{report['candidate_budget']}",
        f"- Selected outcome: **{selected['label']}**",
        f"- Operator target satisfied: **{selected['accepted']}**",
        "",
        "## KPI comparison",
        "",
        "| Policy | eta | C2 | Completion | Throughput (jobs/step) | AoRI | AoSI | Accepted |",
        "|---|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for _, row in summary.sort_values("evaluation_order").iterrows():
        lines.append(
            "| {label} | {eta:.3f} | {c2:.3f} | {completion:.4f} | "
            "{throughput:.3f} | {aori:.3f} | {aosi:.3f} | "
            "{accepted} |".format(
                label=row["label"],
                eta=float(row["eta"]),
                c2=float(row["c2"]),
                completion=float(row["job_completion_rate"]),
                throughput=float(row["throughput_jobs_per_step"]),
                aori=float(row["mean_aori"]),
                aosi=float(row["mean_aosi"]),
                accepted="yes" if bool(row["accepted"]) else "no",
            )
        )
    lines += [
        "",
        "## Decision",
        "",
        str(report["decision_explanation"]),
        "",
        "One authoritative growing JSONL contains the original historical grid and "
        "every completed non-smoke candidate evaluation. Failed candidates are "
        "kept as negative evidence and immediately affect the next shortlist.",
        "",
    ]
    dataset = report.get("experiment_dataset", {})
    if isinstance(dataset, Mapping):
        lines += [
            "## Experiment dataset",
            "",
            f"- Total experiment rows: {dataset.get('total_records', 'unknown')}",
            f"- Historical rows: {dataset.get('static_records', 'unknown')}",
            "- Generated fine-tuning rows: "
            f"{dataset.get('dynamic_evaluation_records', 'unknown')}",
            "- Rows eligible for candidate evidence: "
            f"{dataset.get('eligible_for_candidate_evidence_records', 'unknown')}",
            "",
        ]
    best_attempt = report.get("best_attempt_policy")
    if isinstance(best_attempt, Mapping):
        lines += [
            "## Best unvalidated attempt",
            "",
            "- Alert: **All fine-tuned candidates failed at least one KPI.**",
            f"- Best available policy: {best_attempt.get('label')}",
            "- Selection basis: operator KPI priority, highest to lowest.",
            "- This copy is reported for operator review only; it did not satisfy "
            "the complete verifier and was not selected for automatic deployment.",
            "",
        ]
    return "\n".join(lines)

"""Independent dynamic-load manager for MetaLore.

Each load phase runs the existing intent-adaptation orchestrator in its own
subdirectory. Sensors remain fixed while a reproducible random walk changes UEs.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import secrets
import shutil
import subprocess
import sys
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from intent_adaptation.core import mirror_missing_experiments

DEFAULT_INTENT = PROJECT_ROOT / "intent_adaptation" / "default_intent.json"
ORCHESTRATOR = PROJECT_ROOT / "intent_adaptation" / "run_intent_adaptation.py"
KPI_SPECS = {
    "job_completion_rate": ("job_completion_rate_min", "min", "Completion"),
    "throughput_jobs_per_step": (
        "throughput_jobs_per_step_min",
        "min",
        "Throughput",
    ),
    "mean_aori": ("mean_aori_max", "max", "AoRI"),
    "mean_aosi": ("mean_aosi_max", "max", "AoSI"),
}


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _sync_previous_dynamic_datasets(main_dataset: Path) -> dict[str, Any]:
    run_datasets = sorted(
        (PROJECT_ROOT / "intent_runs").glob(
            "dynamic_*/data/experiments.jsonl"
        )
    )
    audits: list[dict[str, Any]] = []
    for run_dataset in run_datasets:
        audit = mirror_missing_experiments(run_dataset, main_dataset)
        if int(audit.get("appended_records", 0)) > 0:
            audits.append(audit)
    return {
        "main_dataset": str(main_dataset.resolve()),
        "run_datasets_checked": len(run_datasets),
        "appended_records": sum(
            int(audit["appended_records"]) for audit in audits
        ),
        "sources_with_new_records": audits,
    }


def _dynamic_settings(config: Mapping[str, Any]) -> dict[str, Any]:
    raw = config.get("dynamic", {})
    if not isinstance(raw, Mapping):
        raise ValueError("dynamic must be a JSON object")
    configured_seed = raw.get("random_seed")
    random_seed = (
        secrets.randbits(32)
        if configured_seed is None
        or str(configured_seed).strip().lower() in {"auto", "random"}
        else int(configured_seed)
    )
    settings = {
        "max_total_devices": int(raw.get("max_total_devices", 80)),
        "fixed_sensors": int(raw.get("fixed_sensors", 20)),
        "min_ues": int(raw.get("min_ues", 4)),
        "max_ues": int(raw.get("max_ues", 60)),
        "number_of_phases": int(raw.get("number_of_phases", 20)),
        "sampling": "balanced_low_medium_high",
        "random_seed": random_seed,
        "carry_forward_selected_policy": bool(
            raw.get(
                "carry_forward_selected_policy",
                raw.get("carry_forward_accepted_policy", True),
            )
        ),
        "continue_after_failure": bool(raw.get("continue_after_failure", True)),
    }
    if not 24 <= settings["max_total_devices"] <= 80:
        raise ValueError("dynamic.max_total_devices must be between 24 and 80")
    if settings["fixed_sensors"] != 20:
        raise ValueError("dynamic.fixed_sensors must be 20 for this scenario")
    maximum_allowed_ues = settings["max_total_devices"] - settings["fixed_sensors"]
    if not 4 <= settings["min_ues"] <= settings["max_ues"] <= maximum_allowed_ues:
        raise ValueError(
            "dynamic UE range must satisfy 4 <= min_ues <= max_ues <= "
            f"{maximum_allowed_ues}"
        )
    if settings["number_of_phases"] < 1:
        raise ValueError("dynamic.number_of_phases must be positive")
    return settings


def build_load_schedule(settings: Mapping[str, Any]) -> list[tuple[int, int]]:
    """Generate balanced random low/medium/high UE loads with 20 sensors."""

    minimum = int(settings["min_ues"])
    maximum = int(settings["max_ues"])
    sensors = int(settings["fixed_sensors"])
    phases = int(settings["number_of_phases"])
    rng = np.random.default_rng(int(settings["random_seed"]))
    bands = [
        values.astype(int)
        for values in np.array_split(np.arange(minimum, maximum + 1), 3)
        if len(values)
    ]
    band_order: list[int] = []
    while len(band_order) < phases:
        band_order.extend(int(value) for value in rng.permutation(len(bands)))
    schedule: list[tuple[int, int]] = []
    previous_ues: int | None = None
    for band_index in band_order[:phases]:
        candidates = bands[band_index]
        if previous_ues is not None:
            different = candidates[candidates != previous_ues]
            if len(different):
                candidates = different
        ues = int(rng.choice(candidates))
        schedule.append((ues, sensors))
        previous_ues = ues
    if any(
        ues + sensors > int(settings["max_total_devices"])
        for ues, sensors in schedule
    ):
        raise AssertionError("Generated dynamic load exceeds the combined-device cap")
    return schedule

def _phase_intent(
    template: Mapping[str, Any],
    config: Mapping[str, Any],
    ues: int,
    sensors: int,
    phase: int,
) -> dict[str, Any]:
    intent = deepcopy(dict(template))
    targets = {name: float(value) for name, value in config["targets"].items()}
    intent["name"] = f"dynamic_phase_{phase:03d}_{ues}ue_{sensors}sensor"
    intent["description"] = (
        f"Dynamic phase {phase}: {ues} UEs and {sensors} sensors; require "
        f"completion >= {float(targets['job_completion_rate_min']):g}, "
        f"throughput >= {float(targets['throughput_jobs_per_step_min']):g}, "
        f"AoRI <= {float(targets['mean_aori_max']):g}, and "
        f"AoSI <= {float(targets['mean_aosi_max']):g}."
    )
    intent["load"] = {"num_ues": int(ues), "num_sensors": int(sensors)}
    intent["targets"] = {name: float(value) for name, value in targets.items()}
    intent["operator_priority"] = deepcopy(config["operator_priority"])
    if "operational_validity_metrics" in config:
        intent.setdefault("selection", {})["operational_validity_metrics"] = deepcopy(
            config["operational_validity_metrics"]
        )
    intent["candidate_budget"] = int(config.get("max_candidates", 3))
    intent.setdefault("selection", {})["use_best_candidate_after_failure"] = True
    if isinstance(config.get("fine_tuning"), Mapping):
        intent["fine_tuning"].update(config["fine_tuning"])
    if isinstance(config.get("feasibility"), Mapping):
        intent["feasibility"] = {**config["feasibility"], "enabled": True}
    return intent


def _result_row(
    phase: int,
    ues: int,
    sensors: int,
    return_code: int,
    phase_dir: Path,
) -> dict[str, Any]:
    report_path = phase_dir / "final_report.json"
    if return_code != 0 or not report_path.exists():
        row = {
            "phase": phase,
            "num_ues": ues,
            "num_sensors": sensors,
            "total_devices": ues + sensors,
            "status": "phase_execution_failed",
            "accepted": False,
            "qwen_invoked": False,
            "candidates_evaluated": 0,
            "selected_label": "none",
            "selected_policy": None,
            "selected_kind": "none",
            "candidate_selected": False,
            "selection_improved": False,
            "selected_checkpoint_added_timesteps": None,
            "candidate_outcomes": [],
            "candidate_outcomes_json": "[]",
            "return_code": return_code,
        }
        row.update({metric: None for metric in KPI_SPECS})
        row.update({
            f"{prefix}_{metric}": None
            for prefix in ("before", "candidate") for metric in KPI_SPECS
        })
        return row
    report = _read_json(report_path)
    feasibility = report.get("feasibility_analysis") or {}
    selected = report["selected_outcome"]
    baseline = report.get("baseline_outcome") or {}
    candidate = (
        selected
        if selected.get("kind") == "candidate"
        else report.get("best_candidate_outcome") or {}
    )
    raw_candidates = report.get("candidate_outcomes")
    if not isinstance(raw_candidates, list):
        comparison_path = phase_dir / "policy_comparison.csv"
        if comparison_path.exists():
            comparison = pd.read_csv(comparison_path)
            raw_candidates = comparison.loc[
                comparison.get("kind", pd.Series(index=comparison.index)).eq(
                    "candidate"
                )
            ].to_dict(orient="records")
        else:
            raw_candidates = []
    candidate_outcomes: list[dict[str, Any]] = []
    selected_evaluation_id = selected.get("evaluation_id")
    selected_model_sha = selected.get("model_sha256")
    selected_label = selected.get("label")
    comparison_evaluation_id = candidate.get("evaluation_id")
    comparison_model_sha = candidate.get("model_sha256")
    comparison_label = candidate.get("label")
    for fallback_order, raw_candidate in enumerate(raw_candidates, start=1):
        if not isinstance(raw_candidate, Mapping):
            continue
        try:
            evaluation_order = int(raw_candidate.get("evaluation_order", fallback_order))
        except (TypeError, ValueError):
            evaluation_order = fallback_order
        outcome: dict[str, Any] = {
            "candidate_id": f"C{evaluation_order}",
            "evaluation_order": evaluation_order,
            "label": str(raw_candidate.get("label", f"Candidate {evaluation_order}")),
            "eta": raw_candidate.get("eta"),
            "c2": raw_candidate.get("c2"),
            "accepted": bool(raw_candidate.get("accepted", False)),
            "comparison_candidate": bool(
                (
                    comparison_evaluation_id is not None
                    and raw_candidate.get("evaluation_id") == comparison_evaluation_id
                )
                or (
                    comparison_model_sha is not None
                    and raw_candidate.get("model_sha256") == comparison_model_sha
                )
                or raw_candidate.get("label") == comparison_label
            ),
            "selected": bool(
                selected.get("kind") == "candidate"
                and (
                    (
                        selected_evaluation_id is not None
                        and raw_candidate.get("evaluation_id") == selected_evaluation_id
                    )
                    or (
                        selected_model_sha is not None
                        and raw_candidate.get("model_sha256") == selected_model_sha
                    )
                    or raw_candidate.get("label") == selected_label
                )
            ),
        }
        for metric in KPI_SPECS:
            try:
                value = float(raw_candidate.get(metric))
            except (TypeError, ValueError):
                value = math.nan
            outcome[metric] = value if math.isfinite(value) else None
        candidate_outcomes.append(outcome)
    candidate_outcomes.sort(key=lambda item: int(item["evaluation_order"]))
    row = {
        "phase": phase,
        "num_ues": ues,
        "num_sensors": sensors,
        "total_devices": ues + sensors,
        "status": str(report["status"]),
        "accepted": bool(selected["accepted"]),
        "feasibility_result": feasibility.get("feasibility_result"),
        "feasible_allocation_found": feasibility.get("feasible_allocation_found"),
        "feasibility_analysis_path": (
            str(phase_dir / "feasibility_analysis.json") if feasibility else None
        ),
        "best_allocation_bandwidth_to_ues": (
            feasibility.get("best_achievable_allocation_in_search", {}).get("bandwidth_to_ues")
        ),
        "best_allocation_compute_to_ues": (
            feasibility.get("best_achievable_allocation_in_search", {}).get("compute_to_ues")
        ),
        "qwen_invoked": bool(report.get("adaptation_gate", {}).get("qwen_invoked")),
        "candidates_evaluated": int(report.get("candidates_evaluated", 0)),
        "selected_label": str(selected["label"]),
        "selected_policy": str(phase_dir / "selected_policy.zip"),
        "selected_kind": str(selected.get("kind", "baseline")),
        "candidate_selected": selected.get("kind") == "candidate",
        "selection_improved": bool(report.get("selection_improved", False)),
        "before_policy": baseline.get("model_path"),
        "candidate_policy": candidate.get("model_path"),
        "selected_checkpoint_added_timesteps": selected.get("selected_checkpoint_added_timesteps"),
        "candidate_outcomes": candidate_outcomes,
        "candidate_outcomes_json": json.dumps(candidate_outcomes, sort_keys=True),
        "return_code": return_code,
    }
    for metric in KPI_SPECS:
        row[metric] = float(selected[metric])
        row[f"before_{metric}"] = baseline.get(metric)
        row[f"candidate_{metric}"] = candidate.get(metric)
    report_targets = report.get("intent", {}).get("targets", {})
    for target_name, value in report_targets.items():
        if target_name in {spec[0] for spec in KPI_SPECS.values()}:
            row[f"target_{target_name}"] = float(value)
    best_allocation = feasibility.get("best_achievable_allocation_in_search", {})
    for metric in KPI_SPECS:
        row[f"best_allocation_{metric}"] = best_allocation.get(metric)
        row[f"ppo_minus_best_allocation_{metric}"] = (
            feasibility.get("ppo_minus_best_allocation", {}).get(metric)
        )
    return row


def _run_phase(command: list[str], phase_dir: Path) -> int:
    """Stream one phase to the console and persist the same output locally."""

    log_path = phase_dir / "phase.log"
    # Keep the stream binary so Python's universal-newline handling cannot turn
    # tqdm's carriage-return redraws into a separate line for every update.
    with log_path.open("wb") as log:
        environment = os.environ.copy()
        environment["PYTHONUNBUFFERED"] = "1"
        environment["PYTHONIOENCODING"] = "utf-8"
        process = subprocess.Popen(
            command,
            cwd=PROJECT_ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=0,
            env=environment,
        )
        assert process.stdout is not None
        console = sys.stdout.buffer
        while True:
            chunk = process.stdout.read(4096)
            if chunk == b"":
                break
            console.write(chunk)
            console.flush()
            log.write(chunk)
            log.flush()
        return int(process.wait())


def _candidate_outcomes_from_row(row: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Return candidate measurements from an in-memory or CSV-loaded row."""

    raw = row.get("candidate_outcomes")
    if not isinstance(raw, (list, tuple)):
        raw = row.get("candidate_outcomes_json")
    if isinstance(raw, str) and raw.strip():
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            raw = []
    if not isinstance(raw, (list, tuple)):
        return []
    return [dict(item) for item in raw if isinstance(item, Mapping)]


def _as_bool(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes"}
    try:
        if pd.isna(value):
            return False
    except (TypeError, ValueError):
        pass
    return bool(value)


def _target_for_row(
    row: Mapping[str, Any], target_name: str, targets: Mapping[str, Any]
) -> float:
    raw_value = row.get(f"target_{target_name}", targets[target_name])
    try:
        value = float(raw_value)
    except (TypeError, ValueError):
        value = float(targets[target_name])
    return value if math.isfinite(value) else float(targets[target_name])


def _target_series(
    frame: pd.DataFrame, target_name: str, targets: Mapping[str, Any]
) -> np.ndarray:
    column = f"target_{target_name}"
    if column not in frame:
        return np.full(len(frame), float(targets[target_name]), dtype=float)
    values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
    fallback = float(targets[target_name])
    return np.where(np.isfinite(values), values, fallback)


def _recovery_transition(row: Mapping[str, Any]) -> str:
    return "FALSE -> TRUE" if _as_bool(row.get("accepted")) else "FALSE -> FALSE"


def make_dynamic_plots(
    frame: pd.DataFrame,
    targets: Mapping[str, Any],
    output_dir: Path,
    maximum_total: int,
) -> list[Path]:
    plot_dir = output_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    valid = frame.dropna(subset=list(KPI_SPECS)).copy()
    if valid.empty:
        return []
    phases = valid["phase"].astype(int).to_numpy()
    created: list[Path] = []
    load_labels = [
        f"P{int(row.phase)}\n{int(row.num_ues)} UEs"
        for row in valid.itertuples(index=False)
    ]

    figure_width = max(16, min(30, len(phases) * 0.25))
    tick_step = max(1, math.ceil(len(phases) / 30))
    visible_phases = phases[::tick_step]
    visible_labels = load_labels[::tick_step]
    fig, axes = plt.subplots(2, 1, figsize=(figure_width, 9), sharex=True)
    axes[0].stackplot(
        phases,
        valid["num_ues"],
        valid["num_sensors"],
        labels=["UEs", "Sensors"],
        colors=["#4778a8", "#8c6bb1"],
        alpha=0.9,
    )
    axes[0].axhline(
        maximum_total,
        color="#222222",
        linestyle="--",
        linewidth=1.4,
        label=f"Maximum total = {maximum_total}",
    )
    axes[0].set_ylabel("Active devices")
    axes[0].set_title("Dynamic load")
    axes[0].grid(axis="y", alpha=0.22)
    axes[0].legend(loc="upper left", ncol=3)

    for metric, (target_name, direction, label) in KPI_SPECS.items():
        phase_targets = _target_series(valid, target_name, targets)
        values = pd.to_numeric(valid[metric], errors="coerce").to_numpy(dtype=float)
        compliance_ratio = (
            phase_targets / np.maximum(values, 1e-12)
            if direction == "min"
            else values / np.maximum(phase_targets, 1e-12)
        )
        axes[1].plot(phases, compliance_ratio, marker="o", linewidth=1.7, label=label)
    axes[1].axhspan(0.0, 1.0, color="#dcefe3", alpha=0.7)
    axes[1].axhline(1.0, color="#222222", linestyle="--", linewidth=1.4)
    axes[1].set_xlabel("Dynamic phase")
    axes[1].set_ylabel("KPI / threshold ratio")
    axes[1].set_title("KPI compliance (accepted region at or below 1.0)")
    axes[1].set_xticks(visible_phases)
    axes[1].set_xticklabels(visible_labels, rotation=45, ha="right")
    axes[1].grid(alpha=0.22)
    axes[1].legend(loc="upper left", ncol=4)
    fig.suptitle("Dynamic Overview", y=0.99)
    fig.text(0.5, 0.955, "Sensors fixed = 20", ha="center")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    overview = plot_dir / "dynamic_overview.png"
    fig.savefig(overview, dpi=180, bbox_inches="tight")
    plt.close(fig)
    created.append(overview)

    fig, axes = plt.subplots(2, 2, figsize=(figure_width, 9), sharex=True)
    for axis, (metric, (target_name, direction, label)) in zip(
        axes.flat, KPI_SPECS.items()
    ):
        values = pd.to_numeric(valid[metric], errors="coerce").to_numpy(dtype=float)
        phase_targets = _target_series(valid, target_name, targets)
        axis.plot(
            phases,
            values,
            marker="o",
            color="#4778a8",
            linewidth=1.8,
            label="Policy used after phase",
        )
        finite_values = [float(value) for value in values if math.isfinite(float(value))]
        finite_targets = [
            float(value) for value in phase_targets if math.isfinite(float(value))
        ]
        data_min = min([*finite_values, *finite_targets])
        data_max = max([*finite_values, *finite_targets])
        padding = max((data_max - data_min) * 0.05, abs(data_max) * 0.005, 0.001)
        lower = data_min - padding
        upper = data_max + padding
        if upper <= lower:
            upper = lower + 1.0
        axis.set_ylim(lower, upper)
        axis.plot(
            phases, phase_targets, color="#222222", linestyle="--",
            linewidth=1.3, label="Target",
        )
        comparator = ">=" if direction == "min" else "<="
        if direction == "min":
            axis.fill_between(
                phases, phase_targets, upper, color="#dcefe3", alpha=0.55
            )
        else:
            axis.fill_between(
                phases, lower, phase_targets, color="#dcefe3", alpha=0.55
            )
        target_value = float(phase_targets[-1])
        axis.annotate(
            f"Accepted {comparator} {target_value:g}",
            xy=(phases[-1], target_value),
            xytext=(-4, 2),
            textcoords="offset points",
            ha="right",
            va="bottom",
            fontsize=8,
            bbox={
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.82,
                "pad": 1.2,
            },
        )
        axis.set_title(label)
        axis.set_xlabel("Dynamic phase")
        axis.set_xticks(visible_phases)
        axis.set_xticklabels(visible_labels, rotation=45, ha="right")
        axis.grid(alpha=0.22)
        axis.legend(loc="best", fontsize=8)
    fig.suptitle("Dynamic KPIs", y=0.99)
    fig.text(0.5, 0.955, "Sensors fixed = 20", ha="center")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    kpis = plot_dir / "dynamic_kpis.png"
    fig.savefig(kpis, dpi=180, bbox_inches="tight")
    plt.close(fig)
    created.append(kpis)

    recovery_groups: list[tuple[pd.Series, dict[str, Any]]] = []
    for _, row in valid.loc[
        valid["qwen_invoked"].fillna(False).astype(bool)
    ].iterrows():
        # The timeline stores the selected candidate, or the best measured
        # rejected candidate when the incoming policy was retained.
        candidate: dict[str, Any] = {}
        for metric in KPI_SPECS:
            try:
                candidate[metric] = float(row[f"candidate_{metric}"])
            except (KeyError, TypeError, ValueError):
                candidate[metric] = math.nan
        if all(math.isfinite(candidate[metric]) for metric in KPI_SPECS):
            recovery_groups.append((row, candidate))

    accepted_examples = [
        item for item in recovery_groups if _as_bool(item[0].get("accepted"))
    ][:2]
    failed_examples = [
        item for item in recovery_groups if not _as_bool(item[0].get("accepted"))
    ][:1]
    examples = accepted_examples + failed_examples
    if examples:
        fig, axes = plt.subplots(2, 2, figsize=(max(13, 4.5 * len(examples)), 9))
        positions = [(3.0 * index, 3.0 * index + 1.0) for index in range(len(examples))]
        tick_positions = [value for pair in positions for value in pair]
        tick_labels = [
            label
            for row, _ in examples
            for label in (
                f"P{int(row['phase'])} | {int(row['num_ues'])} UEs\nBefore/base",
                "After fine-tuning",
            )
        ]
        for axis, (metric, (target_name, direction, label)) in zip(
            axes.flat, KPI_SPECS.items()
        ):
            plotted_values: list[float] = []
            for (row, candidate), (before_x, after_x) in zip(examples, positions):
                before = float(row[f"before_{metric}"])
                after = float(candidate[metric])
                target = _target_for_row(row, target_name, targets)
                plotted_values.extend((before, after, target))
                accepted = _as_bool(row.get("accepted"))
                color = "#2f855a" if accepted else "#b84a3a"
                axis.plot(
                    [before_x, after_x], [before, after], color="#888888",
                    linewidth=1.2, zorder=2,
                )
                axis.scatter([before_x], [before], marker="o", facecolors="white",
                             edgecolors="#444444", s=55, zorder=4)
                axis.scatter([after_x], [after], marker="D", color=color,
                             edgecolors="#222222", s=55, zorder=4)
                axis.plot([before_x - 0.3, after_x + 0.3], [target, target],
                          color="#222222", linestyle="--", linewidth=1.2,
                          label="Target" if before_x == 0 else None)
                for x, value in ((before_x, before), (after_x, after)):
                    axis.annotate(f"{value:.4g}", (x, value), xytext=(0, 7),
                                  textcoords="offset points", ha="center", fontsize=8)
                if metric == "job_completion_rate":
                    axis.text((before_x + after_x) / 2, 0.97,
                              "Accepted" if accepted else "Not Accepted",
                              transform=axis.get_xaxis_transform(), ha="center",
                              va="top", color=color, fontsize=9, fontweight="bold")
            data_min, data_max = min(plotted_values), max(plotted_values)
            padding = max((data_max - data_min) * 0.12, abs(data_max) * 0.005, 0.001)
            axis.set_ylim(data_min - padding, data_max + padding)
            axis.set_xlim(-0.55, positions[-1][1] + 0.55)
            axis.set_title(label)
            axis.set_ylabel(label)
            axis.set_xticks(tick_positions)
            axis.set_xticklabels(tick_labels, fontsize=8)
            axis.grid(axis="y", alpha=0.22)
            axis.legend(loc="best", fontsize=8)
        fig.suptitle("Fine-Tuning Results", y=0.99)
        fig.text(0.5, 0.955, "Sensors fixed = 20", ha="center")
        if len(accepted_examples) < 2:
            fig.text(0.5, 0.932,
                     f"Only {len(accepted_examples)} accepted adaptation(s) were measured.",
                     ha="center", fontsize=9)
        fig.tight_layout(rect=(0, 0, 1, 0.91))
        fine_tuning_plot = plot_dir / "dynamic_fine_tuning.png"
        fig.savefig(fine_tuning_plot, dpi=180, bbox_inches="tight")
        plt.close(fig)
        created.append(fine_tuning_plot)
    return created


def _markdown_report(
    frame: pd.DataFrame,
    schedule: list[tuple[int, int]],
    plots: list[Path],
) -> str:
    target_names = [spec[0] for spec in KPI_SPECS.values()]
    global_targets: dict[str, float] = {}
    for name in target_names:
        column = f"target_{name}"
        if column in frame:
            values = pd.to_numeric(frame[column], errors="coerce").dropna()
            if len(values):
                global_targets[name] = float(values.iloc[0])
    target_summary = (
        "- Global targets: "
        f"completion >= {global_targets['job_completion_rate_min']:g}, "
        f"throughput >= {global_targets['throughput_jobs_per_step_min']:g}, "
        f"AoRI <= {global_targets['mean_aori_max']:g}, "
        f"AoSI <= {global_targets['mean_aosi_max']:g}."
        if len(global_targets) == len(target_names)
        else "- Global targets: unavailable because no phase completed evaluation."
    )
    lines = [
        "# Dynamic MetaLore run",
        "",
        target_summary,
        f"- Load phases completed: {len(frame)} / {len(schedule)}",
        f"- Accepted phases: {int(frame['accepted'].fillna(False).sum())}",
        f"- Adaptation phases: {int(frame['qwen_invoked'].fillna(False).sum())}",
        f"- Accepted adaptations: {int((frame['qwen_invoked'].fillna(False).astype(bool) & frame['accepted'].fillna(False).astype(bool)).sum())}",
        f"- Failed adaptations: {int((frame['qwen_invoked'].fillna(False).astype(bool) & ~frame['accepted'].fillna(False).astype(bool)).sum())}",
        "- Failures do not stop subsequent load phases.",
        "",
        "| Phase | UEs | Sensors | Total | Completion | Throughput | AoRI | AoSI | Accepted | Adapted | Recovery |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|---|",
    ]
    for _, row in frame.iterrows():
        def value(name: str) -> str:
            raw = row.get(name)
            return "-" if pd.isna(raw) else f"{float(raw):.4f}"

        lines.append(
            f"| {int(row['phase'])} | {int(row['num_ues'])} | "
            f"{int(row['num_sensors'])} | {int(row['total_devices'])} | "
            f"{value('job_completion_rate')} | {value('throughput_jobs_per_step')} | "
            f"{value('mean_aori')} | {value('mean_aosi')} | "
            f"{'yes' if bool(row['accepted']) else 'no'} | "
            f"{'yes' if bool(row['qwen_invoked']) else 'no'} | "
            f"{_recovery_transition(row) if bool(row['qwen_invoked']) else '-'} |"
        )
    if "before_policy_version" in frame:
        lines += [
            "", "## Recovery policy chain", "",
            "Both policies are evaluated at the same phase load and evaluation seeds. "
            "Operational validity is checked first. Among valid policies, satisfied "
            "higher-priority targets have zero remaining gap and selection compares "
            "the next target. A selected improvement may still miss some targets.",
            "",
            "| Phase | Active before | Fine-tuned candidate | Selected | Used next | Recovery |",
            "|---:|---|---|---|---|---|",
        ]
        for _, row in frame.loc[frame["qwen_invoked"].fillna(False).astype(bool)].iterrows():
            candidate_label = (
                row["candidate_policy_version"]
                if pd.notna(row.get("candidate_policy")) else "No completed candidate"
            )
            lines.append(
                f"| {int(row['phase'])} | {row['before_policy_version']} | "
                f"{candidate_label} | {row['selected_policy_version']} | "
                f"{row['next_policy_version']} | {_recovery_transition(row)} |"
            )
    candidate_measurements: list[tuple[pd.Series, dict[str, Any]]] = []
    for _, row in frame.loc[
        frame["qwen_invoked"].fillna(False).astype(bool)
    ].iterrows():
        candidate_measurements.extend(
            (row, outcome) for outcome in _candidate_outcomes_from_row(row)
        )
    if candidate_measurements:
        lines += [
            "",
            "## Fine-tuning candidate key",
            "",
            "C1, C2, and later IDs are the evaluation order within one phase. "
            "This table retains every measured candidate. The Fine-Tuning Results "
            "figure shows at most two genuinely accepted phases and one failed phase, "
            "with before/base, after, target, and acceptance for each KPI.",
            "",
            "| Phase | ID | Reward settings | Selected | All targets met | Completion | Throughput | AoRI | AoSI |",
            "|---:|---:|---|:---:|:---:|---:|---:|---:|---:|",
        ]

        def candidate_value(outcome: Mapping[str, Any], name: str) -> str:
            try:
                raw = float(outcome.get(name))
            except (TypeError, ValueError):
                return "-"
            return f"{raw:.6g}" if math.isfinite(raw) else "-"

        for phase_row, outcome in candidate_measurements:
            candidate_id = outcome.get(
                "candidate_id",
                f"C{int(outcome.get('evaluation_order', 0))}",
            )
            reward_settings = str(outcome.get("label", "-")).replace("|", r"\|")
            lines.append(
                f"| {int(phase_row['phase'])} | {candidate_id} | {reward_settings} | "
                f"{'yes' if bool(outcome.get('selected')) else 'no'} | "
                f"{'yes' if bool(outcome.get('accepted')) else 'no'} | "
                f"{candidate_value(outcome, 'job_completion_rate')} | "
                f"{candidate_value(outcome, 'throughput_jobs_per_step')} | "
                f"{candidate_value(outcome, 'mean_aori')} | "
                f"{candidate_value(outcome, 'mean_aosi')} |"
            )
    if "feasibility_result" in frame:
        audited = frame.loc[frame["feasibility_result"].notna()]
        if not audited.empty:
            lines += [
                "", "## Resource-allocation feasibility", "",
                "Each audit evaluates legal fixed bandwidth and compute splits over "
                "multiple episodes. A missing feasible split is an empirical result "
                "for this grid, not a proof about every adaptive policy.", "",
                "| Phase | UEs | Result | Bandwidth to UEs | Compute to UEs | Best completion | Best throughput | Best AoRI | Best AoSI | PPO minus best AoRI | PPO minus best AoSI |",
                "|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
            for _, row in audited.iterrows():
                def audit_value(name: str) -> str:
                    raw = row.get(name)
                    return "-" if pd.isna(raw) else f"{float(raw):.4f}"

                result = str(row["feasibility_result"]).replace("|", r"\|")
                lines.append(
                    f"| {int(row['phase'])} | {int(row['num_ues'])} | {result} | "
                    f"{audit_value('best_allocation_bandwidth_to_ues')} | "
                    f"{audit_value('best_allocation_compute_to_ues')} | "
                    f"{audit_value('best_allocation_job_completion_rate')} | "
                    f"{audit_value('best_allocation_throughput_jobs_per_step')} | "
                    f"{audit_value('best_allocation_mean_aori')} | "
                    f"{audit_value('best_allocation_mean_aosi')} | "
                    f"{audit_value('ppo_minus_best_allocation_mean_aori')} | "
                    f"{audit_value('ppo_minus_best_allocation_mean_aosi')} |"
                )
    lines += ["", "## Plots", ""]
    lines.extend(f"- {path}" for path in plots)
    return "\n".join(lines) + "\n"


def run(config_path: Path, output_dir: Path) -> int:
    config = _read_json(config_path)
    template = _read_json(DEFAULT_INTENT)
    settings = _dynamic_settings(config)
    schedule = build_load_schedule(settings)

    output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(config_path, output_dir / "run_config.json")
    source_dataset = PROJECT_ROOT / "data" / "experiments.jsonl"
    run_dataset = output_dir / "data" / "experiments.jsonl"
    run_dataset.parent.mkdir(parents=True, exist_ok=True)
    if not source_dataset.exists():
        raise FileNotFoundError(f"Experiment dataset not found: {source_dataset}")
    startup_sync_audit = _sync_previous_dynamic_datasets(source_dataset)
    _write_json(
        output_dir / "main_dataset_sync_audit.json",
        startup_sync_audit,
    )
    shutil.copy2(source_dataset, run_dataset)
    _write_json(output_dir / "dynamic_schedule.json", {"loads": schedule, **settings})
    current_policy: Path | None = None
    current_version = "Base PPO"
    policy_generation = 0
    known_infeasible_loads: set[tuple[int, int]] = set()
    rows: list[dict[str, Any]] = []

    print("\n=== INDEPENDENT DYNAMIC MODE ===")
    print("Load schedule:", " -> ".join(f"{u}UE/{s}S" for u, s in schedule))
    print("Maximum combined devices:", settings["max_total_devices"])
    print("Failures are reported and the next phase continues.")

    for phase, (ues, sensors) in enumerate(schedule, start=1):
        phase_dir = output_dir / "phases" / f"{phase:03d}_{ues}ue_{sensors}sensor"
        phase_dir.mkdir(parents=True, exist_ok=False)
        intent = _phase_intent(template, config, ues, sensors, phase)
        if "feasibility" in intent:
            intent["feasibility"]["cache_dir"] = str(output_dir / "feasibility_cache")
            intent["feasibility"]["known_infeasible"] = (ues, sensors) in known_infeasible_loads
        intent_path = phase_dir / "requested_intent.json"
        _write_json(intent_path, intent)
        command = [
            sys.executable,
            "-u",
            str(ORCHESTRATOR),
            "--intent",
            str(intent_path),
            "--output-dir",
            str(phase_dir),
            "--dataset",
            str(run_dataset),
            "--mirror-dataset",
            str(source_dataset),
            "--ollama-model",
            str(config.get("ollama_model", "auto")),
        ]
        phase_input_policy: Path | None = None
        if current_policy is not None:
            # The shared active_policy.zip changes after later recoveries. Give
            # every phase an immutable input copy so its report path and SHA
            # remain reproducible after the dynamic run finishes.
            phase_input_policy = phase_dir / "incoming_policy.zip"
            shutil.copy2(current_policy, phase_input_policy)
            command.extend(["--base-model", str(phase_input_policy)])
        if bool(config.get("progress_bar", True)):
            command.append("--progress-bar")
        if bool(config.get("allow_deterministic_fallback", False)):
            command.append("--allow-deterministic-fallback")

        print(f"\n=== DYNAMIC PHASE {phase}/{len(schedule)}: {ues} UEs / {sensors} sensors ===")
        return_code = _run_phase(command, phase_dir)
        row = _result_row(phase, ues, sensors, return_code, phase_dir)
        row["incoming_policy"] = (
            str(phase_input_policy) if phase_input_policy is not None else None
        )
        row["before_policy_version"] = current_version
        if row["candidate_selected"]:
            policy_generation += 1
            selected_version = f"PPO v{policy_generation}"
        else:
            selected_version = current_version
        row["selected_policy_version"] = selected_version
        row["candidate_policy_version"] = (
            selected_version if row["candidate_selected"] else f"Candidate P{phase}"
        )
        row["policy_carried_forward"] = False
        if (
            return_code == 0
            and settings["carry_forward_selected_policy"]
            and row["selected_policy"]
            and (row["accepted"] or row["selection_improved"])
        ):
            # Each phase retains its own immutable selected_policy.zip; this
            # working copy is the exact checkpoint used to start the next phase.
            carried = output_dir / "active_policy.zip"
            shutil.copy2(Path(str(row["selected_policy"])), carried)
            current_policy = carried
            current_version = selected_version
            row["policy_carried_forward"] = True
            print("Selected policy carried into the next load phase:", current_version)
            if not row["accepted"]:
                print("Priority targets improved; some operator targets remain unsatisfied.")
        row["next_policy_version"] = current_version
        if row.get("feasible_allocation_found") is False:
            known_infeasible_loads.add((ues, sensors))
        rows.append(row)
        pd.DataFrame(rows).to_csv(output_dir / "dynamic_timeline.csv", index=False)
        _write_json(output_dir / "dynamic_progress.json", {"phases": rows})
        if return_code != 0 and not settings["continue_after_failure"]:
            break

    frame = pd.DataFrame(rows)
    plots = make_dynamic_plots(
        frame,
        config["targets"],
        output_dir,
        int(settings["max_total_devices"]),
    )
    report = {
        "mode": "dynamic",
        "random_initial_load": {
            "num_ues": schedule[0][0],
            "num_sensors": schedule[0][1],
        },
        "random_seed": settings["random_seed"],
        "maximum_total_devices": settings["max_total_devices"],
        "scheduled_phases": len(schedule),
        "completed_phases": len(rows),
        "accepted_phases": int(frame["accepted"].fillna(False).sum()),
        "adaptation_phases": int(frame["qwen_invoked"].fillna(False).sum()),
        "accepted_adaptations": int((frame["qwen_invoked"].fillna(False).astype(bool) & frame["accepted"].fillna(False).astype(bool)).sum()),
        "failed_adaptations": int((frame["qwen_invoked"].fillna(False).astype(bool) & ~frame["accepted"].fillna(False).astype(bool)).sum()),
        "failed_adaptations_with_feasible_fixed_allocation": int((frame["qwen_invoked"].fillna(False).astype(bool) & frame.get("feasible_allocation_found", pd.Series(index=frame.index, dtype=object)).eq(True)).sum()),
        "failed_adaptations_without_feasible_fixed_allocation": int((frame["qwen_invoked"].fillna(False).astype(bool) & frame.get("feasible_allocation_found", pd.Series(index=frame.index, dtype=object)).eq(False)).sum()),
        "continued_after_failures": settings["continue_after_failure"],
        "carry_forward_selected_policy": settings["carry_forward_selected_policy"],
        "active_policy_version": current_version,
        "self_contained_dataset": str(run_dataset),
        "main_experiment_dataset": str(source_dataset),
        "plots": [str(path) for path in plots],
        "phases": rows,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    _write_json(output_dir / "dynamic_report.json", report)
    (output_dir / "dynamic_report.md").write_text(
        _markdown_report(frame, schedule, plots), encoding="utf-8"
    )
    print("\n=== DYNAMIC RUN COMPLETE ===")
    print("Phases completed:", len(rows), "/", len(schedule))
    print("Timeline:", output_dir / "dynamic_timeline.csv")
    print("Report:", output_dir / "dynamic_report.md")
    print("Plots:", output_dir / "plots")
    return 0 if len(rows) == len(schedule) else 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run isolated MetaLore dynamic mode")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    return run(Path(args.config).resolve(), Path(args.output_dir).resolve())


if __name__ == "__main__":
    raise SystemExit(main())

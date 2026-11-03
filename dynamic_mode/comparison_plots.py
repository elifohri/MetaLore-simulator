"""Compare an active policy and its measured recovery candidate at the same load."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


KPI_SPECS = {
    "job_completion_rate": ("job_completion_rate_min", "min", "Completion rate"),
    "throughput_jobs_per_step": (
        "throughput_jobs_per_step_min", "min", "Throughput (jobs/step)"
    ),
    "mean_aori": ("mean_aori_max", "max", "AoRI"),
    "mean_aosi": ("mean_aosi_max", "max", "AoSI"),
}
BEFORE_COLOR = "#4778a8"
CANDIDATE_COLOR = "#de8f3f"
ACCEPTABLE_COLOR = "#dcefe3"


def _flag(value: Any) -> bool:
    if pd.isna(value):
        return False
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes"}
    return bool(value)


def _label(row: pd.Series, name: str, fallback: str) -> str:
    value = row.get(name)
    return fallback if pd.isna(value) else str(value)


def _target_region(axis: Any, values: np.ndarray, target: float, direction: str) -> None:
    # Bars start at zero so a small difference is not exaggerated by truncating the axis.
    lower = min(0.0, float(np.min(values)), target)
    upper = max(0.0, float(np.max(values)), target)
    extent = upper - lower or 1.0
    upper += extent * 0.18
    if lower < 0.0:
        lower -= extent * 0.08
    axis.set_ylim(lower, upper)
    axis.axhspan(
        target if direction == "min" else lower,
        upper if direction == "min" else target,
        color=ACCEPTABLE_COLOR,
        alpha=0.7,
        zorder=0,
    )
    axis.axhline(target, color="#222222", linestyle="--", linewidth=1.3)
    inequality = ">=" if direction == "min" else "<="
    axis.text(
        0.99, target, f"Accepted {inequality} {target:g}",
        transform=axis.get_yaxis_transform(),
        ha="right", va="bottom", fontsize=8,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.75, "pad": 1},
    )
    axis.set_axisbelow(True)
    axis.grid(axis="y", alpha=0.22)


def _legend(fig: Any, before: str, candidate: str) -> None:
    fig.legend(
        handles=[
            Patch(facecolor=BEFORE_COLOR, label=before),
            Patch(facecolor=CANDIDATE_COLOR, label=candidate),
            Line2D([0], [0], color="#222222", linestyle="--", label="Target"),
            Patch(facecolor=ACCEPTABLE_COLOR, label="Acceptable region"),
        ],
        loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.015), frameon=False,
    )


def _comparison_figure(row: pd.Series, targets: Mapping[str, Any]) -> Any:
    before = _label(row, "before_policy_version", "Active PPO")
    candidate = _label(row, "candidate_policy_version", "Fine-tuned PPO")
    selected = _label(row, "selected_policy_version", before)
    candidate_selected = _flag(row.get("candidate_selected", False))
    candidate_satisfied = all(
        float(row[f"candidate_{metric}"]) >= float(targets[target_name])
        if direction == "min"
        else float(row[f"candidate_{metric}"]) <= float(targets[target_name])
        for metric, (target_name, direction, _) in KPI_SPECS.items()
    )
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for axis, (metric, (target_name, direction, label)) in zip(axes.flat, KPI_SPECS.items()):
        values = np.array([row[f"before_{metric}"], row[f"candidate_{metric}"]], dtype=float)
        _target_region(axis, values, float(targets[target_name]), direction)
        bars = axis.bar([0, 1], values, width=0.52, color=[BEFORE_COLOR, CANDIDATE_COLOR])
        axis.bar_label(bars, labels=[f"{value:.5g}" for value in values], padding=4, fontsize=10)
        delta = float(values[1] - values[0])
        favorable = delta if direction == "min" else -delta
        change = "improved" if favorable > 0 else "regressed" if favorable < 0 else "unchanged"
        axis.set_title(f"{label} | change {delta:+.5g} ({change})", fontsize=10)
        axis.set_xticks([0, 1], [f"Before: {before}", f"Candidate: {candidate}"])
        axis.set_ylabel(label)
    outcome = "candidate selected" if candidate_selected else "candidate not selected"
    fig.suptitle(
        f"Recovery at phase {int(row['phase'])}: {before} vs {candidate}\n"
        f"Same load: {int(row['num_ues'])} UEs / {int(row['num_sensors'])} sensors | {outcome}\n"
        f"Candidate meets all targets: {'yes' if candidate_satisfied else 'no'} | "
        f"Selected policy: {selected} (all targets met: {'yes' if _flag(row.get('accepted', False)) else 'no'})",
        fontsize=11,
    )
    _legend(fig, f"Before: {before}", f"Candidate: {candidate}")
    fig.tight_layout(rect=(0, 0.075, 1, 0.99))
    return fig


def _combined_figure(recoveries: pd.DataFrame, targets: Mapping[str, Any]) -> Any:
    count = len(recoveries)
    fig, axes = plt.subplots(2, 2, figsize=(max(14, min(32, count * 2.7)), 10))
    positions = np.arange(count)
    labels = []
    for _, row in recoveries.iterrows():
        before = _label(row, "before_policy_version", "Active PPO")
        candidate = _label(row, "candidate_policy_version", "Fine-tuned PPO")
        status = "selected" if _flag(row.get("candidate_selected", False)) else "rejected"
        labels.append(
            f"P{int(row['phase'])}: {int(row['num_ues'])}UE/{int(row['num_sensors'])}S\n"
            f"{before} -> {candidate}\nCandidate {status}"
        )
    for axis, (metric, (target_name, direction, label)) in zip(axes.flat, KPI_SPECS.items()):
        before_values = recoveries[f"before_{metric}"].to_numpy(dtype=float)
        candidate_values = recoveries[f"candidate_{metric}"].to_numpy(dtype=float)
        _target_region(
            axis, np.concatenate([before_values, candidate_values]), float(targets[target_name]), direction
        )
        before_bars = axis.bar(positions - 0.19, before_values, width=0.36, color=BEFORE_COLOR)
        candidate_bars = axis.bar(positions + 0.19, candidate_values, width=0.36, color=CANDIDATE_COLOR)
        for bars, values in ((before_bars, before_values), (candidate_bars, candidate_values)):
            axis.bar_label(
                bars, labels=[f"{value:.5g}" for value in values], padding=3,
                fontsize=8, rotation=90 if count > 6 else 0,
            )
        axis.set_title(label)
        axis.set_ylabel(label)
        axis.set_xticks(positions, labels, rotation=35 if count > 3 else 0,
                        ha="right" if count > 3 else "center", fontsize=8)
    fig.suptitle(
        "PPO recovery comparisons across dynamic phases\n"
        "Each pair is evaluated at the same phase load; model versions follow the active policy",
        fontsize=12,
    )
    _legend(fig, "Active PPO before recovery", "Fine-tuned candidate")
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    return fig


def make_recovery_comparison_plots(
    frame: pd.DataFrame,
    targets: Mapping[str, Any],
    output_dir: Path,
) -> list[Path]:
    """Plot measured before/candidate values, excluding recoveries with missing measurements.

    The caller provides both evaluations at the current phase's load. Candidate
    values remain visible even when the active policy wins the selection.
    """
    required = [f"{prefix}_{metric}" for prefix in ("before", "candidate") for metric in KPI_SPECS]
    if "qwen_invoked" not in frame or any(column not in frame for column in required):
        return []
    recoveries = frame.loc[frame["qwen_invoked"].map(_flag)].copy()
    recoveries[required] = recoveries[required].apply(pd.to_numeric, errors="coerce")
    recoveries = recoveries.loc[np.isfinite(recoveries[required].to_numpy(dtype=float)).all(axis=1)]
    if recoveries.empty:
        return []
    recoveries = recoveries.sort_values("phase", kind="stable")
    plot_dir = Path(output_dir) / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []
    for _, row in recoveries.iterrows():
        fig = _comparison_figure(row, targets)
        path = plot_dir / f"recovery_phase_{int(row['phase']):03d}.png"
        fig.savefig(path, dpi=180, bbox_inches="tight")
        plt.close(fig)
        created.append(path)
    fig = _combined_figure(recoveries, targets)
    path = plot_dir / "dynamic_recovery_comparisons.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    created.append(path)
    return created

"""Priority-aware fixed-action feasibility diagnostic for MetaLore.

Purpose
-------
This script DOES NOT train PPO and DOES NOT search eta/C2.
It directly sweeps the two real control actions:

  Pc / rho_C : communication (bandwidth) fraction given to UEs
  Pp / rho_P : processing (MEC compute) fraction given to UEs

Sensors receive the complements (1-Pc) and (1-Pp).

It answers three separate questions:
1) Can priority #1 be satisfied by any tested static Pc/Pp allocation?
2) Can priorities #1 and #2 be satisfied simultaneously?
3) Can the complete operator intent be satisfied?

If a feasible static point exists but PPO fine-tuning fails to reach it, this is
strong evidence of an optimization/reward/training problem rather than a raw
resource-action-space impossibility.

If no static point is found, that is a feasibility warning, not a mathematical
proof that no dynamic policy could ever work.

Example
-------
python diagnose_priority_feasibility.py --config run_config.json --ues 58 --sensors 22 --grid-step 0.05 --episodes 3
"""

from __future__ import annotations

import argparse
import json
import math
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from intent_adaptation.core import load_intent, summarize_episode_metrics
from intent_adaptation.dynamic_env import DynamicLoadSingleCellEnv
from intent_adaptation.ppo_runtime import _dynamic_config


ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = ROOT / "run_config.json"
DEFAULT_INTENT = ROOT / "intent_adaptation" / "default_intent.json"

TARGET_SPECS = {
    "mean_aori": ("mean_aori_max", "max"),
    "mean_aosi": ("mean_aosi_max", "max"),
    "job_completion_rate": ("job_completion_rate_min", "min"),
    "throughput_jobs_per_step": ("throughput_jobs_per_step_min", "min"),
}

FRIENDLY = {
    "mean_aori": "AoRI",
    "mean_aosi": "AoSI",
    "job_completion_rate": "Completion",
    "throughput_jobs_per_step": "Throughput",
}


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return value


def safe_float(value: Any, fallback: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return fallback
    return number if math.isfinite(number) else fallback


def build_intent(config: dict[str, Any], ues: int, sensors: int) -> dict[str, Any]:
    intent = deepcopy(load_intent(DEFAULT_INTENT))
    intent["name"] = f"priority_feasibility_{ues}ue_{sensors}sensor"
    intent["load"] = {"num_ues": int(ues), "num_sensors": int(sensors)}

    if isinstance(config.get("operator_priority"), list):
        intent["operator_priority"] = list(config["operator_priority"])

    if isinstance(config.get("targets"), dict):
        intent["targets"] = {
            name: float(value) for name, value in config["targets"].items()
        }

    if isinstance(config.get("fine_tuning"), dict):
        intent["fine_tuning"].update(config["fine_tuning"])

    return intent


def priority_order(intent: dict[str, Any]) -> list[str]:
    configured = intent.get("operator_priority", [])
    order = [m for m in configured if m in TARGET_SPECS]
    for metric in TARGET_SPECS:
        if metric not in order:
            order.append(metric)
    return order


def normalized_violation(metric: str, value: float, intent: dict[str, Any]) -> float:
    threshold_name, direction = TARGET_SPECS[metric]
    threshold = float(intent["targets"][threshold_name])
    denominator = max(abs(threshold), 1e-9)
    if not math.isfinite(value):
        return math.inf
    if direction == "max":
        return max(0.0, (value - threshold) / denominator)
    return max(0.0, (threshold - value) / denominator)


def metric_pass(metric: str, value: float, intent: dict[str, Any]) -> bool:
    threshold_name, direction = TARGET_SPECS[metric]
    threshold = float(intent["targets"][threshold_name])
    if not math.isfinite(value):
        return False
    return value <= threshold if direction == "max" else value >= threshold


def one_episode(
    intent: dict[str, Any],
    *,
    pc: float,
    pp: float,
    seed: int,
) -> dict[str, Any]:
    """Run one fixed-action episode.

    pc = rho_C = UE communication/bandwidth fraction.
    pp = rho_P = UE processing/MEC fraction.
    """
    settings = intent["evaluation"]
    steps = int(settings["episode_steps"])
    hold = int(settings["load_hold_steps"])
    target = (int(intent["load"]["num_ues"]), int(intent["load"]["num_sensors"]))
    phases = max(1, math.ceil(steps / hold))

    config = _dynamic_config(
        intent,
        float(intent["base_reward"]["eta"]),
        float(intent["base_reward"]["c2"]),
        steps,
        hold,
        int(seed),
        [target] * phases,
    )

    env = DynamicLoadSingleCellEnv(config=config)
    try:
        env.reset(seed=int(seed))
        action = np.asarray([pc, pp], dtype=np.float32)
        done = False
        count = 0
        rewards: list[float] = []

        while not done:
            _, reward, terminated, truncated, _ = env.step(action)
            rewards.append(float(reward))
            count += 1
            done = bool(terminated or truncated)

        final = env.metrics.finalize(env.job_tracker)
        generated = safe_float(final.get("jobs_generated"), 0.0)
        processed = safe_float(final.get("jobs_processed"), 0.0)

        return {
            "seed": int(seed),
            "steps": int(count),
            "pc_bw_to_ues": float(pc),
            "pp_compute_to_ues": float(pp),
            "sensor_bw_fraction": float(1.0 - pc),
            "sensor_compute_fraction": float(1.0 - pp),
            "jobs_generated": generated,
            "jobs_processed": processed,
            "job_completion_rate": safe_float(final.get("job_completion_rate"), 0.0),
            "throughput_jobs_per_step": processed / max(1, count),
            "mean_aori": safe_float(final.get("mean_aori"), steps * 2.0),
            "mean_aosi": safe_float(final.get("mean_aosi"), steps * 2.0),
            "total_reward": float(np.sum(rewards)),
        }
    finally:
        env.close()


def evaluate_pair(
    intent: dict[str, Any],
    *,
    pc: float,
    pp: float,
    episodes: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    base_seed = int(intent["evaluation"]["seed"])
    rows = []
    for index in range(episodes):
        # Same seed set is used for every Pc/Pp pair, so pair comparisons are fair.
        seed = base_seed + index * 10_009
        rows.append(one_episode(intent, pc=pc, pp=pp, seed=seed))

    frame = pd.DataFrame(rows)
    aggregate = summarize_episode_metrics(frame)

    # summarize_episode_metrics does not know our Pc/Pp column aliases.
    aggregate["pc_bw_to_ues"] = float(pc)
    aggregate["pp_compute_to_ues"] = float(pp)
    aggregate["sensor_bw_fraction"] = float(1.0 - pc)
    aggregate["sensor_compute_fraction"] = float(1.0 - pp)

    order = priority_order(intent)
    for metric in TARGET_SPECS:
        value = safe_float(aggregate.get(metric), math.inf)
        aggregate[f"pass_{metric}"] = metric_pass(metric, value, intent)
        aggregate[f"violation_{metric}"] = normalized_violation(metric, value, intent)

    aggregate["all_targets_pass"] = all(
        bool(aggregate[f"pass_{metric}"]) for metric in TARGET_SPECS
    )

    # Number of consecutive priorities passed starting from priority #1.
    prefix = 0
    for metric in order:
        if bool(aggregate[f"pass_{metric}"]):
            prefix += 1
        else:
            break
    aggregate["priority_prefix_passed"] = prefix

    # Strict lexicographic key: priority #1 dominates #2, etc.
    # Satisfied metrics contribute zero; exceeding a threshold gives no extra credit.
    aggregate["strict_priority_key"] = tuple(
        float(aggregate[f"violation_{metric}"]) for metric in order
    )
    aggregate["max_normalized_violation"] = max(
        float(aggregate[f"violation_{metric}"]) for metric in TARGET_SPECS
    )
    aggregate["sum_normalized_violation"] = sum(
        float(aggregate[f"violation_{metric}"]) for metric in TARGET_SPECS
    )

    return frame, aggregate


def grid_values(step: float, minimum: float, maximum: float) -> list[float]:
    if not (0.0 < minimum < maximum < 1.0):
        raise ValueError("Require 0 < --min-split < --max-split < 1")
    if not 0.01 <= step <= 0.40:
        raise ValueError("--grid-step must be between 0.01 and 0.40")
    values = np.arange(minimum, maximum + step * 0.25, step)
    values = np.clip(values, minimum, maximum)
    return sorted({round(float(x), 6) for x in values} | {round(maximum, 6)})


def strict_sort(frame: pd.DataFrame, order: list[str]) -> pd.DataFrame:
    columns = [f"violation_{metric}" for metric in order]
    columns += ["max_normalized_violation", "sum_normalized_violation"]
    return frame.sort_values(columns, ascending=True).reset_index(drop=True)


def pareto_aori_aosi(frame: pd.DataFrame) -> pd.DataFrame:
    """Return non-dominated points for minimizing AoRI and AoSI.

    Prefer points satisfying completion+throughput guardrails. If none do,
    compute the frontier from all points.
    """
    guard = frame[
        frame["pass_job_completion_rate"].astype(bool)
        & frame["pass_throughput_jobs_per_step"].astype(bool)
    ].copy()
    pool = guard if not guard.empty else frame.copy()
    pool = pool.sort_values(["mean_aori", "mean_aosi"]).reset_index(drop=True)

    keep = []
    best_aosi = math.inf
    for idx, row in pool.iterrows():
        aosi = float(row["mean_aosi"])
        if aosi < best_aosi - 1e-12:
            keep.append(idx)
            best_aosi = aosi
    return pool.loc[keep].copy().reset_index(drop=True)


def fmt_candidate(row: pd.Series | None) -> str:
    if row is None:
        return "None"
    return (
        f"Pc/rho_C={float(row['pc_bw_to_ues']):.3f}, "
        f"Pp/rho_P={float(row['pp_compute_to_ues']):.3f}, "
        f"AoRI={float(row['mean_aori']):.3f}, "
        f"AoSI={float(row['mean_aosi']):.3f}, "
        f"Completion={float(row['job_completion_rate']):.4f}, "
        f"Throughput={float(row['throughput_jobs_per_step']):.3f}"
    )


def make_plot(frame: pd.DataFrame, intent: dict[str, Any], output: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 7))

    passed_first = frame["pass_mean_aori"].astype(bool)
    full = frame["all_targets_pass"].astype(bool)

    rejected = frame[~full]
    if not rejected.empty:
        scatter = ax.scatter(
            rejected["mean_aori"],
            rejected["mean_aosi"],
            c=rejected["priority_prefix_passed"],
            s=45,
            alpha=0.75,
        )
        fig.colorbar(scatter, ax=ax, label="Number of leading priorities satisfied")

    if passed_first.any():
        subset = frame[passed_first]
        ax.scatter(
            subset["mean_aori"], subset["mean_aosi"],
            marker="x", s=55, label="AoRI target satisfied"
        )

    if full.any():
        subset = frame[full]
        ax.scatter(
            subset["mean_aori"], subset["mean_aosi"],
            marker="*", s=190, label="All KPI targets satisfied"
        )

    ax.axvline(float(intent["targets"]["mean_aori_max"]), linestyle="--", label="AoRI threshold")
    ax.axhline(float(intent["targets"]["mean_aosi_max"]), linestyle="--", label="AoSI threshold")
    ax.set_xlabel("Mean AoRI")
    ax.set_ylabel("Mean AoSI")
    ax.set_title(
        f"Priority feasibility: {intent['load']['num_ues']} UEs / "
        f"{intent['load']['num_sensors']} sensors"
    )
    ax.grid(alpha=0.25)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--ues", type=int, default=None)
    parser.add_argument("--sensors", type=int, default=None)
    parser.add_argument("--grid-step", type=float, default=0.05)
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--min-split", type=float, default=0.05)
    parser.add_argument("--max-split", type=float, default=0.95)
    parser.add_argument("--output-dir", default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.episodes < 1:
        raise ValueError("--episodes must be >= 1")

    config_path = Path(args.config).expanduser().resolve()
    config = read_json(config_path)

    ues = int(args.ues if args.ues is not None else config.get("num_ues", 57))
    sensors = int(args.sensors if args.sensors is not None else config.get("num_sensors", 20))
    intent = build_intent(config, ues, sensors)
    order = priority_order(intent)
    values = grid_values(args.grid_step, args.min_split, args.max_split)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else ROOT / "priority_feasibility_runs" / f"{ues}ue_{sensors}sensor_{timestamp}"
    )
    output.mkdir(parents=True, exist_ok=False)

    print("\n=== PRIORITY-AWARE RESOURCE FEASIBILITY TEST ===")
    print(f"Load: {ues} UEs / {sensors} sensors")
    print("Priority:", " > ".join(FRIENDLY[m] for m in order))
    print("Targets:", json.dumps(intent["targets"], indent=2))
    print(f"Grid: {len(values)} Pc values x {len(values)} Pp values = {len(values)**2} pairs")
    print(f"Episodes per pair: {args.episodes}")
    print("No PPO training. No eta/C2 search.\n")

    aggregates: list[dict[str, Any]] = []
    episode_frames: list[pd.DataFrame] = []
    total = len(values) ** 2
    index = 0

    for pc in values:
        for pp in values:
            index += 1
            episodes_df, aggregate = evaluate_pair(
                intent, pc=pc, pp=pp, episodes=args.episodes
            )
            aggregates.append(aggregate)
            episode_frames.append(episodes_df)

            flags = "".join(
                "Y" if bool(aggregate[f"pass_{metric}"]) else "N"
                for metric in order
            )
            print(
                f"[{index:03d}/{total:03d}] Pc={pc:.2f} Pp={pp:.2f} | "
                f"AoRI={aggregate['mean_aori']:.3f} "
                f"AoSI={aggregate['mean_aosi']:.3f} "
                f"Comp={aggregate['job_completion_rate']:.4f} "
                f"Thr={aggregate['throughput_jobs_per_step']:.2f} | "
                f"priority-pass={flags}"
            )

    results = pd.DataFrame(aggregates)

    # Tuples do not serialize nicely to CSV; create explicit priority violation columns.
    results = strict_sort(results, order)
    results.to_csv(output / "all_resource_pairs.csv", index=False)
    pd.concat(episode_frames, ignore_index=True).to_csv(
        output / "episode_results.csv", index=False
    )

    top_n = min(25, len(results))
    results.head(top_n).to_csv(output / "top_strict_priority_candidates.csv", index=False)

    pareto = pareto_aori_aosi(results)
    pareto.to_csv(output / "pareto_aori_aosi.csv", index=False)
    make_plot(results, intent, output / "aori_aosi_priority_map.png")

    prefix_summary: list[dict[str, Any]] = []
    for k in range(1, len(order) + 1):
        prefix_metrics = order[:k]
        mask = pd.Series(True, index=results.index)
        for metric in prefix_metrics:
            mask &= results[f"pass_{metric}"].astype(bool)
        candidates = results[mask]

        if not candidates.empty:
            best = strict_sort(candidates, order).iloc[0]
            found = True
        else:
            # Best approximation for the requested prefix, still respecting order.
            prefix_cols = [f"violation_{m}" for m in prefix_metrics]
            best = results.sort_values(prefix_cols, ascending=True).iloc[0]
            found = False

        prefix_summary.append(
            {
                "priorities_considered": [FRIENDLY[m] for m in prefix_metrics],
                "all_prefix_targets_feasible_in_grid": bool(found),
                "matching_pairs": int(len(candidates)),
                "best_candidate": {
                    "pc_bw_to_ues": float(best["pc_bw_to_ues"]),
                    "pp_compute_to_ues": float(best["pp_compute_to_ues"]),
                    "mean_aori": float(best["mean_aori"]),
                    "mean_aosi": float(best["mean_aosi"]),
                    "job_completion_rate": float(best["job_completion_rate"]),
                    "throughput_jobs_per_step": float(best["throughput_jobs_per_step"]),
                },
            }
        )

    full_feasible = results[results["all_targets_pass"].astype(bool)]
    best_strict = results.iloc[0]

    first_metric = order[0]
    first_pass = results[results[f"pass_{first_metric}"].astype(bool)]
    first_two = order[:2]
    first_two_mask = pd.Series(True, index=results.index)
    for metric in first_two:
        first_two_mask &= results[f"pass_{metric}"].astype(bool)
    first_two_pass = results[first_two_mask]

    report = {
        "load": intent["load"],
        "targets": intent["targets"],
        "operator_priority": order,
        "operator_priority_friendly": [FRIENDLY[m] for m in order],
        "grid_step": float(args.grid_step),
        "grid_values": values,
        "episodes_per_pair": int(args.episodes),
        "pairs_evaluated": int(len(results)),
        "priority_1_feasible": bool(len(first_pass)),
        "priority_1_matching_pairs": int(len(first_pass)),
        "priority_1_and_2_feasible_together": bool(len(first_two_pass)),
        "priority_1_and_2_matching_pairs": int(len(first_two_pass)),
        "complete_intent_feasible": bool(len(full_feasible)),
        "complete_intent_matching_pairs": int(len(full_feasible)),
        "strict_priority_best": {
            "pc_bw_to_ues": float(best_strict["pc_bw_to_ues"]),
            "pp_compute_to_ues": float(best_strict["pp_compute_to_ues"]),
            "mean_aori": float(best_strict["mean_aori"]),
            "mean_aosi": float(best_strict["mean_aosi"]),
            "job_completion_rate": float(best_strict["job_completion_rate"]),
            "throughput_jobs_per_step": float(best_strict["throughput_jobs_per_step"]),
            "priority_prefix_passed": int(best_strict["priority_prefix_passed"]),
        },
        "prefix_analysis": prefix_summary,
        "interpretation_note": (
            "A feasible static point proves the current Pc/Pp action space can express that result. "
            "No static point does not prove every dynamic policy is impossible."
        ),
    }
    (output / "priority_feasibility_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    lines = []
    lines.append("PRIORITY-AWARE RESOURCE FEASIBILITY SUMMARY")
    lines.append("=" * 48)
    lines.append(f"Load: {ues} UEs / {sensors} sensors")
    lines.append("Priority: " + " > ".join(FRIENDLY[m] for m in order))
    lines.append(f"Pairs evaluated: {len(results)}")
    lines.append(f"Episodes per pair: {args.episodes}")
    lines.append("")
    lines.append(
        f"Priority #1 ({FRIENDLY[first_metric]}) feasible: "
        f"{'YES' if len(first_pass) else 'NO'} ({len(first_pass)} pairs)"
    )
    lines.append(
        f"Priorities #1 + #2 feasible together: "
        f"{'YES' if len(first_two_pass) else 'NO'} ({len(first_two_pass)} pairs)"
    )
    lines.append(
        f"Complete intent feasible: {'YES' if len(full_feasible) else 'NO'} "
        f"({len(full_feasible)} pairs)"
    )
    lines.append("")
    lines.append("Best strict-priority candidate:")
    lines.append("  " + fmt_candidate(best_strict))
    lines.append("")

    for item in prefix_summary:
        names = " + ".join(item["priorities_considered"])
        lines.append(
            f"{names}: {'FEASIBLE' if item['all_prefix_targets_feasible_in_grid'] else 'NOT FOUND'} "
            f"({item['matching_pairs']} matching pairs)"
        )
        b = item["best_candidate"]
        lines.append(
            "  best: "
            f"Pc={b['pc_bw_to_ues']:.3f}, Pp={b['pp_compute_to_ues']:.3f}, "
            f"AoRI={b['mean_aori']:.3f}, AoSI={b['mean_aosi']:.3f}, "
            f"Completion={b['job_completion_rate']:.4f}, "
            f"Throughput={b['throughput_jobs_per_step']:.3f}"
        )

    lines.append("")
    lines.append("Interpretation:")
    if len(full_feasible):
        lines.append(
            "- At least one static Pc/Pp allocation satisfies the complete operator intent."
        )
        lines.append(
            "- If PPO fine-tuning does not reach it, focus on training/reward/search rather than claiming capacity impossibility."
        )
    elif len(first_two_pass):
        lines.append(
            "- Priorities #1 and #2 can be satisfied together, but at least one lower-priority KPI prevents complete intent satisfaction."
        )
    elif len(first_pass):
        lines.append(
            "- Priority #1 can be satisfied, but no tested static allocation also satisfies priority #2."
        )
        lines.append(
            "- This is evidence of a resource trade-off in the tested global Pc/Pp action space."
        )
    else:
        lines.append(
            "- No tested static allocation satisfies priority #1. This is a strong feasibility warning."
        )
        lines.append(
            "- Do not call it a mathematical impossibility yet: a state-dependent scheduler/dynamic policy could still outperform fixed splits."
        )

    summary_text = "\n".join(lines) + "\n"
    (output / "SUMMARY.txt").write_text(summary_text, encoding="utf-8")

    print("\n" + summary_text)
    print("Files saved in:", output)
    print("Send me these 3 files:")
    print("  1) SUMMARY.txt")
    print("  2) top_strict_priority_candidates.csv")
    print("  3) pareto_aori_aosi.csv")
    print("Optional but useful: aori_aosi_priority_map.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

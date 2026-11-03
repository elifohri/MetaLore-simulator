"""Focused boundary feasibility scan for MetaLore.

This script reuses diagnose_priority_feasibility.py and performs a finer scan
around the AoRI/AoSI transition region with separate Pc and Pp ranges.

Example:
python diagnose_boundary_feasibility.py --config run_config.json --ues 57 --sensors 20 --pc-min 0.65 --pc-max 0.86 --pc-step 0.01 --pp-min 0.50 --pp-max 0.90 --pp-step 0.05 --episodes 10
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from diagnose_priority_feasibility import (
    ROOT,
    DEFAULT_CONFIG,
    FRIENDLY,
    TARGET_SPECS,
    read_json,
    build_intent,
    priority_order,
    evaluate_pair,
    strict_sort,
    pareto_aori_aosi,
    make_plot,
)


def values_between(start: float, stop: float, step: float) -> list[float]:
    if not (0.0 < start <= stop < 1.0):
        raise ValueError("Ranges must satisfy 0 < min <= max < 1")
    if step <= 0:
        raise ValueError("Step must be > 0")
    vals = np.arange(start, stop + step * 0.25, step)
    vals = np.clip(vals, start, stop)
    return sorted({round(float(x), 6) for x in vals} | {round(stop, 6)})


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=str(DEFAULT_CONFIG))
    p.add_argument("--ues", type=int, required=True)
    p.add_argument("--sensors", type=int, required=True)

    p.add_argument("--pc-min", type=float, default=0.65)
    p.add_argument("--pc-max", type=float, default=0.86)
    p.add_argument("--pc-step", type=float, default=0.01)

    p.add_argument("--pp-min", type=float, default=0.50)
    p.add_argument("--pp-max", type=float, default=0.90)
    p.add_argument("--pp-step", type=float, default=0.05)

    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--output-dir", default=None)
    return p.parse_args()


def fmt(row: pd.Series) -> str:
    return (
        f"Pc={row['pc_bw_to_ues']:.3f}, Pp={row['pp_compute_to_ues']:.3f}, "
        f"AoRI={row['mean_aori']:.3f}, AoSI={row['mean_aosi']:.3f}, "
        f"Completion={row['job_completion_rate']:.4f}, "
        f"Throughput={row['throughput_jobs_per_step']:.3f}"
    )


def main() -> int:
    args = parse_args()
    if args.episodes < 1:
        raise ValueError("--episodes must be >= 1")

    config = read_json(Path(args.config).expanduser().resolve())
    intent = build_intent(config, args.ues, args.sensors)
    order = priority_order(intent)

    pc_values = values_between(args.pc_min, args.pc_max, args.pc_step)
    pp_values = values_between(args.pp_min, args.pp_max, args.pp_step)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else ROOT / "priority_boundary_runs" /
        f"{args.ues}ue_{args.sensors}sensor_{timestamp}"
    )
    output.mkdir(parents=True, exist_ok=False)

    print("\n=== FOCUSED AoRI/AoSI BOUNDARY TEST ===")
    print(f"Load: {args.ues} UEs / {args.sensors} sensors")
    print("Priority:", " > ".join(FRIENDLY[m] for m in order))
    print("Targets:", json.dumps(intent["targets"], indent=2))
    print(f"Pc: {args.pc_min:.3f} -> {args.pc_max:.3f}, step {args.pc_step:.3f} ({len(pc_values)} values)")
    print(f"Pp: {args.pp_min:.3f} -> {args.pp_max:.3f}, step {args.pp_step:.3f} ({len(pp_values)} values)")
    print(f"Pairs: {len(pc_values) * len(pp_values)}")
    print(f"Episodes per pair: {args.episodes}")
    print("No PPO training. No eta/C2 search.\n")

    aggregates = []
    episode_frames = []
    total = len(pc_values) * len(pp_values)
    idx = 0

    for pc in pc_values:
        for pp in pp_values:
            idx += 1
            ep_df, agg = evaluate_pair(
                intent, pc=pc, pp=pp, episodes=args.episodes
            )
            aggregates.append(agg)
            episode_frames.append(ep_df)

            flags = "".join(
                "Y" if bool(agg[f"pass_{m}"]) else "N" for m in order
            )
            print(
                f"[{idx:03d}/{total:03d}] Pc={pc:.2f} Pp={pp:.2f} | "
                f"AoRI={agg['mean_aori']:.3f} AoSI={agg['mean_aosi']:.3f} "
                f"Comp={agg['job_completion_rate']:.4f} "
                f"Thr={agg['throughput_jobs_per_step']:.2f} | "
                f"priority-pass={flags}"
            )

    results = pd.DataFrame(aggregates)
    results = strict_sort(results, order)
    results.to_csv(output / "all_boundary_pairs.csv", index=False)
    pd.concat(episode_frames, ignore_index=True).to_csv(
        output / "boundary_episode_results.csv", index=False
    )

    results.head(min(30, len(results))).to_csv(
        output / "top_strict_priority_candidates.csv", index=False
    )

    pareto = pareto_aori_aosi(results)
    pareto.to_csv(output / "pareto_aori_aosi.csv", index=False)
    make_plot(results, intent, output / "aori_aosi_boundary_map.png")

    # Explicitly find the best second-priority result among points that satisfy priority #1.
    p1 = order[0]
    p2 = order[1] if len(order) > 1 else None

    p1_pass = results[results[f"pass_{p1}"].astype(bool)].copy()
    if not p1_pass.empty and p2 is not None:
        p1_best_for_p2 = p1_pass.sort_values(
            [f"violation_{p2}", f"violation_{p1}"]
        ).iloc[0]
    elif not p1_pass.empty:
        p1_best_for_p2 = p1_pass.iloc[0]
    else:
        p1_best_for_p2 = None

    first_two_mask = pd.Series(True, index=results.index)
    for m in order[:2]:
        first_two_mask &= results[f"pass_{m}"].astype(bool)
    first_two_pass = results[first_two_mask].copy()

    full = results[results["all_targets_pass"].astype(bool)].copy()

    # Per-Pc summary: best AoSI achievable over all Pp for each Pc,
    # plus best AoRI achievable over all Pp.
    per_pc_rows = []
    for pc, group in results.groupby("pc_bw_to_ues"):
        best_aosi = group.sort_values(["mean_aosi", "mean_aori"]).iloc[0]
        best_aori = group.sort_values(["mean_aori", "mean_aosi"]).iloc[0]
        per_pc_rows.append({
            "pc_bw_to_ues": float(pc),
            "best_aosi": float(best_aosi["mean_aosi"]),
            "pp_for_best_aosi": float(best_aosi["pp_compute_to_ues"]),
            "aori_at_best_aosi": float(best_aosi["mean_aori"]),
            "best_aori": float(best_aori["mean_aori"]),
            "pp_for_best_aori": float(best_aori["pp_compute_to_ues"]),
            "aosi_at_best_aori": float(best_aori["mean_aosi"]),
            "any_aori_pass": bool(group["pass_mean_aori"].astype(bool).any()),
            "any_aosi_pass": bool(group["pass_mean_aosi"].astype(bool).any()),
            "any_aori_aosi_pass": bool(
                (group["pass_mean_aori"].astype(bool)
                 & group["pass_mean_aosi"].astype(bool)).any()
            ),
        })
    pd.DataFrame(per_pc_rows).sort_values("pc_bw_to_ues").to_csv(
        output / "pc_transition_summary.csv", index=False
    )

    lines = [
        "FOCUSED AoRI/AoSI BOUNDARY SUMMARY",
        "=" * 45,
        f"Load: {args.ues} UEs / {args.sensors} sensors",
        f"Priority: {' > '.join(FRIENDLY[m] for m in order)}",
        f"Pc range: {args.pc_min:.3f}..{args.pc_max:.3f}, step={args.pc_step:.3f}",
        f"Pp range: {args.pp_min:.3f}..{args.pp_max:.3f}, step={args.pp_step:.3f}",
        f"Pairs evaluated: {len(results)}",
        f"Episodes per pair: {args.episodes}",
        "",
        f"Priority #1 feasible: {'YES' if len(p1_pass) else 'NO'} ({len(p1_pass)} pairs)",
        f"Priority #1 + #2 feasible together: {'YES' if len(first_two_pass) else 'NO'} ({len(first_two_pass)} pairs)",
        f"Complete intent feasible: {'YES' if len(full) else 'NO'} ({len(full)} pairs)",
        "",
    ]

    if p1_best_for_p2 is not None:
        lines += [
            "Best priority-#2 result while keeping priority #1 satisfied:",
            "  " + fmt(p1_best_for_p2),
            "",
        ]

    if len(first_two_pass):
        best12 = strict_sort(first_two_pass, order).iloc[0]
        lines += [
            "Best point satisfying priorities #1 and #2:",
            "  " + fmt(best12),
            "",
        ]
    else:
        lines += [
            "No tested point satisfied priorities #1 and #2 simultaneously.",
            "",
        ]

    best_strict = results.iloc[0]
    lines += [
        "Best strict-priority point overall:",
        "  " + fmt(best_strict),
        "",
        "Interpretation:",
        "- This focused scan checks whether the coarse 0.05 grid missed a narrow feasible region.",
        "- If #1+#2 are still not found, the evidence for an AoRI/AoSI trade-off becomes much stronger.",
        "- This still does not mathematically rule out a dynamic state-dependent scheduler/policy.",
    ]

    (output / "SUMMARY.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n" + "\n".join(lines))
    print(f"\nSaved to: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

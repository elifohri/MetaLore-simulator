"""
audit_kpi_evaluation.py

Independent KPI-evaluation audit for MetaLore.

IMPORTANT:
- Does NOT modify MetaLore source code.
- Does NOT train PPO.
- Does NOT change C2/eta.
- Uses the same fixed Pc/Pp simulation as diagnose_priority_feasibility.py.
- Compares the existing episode KPIs with additional diagnostics that include
  unfinished jobs still waiting in TX/MEC queues at the end of the episode.

Main question:
Can the current completed-job-only AoRI/AoSI evaluation make a policy look
better than the actual queued workload?

Example:
python audit_kpi_evaluation.py --config run_config.json --ues 57 --sensors 20 --pairs "0.70,0.80;0.73,0.80;0.80,0.70;0.83,0.55" --episodes 10
"""

from __future__ import annotations

import argparse
import json
import math
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from diagnose_priority_feasibility import (
    ROOT,
    DEFAULT_CONFIG,
    DEFAULT_INTENT,
    read_json,
    safe_float,
    build_intent,
    metric_pass,
)

from intent_adaptation.dynamic_env import DynamicLoadSingleCellEnv
from intent_adaptation.ppo_runtime import _dynamic_config


def parse_pairs(text: str) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for item in text.split(";"):
        item = item.strip()
        if not item:
            continue
        bits = [x.strip() for x in item.split(",")]
        if len(bits) != 2:
            raise ValueError(
                f"Invalid pair {item!r}. Use Pc,Pp;Pc,Pp, e.g. "
                '"0.70,0.80;0.83,0.55"'
            )
        pc, pp = map(float, bits)
        if not (0.0 < pc < 1.0 and 0.0 < pp < 1.0):
            raise ValueError("Pc and Pp must be strictly between 0 and 1")
        out.append((pc, pp))
    if not out:
        raise ValueError("At least one Pc,Pp pair is required.")
    return out


def queue_jobs(queue) -> list:
    """Safely extract Job objects from MetaLore JobQueue without modifying it."""
    raw = getattr(queue, "_q", None)
    if raw is None:
        return []
    return list(raw)


def percentile(values: list[float], q: float) -> float:
    return float(np.percentile(values, q)) if values else math.nan


def mean_or_nan(values: Iterable[float]) -> float:
    vals = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return float(np.mean(vals)) if vals else math.nan


def collect_pending_jobs(env) -> tuple[list, list, list, list]:
    """Return pending jobs split by class and location."""
    ue_tx = []
    sensor_tx = []
    for ue in env.users.values():
        ue_tx.extend(queue_jobs(ue.tx_queue))
    for sensor in env.sensors.values():
        sensor_tx.extend(queue_jobs(sensor.tx_queue))

    ue_proc = []
    sensor_proc = []
    for bs in env.stations.values():
        ue_proc.extend(queue_jobs(bs.proc_queues["UE"]))
        sensor_proc.extend(queue_jobs(bs.proc_queues["SENSOR"]))

    return ue_tx, ue_proc, sensor_tx, sensor_proc


def per_type_counts(job_tracker, entity_type: str) -> tuple[int, int]:
    generated = 0
    processed = 0
    for (etype, _eid), counts in job_tracker.ep_per_entity.items():
        if etype == entity_type:
            generated += int(counts.jobs_generated)
            processed += int(counts.jobs_processed)
    return generated, processed


def current_sensor_proxy_for_pending_ue(job, job_tracker) -> float | None:
    """
    Diagnostic only, NOT a replacement AoSI KPI.

    For a pending UE job, use the latest sensor job processed by episode end
    for its nearest sensor and compare that sensor generation time with the UE
    request generation time.

    The real final AoSI may differ because another sensor update may be
    processed before the UE job eventually completes.
    """
    sid = getattr(job, "nearest_sensor_id", None)
    if sid is None:
        return None
    sensor_job = job_tracker.sensor_latest_processed_job.get(sid)
    if sensor_job is None:
        return None
    return abs(float(sensor_job.generated_at) - float(job.generated_at))


def run_one_episode(
    intent: dict[str, Any],
    *,
    pc: float,
    pp: float,
    seed: int,
) -> dict[str, Any]:
    settings = intent["evaluation"]
    steps = int(settings["episode_steps"])
    hold = int(settings["load_hold_steps"])
    target = (int(intent["load"]["num_ues"]), int(intent["load"]["num_sensors"]))
    phases = max(1, math.ceil(steps / hold))

    cfg = _dynamic_config(
        intent,
        float(intent["base_reward"]["eta"]),
        float(intent["base_reward"]["c2"]),
        steps,
        hold,
        int(seed),
        [target] * phases,
    )

    env = DynamicLoadSingleCellEnv(config=cfg)
    try:
        env.reset(seed=int(seed))
        action = np.asarray([pc, pp], dtype=np.float32)

        done = False
        count = 0
        while not done:
            _, _reward, terminated, truncated, _info = env.step(action)
            count += 1
            done = bool(terminated or truncated)

        # ---------------------------
        # ORIGINAL MetaLore evaluator
        # ---------------------------
        final = env.metrics.finalize(env.job_tracker)

        completed_ue = [
            j for j in env.job_tracker.completed_jobs
            if getattr(j, "entity_type", None) == "UE"
        ]
        completed_sensor = [
            j for j in env.job_tracker.completed_jobs
            if getattr(j, "entity_type", None) == "SENSOR"
        ]

        current_aori_values = [
            float(j.aori) for j in completed_ue if j.aori is not None
        ]
        current_aosi_values = [
            float(j.aosi) for j in completed_ue if j.aosi is not None
        ]

        # ---------------------------
        # END-OF-EPISODE PENDING JOBS
        # ---------------------------
        ue_tx, ue_proc, sensor_tx, sensor_proc = collect_pending_jobs(env)
        pending_ue = ue_tx + ue_proc
        pending_sensor = sensor_tx + sensor_proc

        end_time = float(env.time)

        # Current age of every unfinished UE request.
        # This is a LOWER BOUND on eventual AoRI because eventual completion
        # can only happen at the same or a later time.
        pending_ue_ages = [
            max(0.0, end_time - float(j.generated_at))
            for j in pending_ue
        ]

        # Completed + current age of unfinished requests.
        # This is a censoring-aware LOWER BOUND, not a replacement KPI.
        aori_lower_bound_values = current_aori_values + pending_ue_ages
        pending_aware_aori_lower_bound = mean_or_nan(aori_lower_bound_values)

        # AoSI coverage among completed UE jobs.
        completed_ue_with_aosi = len(current_aosi_values)
        aosi_coverage_completed = (
            completed_ue_with_aosi / len(completed_ue)
            if completed_ue else 0.0
        )

        # Diagnostic sensor-context proxy for unfinished UE jobs.
        pending_aosi_proxy = []
        pending_missing_sensor_context = 0
        for job in pending_ue:
            proxy = current_sensor_proxy_for_pending_ue(job, env.job_tracker)
            if proxy is None:
                pending_missing_sensor_context += 1
            else:
                pending_aosi_proxy.append(float(proxy))

        ue_generated, ue_processed = per_type_counts(env.job_tracker, "UE")
        sensor_generated, sensor_processed = per_type_counts(
            env.job_tracker, "SENSOR"
        )

        all_generated = int(env.job_tracker.ep_totals.jobs_generated)
        all_processed = int(env.job_tracker.ep_totals.jobs_processed)

        ue_completion = (
            ue_processed / ue_generated if ue_generated > 0 else math.nan
        )
        sensor_completion = (
            sensor_processed / sensor_generated
            if sensor_generated > 0 else math.nan
        )
        aggregate_completion = (
            all_processed / all_generated if all_generated > 0 else math.nan
        )

        # Accounting sanity checks. In this simulator there should normally be
        # no dropping; generated - processed should approximately equal pending.
        ue_unfinished_from_counts = ue_generated - ue_processed
        sensor_unfinished_from_counts = sensor_generated - sensor_processed

        return {
            "seed": int(seed),
            "episode_steps": int(count),
            "episode_end_time": end_time,
            "pc_bw_to_ues": float(pc),
            "pp_compute_to_ues": float(pp),
            "sensor_bw_fraction": float(1.0 - pc),
            "sensor_compute_fraction": float(1.0 - pp),

            # Existing reported metrics
            "current_job_completion_rate": safe_float(
                final.get("job_completion_rate"), math.nan
            ),
            "current_mean_aori_completed_only": safe_float(
                final.get("mean_aori"), math.nan
            ),
            "current_mean_aosi_completed_only": safe_float(
                final.get("mean_aosi"), math.nan
            ),
            "current_throughput_all_jobs_per_step": (
                all_processed / max(1, count)
            ),

            # Class-specific workload
            "ue_generated": ue_generated,
            "ue_processed": ue_processed,
            "ue_completion_rate": ue_completion,
            "ue_throughput_jobs_per_step": ue_processed / max(1, count),
            "sensor_generated": sensor_generated,
            "sensor_processed": sensor_processed,
            "sensor_completion_rate": sensor_completion,
            "sensor_throughput_jobs_per_step": sensor_processed / max(1, count),
            "aggregate_generated": all_generated,
            "aggregate_processed": all_processed,
            "aggregate_completion_recomputed": aggregate_completion,

            # Completed UE metrics and coverage
            "completed_ue_jobs": len(completed_ue),
            "completed_sensor_jobs": len(completed_sensor),
            "completed_ue_with_aori": len(current_aori_values),
            "completed_ue_with_aosi": completed_ue_with_aosi,
            "aosi_coverage_among_completed_ue": aosi_coverage_completed,

            # Pending UE/sensor workload
            "pending_ue_total": len(pending_ue),
            "pending_ue_tx": len(ue_tx),
            "pending_ue_proc": len(ue_proc),
            "pending_sensor_total": len(pending_sensor),
            "pending_sensor_tx": len(sensor_tx),
            "pending_sensor_proc": len(sensor_proc),
            "ue_unfinished_from_counts": ue_unfinished_from_counts,
            "sensor_unfinished_from_counts": sensor_unfinished_from_counts,
            "ue_pending_accounting_gap": (
                ue_unfinished_from_counts - len(pending_ue)
            ),
            "sensor_pending_accounting_gap": (
                sensor_unfinished_from_counts - len(pending_sensor)
            ),

            # Pending UE age diagnostics
            "pending_ue_age_mean": mean_or_nan(pending_ue_ages),
            "pending_ue_age_p50": percentile(pending_ue_ages, 50),
            "pending_ue_age_p95": percentile(pending_ue_ages, 95),
            "pending_ue_age_p99": percentile(pending_ue_ages, 99),
            "pending_ue_age_max": max(pending_ue_ages) if pending_ue_ages else math.nan,

            # Strong audit metric:
            # mean(completed AoRI + current age of unfinished UE requests)
            "pending_aware_aori_lower_bound": pending_aware_aori_lower_bound,

            # Pending sensor-context diagnostic
            "pending_ue_with_sensor_proxy": len(pending_aosi_proxy),
            "pending_ue_missing_sensor_context": pending_missing_sensor_context,
            "pending_aosi_proxy_mean": mean_or_nan(pending_aosi_proxy),
            "pending_aosi_proxy_p95": percentile(pending_aosi_proxy, 95),
        }
    finally:
        env.close()


def aggregate_pair(frame: pd.DataFrame, intent: dict[str, Any]) -> dict[str, Any]:
    numeric_cols = [
        c for c in frame.columns
        if c not in {"seed"}
        and pd.api.types.is_numeric_dtype(frame[c])
    ]

    out: dict[str, Any] = {
        "episodes": len(frame),
        "pc_bw_to_ues": float(frame["pc_bw_to_ues"].iloc[0]),
        "pp_compute_to_ues": float(frame["pp_compute_to_ues"].iloc[0]),
    }

    for col in numeric_cols:
        if col in {"pc_bw_to_ues", "pp_compute_to_ues"}:
            continue
        vals = pd.to_numeric(frame[col], errors="coerce")
        out[col] = float(vals.mean()) if vals.notna().any() else math.nan
        out[col + "_std"] = (
            float(vals.std(ddof=1))
            if vals.notna().sum() > 1
            else 0.0
        )

    targets = intent["targets"]
    aori_target = float(targets["mean_aori_max"])
    aosi_target = float(targets["mean_aosi_max"])
    completion_target = float(targets["job_completion_rate_min"])
    throughput_target = float(targets["throughput_jobs_per_step_min"])

    out["target_aori_max"] = aori_target
    out["target_aosi_max"] = aosi_target
    out["target_completion_min"] = completion_target
    out["target_throughput_min"] = throughput_target

    # Existing evaluation pass/fail
    out["current_aori_pass"] = (
        out["current_mean_aori_completed_only"] <= aori_target
    )
    out["current_aosi_pass"] = (
        out["current_mean_aosi_completed_only"] <= aosi_target
    )
    out["current_completion_pass"] = (
        out["current_job_completion_rate"] >= completion_target
    )
    out["current_throughput_pass"] = (
        out["current_throughput_all_jobs_per_step"] >= throughput_target
    )

    # Audit interpretation of AoRI:
    # If even the LOWER BOUND including pending requests exceeds the AoRI target,
    # then a completed-only AoRI pass is not representative of all generated UE requests.
    out["pending_aware_aori_lower_bound_pass"] = (
        out["pending_aware_aori_lower_bound"] <= aori_target
    )

    out["ue_completion_pass_using_same_target"] = (
        out["ue_completion_rate"] >= completion_target
    )

    out["evaluation_changes_aori_conclusion"] = bool(
        out["current_aori_pass"]
        and not out["pending_aware_aori_lower_bound_pass"]
    )

    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=str(DEFAULT_CONFIG))
    p.add_argument("--ues", type=int, required=True)
    p.add_argument("--sensors", type=int, required=True)
    p.add_argument(
        "--pairs",
        default="0.70,0.80;0.73,0.80;0.80,0.70;0.83,0.55",
        help='Semicolon-separated Pc,Pp pairs, e.g. "0.70,0.80;0.83,0.55"',
    )
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--output-dir", default=None)
    args = p.parse_args()

    if args.episodes < 1:
        raise ValueError("--episodes must be >= 1")

    pairs = parse_pairs(args.pairs)
    config_path = Path(args.config).expanduser().resolve()
    config = read_json(config_path)
    intent = build_intent(config, args.ues, args.sensors)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    output = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else ROOT / "kpi_evaluation_audit_runs"
        / f"{args.ues}ue_{args.sensors}sensor_{ts}"
    )
    output.mkdir(parents=True, exist_ok=False)

    print("\n=== KPI EVALUATION AUDIT ===")
    print(f"Load: {args.ues} UEs / {args.sensors} sensors")
    print(f"Episodes per pair: {args.episodes}")
    print("Pairs:", ", ".join(f"Pc={pc:.2f}/Pp={pp:.2f}" for pc, pp in pairs))
    print("Targets:", json.dumps(intent["targets"], indent=2))
    print("\nThis does NOT modify the simulator or KPI code.\n")

    all_episode_rows = []
    pair_rows = []
    base_seed = int(intent["evaluation"]["seed"])

    for pc, pp in pairs:
        rows = []
        print(f"\n--- Pc={pc:.3f}, Pp={pp:.3f} ---")
        for ep in range(args.episodes):
            seed = base_seed + ep * 10_009
            row = run_one_episode(intent, pc=pc, pp=pp, seed=seed)
            rows.append(row)
            all_episode_rows.append(row)

            print(
                f"[{ep+1:02d}/{args.episodes:02d}] "
                f"current AoRI={row['current_mean_aori_completed_only']:.3f}, "
                f"pending-aware AoRI LB={row['pending_aware_aori_lower_bound']:.3f}, "
                f"pending UE={row['pending_ue_total']}, "
                f"UE comp={row['ue_completion_rate']:.4f}, "
                f"current AoSI={row['current_mean_aosi_completed_only']:.3f}"
            )

        frame = pd.DataFrame(rows)
        agg = aggregate_pair(frame, intent)
        pair_rows.append(agg)

    episodes_df = pd.DataFrame(all_episode_rows)
    summary_df = pd.DataFrame(pair_rows)

    episodes_df.to_csv(output / "episode_audit_details.csv", index=False)
    summary_df.to_csv(output / "kpi_audit_summary.csv", index=False)

    lines = [
        "METALORE KPI EVALUATION AUDIT",
        "=" * 50,
        f"Load: {args.ues} UEs / {args.sensors} sensors",
        f"Episodes per pair: {args.episodes}",
        "",
        "Meaning of the audit:",
        "- current AoRI = existing MetaLore mean over COMPLETED UE jobs only.",
        "- pending-aware AoRI LB = completed AoRI values plus current ages of unfinished UE jobs.",
        "- LB means LOWER BOUND: unfinished jobs can only have equal or larger final AoRI.",
        "- If current AoRI passes but the lower bound fails, the completed-only evaluator is optimistic.",
        "- AoSI proxy for pending jobs is diagnostic only; it is NOT substituted for the official AoSI.",
        "",
    ]

    for row in pair_rows:
        lines += [
            f"Pc={row['pc_bw_to_ues']:.3f}, Pp={row['pp_compute_to_ues']:.3f}",
            f"  CURRENT mean AoRI completed-only: "
            f"{row['current_mean_aori_completed_only']:.3f} "
            f"({'PASS' if row['current_aori_pass'] else 'FAIL'})",
            f"  AUDIT pending-aware AoRI lower bound: "
            f"{row['pending_aware_aori_lower_bound']:.3f} "
            f"({'PASS' if row['pending_aware_aori_lower_bound_pass'] else 'FAIL'})",
            f"  Current mean AoSI completed-only: "
            f"{row['current_mean_aosi_completed_only']:.3f} "
            f"({'PASS' if row['current_aosi_pass'] else 'FAIL'})",
            f"  Aggregate completion: {row['current_job_completion_rate']:.4f}",
            f"  UE-only completion: {row['ue_completion_rate']:.4f}",
            f"  Sensor-only completion: {row['sensor_completion_rate']:.4f}",
            f"  Pending UE jobs at episode end: {row['pending_ue_total']:.1f}",
            f"  Pending UE age mean/p95/max: "
            f"{row['pending_ue_age_mean']:.2f} / "
            f"{row['pending_ue_age_p95']:.2f} / "
            f"{row['pending_ue_age_max']:.2f}",
            f"  Evaluation changes AoRI conclusion: "
            f"{'YES' if row['evaluation_changes_aori_conclusion'] else 'NO'}",
            "",
        ]

    changed = [
        r for r in pair_rows if r["evaluation_changes_aori_conclusion"]
    ]
    if changed:
        lines += [
            "MAIN AUDIT RESULT:",
            "At least one tested allocation passes AoRI with the existing completed-job-only",
            "metric but FAILS even the pending-aware LOWER BOUND.",
            "Therefore the current evaluator can materially overstate AoRI performance.",
            "",
        ]
    else:
        lines += [
            "MAIN AUDIT RESULT:",
            "For these tested allocations, adding unfinished UE-request age did not reverse",
            "the AoRI pass/fail conclusion. The evaluation bias is therefore not enough by",
            "itself to explain the observed feasibility result for these points.",
            "",
        ]

    (output / "SUMMARY.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n" + "\n".join(lines))
    print(f"Saved to: {output}")
    print("\nSend me SUMMARY.txt and kpi_audit_summary.csv.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

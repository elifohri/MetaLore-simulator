"""Empirical resource-allocation audit for an unmet operator intent.

The search runs the unchanged simulator with legal fixed actions. It can find a
feasible allocation, but absence of one is evidence limited to the tested grid;
a state-dependent policy may still do better.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from intent_adaptation.core import (
    metric_checks, summarize_episode_metrics,
    operator_priority_key, operator_priority_order, operator_selection_key,
    operational_validity_metrics, operational_validity_status,
    weighted_violation_score, write_json,
)
from intent_adaptation.dynamic_env import DynamicLoadSingleCellEnv, MIN_RESOURCE_SHARE
from intent_adaptation.ppo_runtime import _dynamic_config

METRICS = ("job_completion_rate", "throughput_jobs_per_step", "mean_aori", "mean_aosi")
DEFAULT_BANDWIDTH_SHARES = (0.05, 0.45, 0.60, 0.65, 0.675, 0.685, 0.70, 0.725, 0.75, 0.95)
DEFAULT_COMPUTE_SHARES = (0.05, 0.45, 0.65, 0.95)


def allocation_priority_key(
    allocation: Mapping[str, Any], intent: Mapping[str, Any]
) -> tuple[float, ...]:
    """Rank validity first, then ordered target-aware KPI gaps."""

    return operator_selection_key(allocation, intent)


def rank_allocations(
    allocations: list[dict[str, Any]], intent: Mapping[str, Any]
) -> list[dict[str, Any]]:
    """Annotate and return measured allocations in final lexicographic order."""

    ordered = sorted(
        enumerate(allocations),
        key=lambda item: (allocation_priority_key(item[1], intent), item[0]),
    )
    ranked: list[dict[str, Any]] = []
    for rank, (_, allocation) in enumerate(ordered, start=1):
        allocation.update(operational_validity_status(allocation, intent))
        allocation["operator_selection_key"] = list(
            allocation_priority_key(allocation, intent)
        )
        allocation["lexicographic_rank"] = rank
        ranked.append(allocation)
    return ranked


def evaluate_allocation(
    intent: Mapping[str, Any], bandwidth_to_ues: float, compute_to_ues: float,
    *, episodes: int, episode_steps: int, seed: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Use the same episode seeds, environment and KPI aggregation as PPO evaluation."""
    low, high = MIN_RESOURCE_SHARE, 1.0 - MIN_RESOURCE_SHARE
    if not (low <= bandwidth_to_ues <= high and low <= compute_to_ues <= high):
        raise ValueError("Allocation is outside the environment action space")
    ues = int(intent["load"]["num_ues"])
    sensors = int(intent["load"]["num_sensors"])
    hold_steps = int(intent["evaluation"]["load_hold_steps"])
    fixed_schedule = [(ues, sensors)] * math.ceil(episode_steps / hold_steps)
    action = np.array([bandwidth_to_ues, compute_to_ues], dtype=np.float32)
    rows: list[dict[str, Any]] = []
    for episode_index in range(episodes):
        episode_seed = seed + episode_index * 10_009
        config = _dynamic_config(
            intent, float(intent["base_reward"]["eta"]),
            float(intent["base_reward"]["c2"]), episode_steps,
            hold_steps, episode_seed, fixed_schedule,
        )
        # These terms only compute training reward. Fixed actions never use that
        # reward, and disabling its queue scans leaves transitions and KPI
        # definitions unchanged. Verified on identical seeds before this audit.
        for reward_term in (
            "completion_bonus", "aori_excess_penalty", "aosi_excess_penalty",
            "backlog_penalty", "pending_ue_age_penalty", "pending_aosi_penalty",
        ):
            config["reward"][reward_term] = 0.0
        env = DynamicLoadSingleCellEnv(config=config)
        try:
            env.reset(seed=episode_seed)
            done = False
            steps = 0
            while not done:
                _, _, terminated, truncated, _ = env.step(action)
                done = bool(terminated or truncated)
                steps += 1
            measured = env.metrics.finalize(env.job_tracker)
            row = {
                "episode": episode_index + 1,
                "seed": episode_seed,
                "num_ues": ues,
                "num_sensors": sensors,
                "bandwidth_to_ues": float(bandwidth_to_ues),
                "compute_to_ues": float(compute_to_ues),
                "job_completion_rate": float(measured["job_completion_rate"]),
                "throughput_jobs_per_step": float(measured["jobs_processed"]) / steps,
                "mean_aori": float(measured["mean_aori"]),
                "mean_aosi": float(measured["mean_aosi"]),
            }
            row["episode_targets_satisfied"] = all(
                check["passed"] for check in metric_checks(row, intent).values()
            )
            rows.append(row)
        finally:
            env.close()
    frame = pd.DataFrame(rows)
    aggregate = summarize_episode_metrics(frame)
    aggregate.update({
        "num_ues": ues, "num_sensors": sensors,
        "bandwidth_to_ues": float(bandwidth_to_ues),
        "compute_to_ues": float(compute_to_ues),
        "episodes": episodes, "episode_steps": episode_steps,
        "evaluation_seed": seed,
    })
    aggregate["intent_satisfied"] = all(
        check["passed"] for check in metric_checks(aggregate, intent).values()
    )
    aggregate["operator_priority_highest_to_lowest"] = operator_priority_order(intent)
    aggregate["priority_violation_vector"] = list(
        operator_priority_key(aggregate, intent)
    )
    aggregate.update(operational_validity_status(aggregate, intent))
    aggregate["operator_selection_key"] = list(
        allocation_priority_key(aggregate, intent)
    )
    aggregate["weighted_violation_score"] = weighted_violation_score(aggregate, intent)
    return frame, aggregate


def analyze_feasibility(
    intent: Mapping[str, Any], ppo_metrics: Mapping[str, Any], output_dir: Path,
) -> dict[str, Any]:
    """Search legal fixed splits, cache load-level evidence, and compare PPO."""
    settings = intent.get("feasibility", {})
    episodes = max(2, int(settings.get("episodes", 2)))
    confirmation_episodes = max(episodes, int(settings.get("confirmation_episodes", 5)))
    episode_steps = int(intent["evaluation"]["episode_steps"])
    seed = int(intent["evaluation"]["seed"])
    bandwidth = tuple(float(x) for x in settings.get(
        "bandwidth_shares", DEFAULT_BANDWIDTH_SHARES
    ))
    compute = tuple(float(x) for x in settings.get(
        "compute_shares", DEFAULT_COMPUTE_SHARES
    ))
    for value in (*bandwidth, *compute):
        if not MIN_RESOURCE_SHARE <= value <= 1.0 - MIN_RESOURCE_SHARE:
            raise ValueError("Feasibility grid includes an invalid resource share")
    signature = {
        "load": intent["load"], "targets": intent["targets"],
        "base_station": intent["base_station"], "base_reward": intent["base_reward"],
        "episodes": episodes, "confirmation_episodes": confirmation_episodes,
        "episode_steps": episode_steps, "seed": seed,
        "bandwidth_shares": bandwidth, "compute_shares": compute,
        "operator_priority": operator_priority_order(intent),
        "operational_validity_metrics": operational_validity_metrics(intent),
        "allocation_selection_rule": (
            "operational_validity_then_lexicographic_target_gaps_v2"
        ),
        "reward_shaping_disabled_for_fixed_action_audit": True,
    }
    digest = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:16]
    cache_dir = Path(settings.get("cache_dir", output_dir / "feasibility_cache"))
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"allocation_search_{digest}.json"
    allocation_csv = cache_dir / f"allocation_search_{digest}.csv"
    episodes_csv = cache_dir / f"allocation_episodes_{digest}.csv"
    if cache_path.exists():
        search = json.loads(cache_path.read_text(encoding="utf-8"))
    else:
        aggregates: list[dict[str, Any]] = []
        episode_frames: list[pd.DataFrame] = []
        for bw in bandwidth:
            for comp in compute:
                frame, aggregate = evaluate_allocation(
                    intent, bw, comp, episodes=episodes,
                    episode_steps=episode_steps, seed=seed,
                )
                aggregates.append(aggregate)
                episode_frames.append(frame)
        # Confirm the closest measured splits and every preliminary passing split
        # on the same five-seed protocol used to accept a PPO checkpoint.
        ordered = rank_allocations(aggregates, intent)

        confirm = ordered[:3]
        confirm += [row for row in ordered if row["intent_satisfied"] and row not in confirm]
        confirmations: list[dict[str, Any]] = []
        for row in confirm:
            frame, aggregate = evaluate_allocation(
                intent, row["bandwidth_to_ues"], row["compute_to_ues"],
                episodes=confirmation_episodes, episode_steps=episode_steps, seed=seed,
            )
            aggregate["confirmation"] = True
            confirmations.append(aggregate)
            frame = frame.copy()
            frame["confirmation"] = True
            episode_frames.append(frame)
        for row in aggregates:
            row["confirmation"] = False
        ranked_confirmations = rank_allocations(confirmations, intent)
        all_rows = ordered + ranked_confirmations
        pd.DataFrame(all_rows).to_csv(allocation_csv, index=False)
        pd.concat(episode_frames, ignore_index=True).to_csv(episodes_csv, index=False)
        confirmed_feasible = [row for row in ranked_confirmations if row["intent_satisfied"]]
        best = (ranked_confirmations or ordered)[0]
        search = {
            "search_type": "legal_fixed_resource_allocation_grid",
            "best_allocation_rule": (
                "operational-validity gate, then lexicographic normalized target gaps in configured operator-priority order"
            ),
            "operator_priority_highest_to_lowest": operator_priority_order(intent),
            "operational_validity_metrics": operational_validity_metrics(intent),
            "operationally_valid_allocation_found": any(
                row["operationally_valid"] for row in ranked_confirmations
            ),
            "scope": "Empirical fixed actions; a dynamic policy may outperform the grid.",
            "signature": signature,
            "allocations_evaluated": len(aggregates),
            "confirmation_allocations": len(confirmations),
            "feasible_allocation_found": bool(confirmed_feasible),
            "best_achievable_allocation_in_search": best,
            "allocation_results_csv": str(allocation_csv.resolve()),
            "episode_results_csv": str(episodes_csv.resolve()),
        }
        write_json(cache_path, search)
    best = search["best_achievable_allocation_in_search"]
    comparison = {
        metric: float(ppo_metrics[metric]) - float(best[metric]) for metric in METRICS
    }
    result = {
        **search,
        "cache_path": str(cache_path.resolve()),
        "ppo_result": {metric: float(ppo_metrics[metric]) for metric in METRICS},
        "ppo_minus_best_allocation": comparison,
        "ppo_weighted_violation_score": weighted_violation_score(ppo_metrics, intent),
        "ppo_operational_validity": operational_validity_status(ppo_metrics, intent),
        "best_allocation_weighted_violation_score": best["weighted_violation_score"],
        "feasibility_result": (
            "Feasible tested allocation found"
            if search["feasible_allocation_found"]
            else "Operator intent infeasible under current resource constraints"
        ),
        "interpretation_limit": (
            "No tested fixed allocation satisfied the full intent. This does not "
            "prove that every state-dependent policy is infeasible."
            if not search["feasible_allocation_found"] else None
        ),
    }
    write_json(output_dir / "feasibility_analysis.json", result)
    return result

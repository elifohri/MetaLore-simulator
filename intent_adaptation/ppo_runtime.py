from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import shutil
import sys
import time
import zipfile
from copy import deepcopy
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from intent_adaptation.dynamic_env import (
    DynamicLoadSingleCellEnv,
    build_dynamic_config,
    make_env_factory,
)
from intent_adaptation.core import (
    file_sha256,
    json_safe,
    metric_checks,
    operator_priority_order,
    operator_priority_key,
    operator_selection_key,
    operational_validity_status,
    priority_gap_improvement,
    summarize_episode_metrics,
    utc_now,
    weighted_violation_score,
    write_json,
)


def _checkpoint_system_info(model_path: Path) -> str | None:
    try:
        with zipfile.ZipFile(model_path, "r") as archive:
            if "system_info.txt" in archive.namelist():
                return archive.read("system_info.txt").decode("utf-8", errors="replace")
    except (OSError, zipfile.BadZipFile):
        return None
    return None


def inspect_base_model(
    model_path: Path,
    device: str = "cpu",
    intent: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    model_path = model_path.expanduser().resolve()
    if not model_path.exists():
        raise FileNotFoundError(f"Base PPO checkpoint not found: {model_path}")
    model = PPO.load(str(model_path), device=device)
    observation_space = model.observation_space
    action_space = model.action_space
    metadata = {
        "path": str(model_path),
        "sha256": file_sha256(model_path),
        "size_bytes": model_path.stat().st_size,
        "ppo_num_timesteps": int(model.num_timesteps),
        "observation_space": repr(observation_space),
        "observation_shape": list(observation_space.shape or []),
        "action_space": repr(action_space),
        "action_shape": list(action_space.shape or []),
        "n_steps_per_env": int(model.n_steps),
        "batch_size": int(model.batch_size),
        "n_epochs": int(model.n_epochs),
        "gamma": float(model.gamma),
        "gae_lambda": float(model.gae_lambda),
        "clip_range": repr(model.clip_range),
        "learning_rate": repr(model.learning_rate),
        "policy_class": model.policy.__class__.__name__,
        "policy_kwargs": repr(model.policy_kwargs),
        "device_loaded": str(model.device),
        "stable_baselines3_system_info": _checkpoint_system_info(model_path),
        "inspected_at_utc": utc_now(),
    }
    if metadata["observation_shape"] != [8]:
        raise ValueError(
            "The base checkpoint does not use the expected 8-value dynamic "
            f"observation. Found {metadata['observation_shape']}."
        )
    if metadata["action_shape"] != [2]:
        raise ValueError(
            "The base checkpoint does not use the expected 2-value resource "
            f"action. Found {metadata['action_shape']}."
        )
    if intent is not None:
        target = (
            int(intent["load"]["num_ues"]),
            int(intent["load"]["num_sensors"]),
        )
        config = _dynamic_config(
            intent,
            eta=float(intent["base_reward"]["eta"]),
            c2=float(intent["base_reward"]["c2"]),
            episode_steps=20,
            load_hold_steps=10,
            seed=int(intent["evaluation"]["seed"]),
            fixed_schedule=[target, target],
        )
        env = DynamicLoadSingleCellEnv(config=config)
        try:
            if env.observation_space != model.observation_space:
                raise ValueError(
                    "The selected PPO observation space does not match the "
                    "standalone Big20 runtime environment. "
                    f"Model={model.observation_space!r}; "
                    f"environment={env.observation_space!r}."
                )
            if env.action_space != model.action_space:
                raise ValueError(
                    "The selected PPO action space does not match the "
                    "standalone Big20 runtime environment. "
                    f"Model={model.action_space!r}; environment={env.action_space!r}."
                )
            observation, _ = env.reset()
            metadata["runtime_environment_validation"] = {
                "passed": True,
                "observation_shape": list(observation.shape),
                "target_load": list(target),
            }
        finally:
            env.close()
    return metadata


def _nearest_even(value: int, minimum: int, maximum: int) -> int:
    clipped = int(np.clip(value, minimum, maximum))
    if clipped % 2:
        clipped = clipped - 1 if clipped > minimum else clipped + 1
    return int(np.clip(clipped, minimum, maximum))


def build_fine_tune_phase_schedule(
    intent: Mapping[str, Any],
    episode_steps: int,
    load_hold_steps: int,
) -> list[tuple[int, int]]:
    target_u = int(intent["load"]["num_ues"])
    target_s = int(intent["load"]["num_sensors"])
    settings = intent["fine_tuning"]
    station = intent["base_station"]
    pool_u = int(station["pool_max_ues"])
    pool_s = int(station["pool_max_sensors"])
    delta_u = int(settings["neighbor_ue_delta"])
    delta_s = int(settings["neighbor_sensor_delta"])
    phases = max(1, math.ceil(episode_steps / load_hold_steps))
    target_count = int(
        np.clip(
            round(phases * float(settings["target_phase_fraction"])),
            1,
            phases,
        )
    )
    neighbor_count = phases - target_count

    raw_neighbors = [
        (target_u - delta_u, target_s),
        (target_u + delta_u, target_s),
        (target_u, target_s - delta_s),
        (target_u, target_s + delta_s),
        (target_u - delta_u, target_s - delta_s),
        (target_u + delta_u, target_s + delta_s),
    ]
    neighbors: list[tuple[int, int]] = []
    for ues, sensors in raw_neighbors:
        pair = (
            _nearest_even(ues, 4, pool_u),
            _nearest_even(sensors, 4, pool_s),
        )
        if pair != (target_u, target_s) and pair not in neighbors:
            neighbors.append(pair)
    if not neighbors:
        neighbors = [(target_u, target_s)]

    # Spread neighborhood phases across the episode instead of grouping them.
    schedule: list[tuple[int, int]] = []
    used_neighbors = 0
    for index in range(phases):
        desired_neighbors = math.floor((index + 1) * neighbor_count / phases)
        if used_neighbors < desired_neighbors:
            schedule.append(neighbors[used_neighbors % len(neighbors)])
            used_neighbors += 1
        else:
            schedule.append((target_u, target_s))
    return schedule


class FineTuningProgressCallback(BaseCallback):
    """Use the same single-line candidate progress bar in every run mode."""

    _RED_FORMAT = "\033[31m{l_bar}{bar}{r_bar}\033[0m"
    _GREEN_FORMAT = "\033[32m{l_bar}{bar}{r_bar}\033[0m"

    def __init__(self, label: str = "Fine-tuning PPO") -> None:
        super().__init__(verbose=0)
        self.label = label
        self._pbar: tqdm | None = None

    def _on_training_start(self) -> None:
        total = max(
            0,
            int(self.locals["total_timesteps"]) - int(self.model.num_timesteps),
        )
        self._pbar = tqdm(
            total=total,
            desc=self.label,
            unit="step",
            file=sys.stdout,
            dynamic_ncols=True,
            mininterval=0.1,
            bar_format=self._RED_FORMAT,
        )

    def _on_step(self) -> bool:
        if self._pbar is not None:
            self._pbar.update(int(self.training_env.num_envs))
        return True

    def _on_training_end(self) -> None:
        if self._pbar is None:
            return
        if self._pbar.n >= self._pbar.total:
            self._pbar.bar_format = self._GREEN_FORMAT
        self._pbar.refresh()
        self._pbar.close()

class KpiCheckpointCallback(BaseCallback):
    """Retain the trained checkpoint closest to the prioritized KPI contract."""

    def __init__(
        self,
        *,
        candidate_dir: Path,
        intent: Mapping[str, Any],
        eta: float,
        c2: float,
        eval_freq: int,
        eval_episodes: int,
        starting_timesteps: int,
        device: str,
        anchor_metrics: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(verbose=0)
        self.candidate_dir = candidate_dir
        self.intent = intent
        self.eta = float(eta)
        self.c2 = float(c2)
        self.eval_freq = max(1, int(eval_freq))
        self.eval_episodes = max(1, int(eval_episodes))
        self.starting_timesteps = int(starting_timesteps)
        self.device = str(device)
        self.anchor_metrics = (
            dict(anchor_metrics) if anchor_metrics is not None else None
        )
        self.best_score: tuple[float, ...] | None = None
        self.best_model_path: Path | None = None
        self.best_aggregate: dict[str, Any] | None = None
        self.best_promotable_score: tuple[float, ...] | None = None
        self.best_promotable_model_path: Path | None = None
        self.best_promotable_aggregate: dict[str, Any] | None = None
        self.latest_model_path: Path | None = None
        self.evaluations: list[dict[str, Any]] = []
        self.stopped_on_kpi_success = False
        # Retained in metadata for compatibility with earlier runs.
        self.stopped_on_feasibility_infeasibility = False

    def _on_step(self) -> bool:
        if self.n_calls % self.eval_freq:
            return True
        self._evaluate_checkpoint()
        # A confirmed checkpoint already meets the complete four-KPI contract.
        # Stop this candidate immediately instead of spending the remaining
        # timestep budget on unnecessary PPO updates.
        return not self.stopped_on_kpi_success

    def _on_training_end(self) -> None:
        if self.stopped_on_kpi_success:
            return
        # The last PPO update happens after the final rollout callbacks. Evaluate
        # it too, including runs shorter than the checkpoint interval.
        self.num_timesteps = int(self.model.num_timesteps)
        self._evaluate_checkpoint(final=True)

    def _evaluate_checkpoint(self, *, final: bool = False) -> None:
        added = max(0, int(self.num_timesteps) - self.starting_timesteps)
        checkpoint_name = "final PPO update" if final else "fine-tuning checkpoint"
        tqdm.write(f"Evaluating {checkpoint_name} at +{added:,} steps...")
        checkpoint_dir = self.candidate_dir / "kpi_checkpoints"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        suffix = "final" if final else "steps"
        checkpoint_stem = f"ppo_{added:09d}_{suffix}"
        audit_stem = f"ppo_{added:09d}" + ("_final" if final else "")
        checkpoint_path = checkpoint_dir / f"{checkpoint_stem}.zip"
        self.model.save(str(checkpoint_path))
        self.latest_model_path = checkpoint_path
        episodes, aggregate = evaluate_model(
            checkpoint_path,
            self.eta,
            self.c2,
            self.intent,
            episodes=self.eval_episodes,
            device=self.device,
        )
        checks = metric_checks(aggregate, self.intent)
        accepted = all(bool(item["passed"]) for item in checks.values())
        score = float(weighted_violation_score(aggregate, self.intent))
        max_violation = max(
            float(item["normalized_violation"]) for item in checks.values()
        )
        record = {
            "added_timesteps": added,
            "final_training_update": bool(final),
            "model_path": str(checkpoint_path),
            "accepted": bool(accepted),
            "weighted_violation_score": score,
            "maximum_normalized_violation": max_violation,
            "metrics": {
                name: float(check["value"]) for name, check in checks.items()
            },
        }
        priority_order = operator_priority_order(self.intent)
        priority_gaps = operator_priority_key(aggregate, self.intent)
        validity = operational_validity_status(aggregate, self.intent)
        improvement = (
            priority_gap_improvement(
                aggregate, self.anchor_metrics, self.intent
            )
            if self.anchor_metrics is not None
            else None
        )
        selection_key = operator_selection_key(aggregate, self.intent)
        eligible = all(math.isfinite(value) for value in selection_key)
        anchor_selection_key: tuple[float, ...] | None = None
        if self.anchor_metrics is not None:
            anchor_selection_key = operator_selection_key(
                self.anchor_metrics, self.intent
            )
        promotable = eligible and (
            anchor_selection_key is None
            or (
                all(math.isfinite(value) for value in anchor_selection_key)
                and selection_key < anchor_selection_key
            )
        )
        record["operator_priority_highest_to_lowest"] = priority_order
        record["priority_value_semantics"] = (
            "normalized_unmet_threshold_gap_zero_when_satisfied"
        )
        # Retain this field for consumers of earlier checkpoint metadata.
        record["strict_priority_value_vector"] = list(priority_gaps)
        record["priority_violation_vector"] = list(priority_gaps)
        record["priority_selection_key"] = list(priority_gaps)
        record.update(validity)
        record["operator_priority_selection_key"] = list(selection_key)
        record["anchor_operator_priority_selection_key"] = (
            list(anchor_selection_key) if anchor_selection_key is not None else None
        )
        record["checkpoint_improvement"] = improvement
        record["eligible_for_checkpoint_selection"] = bool(eligible)
        record["promotable_against_anchor"] = bool(promotable)
        self.evaluations.append(record)
        episodes.to_csv(
            checkpoint_dir / f"{audit_stem}_episodes.csv", index=False
        )
        write_json(
            checkpoint_dir / f"{audit_stem}_evaluation.json",
            {**record, "aggregate": aggregate, "metric_checks": checks},
        )
        tqdm.write(
            f"Fine-tuning +{added:,} steps: "
            f"completion={aggregate['job_completion_rate']:.4f}, "
            f"throughput={aggregate['throughput_jobs_per_step']:.3f}, "
            f"AoRI={aggregate['mean_aori']:.3f}, "
            f"AoSI={aggregate['mean_aosi']:.3f}, Accepted={accepted}"
        )
        if eligible and (
            self.best_score is None or selection_key < self.best_score
        ):
            self.best_score = selection_key
            self.best_model_path = checkpoint_path
            self.best_aggregate = aggregate
        if promotable and (
            self.best_promotable_score is None
            or selection_key < self.best_promotable_score
        ):
            self.best_promotable_score = selection_key
            self.best_promotable_model_path = checkpoint_path
            self.best_promotable_aggregate = aggregate
        if accepted:
            self.stopped_on_kpi_success = True

def _dynamic_config(
    intent: Mapping[str, Any],
    eta: float,
    c2: float,
    episode_steps: int,
    load_hold_steps: int,
    seed: int,
    fixed_schedule: Sequence[tuple[int, int]],
) -> dict[str, Any]:
    station = intent["base_station"]
    config = build_dynamic_config(
        eta=float(eta),
        c2=float(c2),
        episode_steps=int(episode_steps),
        load_hold_steps=int(load_hold_steps),
        seed=int(seed),
        support_total=int(station["practical_supported_total_devices"]),
        train_max_ues=int(station["train_max_ues"]),
        train_max_sensors=int(station["train_max_sensors"]),
        pool_max_ues=int(station["pool_max_ues"]),
        pool_max_sensors=int(station["pool_max_sensors"]),
        fixed_schedule=fixed_schedule,
    )
    targets = {name: float(value) for name, value in intent["targets"].items()}
    shaping = {
        "completion_bonus": 1.0,
        "aori_excess_penalty": 2.0,
        "aosi_excess_penalty": 2.0,
        "backlog_penalty": 0.25,
        "pending_ue_age_penalty": 4.0,
        "pending_aosi_penalty": 2.0,
    }
    configured_shaping = intent.get("fine_tuning", {}).get("reward_shaping", {})
    if isinstance(configured_shaping, Mapping):
        shaping.update(
            {name: float(value) for name, value in configured_shaping.items()}
        )
    config["reward"].update(targets)
    config["reward"].update(shaping)
    # C2 now begins penalizing completed UE jobs at the requested AoRI boundary.
    config["reward"]["e2e_delay_threshold"] = targets["mean_aori_max"]
    return config

def fine_tune_candidate(
    base_model_path: Path,
    candidate: Mapping[str, Any],
    intent: Mapping[str, Any],
    candidate_dir: Path,
    *,
    timesteps: int | None = None,
    requested_num_envs: int | None = None,
    device: str | None = None,
    start_method: str = "auto",
    progress_bar: bool = False,
    resume: bool = True,
    checkpoint_anchor_metrics: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    candidate_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = candidate_dir / "fine_tune_metadata.json"
    adapted_model_path = candidate_dir / "adapted_model.zip"
    source_copy_path = candidate_dir / "candidate_start_from_general_ppo.zip"

    eta = float(candidate["eta"])
    c2 = float(candidate["c2"])
    settings = intent["fine_tuning"]
    train_timesteps = int(timesteps or settings["timesteps"])
    requested_envs = int(requested_num_envs or settings["num_envs"])
    selected_device = str(device or settings["device"])
    base_model_path = base_model_path.expanduser().resolve()
    base_sha256 = file_sha256(base_model_path)

    def checkpoint_metric_snapshot(
        metrics: Mapping[str, Any] | None,
    ) -> dict[str, float | None] | None:
        if metrics is None:
            return None
        snapshot: dict[str, float | None] = {}
        for metric, check in metric_checks(metrics, intent).items():
            value = float(check["value"])
            snapshot[metric] = value if math.isfinite(value) else None
        return snapshot

    checkpoint_anchor_signature = checkpoint_metric_snapshot(
        checkpoint_anchor_metrics
    )
    run_signature_payload = {
        "load": intent["load"],
        "base_station": intent["base_station"],
        "fine_tuning": settings,
        "checkpoint_selection": "operational_validity_then_operator_priority_v7",
        "checkpoint_anchor_metrics": checkpoint_anchor_signature,
        "operator_priority": operator_priority_order(intent),
        "targets": intent["targets"],
        "evaluation": intent["evaluation"],
        "eta": eta,
        "c2": c2,
        "requested_timesteps": train_timesteps,
        "requested_num_envs": requested_envs,
        "device": selected_device,
        "start_method": start_method,
    }
    run_signature = hashlib.sha256(
        json.dumps(
            json_safe(run_signature_payload),
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()

    if resume and metadata_path.exists() and adapted_model_path.exists():
        existing = json.loads(metadata_path.read_text(encoding="utf-8"))
        try:
            resume_matches = (
                existing.get("status") == "completed"
                and existing.get("base_model_sha256") == base_sha256
                and math.isclose(float(existing.get("eta")), eta)
                and math.isclose(float(existing.get("c2")), c2)
                and int(existing.get("requested_fine_tune_timesteps"))
                == train_timesteps
                and existing.get("run_signature") == run_signature
            )
        except (TypeError, ValueError):
            resume_matches = False
        if resume_matches:
            return existing

    if source_copy_path.exists():
        source_copy_path.unlink()
    shutil.copy2(base_model_path, source_copy_path)

    probe = PPO.load(str(source_copy_path), device=selected_device)
    fine_tune_n_steps = int(settings.get("n_steps", 1024))
    fine_tune_batch_size = int(settings.get("batch_size", 256))
    minimum_envs_for_batch = max(
        1, math.ceil(fine_tune_batch_size / max(1, fine_tune_n_steps))
    )
    effective_num_envs = max(requested_envs, minimum_envs_for_batch)
    if effective_num_envs != requested_envs:
        print(
            f"Adjusted fine-tuning environments from {requested_envs} to "
            f"{effective_num_envs} so one rollout is not smaller than the "
            "fine-tuning PPO batch size."
        )

    episode_steps = int(settings["episode_steps"])
    hold_steps = int(settings["load_hold_steps"])
    phase_schedule = build_fine_tune_phase_schedule(
        intent, episode_steps, hold_steps
    )
    # Use the same fine-tuning seeds for every independent candidate copy. The
    # reward pair is then the controlled experimental difference.
    seed = int(settings["seed"])
    base_config = _dynamic_config(
        intent,
        eta,
        c2,
        episode_steps,
        hold_steps,
        seed,
        phase_schedule,
    )
    monitor_dir = candidate_dir / "monitors"
    monitor_dir.mkdir(parents=True, exist_ok=True)
    env_fns = [
        make_env_factory(
            deepcopy(base_config),
            rank=rank,
            monitor_dir=monitor_dir,
            run_tag="fine_tune",
        )
        for rank in range(effective_num_envs)
    ]

    if effective_num_envs > 1:
        if start_method == "auto":
            actual_start_method = (
                "spawn" if platform.system().lower().startswith("win") else "fork"
            )
        else:
            actual_start_method = start_method
        train_env = SubprocVecEnv(env_fns, start_method=actual_start_method)
    else:
        actual_start_method = "none"
        train_env = DummyVecEnv(env_fns)

    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    # Create a fresh long-horizon trainer, then transfer only neural-network
    # weights. This is warm-start fine-tuning without the old rollout horizon,
    # optimizer moments, or learning-progress state.
    model = PPO(
        "MlpPolicy",
        train_env,
        learning_rate=float(settings.get("learning_rate", 0.0001)),
        n_steps=fine_tune_n_steps,
        batch_size=fine_tune_batch_size,
        n_epochs=int(settings.get("n_epochs", 10)),
        gamma=float(settings.get("gamma", 0.995)),
        gae_lambda=float(settings.get("gae_lambda", 0.95)),
        clip_range=float(settings.get("clip_range", 0.1)),
        ent_coef=float(settings.get("ent_coef", 0.005)),
        vf_coef=float(settings.get("vf_coef", 0.5)),
        max_grad_norm=float(settings.get("max_grad_norm", 0.5)),
        policy_kwargs=deepcopy(probe.policy_kwargs),
        device=selected_device,
        seed=seed,
        verbose=0,
    )
    model.policy.load_state_dict(probe.policy.state_dict(), strict=True)
    del probe
    model.tensorboard_log = None
    starting_timesteps = int(model.num_timesteps)
    reset_optimizer = True
    checkpoint_every = int(settings["checkpoint_every"])
    checkpoint_eval_episodes = int(
        settings.get(
            "checkpoint_eval_episodes", intent["evaluation"]["episodes"]
        )
    )
    checkpoint_anchor_for_selection = checkpoint_anchor_metrics
    if checkpoint_anchor_for_selection is None:
        _, checkpoint_anchor_for_selection = evaluate_model(
            source_copy_path,
            eta,
            c2,
            intent,
            episodes=checkpoint_eval_episodes,
            device=selected_device,
        )
    checkpoint_anchor_snapshot = checkpoint_metric_snapshot(
        checkpoint_anchor_for_selection
    )
    checkpoint_callback = CheckpointCallback(
        save_freq=max(1, checkpoint_every // effective_num_envs),
        save_path=str(candidate_dir / "checkpoints"),
        name_prefix="fine_tuned_candidate",
        save_replay_buffer=False,
        save_vecnormalize=False,
    )
    kpi_callback = KpiCheckpointCallback(
        candidate_dir=candidate_dir,
        intent=intent,
        eta=eta,
        c2=c2,
        eval_freq=max(1, checkpoint_every // effective_num_envs),
        eval_episodes=checkpoint_eval_episodes,
        starting_timesteps=starting_timesteps,
        device=selected_device,
        anchor_metrics=checkpoint_anchor_for_selection,
    )
    callbacks: list[BaseCallback] = [checkpoint_callback, kpi_callback]
    if progress_bar:
        callbacks.append(FineTuningProgressCallback(f"Candidate {candidate.get('rank', 0)} fine-tuning"))
    callback = CallbackList(callbacks)

    tqdm.write(
        f"Fine-tuning PPO: up to {train_timesteps:,} steps; "
        f"evaluating KPIs every {checkpoint_every:,} steps."
    )
    started = time.perf_counter()
    try:
        model.learn(
            total_timesteps=train_timesteps,
            callback=callback,
            progress_bar=False,
            reset_num_timesteps=True,
        )
        elapsed = time.perf_counter() - started
        final_timesteps = int(model.num_timesteps)
        selected_checkpoint_reused_start_policy = False
        selected_trained_checkpoint = (
            kpi_callback.best_promotable_model_path
            or kpi_callback.best_model_path
            or kpi_callback.latest_model_path
        )
        if selected_trained_checkpoint is not None:
            shutil.copy2(selected_trained_checkpoint, adapted_model_path)
        else:
            shutil.copy2(source_copy_path, adapted_model_path)
            selected_checkpoint_reused_start_policy = True
    finally:
        train_env.close()

    metadata = {
        "status": "completed",
        "run_signature": run_signature,
        "eta": eta,
        "c2": c2,
        "candidate_rank": int(candidate.get("rank", 0)),
        "candidate_source": candidate.get("source"),
        "candidate_reason": candidate.get("reason"),
        "base_model_path": str(base_model_path),
        "base_model_sha256": base_sha256,
        "candidate_start_copy": str(source_copy_path),
        "adapted_model_path": str(adapted_model_path),
        "adapted_model_sha256": file_sha256(adapted_model_path),
        "starting_ppo_timesteps": starting_timesteps,
        "optimizer_state_reset": reset_optimizer,
        "trainer_mode": "fresh_ppo_with_transferred_policy_weights",
        "fine_tune_n_steps": fine_tune_n_steps,
        "fine_tune_batch_size": fine_tune_batch_size,
        "requested_fine_tune_timesteps": train_timesteps,
        "final_ppo_timesteps": final_timesteps,
        "actual_added_timesteps": final_timesteps - starting_timesteps,
        "selected_checkpoint_path": (
            str(selected_trained_checkpoint)
            if selected_trained_checkpoint is not None
            else str(source_copy_path)
        ),
        "selected_checkpoint_added_timesteps": (
            int(selected_trained_checkpoint.stem.split("_")[1])
            if selected_trained_checkpoint is not None
            else 0
        ),
        "selected_checkpoint_reused_start_policy": selected_checkpoint_reused_start_policy,
        "selected_checkpoint_improves_anchor": bool(
            selected_trained_checkpoint is not None
            and any(
                record["model_path"] == str(selected_trained_checkpoint)
                and record["promotable_against_anchor"]
                for record in kpi_callback.evaluations
            )
        ),
        "best_promotable_checkpoint_path": (
            str(kpi_callback.best_promotable_model_path)
            if kpi_callback.best_promotable_model_path is not None
            else None
        ),
        "checkpoint_selection_policy": "operational_validity_then_operator_priority_v7",
        "checkpoint_anchor_metrics": checkpoint_anchor_snapshot,
        "checkpoint_eval_episodes": kpi_callback.eval_episodes,
        "checkpoint_evaluations": kpi_callback.evaluations,
        "stopped_on_kpi_success": kpi_callback.stopped_on_kpi_success,
        "stopped_on_feasibility_infeasibility": (
            kpi_callback.stopped_on_feasibility_infeasibility
        ),
        "fine_tune_seconds": elapsed,
        "requested_num_envs": requested_envs,
        "effective_num_envs": effective_num_envs,
        "subprocess_start_method": actual_start_method,
        "device": selected_device,
        "torch_threads": torch.get_num_threads(),
        "phase_schedule": [list(pair) for pair in phase_schedule],
        "episode_steps": episode_steps,
        "load_hold_steps": hold_steps,
        "completed_at_utc": utc_now(),
    }
    write_json(metadata_path, metadata)
    return metadata


def _safe_metric(value: Any, fallback: float) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return fallback
    return result if math.isfinite(result) else fallback


def evaluate_model(
    model_path: Path,
    eta: float,
    c2: float,
    intent: Mapping[str, Any],
    *,
    episodes: int | None = None,
    episode_steps: int | None = None,
    load_hold_steps: int | None = None,
    seed: int | None = None,
    device: str | None = None,
    show_progress: bool = False,
    progress_label: str = "PPO evaluation",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    settings = intent["evaluation"]
    evaluation_episodes = int(episodes or settings["episodes"])
    max_steps = int(episode_steps or settings["episode_steps"])
    hold_steps = int(load_hold_steps or settings["load_hold_steps"])
    base_seed = int(seed or settings["seed"])
    selected_device = str(device or intent["fine_tuning"]["device"])
    target = (
        int(intent["load"]["num_ues"]),
        int(intent["load"]["num_sensors"]),
    )
    phases = max(1, math.ceil(max_steps / hold_steps))
    fixed_schedule = [target] * phases
    model = PPO.load(str(model_path), device=selected_device)
    rows: list[dict[str, Any]] = []
    progress = (
        tqdm(
            total=evaluation_episodes * max_steps,
            desc=progress_label,
            unit="step",
            file=sys.stdout,
            dynamic_ncols=True,
            bar_format=FineTuningProgressCallback._RED_FORMAT,
        )
        if show_progress else None
    )

    for episode_index in range(evaluation_episodes):
        episode_seed = base_seed + episode_index * 10_009
        config = _dynamic_config(
            intent,
            eta,
            c2,
            max_steps,
            hold_steps,
            episode_seed,
            fixed_schedule,
        )
        env = DynamicLoadSingleCellEnv(config=config)
        obs, _ = env.reset(seed=episode_seed)
        done = False
        rewards: list[float] = []
        bandwidth_actions: list[float] = []
        computation_actions: list[float] = []
        step_count = 0
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            done = bool(terminated or truncated)
            rewards.append(float(reward))
            executed = getattr(env, "_last_executed_action", action)
            bandwidth_actions.append(float(executed[0]))
            computation_actions.append(float(executed[1]))
            step_count += 1
            if progress is not None:
                progress.update(1)

        # An environment may legitimately finish before its configured step cap.
        if progress is not None and step_count < max_steps:
            progress.total -= max_steps - step_count
            progress.refresh()

        final = env.metrics.finalize(env.job_tracker)
        min_share = float(config["reward"]["min_resource_share"])
        max_share = 1.0 - min_share
        boundary_tolerance = 1e-4
        ue_proc_queue_jobs = np.zeros(step_count, dtype=float)
        sensor_proc_queue_jobs = np.zeros(step_count, dtype=float)
        for values in env.metrics.step_per_bs["ue_proc_queue_jobs"].values():
            ue_proc_queue_jobs += np.asarray(values[:step_count], dtype=float)
        for values in env.metrics.step_per_bs["sensor_proc_queue_jobs"].values():
            sensor_proc_queue_jobs += np.asarray(values[:step_count], dtype=float)
        ue_tx_queue_jobs = np.asarray(
            env.metrics.step_totals["ue_tx_queue_jobs"], dtype=float
        )
        sensor_tx_queue_jobs = np.asarray(
            env.metrics.step_totals["sensor_tx_queue_jobs"], dtype=float
        )
        jobs_generated = _safe_metric(final.get("jobs_generated"), 0.0)
        jobs_transmitted = _safe_metric(final.get("jobs_transmitted"), 0.0)
        jobs_processed = _safe_metric(final.get("jobs_processed"), 0.0)
        row = {
            "episode": episode_index + 1,
            "seed": episode_seed,
            "num_ues": target[0],
            "num_sensors": target[1],
            "eta": float(eta),
            "c2": float(c2),
            "steps": step_count,
            "jobs_generated": jobs_generated,
            "jobs_transmitted": jobs_transmitted,
            "jobs_processed": jobs_processed,
            "job_completion_rate": _safe_metric(
                final.get("job_completion_rate"), 0.0
            ),
            "throughput_jobs_per_step": (
                jobs_processed / step_count if step_count else 0.0
            ),
            "mean_aori": _safe_metric(final.get("mean_aori"), max_steps * 2.0),
            "mean_aosi": _safe_metric(final.get("mean_aosi"), max_steps * 2.0),
            "mean_bw_split_to_ues": float(np.mean(bandwidth_actions)),
            "mean_comp_split_to_ues": float(np.mean(computation_actions)),
            "bw_action_step_std": float(np.std(bandwidth_actions)),
            "comp_action_step_std": float(np.std(computation_actions)),
            "bw_action_at_boundary_fraction": float(np.mean(
                (np.asarray(bandwidth_actions) <= min_share + boundary_tolerance)
                | (np.asarray(bandwidth_actions) >= max_share - boundary_tolerance)
            )),
            "comp_action_at_boundary_fraction": float(np.mean(
                (np.asarray(computation_actions) <= min_share + boundary_tolerance)
                | (np.asarray(computation_actions) >= max_share - boundary_tolerance)
            )),
            "mean_ue_pending_jobs": float(np.mean(
                ue_tx_queue_jobs + ue_proc_queue_jobs
            )),
            "mean_sensor_pending_jobs": float(np.mean(
                sensor_tx_queue_jobs + sensor_proc_queue_jobs
            )),
            "total_reward": float(np.sum(rewards)),
        }
        checks = metric_checks(row, intent)
        row["episode_targets_satisfied"] = all(
            check["passed"] for check in checks.values()
        )
        rows.append(row)
        env.close()

    episode_frame = pd.DataFrame(rows)
    aggregate = summarize_episode_metrics(episode_frame)
    aggregate.update(
        {
            "metric_schema_version": 4,
            "model_path": str(Path(model_path).resolve()),
            "model_sha256": file_sha256(Path(model_path)),
            "eta": float(eta),
            "c2": float(c2),
            "num_ues": target[0],
            "num_sensors": target[1],
            "evaluation_seed": base_seed,
            "episode_steps": max_steps,
            "load_hold_steps": hold_steps,
            "device": selected_device,
            "evaluated_at_utc": utc_now(),
        }
    )
    if progress is not None:
        if len(episode_frame) != evaluation_episodes or progress.n != progress.total:
            progress.close()
            raise RuntimeError("Evaluation ended before its configured workload completed.")
        progress.bar_format = FineTuningProgressCallback._GREEN_FORMAT
        progress.refresh()
        progress.close()
    return episode_frame, aggregate

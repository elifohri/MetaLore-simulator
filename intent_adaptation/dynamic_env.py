from __future__ import annotations

"""Exact dynamic MetaLore environment used by the selected general PPO.

This is the runtime-only extraction of the Big20 training environment.  It keeps
the selected 199,968-timestep checkpoint independent of the old ``cluster``
scripts while preserving its 8-value observation and 2-value action spaces.
"""

import math
from copy import deepcopy
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from gymnasium import spaces
from stable_baselines3.common.monitor import Monitor

from metalore.config.default import default_config
from metalore.handlers.smart_city import SmartCityHandler
from metalore.scenarios import SingleCellEnv


BS_POSITION = (100.0, 100.0)
BS_BANDWIDTH_HZ = 600e6
BS_COMPUTE_CAPACITY = 800.0
MAP_WIDTH = 200.0
MAP_HEIGHT = 200.0

POOL_MAX_UE = 100
POOL_MAX_SENSOR = 50
MIN_UE = 4
TRAIN_MAX_UE = 80
UE_STEP = 2
MIN_SENSOR = 4
TRAIN_MAX_SENSOR = 40
SENSOR_STEP = 2

SYNC_BASE_REWARD = 10.0
E2E_DELAY_THRESHOLD = 2.0
MIN_RESOURCE_SHARE = 0.05

DEFAULT_LOAD_HOLD_STEPS = 50
SUPPORTED_PHASE_PROBABILITY = 0.70
MODERATE_PHASE_PROBABILITY = 0.20
STRONG_PHASE_PROBABILITY = 0.10
MODERATE_OVERLOAD_TOTAL_MAX = 100


class DynamicQueueHandler(SmartCityHandler):
    """Queue-focused fixed-size observation used to train the general PPO."""

    @classmethod
    def observation_space(cls, env) -> spaces.Space:
        low = np.zeros(8, dtype=np.float32)
        high = np.array(
            [1e4, 1e4, 1e4, 1e4, 1.0, 1.0, 1e4, 1e4],
            dtype=np.float32,
        )
        return spaces.Box(low=low, high=high, dtype=np.float32)

    @classmethod
    def observation(cls, env) -> np.ndarray:
        active_ues = max(1, len(env.active_ues))
        active_sensors = max(1, len(env.active_sensors))

        ue_tx_q = sum(ue.tx_queue.length for ue in env.active_ues)
        sensor_tx_q = sum(sensor.tx_queue.length for sensor in env.active_sensors)
        ue_proc_q = sum(
            bs.proc_queues["UE"].length for bs in env.stations.values()
        )
        sensor_proc_q = sum(
            bs.proc_queues["SENSOR"].length for bs in env.stations.values()
        )

        limits = env.config.get("dynamic_load", {})
        max_ues = max(1, int(limits.get("max_ues", env.num_ues)))
        max_sensors = max(1, int(limits.get("max_sensors", env.num_sensors)))
        latest_aori = env.metrics.latest("mean_aori") or 0.0
        latest_aosi = env.metrics.latest("mean_aosi") or 0.0

        return np.array(
            [
                ue_tx_q / active_ues,
                sensor_tx_q / active_sensors,
                ue_proc_q / active_ues,
                sensor_proc_q / active_sensors,
                len(env.active_ues) / max_ues,
                len(env.active_sensors) / max_sensors,
                latest_aori,
                latest_aosi,
            ],
            dtype=np.float32,
        )

    @classmethod
    def reward(cls, env) -> float:
        """Add dense, target-aware feedback to the original sparse reward.

        The original eta/C2 terms remain intact.  These extra terms reward job
        completion every step and penalize KPI excess and queued work, giving PPO
        a gradient before an episode-level aggregate target is finally crossed.
        """
        value = float(super().reward(env))
        reward_cfg = env.config["reward"]
        required_targets = ("mean_aori_max", "mean_aosi_max")
        if not all(name in reward_cfg for name in required_targets):
            return value

        completed_jobs = list(env.job_tracker.step_completed_jobs)
        completion_bonus = float(reward_cfg.get("completion_bonus", 0.0))
        value += completion_bonus * len(completed_jobs)

        aori_target = max(float(reward_cfg["mean_aori_max"]), 1e-9)
        aosi_target = max(float(reward_cfg["mean_aosi_max"]), 1e-9)
        aori_weight = float(reward_cfg.get("aori_excess_penalty", 0.0))
        aosi_weight = float(reward_cfg.get("aosi_excess_penalty", 0.0))
        for job in completed_jobs:
            if job.entity_type != "UE":
                continue
            if job.aori is not None:
                value -= aori_weight * max(0.0, float(job.aori) / aori_target - 1.0)
            if job.aosi is not None:
                value -= aosi_weight * max(0.0, float(job.aosi) / aosi_target - 1.0)

        queued_jobs = sum(ue.tx_queue.length for ue in env.active_ues)
        queued_jobs += sum(sensor.tx_queue.length for sensor in env.active_sensors)
        queued_jobs += sum(
            bs.proc_queues["UE"].length + bs.proc_queues["SENSOR"].length
            for bs in env.stations.values()
        )
        active_devices = max(1, len(env.active_ues) + len(env.active_sensors))
        backlog_weight = float(reward_cfg.get("backlog_penalty", 0.0))
        value -= backlog_weight * queued_jobs / active_devices

        # Completed-job delay is sparse and omits work left in the queues.
        # Charge an age cost while UE requests are pending so PPO can learn
        # which allocation prevents AoRI from growing before a job finishes.
        pending_age_weight = float(
            reward_cfg.get("pending_ue_age_penalty", 0.0)
        )
        if pending_age_weight:
            pending_ue_age_excess = 0.0
            ue_queues = [ue.tx_queue for ue in env.active_ues]
            ue_queues.extend(
                bs.proc_queues["UE"] for bs in env.stations.values()
            )
            for queue in ue_queues:
                pending_ue_age_excess += sum(
                    max(0.0, float(env.time - job.generated_at) - aori_target)
                    for job in queue._q
                )
            value -= pending_age_weight * pending_ue_age_excess / (
                max(1, len(env.active_ues)) * aori_target
            )

        # Approximate each pending UE request's eventual AoSI with the latest
        # processed snapshot for its associated sensor. This uses the same time
        # offset as Job.aosi, so the dense signal cannot reward a change that
        # moves the reported KPI in the opposite direction.
        pending_aosi_weight = float(
            reward_cfg.get("pending_aosi_penalty", 0.0)
        )
        if pending_aosi_weight:
            latest_sensor_jobs = env.job_tracker.sensor_latest_processed_job
            pending_aosi_excess = 0.0
            pending_ue_jobs = 0
            for queue in ue_queues:
                for job in queue._q:
                    sensor_job = latest_sensor_jobs.get(job.nearest_sensor_id)
                    if sensor_job is None:
                        continue
                    pending_ue_jobs += 1
                    pending_aosi_excess += max(
                        0.0,
                        abs(float(sensor_job.generated_at - job.generated_at))
                        - aosi_target,
                    )
            value -= pending_aosi_weight * pending_aosi_excess / (
                max(1, pending_ue_jobs) * aosi_target
            )
        return float(value)


class DynamicLoadSingleCellEnv(SingleCellEnv):
    """Single policy with piecewise-constant active UE and sensor counts."""

    def __init__(self, config: Dict[str, Any], render_mode: Optional[str] = None):
        super().__init__(config=config, render_mode=render_mode)
        dcfg = self.config.get("dynamic_load", {})

        self.pool_max_ues = int(dcfg.get("pool_max_ues", POOL_MAX_UE))
        self.pool_max_sensors = int(
            dcfg.get("pool_max_sensors", POOL_MAX_SENSOR)
        )
        self.train_max_ues = int(dcfg.get("train_max_ues", TRAIN_MAX_UE))
        self.train_max_sensors = int(
            dcfg.get("train_max_sensors", TRAIN_MAX_SENSOR)
        )
        self.load_hold_steps = max(
            1, int(dcfg.get("load_hold_steps", DEFAULT_LOAD_HOLD_STEPS))
        )

        self.ue_values = list(
            range(MIN_UE, self.train_max_ues + 1, UE_STEP)
        )
        self.sensor_values = list(
            range(MIN_SENSOR, self.train_max_sensors + 1, SENSOR_STEP)
        )
        self.support_total = int(dcfg.get("support_total", 80))
        self.moderate_total_max = int(
            dcfg.get("moderate_total_max", MODERATE_OVERLOAD_TOTAL_MAX)
        )
        self.phase_probabilities = np.asarray(
            dcfg.get(
                "phase_probabilities",
                [
                    SUPPORTED_PHASE_PROBABILITY,
                    MODERATE_PHASE_PROBABILITY,
                    STRONG_PHASE_PROBABILITY,
                ],
            ),
            dtype=float,
        )
        self.phase_probabilities = (
            self.phase_probabilities / self.phase_probabilities.sum()
        )

        self.fixed_target = dcfg.get("fixed_target")
        self.fixed_schedule = dcfg.get("fixed_schedule")
        self.clear_departing_tx_queues = bool(
            dcfg.get("clear_departing_tx_queues", True)
        )
        self.schedule_rng = np.random.default_rng(int(self.seed) + 900_001)
        self.entity_rng = np.random.default_rng(int(self.seed) + 900_101)
        self.load_schedule: List[Tuple[int, int]] = []
        self._active_ue_ids: set[int] = set()
        self._active_sensor_ids: set[int] = set()

        all_pairs = [
            (ues, sensors)
            for ues in self.ue_values
            for sensors in self.sensor_values
        ]
        max_training_total = self.train_max_ues + self.train_max_sensors
        moderate_max = min(self.moderate_total_max, max_training_total)
        self.region_pairs: Dict[str, List[Tuple[int, int]]] = {
            "supported": [
                pair for pair in all_pairs if sum(pair) <= self.support_total
            ],
            "moderate": [
                pair
                for pair in all_pairs
                if self.support_total < sum(pair) <= moderate_max
            ],
            "strong": [
                pair for pair in all_pairs if sum(pair) > moderate_max
            ],
        }
        for region in ("supported", "moderate", "strong"):
            if not self.region_pairs[region]:
                self.region_pairs[region] = all_pairs

    def _sample_training_pair(
        self, previous: Optional[Tuple[int, int]]
    ) -> Tuple[int, int]:
        region = str(
            self.schedule_rng.choice(
                ["supported", "moderate", "strong"],
                p=self.phase_probabilities,
            )
        )
        pairs = self.region_pairs[region]
        pair = pairs[int(self.schedule_rng.integers(0, len(pairs)))]
        if previous is not None and len(pairs) > 1:
            for _ in range(20):
                if pair != previous:
                    break
                pair = pairs[int(self.schedule_rng.integers(0, len(pairs)))]
        return int(pair[0]), int(pair[1])

    @staticmethod
    def _nearest_grid_value(
        value: float, minimum: int, maximum: int, step: int
    ) -> int:
        rounded = minimum + int(round((value - minimum) / step)) * step
        return int(np.clip(rounded, minimum, maximum))

    def _build_fixed_target_schedule(
        self, target_u: int, target_s: int
    ) -> List[Tuple[int, int]]:
        target_u = int(np.clip(target_u, MIN_UE, self.pool_max_ues))
        target_s = int(np.clip(target_s, MIN_SENSOR, self.pool_max_sensors))
        phases = max(1, math.ceil(self.EP_MAX_TIME / self.load_hold_steps))
        ramp_phases = max(2, int(round(0.40 * phases)))
        phase_pairs: List[Tuple[int, int]] = []
        for phase in range(phases):
            if phase < ramp_phases:
                fraction = phase / max(1, ramp_phases - 1)
                ues = self._nearest_grid_value(
                    MIN_UE + fraction * (target_u - MIN_UE),
                    MIN_UE,
                    self.pool_max_ues,
                    UE_STEP,
                )
                sensors = self._nearest_grid_value(
                    MIN_SENSOR + fraction * (target_s - MIN_SENSOR),
                    MIN_SENSOR,
                    self.pool_max_sensors,
                    SENSOR_STEP,
                )
                phase_pairs.append((ues, sensors))
            else:
                phase_pairs.append((target_u, target_s))
        return [
            phase_pairs[
                min(timestep // self.load_hold_steps, len(phase_pairs) - 1)
            ]
            for timestep in range(self.EP_MAX_TIME)
        ]

    def _build_training_schedule(self) -> List[Tuple[int, int]]:
        phases = max(1, math.ceil(self.EP_MAX_TIME / self.load_hold_steps))
        phase_pairs: List[Tuple[int, int]] = []
        previous: Optional[Tuple[int, int]] = None
        for _ in range(phases):
            previous = self._sample_training_pair(previous)
            phase_pairs.append(previous)
        return [
            phase_pairs[
                min(timestep // self.load_hold_steps, len(phase_pairs) - 1)
            ]
            for timestep in range(self.EP_MAX_TIME)
        ]

    def _build_explicit_schedule(self) -> List[Tuple[int, int]]:
        phases = [
            (int(pair[0]), int(pair[1]))
            for pair in (self.fixed_schedule or [])
        ]
        if not phases:
            raise ValueError("fixed_schedule is empty")
        for ues, sensors in phases:
            if not (MIN_UE <= ues <= self.pool_max_ues):
                raise ValueError(f"Invalid fixed-schedule UE count: {ues}")
            if not (MIN_SENSOR <= sensors <= self.pool_max_sensors):
                raise ValueError(
                    f"Invalid fixed-schedule sensor count: {sensors}"
                )
        required = max(1, math.ceil(self.EP_MAX_TIME / self.load_hold_steps))
        if len(phases) < required:
            phases = (phases * math.ceil(required / len(phases)))[:required]
        else:
            phases = phases[:required]
        return [
            phases[min(timestep // self.load_hold_steps, len(phases) - 1)]
            for timestep in range(self.EP_MAX_TIME)
        ]

    def _build_schedule(self) -> List[Tuple[int, int]]:
        if self.fixed_schedule is not None:
            return self._build_explicit_schedule()
        if self.fixed_target is not None:
            return self._build_fixed_target_schedule(
                int(self.fixed_target[0]), int(self.fixed_target[1])
            )
        return self._build_training_schedule()

    def _resize_active_ids(
        self,
        current: set[int],
        all_ids: Sequence[int],
        target_count: int,
        entity_lookup: Dict[int, Any],
        force_new: bool = False,
    ) -> set[int]:
        all_ids_set = set(int(value) for value in all_ids)
        current = set() if force_new else set(current).intersection(all_ids_set)
        if len(current) > target_count:
            departing = self.entity_rng.choice(
                sorted(current),
                size=len(current) - target_count,
                replace=False,
            ).tolist()
            for entity_id in departing:
                current.remove(int(entity_id))
                if self.clear_departing_tx_queues:
                    entity_lookup[int(entity_id)].reset_queue()
        if len(current) < target_count:
            inactive = sorted(all_ids_set.difference(current))
            arriving = self.entity_rng.choice(
                inactive,
                size=target_count - len(current),
                replace=False,
            ).tolist()
            current.update(int(entity_id) for entity_id in arriving)
        return current

    def _apply_active_counts(
        self,
        num_ues: int,
        num_sensors: int,
        *,
        force_new: bool = False,
    ) -> None:
        if not (MIN_UE <= num_ues <= self.pool_max_ues):
            raise ValueError(f"Invalid active UE count: {num_ues}")
        if not (MIN_SENSOR <= num_sensors <= self.pool_max_sensors):
            raise ValueError(f"Invalid active sensor count: {num_sensors}")

        self._active_ue_ids = self._resize_active_ids(
            self._active_ue_ids,
            list(self.users.keys()),
            int(num_ues),
            self.users,
            force_new=force_new,
        )
        self._active_sensor_ids = self._resize_active_ids(
            self._active_sensor_ids,
            list(self.sensors.keys()),
            int(num_sensors),
            self.sensors,
            force_new=force_new,
        )
        self.active_ues = sorted(
            [self.users[entity_id] for entity_id in self._active_ue_ids],
            key=lambda entity: entity.id,
        )
        self.active_sensors = sorted(
            [
                self.sensors[entity_id]
                for entity_id in self._active_sensor_ids
            ],
            key=lambda entity: entity.id,
        )
        active_users = {ue.id: ue for ue in self.active_ues}
        active_sensors = {
            sensor.id: sensor for sensor in self.active_sensors
        }
        self.association.update_association(
            self.stations, active_users, active_sensors
        )
        self.validate_connections()

    def reset(self, *, seed=None, options=None):
        _, _ = super().reset(seed=seed, options=options)
        self.load_schedule = self._build_schedule()
        self._active_ue_ids = set()
        self._active_sensor_ids = set()
        self._apply_active_counts(*self.load_schedule[0], force_new=True)
        observation = self.handler.observation(self)
        info = self.handler.info(self)
        info["dynamic_target_ues"] = int(
            max(ues for ues, _ in self.load_schedule)
        )
        info["dynamic_target_sensors"] = int(
            max(sensors for _, sensors in self.load_schedule)
        )
        info["load_hold_steps"] = self.load_hold_steps
        return observation, info

    def step(self, actions):
        current_index = min(int(self.time), len(self.load_schedule) - 1)
        self._apply_active_counts(*self.load_schedule[current_index])
        observation, reward, terminated, truncated, info = super().step(
            actions
        )
        if not (terminated or truncated):
            next_index = min(int(self.time), len(self.load_schedule) - 1)
            self._apply_active_counts(*self.load_schedule[next_index])
            observation = self.handler.observation(self)
            info.update(self.handler.info(self))
        return observation, reward, terminated, truncated, info


def build_dynamic_config(
    *,
    eta: float,
    c2: float,
    episode_steps: int,
    load_hold_steps: int,
    seed: int,
    support_total: int,
    train_max_ues: int,
    train_max_sensors: int,
    pool_max_ues: int,
    pool_max_sensors: int,
    fixed_target: Optional[Tuple[int, int]] = None,
    fixed_schedule: Optional[Sequence[Tuple[int, int]]] = None,
    bandwidth_hz: float = BS_BANDWIDTH_HZ,
    compute_capacity: float = BS_COMPUTE_CAPACITY,
) -> Dict[str, Any]:
    config = default_config()
    config["environment"].update(
        {
            "width": MAP_WIDTH,
            "height": MAP_HEIGHT,
            "num_ues": int(pool_max_ues),
            "num_sensors": int(pool_max_sensors),
            "max_steps": int(episode_steps),
            "seed": int(seed),
            "reset_rng_episode": False,
            "handler": DynamicQueueHandler,
        }
    )
    config["bs"].update(
        {
            "positions": [BS_POSITION],
            "bandwidth": float(bandwidth_hz),
            "compute_capacity": float(compute_capacity),
        }
    )
    config["reward"].update(
        {
            "delay_penalty": float(c2),
            "sync_base_reward": SYNC_BASE_REWARD,
            "discount_factor": float(eta),
            "e2e_delay_threshold": E2E_DELAY_THRESHOLD,
            "min_resource_share": MIN_RESOURCE_SHARE,
        }
    )
    config["dynamic_load"] = {
        "pool_max_ues": int(pool_max_ues),
        "pool_max_sensors": int(pool_max_sensors),
        "train_max_ues": int(train_max_ues),
        "train_max_sensors": int(train_max_sensors),
        "load_hold_steps": int(load_hold_steps),
        "support_total": int(support_total),
        "moderate_total_max": MODERATE_OVERLOAD_TOTAL_MAX,
        "phase_probabilities": [
            SUPPORTED_PHASE_PROBABILITY,
            MODERATE_PHASE_PROBABILITY,
            STRONG_PHASE_PROBABILITY,
        ],
        "fixed_target": list(fixed_target) if fixed_target is not None else None,
        "fixed_schedule": (
            [list(pair) for pair in fixed_schedule]
            if fixed_schedule is not None
            else None
        ),
        "clear_departing_tx_queues": True,
    }
    return config


def make_env_factory(
    base_config: Dict[str, Any],
    rank: int,
    monitor_dir: Path,
    run_tag: str,
) -> Callable[[], DynamicLoadSingleCellEnv]:
    def _init() -> DynamicLoadSingleCellEnv:
        config = deepcopy(base_config)
        config["environment"]["seed"] = (
            int(base_config["environment"]["seed"]) + rank * 10_003
        )
        env = DynamicLoadSingleCellEnv(config=config)
        monitor_file = (
            monitor_dir / f"train_env_{rank}_{run_tag}_monitor.csv"
        )
        return Monitor(env, filename=str(monitor_file))

    return _init


def queue_series(env: DynamicLoadSingleCellEnv) -> np.ndarray:
    """Return total UE/sensor transmission and MEC queue jobs per step."""
    count = env.metrics.num_steps
    if count == 0:
        return np.zeros(1, dtype=float)
    ue_tx = np.asarray(
        env.metrics.step_totals["ue_tx_queue_jobs"], dtype=float
    )
    sensor_tx = np.asarray(
        env.metrics.step_totals["sensor_tx_queue_jobs"], dtype=float
    )
    ue_proc = np.zeros(count, dtype=float)
    sensor_proc = np.zeros(count, dtype=float)
    for values in env.metrics.step_per_bs["ue_proc_queue_jobs"].values():
        ue_proc += np.asarray(values[:count], dtype=float)
    for values in env.metrics.step_per_bs["sensor_proc_queue_jobs"].values():
        sensor_proc += np.asarray(values[:count], dtype=float)
    return ue_tx + sensor_tx + ue_proc + sensor_proc


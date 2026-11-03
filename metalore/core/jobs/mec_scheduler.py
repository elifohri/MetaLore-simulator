"""MEC processing schedulers used by MetaLore.

PPO keeps its original role: ``rho_P`` splits total MEC capacity into a UE pool
and a sensor pool.  ``MECLoadAwareScheduler`` then splits one class pool among
source devices according primarily to the *ready CPU-cycle backlog* of each
device::

    score_i = cycle_weight * normalized(ready_cycles_i)
              + age_weight * normalized(oldest_ready_age_i)

Ready cycles are the dominant term.  A small age term protects AoRI/AoSI from
starvation.  Only ready UE jobs are considered, so a request waiting for its
sensor context cannot head-of-line block unrelated ready work.  Within one
device, ready jobs remain oldest-first.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections import defaultdict
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from metalore.core.jobs.job import Job
from metalore.core.jobs.processor import process as fifo_process
from metalore.core.jobs.queue import ProcessQueue

ReadyFn = Optional[Callable[[Job], bool]]


class MECScheduler(ABC):
    def __init__(self, *, seed: int = 0, reset_rng_episode: bool = False, **kwargs) -> None:
        self.seed = int(seed)
        self.reset_rng_episode = bool(reset_rng_episode)
        self.rng = None

    def reset(self) -> None:
        if self.rng is None or self.reset_rng_episode:
            self.rng = np.random.default_rng(self.seed)

    @abstractmethod
    def process(
        self,
        queue: ProcessQueue,
        compute_capacity: float,
        *,
        timestep: int,
        ready_fn: ReadyFn = None,
    ) -> Tuple[float, List[Job]]:
        raise NotImplementedError


class MECFifoScheduler(MECScheduler):
    """Original MetaLore FIFO MEC behavior."""

    def process(
        self,
        queue: ProcessQueue,
        compute_capacity: float,
        *,
        timestep: int,
        ready_fn: ReadyFn = None,
    ) -> Tuple[float, List[Job]]:
        return fifo_process(
            queue,
            float(compute_capacity),
            timestep=int(timestep),
            ready_fn=ready_fn,
        )


class MECLoadAwareScheduler(MECScheduler):
    """Split class compute by ready CPU-cycle backlog with age protection."""

    def __init__(
        self,
        *,
        cycle_weight: float = 1.0,
        age_weight: float = 0.25,
        floor_fraction: float = 0.10,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.cycle_weight = max(0.0, float(cycle_weight))
        self.age_weight = max(0.0, float(age_weight))
        self.floor_fraction = float(np.clip(floor_fraction, 0.0, 1.0))

    @staticmethod
    def _normalize(values: np.ndarray) -> np.ndarray:
        if values.size == 0:
            return values.astype(float)
        maximum = float(np.max(values))
        if maximum <= 0.0:
            return np.zeros_like(values, dtype=float)
        return values.astype(float) / maximum

    def _device_scores(
        self, groups: Dict[int, List[Job]], timestep: int
    ) -> tuple[list[int], np.ndarray, np.ndarray]:
        owners = sorted(groups)
        cycles = np.asarray(
            [
                sum(max(0.0, float(job.cycles_remaining)) for job in groups[owner])
                for owner in owners
            ],
            dtype=float,
        )
        oldest_age = np.asarray(
            [
                max(
                    (
                        max(0.0, float(timestep) - float(job.generated_at))
                        for job in groups[owner]
                    ),
                    default=0.0,
                )
                for owner in owners
            ],
            dtype=float,
        )

        scores = (
            self.cycle_weight * self._normalize(cycles)
            + self.age_weight * self._normalize(oldest_age)
        )
        return owners, np.maximum(scores, 1e-12), cycles

    @staticmethod
    def _oldest_first(jobs: List[Job]) -> List[Job]:
        # Stable sorting retains queue order when generation times are equal.
        return sorted(jobs, key=lambda job: float(job.generated_at))

    @staticmethod
    def _serve_device(
        queue: ProcessQueue,
        jobs: List[Job],
        budget: float,
        *,
        timestep: int,
    ) -> tuple[float, List[Job]]:
        remaining = max(0.0, float(budget))
        consumed = 0.0
        completed: List[Job] = []

        for job in jobs:
            if remaining <= 1e-12:
                break
            if job.proc_start_at is None:
                job.proc_start_at = int(timestep)

            drain = min(max(0.0, float(job.cycles_remaining)), remaining)
            if drain <= 0.0:
                continue

            job.cycles_remaining -= drain
            remaining -= drain
            consumed += drain

            if job.cycles_remaining <= 1e-12:
                job.cycles_remaining = 0.0
                job.proc_end_at = int(timestep)
                job.is_processed = True
                queue.remove(job)
                completed.append(job)
            else:
                # This device has consumed its assigned share for this step.
                break

        return consumed, completed

    def process(
        self,
        queue: ProcessQueue,
        compute_capacity: float,
        *,
        timestep: int,
        ready_fn: ReadyFn = None,
    ) -> Tuple[float, List[Job]]:
        total_capacity = max(0.0, float(compute_capacity))
        if total_capacity <= 0.0 or queue.length == 0:
            return 0.0, []

        # Important for UE processing: an unready request waiting for sensor
        # context is skipped rather than blocking ready work behind it.
        ready_jobs = [
            job for job in queue.items() if ready_fn is None or ready_fn(job)
        ]
        if not ready_jobs:
            return 0.0, []

        groups: Dict[int, List[Job]] = defaultdict(list)
        for job in ready_jobs:
            groups[int(job.entity_id)].append(job)
        for owner in groups:
            groups[owner] = self._oldest_first(groups[owner])

        owners, scores, _ = self._device_scores(groups, int(timestep))
        n = len(owners)
        equal_active_share = total_capacity / n
        floor_each = equal_active_share * self.floor_fraction
        remaining_pool = max(0.0, total_capacity - floor_each * n)
        score_sum = float(np.sum(scores))

        budgets = {
            owner: floor_each
            + (
                remaining_pool * float(score) / score_sum
                if score_sum > 0.0
                else remaining_pool / n
            )
            for owner, score in zip(owners, scores)
        }

        consumed = 0.0
        completed: List[Job] = []
        for owner in owners:
            used, done = self._serve_device(
                queue,
                groups[owner],
                budgets[owner],
                timestep=int(timestep),
            )
            consumed += used
            completed.extend(done)

        # If one device had less ready work than its share, redistribute the
        # unused class capacity once to devices that still have ready cycles.
        leftover = max(0.0, total_capacity - consumed)
        if leftover > 1e-12:
            remaining_ready = [
                job for job in queue.items() if ready_fn is None or ready_fn(job)
            ]
            remaining_groups: Dict[int, List[Job]] = defaultdict(list)
            for job in remaining_ready:
                remaining_groups[int(job.entity_id)].append(job)

            if remaining_groups:
                for owner in remaining_groups:
                    remaining_groups[owner] = self._oldest_first(
                        remaining_groups[owner]
                    )
                r_owners, r_scores, _ = self._device_scores(
                    remaining_groups, int(timestep)
                )
                r_sum = float(np.sum(r_scores))
                initial_leftover = leftover

                for owner, score in zip(r_owners, r_scores):
                    if leftover <= 1e-12:
                        break
                    share = (
                        initial_leftover * float(score) / r_sum
                        if r_sum > 0.0
                        else initial_leftover / len(r_owners)
                    )
                    share = min(share, leftover)
                    used, done = self._serve_device(
                        queue,
                        remaining_groups[owner],
                        share,
                        timestep=int(timestep),
                    )
                    consumed += used
                    leftover -= used
                    completed.extend(done)

        return min(total_capacity, consumed), completed

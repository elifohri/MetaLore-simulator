"""Per-device load-aware radio scheduler.

PPO keeps its original MetaLore role: ``rho_C`` splits the base-station
bandwidth between the UE class and the sensor class.  This scheduler only
splits one already-defined class pool among the individual connected devices.

The load signal is the amount of *actual queued data* that still has to be
transmitted, not just the number of jobs::

    score_i = bits_weight * normalized(queued_bits_i)
              + age_weight * normalized(oldest_job_age_i)

Queued bits are the dominant term.  The age term is deliberately small and is
only a delay/freshness safeguard so that a small old queue is not ignored
forever.  A small fairness floor is reserved among devices that currently have
backlog.  Devices with an empty transmission queue receive zero bandwidth for
that step, so no class capacity is wasted on idle devices.
"""
from __future__ import annotations

from typing import List

import numpy as np

from metalore.core.entities.base_station import BaseStation
from metalore.core.schedulers.base import Scheduler


class LoadAwareScheduler(Scheduler):
    """Split one radio class pool by queued bits with small age protection."""

    def __init__(
        self,
        *,
        bits_weight: float = 1.0,
        age_weight: float = 0.25,
        floor_fraction: float = 0.10,
        sensor_age_multiplier: float = 1.0,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.bits_weight = max(0.0, float(bits_weight))
        self.age_weight = max(0.0, float(age_weight))
        self.floor_fraction = float(np.clip(floor_fraction, 0.0, 1.0))
        self.sensor_age_multiplier = max(0.0, float(sensor_age_multiplier))

    @staticmethod
    def _normalize(values: np.ndarray) -> np.ndarray:
        if values.size == 0:
            return values.astype(float)
        maximum = float(np.max(values))
        if maximum <= 0.0:
            return np.zeros_like(values, dtype=float)
        return values.astype(float) / maximum

    @staticmethod
    def _queued_bits(entity) -> float:
        queue = getattr(entity, "tx_queue", None)
        if queue is None:
            return 0.0
        if hasattr(queue, "total_bits"):
            return max(0.0, float(queue.total_bits))
        # Fallback for very small test doubles.
        items = list(getattr(queue, "_q", []))
        return max(
            0.0,
            float(sum(max(0.0, float(getattr(job, "bits_remaining", 0.0))) for job in items)),
        )

    @staticmethod
    def _oldest_age(entity, timestep: int) -> float:
        queue = getattr(entity, "tx_queue", None)
        if queue is None or getattr(queue, "length", 0) <= 0:
            return 0.0
        head = queue.head()
        if head is None:
            return 0.0
        return max(0.0, float(timestep) - float(head.generated_at))

    def share(self, bs: BaseStation, conns: List, total_resources: float) -> List[float]:
        del bs  # The class pool is already fixed by PPO; no BS-wide search is needed.

        n = len(conns)
        total = max(0.0, float(total_resources))
        if n == 0:
            return []
        if total <= 0.0:
            return [0.0] * n

        queued_bits = np.asarray([self._queued_bits(entity) for entity in conns], dtype=float)
        ages = np.asarray(
            [self._oldest_age(entity, self.timestep) for entity in conns],
            dtype=float,
        )

        active_mask = queued_bits > 1e-12
        active_count = int(np.count_nonzero(active_mask))
        if active_count == 0:
            # Nothing is waiting to be transmitted in this class this step.
            return [0.0] * n

        bits_score = self._normalize(queued_bits)
        age_score = self._normalize(ages)
        if conns and getattr(conns[0], "DEVICE_TYPE", "") == "SENSOR":
            age_score = age_score * self.sensor_age_multiplier

        urgency = self.bits_weight * bits_score + self.age_weight * age_score
        urgency = np.where(active_mask, np.maximum(urgency, 1e-12), 0.0)

        # Fairness floor is reserved only among devices that actually have work.
        # This avoids wasting bandwidth on empty queues while ensuring every
        # backlogged device receives some service each step.
        equal_active_share = total / active_count
        floor_each = equal_active_share * self.floor_fraction
        remaining = max(0.0, total - floor_each * active_count)
        urgency_sum = float(np.sum(urgency))

        allocation = np.zeros(n, dtype=float)
        if urgency_sum <= 0.0 or remaining <= 0.0:
            allocation[active_mask] = equal_active_share
        else:
            allocation[active_mask] = (
                floor_each + remaining * urgency[active_mask] / urgency_sum
            )

        # Conserve the exact PPO-defined class budget despite floating-point
        # rounding.  The correction is applied to an active device only.
        correction = total - float(np.sum(allocation))
        active_indices = np.flatnonzero(active_mask)
        if active_indices.size:
            best = int(active_indices[np.argmax(allocation[active_indices])])
            allocation[best] += correction

        return [max(0.0, float(value)) for value in allocation]

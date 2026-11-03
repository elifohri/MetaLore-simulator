from __future__ import annotations

import unittest
from types import SimpleNamespace

from intent_adaptation.dynamic_env import DynamicQueueHandler
from intent_adaptation.ppo_runtime import _dynamic_config
from metalore.core.jobs.job import Job
from metalore.core.jobs.queue import JobQueue


TARGETS = {
    "job_completion_rate_min": 0.98,
    "throughput_jobs_per_step_min": 20.0,
    "mean_aori_max": 4.0,
    "mean_aosi_max": 6.0,
}


def _job_queue(*jobs: Job) -> JobQueue:
    queue = JobQueue()
    for job in jobs:
        queue.enqueue(job)
    return queue


def _pending_job(
    job_id: int, entity_type: str = "UE", generated_at: int = 0
) -> Job:
    return Job(
        job_id=job_id,
        entity_id=job_id,
        entity_type=entity_type,
        data_size=1.0,
        compute_size=1.0,
        generated_at=generated_at,
    )


class _Metrics:
    def __init__(self, *, aori: float, aosi: float) -> None:
        self.values = {"mean_aori": aori, "mean_aosi": aosi}

    def latest(self, name: str) -> float:
        return self.values[name]


def _reward_env(*, passing: bool) -> SimpleNamespace:
    completed_job = SimpleNamespace(
        entity_type="UE",
        aori=2 if passing else 10,
        aosi=2 if passing else 12,
    )
    pending = [] if passing else [_pending_job(index) for index in range(1, 5)]
    ue_queue = _job_queue(*pending[:2])
    process_queue = _job_queue(*pending[2:])
    tracker = SimpleNamespace(
        step_completed_jobs=[completed_job],
        sensor_latest_processed_job={},
        step_totals=SimpleNamespace(
            jobs_generated=10,
            jobs_processed=10 if passing else 6,
        ),
        ep_totals=SimpleNamespace(
            jobs_generated=100,
            jobs_processed=99 if passing else 75,
        ),
    )
    reward_config = {
        "delay_penalty": -3.0,
        "sync_base_reward": 10.0,
        "discount_factor": 0.7,
        "e2e_delay_threshold": TARGETS["mean_aori_max"],
        "min_resource_share": 0.05,
        **TARGETS,
        "completion_bonus": 1.0,
        "aori_excess_penalty": 2.0,
        "aosi_excess_penalty": 2.0,
        "backlog_penalty": 0.25,
        "pending_ue_age_penalty": 4.0,
        "pending_aosi_penalty": 2.0,
    }
    return SimpleNamespace(
        config={"reward": reward_config},
        job_tracker=tracker,
        active_ues=[SimpleNamespace(tx_queue=ue_queue)],
        active_sensors=[],
        stations={
            0: SimpleNamespace(
                proc_queues={
                    "UE": process_queue,
                    "SENSOR": _job_queue(),
                }
            )
        },
        metrics=_Metrics(
            aori=float(completed_job.aori),
            aosi=float(completed_job.aosi),
        ),
        time=10,
    )


class DynamicTargetAwareRewardTests(unittest.TestCase):
    def test_passing_fresh_completed_state_beats_stale_backlogged_state(self) -> None:
        passing_reward = DynamicQueueHandler.reward(_reward_env(passing=True))
        failing_reward = DynamicQueueHandler.reward(_reward_env(passing=False))

        self.assertGreater(passing_reward, failing_reward)


    def test_older_pending_ue_work_receives_a_lower_reward(self) -> None:
        recent_env = _reward_env(passing=False)
        stale_env = _reward_env(passing=False)
        for queue in (
            stale_env.active_ues[0].tx_queue,
            stale_env.stations[0].proc_queues["UE"],
        ):
            for job in queue._q:
                job._generated_at = -20

        self.assertLess(
            DynamicQueueHandler.reward(stale_env),
            DynamicQueueHandler.reward(recent_env),
        )

    def test_larger_pending_aosi_offset_receives_a_lower_reward(self) -> None:
        aligned_env = _reward_env(passing=False)
        offset_env = _reward_env(passing=False)
        for env in (aligned_env, offset_env):
            for queue in (
                env.active_ues[0].tx_queue,
                env.stations[0].proc_queues["UE"],
            ):
                for job in queue._q:
                    job.nearest_sensor_id = 1
        aligned_env.job_tracker.sensor_latest_processed_job = {
            1: SimpleNamespace(generated_at=0)
        }
        offset_env.job_tracker.sensor_latest_processed_job = {
            1: SimpleNamespace(generated_at=20)
        }

        self.assertLess(
            DynamicQueueHandler.reward(offset_env),
            DynamicQueueHandler.reward(aligned_env),
        )

    def test_dynamic_config_injects_intent_targets_and_shaping_weights(self) -> None:
        intent = {
            "base_station": {
                "practical_supported_total_devices": 80,
                "train_max_ues": 80,
                "train_max_sensors": 40,
                "pool_max_ues": 100,
                "pool_max_sensors": 50,
            },
            "targets": dict(TARGETS),
        }

        config = _dynamic_config(
            intent,
            eta=0.7,
            c2=-3.0,
            episode_steps=100,
            load_hold_steps=10,
            seed=123,
            fixed_schedule=[(40, 20)],
        )

        reward = config["reward"]
        for name, value in TARGETS.items():
            self.assertEqual(reward[name], value)
        self.assertEqual(
            reward["e2e_delay_threshold"], TARGETS["mean_aori_max"]
        )
        self.assertEqual(reward["completion_bonus"], 1.0)
        self.assertEqual(reward["aori_excess_penalty"], 2.0)
        self.assertEqual(reward["aosi_excess_penalty"], 2.0)
        self.assertEqual(reward["backlog_penalty"], 0.25)
        self.assertEqual(reward["pending_ue_age_penalty"], 4.0)
        self.assertEqual(reward["pending_aosi_penalty"], 2.0)


if __name__ == "__main__":
    unittest.main()

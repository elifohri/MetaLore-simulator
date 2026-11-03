from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from intent_adaptation.feasibility import (
    allocation_priority_key,
    analyze_feasibility,
)


class FeasibilityTests(unittest.TestCase):
    def test_allocation_ranking_does_not_trade_aori_for_lower_priorities(self):
        intent = json.loads(Path("intent_adaptation/default_intent.json").read_text())
        intent["operator_priority"] = [
            "mean_aori", "mean_aosi", "job_completion_rate",
            "throughput_jobs_per_step",
        ]
        intent["targets"] = {
            "job_completion_rate_min": 0.98,
            "throughput_jobs_per_step_min": 20.0,
            "mean_aori_max": 1.8,
            "mean_aosi_max": 2.5,
        }
        aori_satisfying = {
            "mean_aori": 1.7,
            "mean_aosi": 10.0,
            "job_completion_rate": 0.90,
            "throughput_jobs_per_step": 10.0,
        }
        balanced_but_aori_failing = {
            "mean_aori": 2.0,
            "mean_aosi": 2.0,
            "job_completion_rate": 0.99,
            "throughput_jobs_per_step": 50.0,
        }
        # The AoRI winner is not operationally valid because completion misses
        # its configured minimum. The validity gate must therefore win first.
        self.assertLess(
            allocation_priority_key(balanced_but_aori_failing, intent),
            allocation_priority_key(aori_satisfying, intent),
        )

        valid_aori_satisfying = dict(aori_satisfying, job_completion_rate=0.98)
        # Once both are valid, strict configured priority applies: the AoRI
        # satisfying allocation wins despite worse lower-priority KPIs.
        self.assertLess(
            allocation_priority_key(valid_aori_satisfying, intent),
            allocation_priority_key(balanced_but_aori_failing, intent),
        )

    def test_legal_allocation_audit_records_real_kpis_and_reuses_cache(self):
        intent = json.loads(Path("intent_adaptation/default_intent.json").read_text())
        intent["load"] = {"num_ues": 45, "num_sensors": 20}
        intent["targets"] = {
            "job_completion_rate_min": 0.98,
            "throughput_jobs_per_step_min": 20.0,
            "mean_aori_max": 1.8,
            "mean_aosi_max": 2.5,
        }
        intent["evaluation"].update(episode_steps=30, load_hold_steps=30)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            intent["feasibility"] = {
                "episodes": 2, "confirmation_episodes": 2,
                "bandwidth_shares": [0.65], "compute_shares": [0.65],
                "cache_dir": str(root / "cache"),
            }
            ppo = {
                "job_completion_rate": 0.8,
                "throughput_jobs_per_step": 10.0,
                "mean_aori": 5.0,
                "mean_aosi": 6.0,
            }
            first = analyze_feasibility(intent, ppo, root / "phase1")
            second = analyze_feasibility(intent, ppo, root / "phase2")
            self.assertEqual(first["cache_path"], second["cache_path"])
            self.assertEqual(first["allocations_evaluated"], 1)
            self.assertEqual(first["best_achievable_allocation_in_search"]["episodes"], 2)
            self.assertEqual(first["best_achievable_allocation_in_search"]["bandwidth_to_ues"], 0.65)
            self.assertTrue(Path(first["allocation_results_csv"]).exists())
            self.assertTrue(Path(first["episode_results_csv"]).exists())
            self.assertEqual(first["ppo_minus_best_allocation"]["mean_aori"],
                             5.0 - first["best_achievable_allocation_in_search"]["mean_aori"])
            self.assertTrue((root / "phase2" / "feasibility_analysis.json").exists())


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import copy
import hashlib
import json
import shutil
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

from intent_adaptation.core import (
    append_experiment,
    build_candidate_shortlist,
    build_llm_prompt,
    build_qwen_evidence,
    load_experiment_dataset,
    load_intent,
    mirror_missing_experiments,
    operator_priority_key,
    operator_priority_order,
    prefer_eta_diversity_after_stall,
    propose_candidates,
    retrieve_adaptation_history,
    validate_evidence_guided_choices,
)


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "experiments.jsonl"
INTENT_TEMPLATE = ROOT / "intent_adaptation" / "default_intent.json"


def target_intent() -> dict:
    intent = copy.deepcopy(load_intent(INTENT_TEMPLATE))
    intent["name"] = "test_52ue_28sensor"
    intent["operator_priority"] = "user_delay"
    intent["load"] = {"num_ues": 52, "num_sensors": 28}
    intent["targets"] = {
        "job_completion_rate_min": 0.97,
        "throughput_jobs_per_step_min": 40.0,
        "mean_aori_max": 6.0,
        "mean_aosi_max": 8.0,
    }
    return intent


BASELINE = {
    "job_completion_rate": 0.9767476558477132,
    "throughput_jobs_per_step": 62.916,
    "mean_aori": 10.27436141909013,
    "mean_aosi": 10.484153159520941,
}


class FakeQwen:
    def __init__(self, responses: list[dict]):
        self.responses = list(responses)
        self.calls = 0

    def chat(self, payload: dict) -> dict:
        index = min(self.calls, len(self.responses) - 1)
        self.calls += 1
        return {
            "message": {"content": json.dumps(self.responses[index])},
            "done": True,
        }


class ThresholdPrioritySelectionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.intent = target_intent()
        self.intent["operator_priority"] = [
            "job_completion_rate", "throughput_jobs_per_step", "mean_aori", "mean_aosi"
        ]
        self.satisfied = {
            "job_completion_rate": 0.97,
            "throughput_jobs_per_step": 40.0,
            "mean_aori": 6.0,
            "mean_aosi": 8.0,
        }

    def key(self, **overrides: float) -> tuple[float, ...]:
        return operator_priority_key(dict(self.satisfied, **overrides), self.intent)

    def test_satisfied_first_priority_defers_to_next_unmet_threshold(self) -> None:
        self.assertLess(
            self.key(job_completion_rate=0.97, throughput_jobs_per_step=39.0),
            self.key(job_completion_rate=0.999, throughput_jobs_per_step=35.0),
        )
        self.assertAlmostEqual(self.key(throughput_jobs_per_step=39.0)[1], 0.025)

    def test_unmet_first_priority_cannot_be_traded_for_lower_priority(self) -> None:
        self.assertLess(
            self.key(job_completion_rate=0.969, throughput_jobs_per_step=10.0),
            self.key(job_completion_rate=0.96, throughput_jobs_per_step=80.0),
        )
        self.assertLess(
            self.key(job_completion_rate=0.97, throughput_jobs_per_step=1.0),
            self.key(job_completion_rate=0.969, throughput_jobs_per_step=80.0),
        )

    def test_satisfied_minimums_advance_to_upper_bound_priorities(self) -> None:
        self.assertLess(
            self.key(throughput_jobs_per_step=40.0, mean_aori=6.1),
            self.key(job_completion_rate=1.0, throughput_jobs_per_step=80.0, mean_aori=9.0),
        )
        self.intent["operator_priority"] = ["mean_aori", "mean_aosi"]
        self.assertLess(self.key(mean_aori=6.0, mean_aosi=9.0), self.key(mean_aori=1.0, mean_aosi=12.0))
        self.assertLess(self.key(mean_aori=6.0, mean_aosi=20.0), self.key(mean_aori=6.01, mean_aosi=1.0))

    def test_all_satisfied_values_tie_including_exact_thresholds(self) -> None:
        self.assertEqual(self.key(), (0.0, 0.0, 0.0, 0.0))
        self.assertEqual(
            self.key(),
            self.key(job_completion_rate=1.0, throughput_jobs_per_step=80.0, mean_aori=1.0, mean_aosi=1.0),
        )

    def test_legacy_single_priority_continues_with_other_required_kpis(self) -> None:
        self.intent["operator_priority"] = "user_delay"
        self.assertEqual(operator_priority_order(self.intent), [
            "mean_aori", "job_completion_rate", "throughput_jobs_per_step", "mean_aosi"
        ])
        self.assertLess(self.key(mean_aori=6.0, mean_aosi=9.0), self.key(mean_aori=1.0, mean_aosi=12.0))

    def test_missing_and_nonfinite_values_are_unsatisfied(self) -> None:
        for invalid in (None, float("nan"), float("inf"), float("-inf")):
            with self.subTest(invalid=invalid):
                metrics = dict(self.satisfied, job_completion_rate=invalid)
                self.assertEqual(operator_priority_key(metrics, self.intent)[0], float("inf"))
        missing = dict(self.satisfied)
        missing.pop("mean_aosi")
        self.assertEqual(operator_priority_key(missing, self.intent)[3], float("inf"))

    def test_failed_attempt_moves_next_candidate_to_a_different_eta_band(self) -> None:
        candidates = [
            {"eta": 0.7, "c2": -2.9},
            {"eta": 0.7, "c2": -3.5},
            {"eta": 0.8, "c2": -3.9},
            {"eta": 0.6, "c2": -2.5},
        ]
        filtered, audit = prefer_eta_diversity_after_stall(
            candidates,
            [{"eta": 0.7, "c2": -2.9, "improves_training_source": False}],
            0.1,
        )
        self.assertEqual([(row["eta"], row["c2"]) for row in filtered], [
            (0.8, -3.9),
            (0.6, -2.5),
        ])
        self.assertTrue(audit["applied"])

        retained, retained_audit = prefer_eta_diversity_after_stall(
            candidates,
            [{"eta": 0.7, "c2": -2.9, "improves_training_source": True}],
            0.1,
        )
        self.assertEqual(retained, candidates)
        self.assertFalse(retained_audit["applied"])

    def test_empirical_shortlist_uses_next_threshold_after_satisfaction(self) -> None:
        rows = [
            dict(self.satisfied, eta=0.5, c2=-2.0, job_completion_rate=0.999, throughput_jobs_per_step=35.0),
            dict(self.satisfied, eta=0.6, c2=-2.0, job_completion_rate=0.97, throughput_jobs_per_step=39.0),
            dict(self.satisfied, eta=0.7, c2=-2.0, job_completion_rate=0.96, throughput_jobs_per_step=80.0),
        ]
        for row in rows:
            row.update(num_ues=52, num_sensors=28, record_type="static_reward_grid")
        shortlist, audit = build_candidate_shortlist(pd.DataFrame(rows), self.intent, BASELINE)
        self.assertEqual(list(shortlist["eta"]), [0.6, 0.5, 0.7])
        self.assertEqual(audit["operator_priority_highest_to_lowest"], self.intent["operator_priority"])

    def test_aori_prediction_precedes_reward_direction_heuristic(self) -> None:
        self.intent["operator_priority"] = [
            "mean_aori", "mean_aosi", "job_completion_rate",
            "throughput_jobs_per_step",
        ]
        rows = [
            dict(
                self.satisfied, eta=0.8, c2=-2.0, mean_aori=9.0,
                num_ues=52, num_sensors=28, record_type="static_reward_grid",
            ),
            dict(
                self.satisfied, eta=0.7, c2=-2.0, mean_aori=5.0,
                num_ues=52, num_sensors=28, record_type="static_reward_grid",
            ),
        ]
        shortlist, _ = build_candidate_shortlist(
            pd.DataFrame(rows), self.intent, BASELINE
        )
        self.assertEqual(float(shortlist.iloc[0]["eta"]), 0.7)

    def checkpoint_callback(self, directory: Path, anchor_metrics: dict | None = None):
        from intent_adaptation.ppo_runtime import KpiCheckpointCallback

        callback = KpiCheckpointCallback(
            candidate_dir=directory, intent=self.intent, eta=0.6, c2=-2.0,
            eval_freq=1, eval_episodes=1, starting_timesteps=0, device="cpu",
            anchor_metrics=anchor_metrics,
        )
        callback.model = mock.Mock()
        callback.model.save.side_effect = lambda path: Path(path).write_bytes(
            str(callback.model.num_timesteps).encode()
        )
        return callback

    def test_checkpoint_winner_preserves_satisfaction_and_records_gaps(self) -> None:
        evaluations = [
            dict(self.satisfied, job_completion_rate=0.999, throughput_jobs_per_step=35.0),
            dict(self.satisfied, job_completion_rate=0.97, throughput_jobs_per_step=39.0),
            dict(self.satisfied, job_completion_rate=1.0, throughput_jobs_per_step=37.0),
            dict(self.satisfied, job_completion_rate=0.98, throughput_jobs_per_step=39.0),
            dict(self.satisfied, job_completion_rate=1.0, throughput_jobs_per_step=40.0, mean_aosi=float("nan")),
        ]
        with tempfile.TemporaryDirectory() as temporary:
            callback = self.checkpoint_callback(Path(temporary))
            results = [(pd.DataFrame([values]), values) for values in evaluations]
            with mock.patch("intent_adaptation.ppo_runtime.evaluate_model", side_effect=results):
                for step in range(1, len(results) + 1):
                    callback.n_calls = step
                    callback.num_timesteps = step * 100
                    callback.model.num_timesteps = step * 100
                    self.assertTrue(callback._on_step())
            self.assertEqual(callback.best_model_path.name, "ppo_000000200_steps.zip")
            self.assertEqual(callback.best_aggregate, evaluations[1])
            saved = json.loads((Path(temporary) / "kpi_checkpoints" / "ppo_000000200_evaluation.json").read_text())
            self.assertEqual(saved["operator_priority_highest_to_lowest"], self.intent["operator_priority"])
            self.assertEqual(saved["priority_violation_vector"], [0.0, 0.025, 0.0, 0.0])

    def test_training_stops_at_first_confirmed_four_kpi_checkpoint(self) -> None:
        failing = dict(self.satisfied, mean_aori=6.2)
        passing = dict(self.satisfied)
        with tempfile.TemporaryDirectory() as temporary:
            callback = self.checkpoint_callback(Path(temporary))
            results = [(pd.DataFrame([values]), values) for values in (failing, passing)]
            with mock.patch("intent_adaptation.ppo_runtime.evaluate_model", side_effect=results) as evaluate:
                callback.n_calls = 1
                callback.num_timesteps = 100
                callback.model.num_timesteps = 100
                self.assertTrue(callback._on_step())
                callback.n_calls = 2
                callback.num_timesteps = 200
                callback.model.num_timesteps = 200
                self.assertFalse(callback._on_step())
                callback._on_training_end()
                self.assertEqual(evaluate.call_count, 2)
            self.assertTrue(callback.stopped_on_kpi_success)
            self.assertEqual(callback.best_model_path.name, "ppo_000000200_steps.zip")
            self.assertEqual(len(callback.evaluations), 2)

    def test_failed_checkpoints_continue_through_full_budget(self) -> None:
        failing = dict(self.satisfied, mean_aori=6.2)
        with tempfile.TemporaryDirectory() as temporary:
            callback = self.checkpoint_callback(Path(temporary))
            callback.intent = copy.deepcopy(self.intent)
            callback.intent["feasibility"] = {"enabled": True}
            with (
                mock.patch("intent_adaptation.ppo_runtime.evaluate_model",
                           return_value=(pd.DataFrame([failing]), failing)) as evaluate,
                mock.patch("intent_adaptation.feasibility.analyze_feasibility") as audit,
            ):
                for rank in range(1, 13):
                    callback.n_calls = rank
                    callback.num_timesteps = rank * 5_000
                    callback.model.num_timesteps = rank * 5_000
                    self.assertTrue(callback._on_step())
                callback._on_training_end()
                audit.assert_not_called()
                self.assertEqual(evaluate.call_count, 13)
            self.assertEqual(
                [record["added_timesteps"] for record in callback.evaluations[:12]],
                list(range(5_000, 60_001, 5_000)),
            )
            self.assertTrue(callback.evaluations[-1]["final_training_update"])
            self.assertFalse(callback.stopped_on_feasibility_infeasibility)
            self.assertFalse(callback.stopped_on_kpi_success)

    def test_final_post_training_update_is_eligible_even_at_same_step(self) -> None:
        earlier = dict(self.satisfied, throughput_jobs_per_step=39.0)
        final = dict(self.satisfied)
        with tempfile.TemporaryDirectory() as temporary:
            callback = self.checkpoint_callback(Path(temporary))
            callback.n_calls = 1
            callback.num_timesteps = 100
            callback.model.num_timesteps = 100
            results = [(pd.DataFrame([values]), values) for values in (earlier, final)]
            with mock.patch("intent_adaptation.ppo_runtime.evaluate_model", side_effect=results):
                callback._on_step()
                callback._on_training_end()
            self.assertEqual(callback.best_model_path.name, "ppo_000000100_final.zip")
            self.assertTrue(callback.evaluations[-1]["final_training_update"])
            self.assertEqual(len(callback.evaluations), 2)

    def test_training_shorter_than_interval_still_selects_evaluated_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            callback = self.checkpoint_callback(Path(temporary))
            callback.eval_freq = 10
            callback.n_calls = 1
            callback.num_timesteps = 100
            callback.model.num_timesteps = 100
            result = (pd.DataFrame([self.satisfied]), self.satisfied)
            with mock.patch("intent_adaptation.ppo_runtime.evaluate_model", return_value=result) as evaluate:
                callback._on_step()
                evaluate.assert_not_called()
                callback._on_training_end()
                evaluate.assert_called_once()
            self.assertEqual(callback.best_model_path.name, "ppo_000000100_final.zip")

    def test_checkpoint_anchor_follows_operator_priority(self) -> None:
        anchor = dict(self.satisfied, throughput_jobs_per_step=39.0)
        regress_other_kpi = dict(
            self.satisfied, throughput_jobs_per_step=39.5, mean_aori=6.5
        )
        improves_cleanly = dict(self.satisfied, throughput_jobs_per_step=39.5)
        with tempfile.TemporaryDirectory() as temporary:
            callback = self.checkpoint_callback(Path(temporary), anchor_metrics=anchor)
            results = [
                (pd.DataFrame([regress_other_kpi]), regress_other_kpi),
                (pd.DataFrame([improves_cleanly]), improves_cleanly),
            ]
            with mock.patch("intent_adaptation.ppo_runtime.evaluate_model", side_effect=results):
                for step in range(1, len(results) + 1):
                    callback.n_calls = step
                    callback.num_timesteps = step * 100
                    callback.model.num_timesteps = step * 100
                    self.assertTrue(callback._on_step())
            self.assertTrue(callback.evaluations[0]["eligible_for_checkpoint_selection"])
            self.assertTrue(callback.evaluations[0]["promotable_against_anchor"])
            self.assertTrue(callback.evaluations[1]["eligible_for_checkpoint_selection"])
            self.assertTrue(callback.evaluations[1]["promotable_against_anchor"])
            self.assertEqual(callback.best_model_path.name, "ppo_000000200_steps.zip")
            self.assertEqual(
                callback.best_promotable_model_path.name,
                "ppo_000000200_steps.zip",
            )

    def test_checkpoint_anchor_keeps_worse_checkpoint_for_honest_attempt_reporting(self) -> None:
        anchor = dict(self.satisfied, throughput_jobs_per_step=39.0)
        worse = dict(self.satisfied, throughput_jobs_per_step=38.0)
        with tempfile.TemporaryDirectory() as temporary:
            callback = self.checkpoint_callback(Path(temporary), anchor_metrics=anchor)
            callback.n_calls = 1
            callback.num_timesteps = 100
            callback.model.num_timesteps = 100
            result = (pd.DataFrame([worse]), worse)
            with mock.patch("intent_adaptation.ppo_runtime.evaluate_model", return_value=result):
                callback._on_step()
            self.assertTrue(callback.evaluations[0]["eligible_for_checkpoint_selection"])
            self.assertFalse(callback.evaluations[0]["promotable_against_anchor"])
            self.assertEqual(callback.best_model_path.name, "ppo_000000100_steps.zip")
            self.assertEqual(callback.best_aggregate, worse)
            self.assertIsNone(callback.best_promotable_model_path)


class CandidateSelectionV4Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.intent = target_intent()
        cls.frame, cls.audit = load_experiment_dataset(DATASET, cls.intent)
        cls.excluded = [
            {"eta": 0.1, "c2": -2.0},
            {"eta": 0.1, "c2": -1.0},
        ]
        cls.shortlist, cls.shortlist_info = build_candidate_shortlist(
            cls.frame,
            cls.intent,
            BASELINE,
            excluded_candidates=cls.excluded,
        )
        cls.qwen_evidence, cls.qwen_evidence_info = build_qwen_evidence(
            cls.frame, cls.intent
        )

    def test_single_dataset_contains_all_existing_experiments(self) -> None:
        self.assertGreaterEqual(self.audit["total_records"], 2209)
        self.assertEqual(self.audit["static_records"], 2209)
        self.assertGreaterEqual(self.audit["dynamic_evaluation_records"], 1)
        # Legacy files may exist in a user working tree, but the canonical runtime
        # uses data/experiments.jsonl as the authoritative experiment dataset.
        self.assertTrue(DATASET.exists())

    def test_real_52_28_shortlist_is_ranked_and_excludes_tried_pairs(self) -> None:
        pairs = [
            (round(float(row.eta), 4), round(float(row.c2), 4))
            for row in self.shortlist.itertuples(index=False)
        ]
        scores = [float(value) for value in self.shortlist["ranker_score"]]
        self.assertEqual(scores, sorted(scores))
        self.assertNotIn((0.1, -2.0), pairs)
        self.assertNotIn((0.1, -1.0), pairs)
        self.assertEqual(len(pairs), self.intent["retrieval"]["candidate_shortlist_size"])

    def test_qwen_gets_full_nearest_grid_and_can_interpolate(self) -> None:
        static = self.qwen_evidence[
            self.qwen_evidence["record_type"].astype(str).eq("static_reward_grid")
        ]
        self.assertEqual(len(static), 45)
        self.assertEqual(static[["eta", "c2"]].drop_duplicates().shape[0], 45)
        self.assertEqual(
            sorted(round(float(v), 2) for v in static["eta"].unique()),
            [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
        )
        self.assertEqual(
            sorted(round(float(v), 1) for v in static["c2"].unique()),
            [-5.0, -4.0, -3.0, -2.0, -1.0],
        )

        accepted, rejected = validate_evidence_guided_choices(
            [{"eta": 0.55, "c2": -2.3, "reason": "local interpolation"}],
            self.qwen_evidence,
            self.shortlist,
            self.intent,
            1,
            excluded_candidates=self.excluded,
        )
        self.assertFalse(rejected)
        self.assertEqual((accepted[0]["eta"], accepted[0]["c2"]), (0.55, -2.3))
        self.assertEqual(accepted[0]["source"], "qwen_local_interpolation")

        accepted, rejected = validate_evidence_guided_choices(
            [{"eta": 1.2, "c2": -9.0, "reason": "wild"}],
            self.qwen_evidence,
            self.shortlist,
            self.intent,
            1,
            excluded_candidates=self.excluded,
        )
        self.assertEqual(accepted, [])
        self.assertTrue(rejected)

    def test_invalid_qwen_choice_is_repaired_with_local_pair(self) -> None:
        prompt = build_llm_prompt(
            self.intent,
            self.frame.head(12),
            BASELINE,
            1,
            candidate_shortlist=self.shortlist,
            shortlist_info=self.shortlist_info,
            qwen_evidence=self.qwen_evidence,
            qwen_evidence_info=self.qwen_evidence_info,
            excluded_candidates=self.excluded,
        )
        client = FakeQwen(
            [
                {"candidates": [{"eta": 1.2, "c2": -9.0, "reason": "bad"}]},
                {"candidates": [{"candidate_id": "E01", "reason": "repair"}]},
            ]
        )
        candidates, trace = propose_candidates(
            client=client,
            model_info={"selected_model": "qwen3:4b"},
            prompt=prompt,
            intent=self.intent,
            candidate_budget=1,
            retrieved=self.frame.head(12),
            allow_deterministic_fallback=False,
            excluded_candidates=self.excluded,
            candidate_shortlist=self.shortlist,
            qwen_evidence=self.qwen_evidence,
        )
        self.assertEqual(client.calls, 2)
        first_catalog = trace["safe_decimal_candidate_catalog"][0]
        self.assertEqual(
            (candidates[0]["eta"], candidates[0]["c2"]),
            (first_catalog["eta"], first_catalog["c2"]),
        )
        self.assertGreaterEqual(
            candidates[0]["eta"] + 1e-12, self.intent["base_reward"]["eta"] - 0.1
        )
        self.assertLess(candidates[0]["c2"], self.intent["base_reward"]["c2"])
        self.assertEqual(candidates[0]["source"], "qwen_local_interpolation")
        self.assertTrue(candidates[0]["repaired_by_qwen"])
        self.assertEqual(len(trace["attempts"]), 2)

    def test_qwen_two_valid_catalog_choices_are_preserved(self) -> None:
        class TwoChoiceQwen:
            def __init__(self) -> None:
                self.calls = 0
                self.schema_max = None

            def chat(self, payload: dict) -> dict:
                self.calls += 1
                schema = payload["format"]
                choices = schema["properties"]["candidates"]
                self.schema_max = choices["maxItems"]
                ids = choices["items"]["properties"]["candidate_id"]["enum"][:2]
                return {
                    "message": {
                        "content": json.dumps({
                            "candidates": [
                                {"candidate_id": candidate_id, "reason": "distinct test choice"}
                                for candidate_id in ids
                            ]
                        })
                    },
                    "done": True,
                }

        client = TwoChoiceQwen()
        candidates, trace = propose_candidates(
            client=client,
            model_info={"selected_model": "qwen3:4b"},
            prompt="choose two distinct candidates",
            intent=self.intent,
            candidate_budget=2,
            retrieved=self.frame.head(12),
            allow_deterministic_fallback=False,
            excluded_candidates=self.excluded,
            candidate_shortlist=self.shortlist,
            qwen_evidence=self.qwen_evidence,
        )
        self.assertEqual(client.calls, 1)
        self.assertEqual(client.schema_max, 2)
        self.assertEqual(len(candidates), 2)
        self.assertNotEqual(
            (candidates[0]["eta"], candidates[0]["c2"]),
            (candidates[1]["eta"], candidates[1]["c2"]),
        )
        self.assertEqual(len(trace["validated_candidates"]), 2)

    def test_explicit_fallback_uses_ranker_top_choice(self) -> None:
        strict_intent = copy.deepcopy(self.intent)
        strict_intent["retrieval"]["qwen_repair_attempts"] = 1
        client = FakeQwen(
            [{"candidates": [{"eta": 1.2, "c2": -9.0, "reason": "bad"}]}]
        )
        candidates, trace = propose_candidates(
            client=client,
            model_info={"selected_model": "qwen3:4b"},
            prompt="choose from shortlist",
            intent=strict_intent,
            candidate_budget=1,
            retrieved=self.frame.head(12),
            allow_deterministic_fallback=True,
            excluded_candidates=self.excluded,
            candidate_shortlist=self.shortlist,
            qwen_evidence=self.qwen_evidence,
        )
        self.assertEqual(candidates[0]["candidate_id"], "P01")
        self.assertEqual(candidates[0]["source"], "empirical_ranker_fallback")
        self.assertTrue(trace["deterministic_fallback_allowed"])

    def test_candidate_append_is_one_row_and_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            copied = Path(tmp) / "experiments.jsonl"
            shutil.copy2(DATASET, copied)
            record = {
                "schema_version": 2,
                "record_id": "unit-test:candidate:1:deadbeef",
                "record_type": "intent_fine_tune_evaluation",
                "experiment_source": "dynamic_fine_tune",
                "experiment_protocol": "copied_general_ppo_fine_tune_100k",
                "run_mode": "operational",
                "status": "completed",
                "eligible_for_retrieval": True,
                "eligible_for_candidate_evidence": True,
                "num_ues": 52,
                "num_sensors": 28,
                "eta": 0.7,
                "c2": -2.0,
                "job_completion_rate": 0.98,
                "throughput_jobs_per_step": 62.0,
                "mean_aori": 7.0,
                "mean_aosi": 7.0,
                "accepted": False,
                "selected": False,
                "best_attempt": False,
                "run_id": "unit-test",
                "evaluation_id": "unit-test:candidate:1:deadbeef",
            }
            before = self.audit["total_records"]
            before_dynamic = self.audit["dynamic_evaluation_records"]
            self.assertTrue(append_experiment(copied, record))
            self.assertFalse(append_experiment(copied, record))
            _, audit = load_experiment_dataset(copied, self.intent)
            self.assertEqual(audit["total_records"], before + 1)
            self.assertEqual(audit["dynamic_evaluation_records"], before_dynamic + 1)

    def test_dataset_mirror_copies_only_missing_record_ids(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_text:
            tmp = Path(tmp_text)
            source = tmp / "source.jsonl"
            destination = tmp / "destination.jsonl"
            shutil.copy2(DATASET, source)
            shutil.copy2(DATASET, destination)
            record = {
                "record_id": "unit-test:mirror:1",
                "evaluation_id": "unit-test:mirror:1",
                "record_type": "intent_fine_tune_evaluation",
                "num_ues": 52,
                "num_sensors": 20,
            }
            self.assertTrue(append_experiment(source, record))
            first = mirror_missing_experiments(source, destination)
            second = mirror_missing_experiments(source, destination)
            self.assertEqual(first["appended_records"], 1)
            self.assertEqual(second["appended_records"], 0)
            matches = [
                json.loads(line)
                for line in destination.read_text(encoding="utf-8").splitlines()
                if line.strip() and "unit-test:mirror:1" in line
            ]
            self.assertEqual(len(matches), 1)

    def test_flat_dataset_supplies_exact_load_dynamic_feedback(self) -> None:
        rows, audit = retrieve_adaptation_history(self.frame, self.intent, limit=100)
        self.assertGreaterEqual(audit["matching_load_records"], 1)
        self.assertTrue(rows)
        self.assertTrue(all(row.get("eta") is not None and row.get("c2") is not None for row in rows))


    def test_history_recomputes_acceptance_for_current_targets(self) -> None:
        record = {
            "record_type": "intent_fine_tune_evaluation",
            "record_id": "old-target-failure",
            "num_ues": self.intent["load"]["num_ues"],
            "num_sensors": self.intent["load"]["num_sensors"],
            "eta": 0.8,
            "c2": -3.0,
            "accepted": False,
            "weighted_violation_score": 99.0,
            "job_completion_rate": 0.99,
            "throughput_jobs_per_step": 70.0,
            "mean_aori": 5.0,
            "mean_aosi": 7.0,
        }
        rows, audit = retrieve_adaptation_history(
            pd.DataFrame([record]), self.intent, limit=10
        )

        self.assertEqual(audit["acceptance_semantics"], "recomputed_against_current_targets")
        self.assertEqual(len(rows), 1)
        self.assertTrue(rows[0]["accepted"])
        self.assertFalse(rows[0]["accepted_at_evaluation"])
        self.assertEqual(rows[0]["weighted_violation_score"], 0.0)
        self.assertEqual(rows[0]["weighted_violation_score_at_evaluation"], 99.0)

    def test_qwen_batch_candidates_start_from_same_base_and_select_best(self) -> None:
        from intent_adaptation import run_intent_adaptation as orchestrator

        with tempfile.TemporaryDirectory() as tmp_text:
            tmp = Path(tmp_text)
            dataset = tmp / "experiments.jsonl"
            shutil.copy2(DATASET, dataset)
            mirror_dataset = tmp / "main_experiments.jsonl"
            shutil.copy2(DATASET, mirror_dataset)
            base_model = tmp / "base.zip"
            base_model.write_bytes(b"base PPO")
            intent = target_intent()
            intent["candidate_budget"] = 2
            intent["operator_priority"] = ["mean_aori", "mean_aosi"]
            intent["selection"]["use_best_candidate_after_failure"] = True
            intent["feasibility"] = {"enabled": True, "known_infeasible": True}
            intent_path = tmp / "intent.json"
            intent_path.write_text(json.dumps(intent), encoding="utf-8")
            output = tmp / "run"
            training_sources: list[Path] = []
            anchor_aori: list[float] = []

            def model_sha(path: Path) -> str:
                return hashlib.sha256(Path(path).read_bytes()).hexdigest()

            def inspect_base_model(path: Path, **_: object) -> dict:
                return {
                    "path": str(path),
                    "sha256": model_sha(path),
                    "ppo_num_timesteps": 199968,
                }

            def fine_tune_candidate(
                *,
                base_model_path: Path,
                candidate_dir: Path,
                candidate: dict,
                checkpoint_anchor_metrics: dict,
                **_: object,
            ) -> dict:
                training_sources.append(Path(base_model_path).resolve())
                anchor_aori.append(float(checkpoint_anchor_metrics["mean_aori"]))
                candidate_dir.mkdir(parents=True, exist_ok=True)
                adapted = candidate_dir / "adapted_model.zip"
                adapted.write_bytes(f"adapted:{candidate['rank']}".encode())
                return {
                    "status": "completed",
                    "eta": candidate["eta"],
                    "c2": candidate["c2"],
                    "adapted_model_path": str(adapted),
                    "adapted_model_sha256": model_sha(adapted),
                    "selected_checkpoint_added_timesteps": 10000 * int(candidate["rank"]),
                    "selected_checkpoint_reused_start_policy": False,
                }

            def aggregate_for(model_path: Path) -> tuple[pd.DataFrame, dict]:
                content = Path(model_path).read_bytes()
                if content == b"base PPO":
                    metrics = {
                        "job_completion_rate": 0.98,
                        "throughput_jobs_per_step": 63.0,
                        "mean_aori": 8.0,
                        "mean_aosi": 12.0,
                    }
                elif content == b"adapted:1":
                    metrics = {
                        "job_completion_rate": 0.98,
                        "throughput_jobs_per_step": 63.0,
                        "mean_aori": 7.0,
                        "mean_aosi": 11.0,
                    }
                else:
                    metrics = {
                        "job_completion_rate": 0.98,
                        "throughput_jobs_per_step": 63.0,
                        "mean_aori": 6.5,
                        "mean_aosi": 10.0,
                    }
                metrics.update(
                    mean_bw_split_to_ues=0.65,
                    mean_comp_split_to_ues=0.68,
                    jobs_generated=64000.0,
                    jobs_transmitted=63000.0,
                    jobs_processed=63000.0,
                    total_reward=1000.0,
                )
                episodes = pd.DataFrame([dict(metrics, episode=1)])
                aggregate = dict(metrics)
                aggregate.update(
                    episodes=1,
                    eta=0.8,
                    c2=-1.0,
                    num_ues=52,
                    num_sensors=28,
                    evaluation_seed=25555,
                    episode_steps=1000,
                    load_hold_steps=50,
                    metric_schema_version=4,
                    model_path=str(model_path),
                    model_sha256=model_sha(model_path),
                )
                return episodes, aggregate

            def load_or_evaluate(*, model_path: Path, **_: object):
                return aggregate_for(model_path)

            def inspect_qwen(*_: object, **__: object) -> dict:
                return {
                    "selected_model": "qwen3:4b",
                    "parameter_size_reported": "4.0B",
                    "quantization_level": "Q4_K_M",
                }

            qwen_calls = {"count": 0}

            def choose_candidate(**kwargs: object):
                qwen_calls["count"] += 1
                self.assertEqual(kwargs["candidate_budget"], 2)
                proposed = [
                    {
                        "candidate_id": f"P{rank}",
                        "shortlist_rank": rank,
                        "ranker_score": 0.0,
                        "eta": 0.5 + rank * 0.05,
                        "c2": -2.0,
                        "reason": "mock batch proposal",
                        "source": "mock",
                        "rank": rank,
                    }
                    for rank in (1, 2)
                ]
                return proposed, {"attempts": [{"validated_candidates": proposed}]}

            fake_runtime = types.ModuleType("intent_adaptation.ppo_runtime")
            fake_runtime.inspect_base_model = inspect_base_model
            fake_runtime.fine_tune_candidate = fine_tune_candidate
            fake_feasibility = types.ModuleType("intent_adaptation.feasibility")
            audit = mock.Mock(return_value={"feasible_allocation_found": False})
            fake_feasibility.analyze_feasibility = audit
            argv = [
                "run_intent_adaptation.py",
                "--dataset",
                str(dataset),
                "--mirror-dataset",
                str(mirror_dataset),
                "--base-model",
                str(base_model),
                "--intent",
                str(intent_path),
                "--output-dir",
                str(output),
            ]
            with (
                mock.patch.dict(sys.modules, {
                    "intent_adaptation.ppo_runtime": fake_runtime,
                    "intent_adaptation.feasibility": fake_feasibility,
                }),
                mock.patch.object(orchestrator, "load_or_evaluate", side_effect=load_or_evaluate),
                mock.patch.object(orchestrator, "inspect_qwen", side_effect=inspect_qwen),
                mock.patch.object(orchestrator, "propose_candidates", side_effect=choose_candidate),
                mock.patch.object(sys, "argv", argv),
            ):
                result = orchestrator.main()

            self.assertEqual(result, 0)
            audit.assert_called_once()
            self.assertEqual(qwen_calls["count"], 1)
            self.assertEqual(training_sources, [base_model.resolve(), base_model.resolve()])
            self.assertEqual(anchor_aori, [8.0, 8.0])
            self.assertEqual(len(json.loads((output / "validated_candidates.json").read_text())), 2)
            self.assertTrue((output / "candidates" / "01_eta0p55_c2m2" / "candidate_result.json").exists())
            self.assertTrue((output / "candidates" / "02_eta0p6_c2m2" / "candidate_result.json").exists())
            self.assertEqual((output / "selected_policy.zip").read_bytes(), b"adapted:2")
            report = json.loads((output / "final_report.json").read_text())
            self.assertTrue(report["selection_improved"])
            self.assertEqual(report["selected_outcome"]["label"], "eta=0.6, C2=-2")
            self.assertEqual(
                report["selected_policy"]["selected_checkpoint_added_timesteps"],
                20000,
            )

    def test_mocked_end_to_end_run_appends_one_row_and_finalizes(self) -> None:
        from intent_adaptation import run_intent_adaptation as orchestrator

        with tempfile.TemporaryDirectory() as tmp_text:
            tmp = Path(tmp_text)
            dataset = tmp / "experiments.jsonl"
            shutil.copy2(DATASET, dataset)
            mirror_dataset = tmp / "main_experiments.jsonl"
            shutil.copy2(DATASET, mirror_dataset)
            base_model = tmp / "base.zip"
            base_model.write_bytes(b"mock base PPO")
            intent = target_intent()
            intent["candidate_budget"] = 1
            intent_path = tmp / "intent.json"
            intent_path.write_text(json.dumps(intent), encoding="utf-8")
            output = tmp / "run"

            def model_sha(path: Path) -> str:
                return hashlib.sha256(Path(path).read_bytes()).hexdigest()

            def inspect_base_model(path: Path, **_: object) -> dict:
                return {
                    "path": str(path),
                    "sha256": model_sha(path),
                    "ppo_num_timesteps": 199968,
                }

            def fine_tune_candidate(*, candidate_dir: Path, candidate: dict, **_: object) -> dict:
                candidate_dir.mkdir(parents=True, exist_ok=True)
                adapted = candidate_dir / "adapted_model.zip"
                adapted.write_bytes(
                    f"adapted:{candidate['eta']}:{candidate['c2']}".encode()
                )
                return {
                    "status": "completed",
                    "eta": candidate["eta"],
                    "c2": candidate["c2"],
                    "adapted_model_path": str(adapted),
                    "adapted_model_sha256": model_sha(adapted),
                    "starting_ppo_timesteps": 199968,
                    "requested_fine_tune_timesteps": 100000,
                    "actual_added_timesteps": 100352,
                    "final_ppo_timesteps": 300320,
                    "effective_num_envs": 4,
                    "episode_steps": 1000,
                    "load_hold_steps": 50,
                }

            def metric_result(model_path: Path, *, passing: bool) -> tuple[pd.DataFrame, dict]:
                metrics = {
                    "job_completion_rate": 0.981 if passing else 0.9767,
                    "throughput_jobs_per_step": 63.0,
                    "mean_aori": 5.0 if passing else 10.27,
                    "mean_aosi": 7.0 if passing else 10.48,
                    "mean_bw_split_to_ues": 0.65,
                    "mean_comp_split_to_ues": 0.68,
                    "jobs_generated": 64000.0,
                    "jobs_transmitted": 63000.0,
                    "jobs_processed": 63000.0,
                    "total_reward": 1000.0,
                }
                episodes = pd.DataFrame(
                    [
                        dict(
                            metrics,
                            episode=i + 1,
                            episode_targets_satisfied=passing,
                        )
                        for i in range(5)
                    ]
                )
                aggregate = dict(metrics)
                aggregate.update(
                    {
                        "episodes": 5,
                        "eta": 0.8,
                        "c2": -2.0 if passing else -1.0,
                        "num_ues": 52,
                        "num_sensors": 28,
                        "evaluation_seed": 25555,
                        "episode_steps": 1000,
                        "load_hold_steps": 50,
                        "metric_schema_version": 4,
                        "model_path": str(model_path),
                        "model_sha256": model_sha(model_path),
                    }
                )
                return episodes, aggregate

            def load_or_evaluate(*, output_prefix: Path, model_path: Path, **_: object):
                return metric_result(model_path, passing=output_prefix.name == "evaluation")

            def inspect_qwen(*_: object, **__: object) -> dict:
                return {
                    "selected_model": "qwen3:4b",
                    "parameter_size_reported": "4.0B",
                    "quantization_level": "Q4_K_M",
                }

            def choose_shortlist(**kwargs: object):
                row = kwargs["candidate_shortlist"].iloc[0]
                candidate = {
                    "candidate_id": str(row["candidate_id"]),
                    "shortlist_rank": int(row["ranker_rank"]),
                    "ranker_score": float(row["ranker_score"]),
                    "eta": float(row["eta"]),
                    "c2": float(row["c2"]),
                    "reason": "mock Qwen selected the empirical top rank",
                    "source": "qwen_evidence_exact",
                    "rank": 1,
                }
                return [candidate], {"attempts": [{"validated_candidates": [candidate]}]}

            fake_runtime = types.ModuleType("intent_adaptation.ppo_runtime")
            fake_runtime.inspect_base_model = inspect_base_model
            fake_runtime.fine_tune_candidate = fine_tune_candidate
            argv = [
                "run_intent_adaptation.py",
                "--dataset",
                str(dataset),
                "--mirror-dataset",
                str(mirror_dataset),
                "--base-model",
                str(base_model),
                "--intent",
                str(intent_path),
                "--output-dir",
                str(output),
            ]
            with (
                mock.patch.dict(sys.modules, {"intent_adaptation.ppo_runtime": fake_runtime}),
                mock.patch.object(orchestrator, "load_or_evaluate", side_effect=load_or_evaluate),
                mock.patch.object(orchestrator, "inspect_qwen", side_effect=inspect_qwen),
                mock.patch.object(orchestrator, "propose_candidates", side_effect=choose_shortlist),
                mock.patch.object(sys, "argv", argv),
            ):
                result = orchestrator.main()

            self.assertEqual(result, 0)
            _, audit = load_experiment_dataset(dataset, intent)
            _, mirror_audit = load_experiment_dataset(mirror_dataset, intent)
            self.assertEqual(audit["total_records"], self.audit["total_records"] + 1)
            self.assertEqual(
                mirror_audit["total_records"],
                self.audit["total_records"] + 1,
            )
            self.assertTrue((output / "mirror_dataset_audit.json").exists())
            self.assertTrue((output / "final_report.md").exists())
            self.assertTrue((output / "selected_policy.zip").exists())
            status = json.loads((output / "run_status.json").read_text())
            self.assertEqual(
                status["status"], "operator_intent_satisfied_by_adapted_policy"
            )
            shortlist = pd.read_csv(output / "qwen_rounds" / "round_01_candidate_shortlist.csv")
            self.assertFalse(shortlist.empty)
            evidence = pd.read_csv(output / "qwen_rounds" / "round_01_qwen_full_evidence.csv")
            self.assertGreaterEqual(evidence[["eta", "c2"]].dropna().drop_duplicates().shape[0], 45)


if __name__ == "__main__":
    unittest.main()


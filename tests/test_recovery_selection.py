from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

from intent_adaptation import run_intent_adaptation as recovery


class RecoverySelectionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.intent = {
            "operator_priority": ["mean_aori", "mean_aosi"],
            "targets": {
                "job_completion_rate_min": 0.97,
                "throughput_jobs_per_step_min": 40.0,
                "mean_aori_max": 6.0,
                "mean_aosi_max": 8.0,
            },
            "selection": {"use_best_candidate_after_failure": True},
        }
        self.baseline = {
            "kind": "baseline",
            "label": "incoming PPO",
            "evaluation_order": 0,
            "accepted": False,
            "weighted_violation_score": 0.5,
            "job_completion_rate": 0.98,
            "throughput_jobs_per_step": 45.0,
            "mean_aori": 5.0,
            "mean_aosi": 12.0,
        }
        self.candidate = dict(
            self.baseline,
            kind="candidate",
            label="adapted PPO",
            evaluation_order=1,
            mean_aori=5.8,
            mean_aosi=10.0,
            evaluation_id="candidate:1",
            selected_checkpoint_added_timesteps=40960,
        )

    def test_satisfied_first_priority_defers_to_second_threshold_gap(self) -> None:
        selected = recovery.select_failed_recovery(
            self.baseline, self.candidate, self.intent
        )
        self.assertIs(selected, self.candidate)
        self.assertFalse(selected["accepted"])

    def test_unmet_first_priority_prefers_closer_threshold(self) -> None:
        self.baseline["mean_aori"] = 8.0
        self.candidate.update(mean_aori=7.0, mean_aosi=11.0)
        self.assertIs(
            recovery.select_failed_recovery(self.baseline, self.candidate, self.intent),
            self.candidate,
        )

    def test_unmet_first_priority_decides_before_lower_priority_regression(self) -> None:
        self.baseline["mean_aori"] = 8.0
        self.candidate.update(mean_aori=7.0, mean_aosi=15.0)
        self.assertIs(
            recovery.select_failed_recovery(self.baseline, self.candidate, self.intent),
            self.candidate,
        )

    def test_retains_baseline_for_ties_regressions_and_invalid_kpis(self) -> None:
        changes = [
            {"mean_aori": 4.0, "mean_aosi": 12.0},
            {"mean_aori": 6.1, "mean_aosi": 8.0},
            {"mean_aori": 4.0, "mean_aosi": float("nan")},
            {"mean_aori": 4.0, "job_completion_rate": float("inf")},
        ]
        for change in changes:
            with self.subTest(change=change):
                candidate = dict(self.candidate, **change)
                self.assertIs(
                    recovery.select_failed_recovery(self.baseline, candidate, self.intent),
                    self.baseline,
                )

    def test_operational_default_and_satisfied_baseline_stay_unchanged(self) -> None:
        operational_intent = copy.deepcopy(self.intent)
        operational_intent["selection"] = {}
        self.assertIs(
            recovery.select_failed_recovery(
                self.baseline, self.candidate, operational_intent
            ),
            self.baseline,
        )
        self.baseline["accepted"] = True
        self.assertIs(
            recovery.select_failed_recovery(self.baseline, self.candidate, self.intent),
            self.baseline,
        )
        self.assertIs(
            recovery.select_failed_recovery(self.baseline, None, self.intent),
            self.baseline,
        )

    def test_best_measured_candidate_ignores_surplus_and_weighted_tiebreak(self) -> None:
        worse = dict(self.candidate, mean_aori=2.0, mean_aosi=11.0)
        tied = dict(
            self.candidate, mean_aori=1.0, weighted_violation_score=0.01,
            evaluation_order=3,
        )
        self.assertIs(
            recovery.best_measured_candidate(
                [self.baseline, worse, self.candidate, tied], self.intent
            ),
            self.candidate,
        )
        self.assertIsNone(recovery.best_measured_candidate([self.baseline], self.intent))

    def test_invalid_candidate_cannot_hide_a_valid_improvement(self) -> None:
        self.baseline["mean_aori"] = 8.0
        invalid = dict(self.candidate, mean_aori=5.0, mean_aosi=float("nan"))
        valid = dict(self.candidate, mean_aori=7.0, mean_aosi=11.0)
        best = recovery.best_measured_candidate(
            [self.baseline, invalid, valid], self.intent
        )
        self.assertIs(best, valid)
        self.assertIs(
            recovery.select_failed_recovery(self.baseline, best, self.intent), valid
        )
        self.assertIs(
            recovery.best_measured_candidate([self.baseline, invalid], self.intent),
            invalid,
        )
        self.assertIs(
            recovery.select_failed_recovery(self.baseline, invalid, self.intent),
            self.baseline,
        )

    def test_best_improving_candidate_uses_first_different_priority_gap(self) -> None:
        self.baseline.update(mean_aori=8.0, mean_aosi=12.0)
        regressing = dict(
            self.candidate, label="first priority only",
            mean_aori=6.5, mean_aosi=15.0, evaluation_order=1,
        )
        safe = dict(
            self.candidate, label="safe improvement",
            mean_aori=7.0, mean_aosi=11.0, evaluation_order=2,
        )
        rows = [self.baseline, regressing, safe]
        self.assertIs(recovery.best_measured_candidate(rows, self.intent), regressing)
        self.assertIs(
            recovery.best_improving_candidate(rows, self.baseline, self.intent),
            regressing,
        )
        self.assertIs(
            recovery.select_failed_recovery(self.baseline, regressing, self.intent),
            regressing,
        )

    def test_final_report_and_copied_checkpoint_match_recovery_selection(self) -> None:
        for promote in (False, True):
            with self.subTest(promote=promote), tempfile.TemporaryDirectory() as temp:
                directory = Path(temp)
                base_model = directory / "incoming.zip"
                candidate_model = directory / "adapted.zip"
                base_model.write_bytes(b"incoming checkpoint")
                candidate_model.write_bytes(b"best trained checkpoint")
                selected = self.candidate if promote else self.baseline
                source = candidate_model if promote else base_model
                with (
                    mock.patch.object(
                        recovery, "load_experiment_dataset",
                        return_value=(pd.DataFrame(), {"total_records": 2}),
                    ),
                    mock.patch.object(recovery, "write_experiment_manifest"),
                    mock.patch.object(recovery, "make_comparison_plots", return_value=[]),
                    mock.patch.object(recovery, "markdown_report", return_value="report"),
                    mock.patch("builtins.print"),
                ):
                    recovery.finalize_run(
                        output_dir=directory,
                        status_path=directory / "run_status.json",
                        run_id="recovery-test",
                        status="improved_unsatisfied" if promote else "baseline_retained",
                        started_at_utc="2026-09-14T00:00:00Z",
                        intent=self.intent,
                        dataset_audit={},
                        retrieval_info={},
                        history_retrieval_info={},
                        base_model_info={},
                        llm_info={},
                        candidate_budget=1,
                        candidates=[],
                        evaluated_candidates=1,
                        summary_rows=[self.baseline, self.candidate],
                        episode_frames=[pd.DataFrame([self.baseline, self.candidate])],
                        selected_row=selected,
                        selected_source=source,
                        decision="Recovery decision",
                        history_path=directory / "history.jsonl",
                        adaptation_gate={"qwen_invoked": True},
                        static_frame=pd.DataFrame(),
                        unified_dataset_path=directory / "experiments.jsonl",
                        unified_dataset_audit={},
                        best_attempt_row=self.candidate,
                        best_attempt_source=candidate_model,
                    )
                report = json.loads((directory / "final_report.json").read_text())
                self.assertEqual(report["baseline_outcome"], self.baseline)
                self.assertEqual(report["best_candidate_outcome"], self.candidate)
                self.assertEqual(report["selected_outcome"], selected)
                self.assertEqual(report["selection_improved"], promote)
                self.assertFalse(report["selected_outcome"]["accepted"])
                self.assertEqual(
                    report["best_attempt_policy"]["selected_for_next_run"], promote
                )
                self.assertEqual((directory / "selected_policy.zip").read_bytes(), source.read_bytes())
                self.assertEqual(
                    report["selected_policy"]["selected_checkpoint_added_timesteps"],
                    40960 if promote else None,
                )

    def test_candidate_row_exposes_selected_training_checkpoint(self) -> None:
        row = recovery.row_from_result(
            kind="candidate", label="checkpoint", evaluation_order=1,
            eta=0.5, c2=-2.0, aggregate={},
            verification={
                "accepted": False,
                "aggregate_targets_satisfied": False,
                "comparison_guardrails_satisfied": True,
                "weighted_violation_score": 0.25,
                "rejection_reasons": ["AoSI target unmet"],
            },
            model_path=Path("adapted.zip"),
            fine_tuning={"selected_checkpoint_added_timesteps": 40960},
        )
        self.assertEqual(row["selected_checkpoint_added_timesteps"], 40960)


if __name__ == "__main__":
    unittest.main()

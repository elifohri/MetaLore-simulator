from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import matplotlib.pyplot as plt
import pandas as pd

from dynamic_mode.run_dynamic import (
    _dynamic_settings,
    _phase_intent,
    _recovery_transition,
    _result_row,
    build_load_schedule,
    make_dynamic_plots,
)


class DynamicModeTests(unittest.TestCase):
    def test_recovery_transition_distinguishes_success_from_remaining_failure(self) -> None:
        self.assertEqual(_recovery_transition({"accepted": True}), "FALSE -> TRUE")
        self.assertEqual(_recovery_transition({"accepted": False}), "FALSE -> FALSE")

    def test_schedule_is_reproducible_with_fixed_sensors(self) -> None:
        settings = _dynamic_settings(
            {
                "dynamic": {
                    "fixed_sensors": 20,
                    "min_ues": 4,
                    "max_ues": 60,
                    "number_of_phases": 20,
                    "maximum_ue_change": 8,
                    "random_seed": 5555,
                }
            }
        )
        first = build_load_schedule(settings)
        second = build_load_schedule(settings)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 20)
        self.assertTrue(all(sensors == 20 for _, sensors in first))
        self.assertTrue(all(4 <= ues <= 60 for ues, _ in first))
        self.assertTrue(all(ues + sensors <= 80 for ues, sensors in first))
        self.assertTrue(all(first[index] != first[index - 1] for index in range(1, 20)))
        for start in range(0, 18, 3):
            block = [ues for ues, _ in first[start : start + 3]]
            self.assertTrue(any(4 <= value <= 22 for value in block))
            self.assertTrue(any(23 <= value <= 41 for value in block))
            self.assertTrue(any(42 <= value <= 60 for value in block))

    def test_random_seed_changes_the_initial_load(self) -> None:
        first = _dynamic_settings({"dynamic": {"random_seed": 5555}})
        second = _dynamic_settings({"dynamic": {"random_seed": 7777}})
        self.assertNotEqual(build_load_schedule(first)[0], build_load_schedule(second)[0])

    def test_result_row_keeps_all_candidate_measurements(self) -> None:
        metrics = {
            "job_completion_rate": 0.98,
            "throughput_jobs_per_step": 56.0,
            "mean_aori": 4.2,
            "mean_aosi": 5.4,
        }
        candidates = [
            {
                "kind": "candidate",
                "label": f"eta=0.{index}, C2=-{index}",
                "evaluation_order": index,
                "eta": index / 10,
                "c2": -float(index),
                "accepted": index == 3,
                **{
                    name: value + (index - 3) * 0.0001
                    for name, value in metrics.items()
                },
            }
            for index in range(1, 6)
        ]
        selected = dict(candidates[2])
        selected["model_path"] = "candidate_3.zip"
        baseline = {
            "kind": "baseline",
            "label": "Base PPO",
            "accepted": False,
            "model_path": "base.zip",
            "job_completion_rate": 0.975,
            "throughput_jobs_per_step": 55.0,
            "mean_aori": 4.8,
            "mean_aosi": 5.8,
        }
        report = {
            "status": "accepted",
            "intent": {
                "targets": {
                    "job_completion_rate_min": 0.98,
                    "throughput_jobs_per_step_min": 53.0,
                    "mean_aori_max": 4.3,
                    "mean_aosi_max": 5.5,
                }
            },
            "adaptation_gate": {"qwen_invoked": True},
            "candidates_evaluated": 5,
            "selection_improved": True,
            "baseline_outcome": baseline,
            "best_candidate_outcome": selected,
            "selected_outcome": selected,
            "candidate_outcomes": candidates,
        }
        with tempfile.TemporaryDirectory() as temporary:
            phase_dir = Path(temporary)
            (phase_dir / "final_report.json").write_text(
                json.dumps(report), encoding="utf-8"
            )
            row = _result_row(2, 54, 24, 0, phase_dir)
        self.assertEqual(
            [candidate["candidate_id"] for candidate in row["candidate_outcomes"]],
            ["C1", "C2", "C3", "C4", "C5"],
        )
        self.assertEqual(
            [
                candidate["candidate_id"]
                for candidate in row["candidate_outcomes"]
                if candidate["selected"]
            ],
            ["C3"],
        )
        self.assertEqual(
            [
                candidate["candidate_id"]
                for candidate in row["candidate_outcomes"]
                if candidate["comparison_candidate"]
            ],
            ["C3"],
        )

        self.assertEqual(row["target_mean_aori_max"], 4.3)
        self.assertEqual(row["target_mean_aosi_max"], 5.5)

    def test_phase_intent_uses_one_global_target_at_every_load(self) -> None:
        targets = {
            "job_completion_rate_min": 0.98,
            "throughput_jobs_per_step_min": 20.0,
            "mean_aori_max": 4.7,
            "mean_aosi_max": 6.6,
        }
        config = {
            "targets": targets,
            "operator_priority": ["mean_aori", "mean_aosi"],
        }
        low = _phase_intent(
            {"selection": {}}, config, ues=10, sensors=20, phase=1
        )
        high = _phase_intent(
            {"selection": {}}, config, ues=59, sensors=20, phase=2
        )
        self.assertEqual(low["targets"], targets)
        self.assertEqual(high["targets"], targets)
        self.assertIsNot(low["targets"], config["targets"])
        self.assertIn("AoRI <= 4.7", high["description"])
        self.assertIn("AoSI <= 6.6", high["description"])

    def test_dynamic_plots_contain_only_valid_phases(self) -> None:
        candidate_outcomes = [
            {
                "candidate_id": f"C{index}",
                "evaluation_order": index,
                "label": f"eta=0.{index}, C2=-{index}",
                "selected": index == 3,
                "accepted": index == 3,
                "job_completion_rate": 0.98 + (index - 3) * 0.0001,
                "throughput_jobs_per_step": 56.0 + (index - 3) * 0.01,
                "mean_aori": 4.2 + (index - 3) * 0.001,
                "mean_aosi": 5.4 + (index - 3) * 0.001,
            }
            for index in range(1, 6)
        ]
        frame = pd.DataFrame(
            [
                {
                    "phase": 1,
                    "num_ues": 52,
                    "num_sensors": 22,
                    "qwen_invoked": False,
                    "job_completion_rate": 0.99,
                    "throughput_jobs_per_step": 57.0,
                    "mean_aori": 3.9,
                    "mean_aosi": 5.0,
                },
                {
                    "phase": 2,
                    "num_ues": 54,
                    "num_sensors": 24,
                    "qwen_invoked": True,
                    "candidate_selected": True,
                    "accepted": True,
                    "job_completion_rate": 0.98,
                    "throughput_jobs_per_step": 56.0,
                    "mean_aori": 4.2,
                    "mean_aosi": 5.4,
                    "before_job_completion_rate": 0.975,
                    "before_throughput_jobs_per_step": 55.0,
                    "before_mean_aori": 4.8,
                    "before_mean_aosi": 5.8,
                    "candidate_job_completion_rate": 0.98,
                    "candidate_throughput_jobs_per_step": 56.0,
                    "candidate_mean_aori": 4.2,
                    "candidate_mean_aosi": 5.4,
                    "candidate_outcomes": candidate_outcomes,
                },
            ]
        )
        targets = {
            "job_completion_rate_min": 0.98,
            "throughput_jobs_per_step_min": 53.0,
            "mean_aori_max": 4.3,
            "mean_aosi_max": 5.5,
        }
        with tempfile.TemporaryDirectory() as temporary:
            paths = make_dynamic_plots(frame, targets, Path(temporary), 80)
            self.assertEqual(
                [path.name for path in paths],
                [
                    "dynamic_overview.png",
                    "dynamic_kpis.png",
                    "dynamic_fine_tuning.png",
                ],
            )
            self.assertTrue(all(path.exists() for path in paths))

    def test_fine_tuning_plot_shows_two_real_acceptances_and_one_failure(self) -> None:
        targets = {
            "job_completion_rate_min": 0.98,
            "throughput_jobs_per_step_min": 53.0,
            "mean_aori_max": 4.3,
            "mean_aosi_max": 5.5,
        }
        baseline = {
            "job_completion_rate": 0.975,
            "throughput_jobs_per_step": 52.0,
            "mean_aori": 4.8,
            "mean_aosi": 5.8,
        }
        rows = []
        for phase, accepted in ((2, True), (4, False), (6, True)):
            candidate = {
                "job_completion_rate": 0.985 if accepted else 0.977,
                "throughput_jobs_per_step": 54.0 if accepted else 52.5,
                "mean_aori": 4.1 if accepted else 4.6,
                "mean_aosi": 5.3 if accepted else 5.7,
            }
            row = {
                "phase": phase,
                "num_ues": 30 + phase,
                "num_sensors": 20,
                "qwen_invoked": True,
                "candidate_selected": True,
                "accepted": accepted,
                "candidate_outcomes": [
                    {
                        "candidate_id": "C1",
                        "selected": True,
                        "accepted": accepted,
                        **candidate,
                    }
                ],
                "target_job_completion_rate_min": targets["job_completion_rate_min"],
                "target_throughput_jobs_per_step_min": targets["throughput_jobs_per_step_min"],
                "target_mean_aori_max": targets["mean_aori_max"],
                "target_mean_aosi_max": targets["mean_aosi_max"],
                **candidate,
            }
            row.update(
                {f"before_{metric}": value for metric, value in baseline.items()}
            )
            row.update(
                {f"candidate_{metric}": value for metric, value in candidate.items()}
            )
            rows.append(row)

        try:
            with tempfile.TemporaryDirectory() as temporary:
                # Keep the generated figures open long enough to inspect the
                # plotted phase labels as well as the saved image.
                with patch("dynamic_mode.run_dynamic.plt.close"):
                    paths = make_dynamic_plots(
                        pd.DataFrame(rows), targets, Path(temporary), 80
                    )
                self.assertIn(
                    "dynamic_fine_tuning.png", [path.name for path in paths]
                )
                figure = plt.gcf()
                tick_labels = [
                    tick.get_text() for tick in figure.axes[2].get_xticklabels()
                ]
                self.assertEqual(len(tick_labels), 6)
                self.assertIn("P2 | 32 UEs\nBefore/base", tick_labels)
                self.assertIn("P4 | 34 UEs\nBefore/base", tick_labels)
                self.assertIn("P6 | 36 UEs\nBefore/base", tick_labels)
                phase_statuses = [label.get_text() for label in figure.axes[0].texts]
                self.assertEqual(phase_statuses.count("Accepted"), 2)
                self.assertEqual(phase_statuses.count("Not Accepted"), 1)
                self.assertEqual(figure._suptitle.get_text(), "Fine-Tuning Results")
                self.assertIn("Sensors fixed = 20", [x.get_text() for x in figure.texts])
                completion_targets = {0.98}
                dashed_levels = {
                    round(float(line.get_ydata()[0]), 4)
                    for line in figure.axes[0].lines
                    if line.get_linestyle() == "--"
                    and len(line.get_ydata()) == 2
                    and float(line.get_ydata()[0]) == float(line.get_ydata()[1])
                }
                self.assertTrue(completion_targets.issubset(dashed_levels))
        finally:
            plt.close("all")

    def test_kpi_and_overview_axes_use_ue_labels_and_nonzero_range(self) -> None:
        targets = {
            "job_completion_rate_min": 0.98,
            "throughput_jobs_per_step_min": 20.0,
            "mean_aori_max": 1.8,
            "mean_aosi_max": 2.5,
        }
        rows = []
        for phase, ues, aori in ((1, 45, 1.3), (2, 48, 1.84), (3, 55, 5.1)):
            rows.append({
                "phase": phase, "num_ues": ues, "num_sensors": 20,
                "qwen_invoked": False, "accepted": aori <= 1.8,
                "job_completion_rate": 0.99,
                "throughput_jobs_per_step": 53.0,
                "mean_aori": aori, "mean_aosi": 2.0,
            })
        try:
            with tempfile.TemporaryDirectory() as temporary:
                with patch("dynamic_mode.run_dynamic.plt.close"):
                    make_dynamic_plots(pd.DataFrame(rows), targets, Path(temporary), 80)
                figures = [plt.figure(number) for number in plt.get_fignums()]
                overview = next(fig for fig in figures if fig._suptitle.get_text() == "Dynamic Overview")
                kpis = next(fig for fig in figures if fig._suptitle.get_text() == "Dynamic KPIs")
                self.assertIn("Sensors fixed = 20", [x.get_text() for x in overview.texts])
                self.assertIn("Sensors fixed = 20", [x.get_text() for x in kpis.texts])
                labels = [x.get_text() for x in kpis.axes[2].get_xticklabels()]
                self.assertIn("P2\n48 UEs", labels)
                self.assertTrue(all("/20S" not in value for value in labels))
                for axis in kpis.axes:
                    self.assertGreater(axis.get_ylim()[0], 0.0)
                    self.assertIn("Target", axis.get_legend_handles_labels()[1])
        finally:
            plt.close("all")

    def test_fine_tuning_plot_is_omitted_without_a_failed_intent(self) -> None:
        frame = pd.DataFrame(
            [
                {
                    "phase": 1,
                    "num_ues": 20,
                    "num_sensors": 20,
                    "qwen_invoked": False,
                    "job_completion_rate": 0.99,
                    "throughput_jobs_per_step": 40.0,
                    "mean_aori": 2.0,
                    "mean_aosi": 3.0,
                }
            ]
        )
        targets = {
            "job_completion_rate_min": 0.98,
            "throughput_jobs_per_step_min": 20.0,
            "mean_aori_max": 3.0,
            "mean_aosi_max": 4.1,
        }
        with tempfile.TemporaryDirectory() as temporary:
            paths = make_dynamic_plots(frame, targets, Path(temporary), 80)
            self.assertEqual(
                [path.name for path in paths],
                ["dynamic_overview.png", "dynamic_kpis.png"],
            )


if __name__ == "__main__":
    unittest.main()







from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from dynamic_mode.comparison_plots import (
    KPI_SPECS,
    _combined_figure,
    _comparison_figure,
    make_recovery_comparison_plots,
)


TARGETS = {
    "job_completion_rate_min": 0.98,
    "throughput_jobs_per_step_min": 53.0,
    "mean_aori_max": 4.0,
    "mean_aosi_max": 5.5,
}


def recovery_row(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "phase": 2, "num_ues": 52, "num_sensors": 20, "qwen_invoked": True,
        "before_policy_version": "Base PPO", "candidate_policy_version": "PPO v1",
        "selected_policy_version": "PPO v1", "candidate_selected": True,
        "selection_improved": True, "accepted": False,
    }
    before = (0.99, 48.0, 4.8, 5.8)
    candidate = (0.985, 52.0, 4.1, 5.4)
    for metric, before_value, candidate_value in zip(KPI_SPECS, before, candidate):
        row[f"before_{metric}"] = before_value
        row[f"candidate_{metric}"] = candidate_value
        row[metric] = candidate_value
    row.update(overrides)
    return row


class DynamicComparisonPlotTests(unittest.TestCase):
    def tearDown(self) -> None:
        plt.close("all")

    def test_recovery_bars_show_measured_values_and_thresholds_even_when_metric_regresses(self) -> None:
        row = pd.Series(recovery_row())
        fig = _comparison_figure(row, TARGETS)
        for axis, (metric, (target_name, _, _)) in zip(fig.axes, KPI_SPECS.items()):
            self.assertEqual(
                [bar.get_height() for bar in axis.containers[0]],
                [row[f"before_{metric}"], row[f"candidate_{metric}"]],
            )
            np.testing.assert_array_equal(axis.lines[0].get_ydata(), [TARGETS[target_name]] * 2)
            texts = [text.get_text() for text in axis.texts]
            self.assertIn(f"{row[f'before_{metric}']:.5g}", texts)
            self.assertIn(f"{row[f'candidate_{metric}']:.5g}", texts)
            self.assertEqual(axis.get_ylim()[0], 0)
        self.assertIn("regressed", fig.axes[0].get_title())
        self.assertIn("improved", fig.axes[1].get_title())
        title = fig._suptitle.get_text()
        self.assertIn("Same load: 52 UEs / 20 sensors", title)
        self.assertIn("Base PPO vs PPO v1", title)
        self.assertIn("candidate selected", title)
        self.assertIn("Candidate meets all targets: no", title)

    def test_rejected_candidate_is_compared_without_replacing_it_with_selected_policy(self) -> None:
        row = pd.Series(recovery_row(
            candidate_policy_version="Candidate P2", selected_policy_version="Base PPO",
            candidate_selected=False, selection_improved=False,
            job_completion_rate=0.99, candidate_job_completion_rate=0.8,
        ))
        fig = _comparison_figure(row, TARGETS)
        self.assertEqual(fig.axes[0].containers[0][1].get_height(), 0.8)
        title = fig._suptitle.get_text()
        self.assertIn("candidate not selected", title)
        self.assertIn("Selected policy: Base PPO", title)

    def test_combined_plot_uses_each_phase_active_policy_and_candidate(self) -> None:
        rows = [recovery_row(), recovery_row(
            phase=5, num_ues=40, before_policy_version="PPO v1", candidate_policy_version="PPO v2",
            selected_policy_version="PPO v2", before_throughput_jobs_per_step=46.0,
            candidate_throughput_jobs_per_step=54.0,
        )]
        fig = _combined_figure(pd.DataFrame(rows), TARGETS)
        axis = fig.axes[1]
        self.assertEqual([bar.get_height() for bar in axis.containers[0]], [48.0, 46.0])
        self.assertEqual([bar.get_height() for bar in axis.containers[1]], [52.0, 54.0])
        labels = [tick.get_text() for tick in axis.get_xticklabels()]
        self.assertIn("Base PPO -> PPO v1", labels[0])
        self.assertIn("PPO v1 -> PPO v2", labels[1])
        self.assertIn("40UE/20S", labels[1])

    def test_smoke_render_skips_missing_candidates_and_non_recovery_phases(self) -> None:
        frame = pd.DataFrame([
            recovery_row(),
            recovery_row(phase=3, candidate_mean_aori=None),
            recovery_row(phase=4, qwen_invoked=False),
            recovery_row(phase=5, candidate_mean_aosi=float("inf")),
            recovery_row(phase=6, qwen_invoked=np.nan),
        ])
        with tempfile.TemporaryDirectory() as temporary:
            paths = make_recovery_comparison_plots(frame, TARGETS, Path(temporary))
            self.assertEqual(
                [path.name for path in paths],
                ["recovery_phase_002.png", "dynamic_recovery_comparisons.png"],
            )
            for path in paths:
                self.assertTrue(path.exists())
                image = plt.imread(path)
                self.assertGreater(image.shape[0], 500)
                self.assertGreater(float(image.std()), 0.05)

    def test_legacy_or_empty_timelines_have_no_fabricated_comparisons(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            self.assertEqual(make_recovery_comparison_plots(pd.DataFrame(), TARGETS, Path(temporary)), [])
            self.assertEqual(make_recovery_comparison_plots(
                pd.DataFrame([{"phase": 1, "qwen_invoked": True}]), TARGETS, Path(temporary)
            ), [])


if __name__ == "__main__":
    unittest.main()

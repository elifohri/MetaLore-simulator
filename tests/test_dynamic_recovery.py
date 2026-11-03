from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from dynamic_mode import run_dynamic as dynamic


METRICS = {
    "job_completion_rate": 0.99,
    "throughput_jobs_per_step": 25.0,
    "mean_aori": 5.2,
    "mean_aosi": 8.0,
}


class DynamicRecoveryTests(unittest.TestCase):
    def test_previous_dynamic_records_are_backfilled_before_new_run(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            main = root / "data" / "experiments.jsonl"
            old = root / "intent_runs" / "dynamic_old" / "data" / "experiments.jsonl"
            main.parent.mkdir(parents=True)
            old.parent.mkdir(parents=True)
            main.write_text('{"record_id":"base"}\n')
            old.write_text(
                '{"record_id":"base"}\n'
                '{"record_id":"dynamic:candidate:1","record_type":'
                '"intent_fine_tune_evaluation"}\n'
            )
            with mock.patch.object(dynamic, "PROJECT_ROOT", root):
                first = dynamic._sync_previous_dynamic_datasets(main)
                second = dynamic._sync_previous_dynamic_datasets(main)
            self.assertEqual(first["appended_records"], 1)
            self.assertEqual(second["appended_records"], 0)
            self.assertEqual(
                main.read_text().count('"record_id": "dynamic:candidate:1"'),
                1,
            )

    def test_selected_improvement_is_used_by_next_phase_and_versions_chain(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "data").mkdir()
            (root / "data" / "experiments.jsonl").write_text("{}\n")
            config = {
                "targets": {
                    "job_completion_rate_min": 0.98,
                    "throughput_jobs_per_step_min": 20.0,
                    "mean_aori_max": 5.3,
                    "mean_aosi_max": 6.8,
                },
                "operator_priority": ["mean_aori", "mean_aosi"],
                "dynamic": {"number_of_phases": 4, "random_seed": 123},
                "progress_bar": False,
            }
            config_path = root / "config.json"
            config_path.write_text(json.dumps(config))
            incoming = []
            incoming_paths = []

            def run_phase(command, phase_dir):
                phase = len(incoming) + 1
                mirror_index = command.index("--mirror-dataset") + 1
                self.assertEqual(
                    Path(command[mirror_index]).resolve(),
                    (root / "data" / "experiments.jsonl").resolve(),
                )
                if "--base-model" in command:
                    incoming_path = Path(command[command.index("--base-model") + 1])
                    incoming_paths.append(incoming_path)
                    self.assertEqual(incoming_path.parent, phase_dir)
                    self.assertEqual(incoming_path.name, "incoming_policy.zip")
                    incoming.append(incoming_path.read_bytes())
                else:
                    incoming_paths.append(None)
                    incoming.append(None)
                intent = json.loads((phase_dir / "requested_intent.json").read_text())
                self.assertTrue(intent["selection"]["use_best_candidate_after_failure"])
                if phase == 4:
                    return 1
                baseline = dict(METRICS, kind="baseline", model_path="incoming.zip", accepted=False)
                candidate = dict(
                    METRICS, kind="candidate", model_path=str(phase_dir / "adapted.zip"),
                    mean_aosi=8.0 - phase * 0.2 if phase < 3 else 9.0,
                    accepted=False, label=f"fine tuned {phase}",
                    selected_checkpoint_added_timesteps=20000,
                )
                selected = candidate if phase < 3 else dict(baseline, label="incoming")
                (phase_dir / "selected_policy.zip").write_bytes(
                    f"checkpoint-v{phase}".encode() if phase < 3 else incoming[-1]
                )
                report = {
                    "status": "best_priority_checkpoint_selected_intent_not_satisfied",
                    "adaptation_gate": {"qwen_invoked": True},
                    "candidates_evaluated": 1,
                    "selected_outcome": selected,
                    "baseline_outcome": baseline,
                    "best_candidate_outcome": candidate,
                    "selection_improved": phase < 3,
                }
                (phase_dir / "final_report.json").write_text(json.dumps(report))
                return 0

            output = root / "output"
            with (
                mock.patch.object(dynamic, "PROJECT_ROOT", root),
                mock.patch.object(dynamic, "_run_phase", side_effect=run_phase),
                mock.patch.object(dynamic, "make_dynamic_plots", return_value=[]),
            ):
                self.assertEqual(dynamic.run(config_path, output), 0)
            self.assertEqual(incoming, [None, b"checkpoint-v1", b"checkpoint-v2", b"checkpoint-v2"])
            self.assertEqual((output / "active_policy.zip").read_bytes(), b"checkpoint-v2")
            self.assertEqual(incoming_paths[1].read_bytes(), b"checkpoint-v1")
            self.assertEqual(incoming_paths[2].read_bytes(), b"checkpoint-v2")
            self.assertEqual(incoming_paths[3].read_bytes(), b"checkpoint-v2")
            report = json.loads((output / "dynamic_report.json").read_text())
            rows = report["phases"]
            self.assertEqual([row["before_policy_version"] for row in rows],
                             ["Base PPO", "PPO v1", "PPO v2", "PPO v2"])
            self.assertEqual([row["selected_policy_version"] for row in rows],
                             ["PPO v1", "PPO v2", "PPO v2", "PPO v2"])
            self.assertEqual([row["policy_carried_forward"] for row in rows],
                             [True, True, False, False])
            self.assertEqual(report["accepted_phases"], 0)
            self.assertEqual(rows[0]["selected_checkpoint_added_timesteps"], 20000)
            self.assertEqual(rows[0]["before_mean_aosi"], 8.0)
            self.assertEqual(rows[0]["candidate_mean_aosi"], 7.8)
            self.assertEqual(rows[2]["candidate_policy_version"], "Candidate P3")
            self.assertEqual(rows[3]["status"], "phase_execution_failed")
            self.assertIsNone(rows[3]["candidate_mean_aosi"])
            self.assertEqual(json.loads((output / "dynamic_progress.json").read_text())["phases"], rows)

    def test_disabling_carry_forward_keeps_base_model_for_next_phase(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "data").mkdir()
            (root / "data" / "experiments.jsonl").write_text("{}\n")
            config = json.loads((dynamic.PROJECT_ROOT / "run_config.json").read_text())
            config["dynamic"].update(
                number_of_phases=2, random_seed=123, carry_forward_selected_policy=False
            )
            config_path = root / "config.json"
            config_path.write_text(json.dumps(config))

            def result_row(phase, ues, sensors, return_code, phase_dir):
                return dict(
                    METRICS, phase=phase, num_ues=ues, num_sensors=sensors,
                    total_devices=ues + sensors, qwen_invoked=True,
                    accepted=False, candidate_selected=True, selection_improved=True,
                    selected_policy=str(phase_dir / "selected_policy.zip"),
                    candidate_policy=str(phase_dir / "adapted.zip"),
                )

            output = root / "output"
            with (
                mock.patch.object(dynamic, "PROJECT_ROOT", root),
                mock.patch.object(dynamic, "_run_phase", return_value=0) as run_phase,
                mock.patch.object(dynamic, "_result_row", side_effect=result_row),
                mock.patch.object(dynamic, "make_dynamic_plots", return_value=[]),
            ):
                self.assertEqual(dynamic.run(config_path, output), 0)
            for call in run_phase.call_args_list:
                self.assertNotIn("--base-model", call.args[0])
            rows = json.loads((output / "dynamic_report.json").read_text())["phases"]
            self.assertEqual([row["selected_policy_version"] for row in rows], ["PPO v1", "PPO v2"])
            self.assertTrue(all(row["next_policy_version"] == "Base PPO" for row in rows))
            self.assertTrue(all(row["before_policy_version"] == "Base PPO" for row in rows))
            self.assertTrue(all(not row["policy_carried_forward"] for row in rows))
            self.assertFalse((output / "active_policy.zip").exists())

    def test_carry_forward_settings_support_old_name_and_new_override(self):
        self.assertTrue(dynamic._dynamic_settings({})["carry_forward_selected_policy"])
        self.assertFalse(dynamic._dynamic_settings({
            "dynamic": {"carry_forward_accepted_policy": False}
        })["carry_forward_selected_policy"])
        self.assertTrue(dynamic._dynamic_settings({
            "dynamic": {
                "carry_forward_accepted_policy": False,
                "carry_forward_selected_policy": True,
            }
        })["carry_forward_selected_policy"])


if __name__ == "__main__":
    unittest.main()

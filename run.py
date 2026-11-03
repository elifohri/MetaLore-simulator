"""Simple launcher for the final MetaLore intent-adaptation experiment.

Edit run_config.json, activate the existing virtual environment, then run:

    python run.py

The advanced orchestrator remains available under intent_adaptation/.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = PROJECT_ROOT / "run_config.json"
ADVANCED_INTENT = PROJECT_ROOT / "intent_adaptation" / "default_intent.json"
ORCHESTRATOR = (
    PROJECT_ROOT / "intent_adaptation" / "run_intent_adaptation.py"
)
DYNAMIC_RUNNER = PROJECT_ROOT / "dynamic_mode" / "run_dynamic.py"
VALID_MODES = {
    "operational": [],
    "dynamic": [],
    "preflight": ["--preflight"],
    "baseline_only": ["--baseline-only"],
    "smoke_test": ["--smoke-test"],
    "forced_comparison": ["--force-adaptation"],
}


def _slug(value: str) -> str:
    text = re.sub(r"[^a-zA-Z0-9]+", "_", value.strip().lower()).strip("_")
    return text or "run"


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def _validate_simple_config(config: dict[str, Any], intent: dict[str, Any]) -> None:
    mode = str(config.get("mode", "")).strip().lower()
    if mode not in VALID_MODES:
        raise ValueError(
            f"mode must be one of {sorted(VALID_MODES)}, found {mode!r}"
        )
    station = intent["base_station"]
    if mode != "dynamic":
        num_ues = int(config["num_ues"])
        num_sensors = int(config["num_sensors"])
        if not 4 <= num_ues <= int(station["pool_max_ues"]):
            raise ValueError(
                f"num_ues must be between 4 and {station['pool_max_ues']}"
            )
        if not 4 <= num_sensors <= int(station["pool_max_sensors"]):
            raise ValueError(
                f"num_sensors must be between 4 and {station['pool_max_sensors']}"
            )
    targets = config.get("targets")
    if not isinstance(targets, dict):
        raise ValueError("targets must be a JSON object")
    required_targets = {
        "job_completion_rate_min",
        "throughput_jobs_per_step_min",
        "mean_aori_max",
        "mean_aosi_max",
    }
    missing = sorted(required_targets.difference(targets))
    if missing:
        raise ValueError(f"run_config targets are missing: {missing}")
    completion = float(targets["job_completion_rate_min"])
    if not 0.0 <= completion <= 1.0:
        raise ValueError("job_completion_rate_min must be between 0 and 1")
    for name in required_targets - {"job_completion_rate_min"}:
        if float(targets[name]) < 0.0:
            raise ValueError(f"{name} must be non-negative")
    maximum_candidates = int(config.get("max_candidates", 5))
    if not 1 <= maximum_candidates <= 5:
        raise ValueError("max_candidates must be between 1 and 5")
    if mode == "dynamic":
        dynamic = config.get("dynamic", {})
        if not isinstance(dynamic, dict):
            raise ValueError("dynamic must be a JSON object")
        maximum_total = int(dynamic.get("max_total_devices", 80))
        if not 8 <= maximum_total <= 80:
            raise ValueError("dynamic.max_total_devices must be between 8 and 80")


def _resolved_intent(
    config: dict[str, Any], template: dict[str, Any]
) -> dict[str, Any]:
    intent = deepcopy(template)
    num_ues = int(config["num_ues"])
    num_sensors = int(config["num_sensors"])
    targets = config["targets"]
    intent["name"] = f"intent_{num_ues}ue_{num_sensors}sensor"
    intent["description"] = (
        f"For one 600 MHz base station with compute capacity 800 serving "
        f"{num_ues} UEs and {num_sensors} sensors, require completion >= "
        f"{float(targets['job_completion_rate_min']):g}, throughput >= "
        f"{float(targets['throughput_jobs_per_step_min']):g} processed jobs "
        f"per simulator step, mean AoRI <= "
        f"{float(targets['mean_aori_max']):g} steps, and mean AoSI <= "
        f"{float(targets['mean_aosi_max']):g} steps."
    )
    intent["operator_priority"] = deepcopy(
        config.get("operator_priority", intent["operator_priority"])
    )
    if "operational_validity_metrics" in config:
        intent.setdefault("selection", {})["operational_validity_metrics"] = deepcopy(
            config["operational_validity_metrics"]
        )
    intent["load"] = {"num_ues": num_ues, "num_sensors": num_sensors}
    intent["targets"] = {
        name: float(targets[name]) for name in targets
    }
    intent["candidate_budget"] = int(config.get("max_candidates", 5))
    if isinstance(config.get("fine_tuning"), dict):
        intent["fine_tuning"].update(config["fine_tuning"])
    return intent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run MetaLore using the short run_config.json interface."
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config_path = Path(args.config).expanduser()
    if not config_path.is_absolute():
        config_path = (Path.cwd() / config_path).resolve()
    if not config_path.exists():
        raise FileNotFoundError(f"Run configuration not found: {config_path}")

    config = _load_json(config_path)
    template = _load_json(ADVANCED_INTENT)
    _validate_simple_config(config, template)
    mode = str(config["mode"]).strip().lower()
    intent = None if mode == "dynamic" else _resolved_intent(config, template)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_name = (
        _slug(f"dynamic_20sensor_{timestamp}")
        if mode == "dynamic"
        else _slug(
            f"{mode}_{intent['load']['num_ues']}ue_"
            f"{intent['load']['num_sensors']}sensor_{timestamp}"
        )
    )
    output_dir = PROJECT_ROOT / "intent_runs" / output_name
    output_dir.mkdir(parents=True, exist_ok=False)
    if mode == "dynamic":
        print("\n=== SIMPLE RUN CONFIGURATION ===")
        print("Mode: dynamic")
        dynamic = config.get("dynamic", {})
        print("Sensors: fixed at", int(dynamic.get("fixed_sensors", 20)))
        print(
            "UEs: random",
            f"{int(dynamic.get('min_ues', 4))} to "
            f"{int(dynamic.get('max_ues', 60))}",
        )
        print("Phases:", int(dynamic.get("number_of_phases", 20)))
        configured_seed = dynamic.get("random_seed")
        print(
            "Random seed:",
            configured_seed
            if configured_seed is not None
            else "automatic (new each run)",
        )
        print(
            "Maximum combined devices:",
            int(config.get("dynamic", {}).get("max_total_devices", 80)),
        )
        command = [
            sys.executable,
            str(DYNAMIC_RUNNER),
            "--config",
            str(config_path),
            "--output-dir",
            str(output_dir),
        ]
        completed = subprocess.run(command, cwd=PROJECT_ROOT, check=False)
        return int(completed.returncode)
    assert intent is not None
    requested_intent = output_dir / "requested_intent.json"
    requested_intent.write_text(
        json.dumps(intent, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    command = [
        sys.executable,
        str(ORCHESTRATOR),
        "--intent",
        str(requested_intent),
        "--ollama-model",
        str(config.get("ollama_model", "auto")),
        "--output-dir",
        str(output_dir),
    ]
    command.extend(VALID_MODES[mode])
    if bool(config.get("progress_bar", True)):
        command.append("--progress-bar")
    if bool(config.get("allow_deterministic_fallback", False)):
        command.append("--allow-deterministic-fallback")

    print("\n=== SIMPLE RUN CONFIGURATION ===")
    print("Mode:", mode)
    print(
        "Load:",
        f"{intent['load']['num_ues']} UEs / "
        f"{intent['load']['num_sensors']} sensors",
    )
    print("Targets:", json.dumps(intent["targets"], sort_keys=True))
    print("Maximum candidates:", intent["candidate_budget"])
    print("Starting final orchestrator...\n")
    completed = subprocess.run(command, cwd=PROJECT_ROOT, check=False)
    return int(completed.returncode)


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = PROJECT_ROOT / "run_config.json"
RUNNER = PROJECT_ROOT / "dynamic_mode" / "run_dynamic.py"


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("run_config.json must contain a JSON object")
    return value


def _validate(config: dict[str, Any]) -> None:
    mode = str(config.get("mode", "dynamic")).lower()
    if mode not in {"dynamic", "single"}:
        raise ValueError("mode must be 'dynamic' or 'single'")
    targets = config.get("targets")
    if not isinstance(targets, dict):
        raise ValueError("targets must be a JSON object")
    for key in (
        "job_completion_rate_min",
        "throughput_jobs_per_step_min",
        "mean_aori_max",
        "mean_aosi_max",
    ):
        if key not in targets:
            raise ValueError(f"Missing target: {key}")
    if mode == "single":
        if int(config.get("num_ues", 0)) < 4 or int(config.get("num_sensors", 0)) < 4:
            raise ValueError("single mode requires num_ues and num_sensors >= 4")
    scheduler = config.get("scheduler", {})
    if str(scheduler.get("radio_profile", "load_aware")) not in {"load_aware", "resource_fair"}:
        raise ValueError("scheduler.radio_profile must be load_aware or resource_fair")
    if str(scheduler.get("mec_profile", "mec_load_aware")) not in {"mec_load_aware", "fifo"}:
        raise ValueError("scheduler.mec_profile must be mec_load_aware or fifo")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config_path = Path(args.config).expanduser().resolve()
    config = _load(config_path)
    _validate(config)

    mode = str(config.get("mode", "dynamic")).lower()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = PROJECT_ROOT / "runs" / f"{mode}_load_aware_{stamp}"
    output_dir.mkdir(parents=True, exist_ok=False)

    scheduler = config.get("scheduler", {})
    print("\n=== SIMPLE RUN CONFIGURATION ===")
    print("Mode:", mode)
    if mode == "single":
        print("Load:", f"{config['num_ues']} UEs / {config['num_sensors']} sensors")
    else:
        dynamic = config.get("dynamic", {})
        print("Phases:", dynamic.get("number_of_phases", 20))
        print("UE range:", dynamic.get("min_ues", 20), "to", dynamic.get("max_ues", 80))
        print("Sensor range:", dynamic.get("min_sensors", 10), "to", dynamic.get("max_sensors", 40))
        print("Maximum combined devices:", dynamic.get("max_total_devices", 100))
    print("Radio scheduler:", scheduler.get("radio_profile", "load_aware"))
    print("MEC scheduler:", scheduler.get("mec_profile", "mec_load_aware"))
    print("Targets:", json.dumps(config["targets"], sort_keys=True))
    print()

    command = [
        sys.executable,
        str(RUNNER),
        "--config",
        str(config_path),
        "--output-dir",
        str(output_dir),
    ]
    completed = subprocess.run(command, cwd=PROJECT_ROOT, check=False)
    return int(completed.returncode)


if __name__ == "__main__":
    raise SystemExit(main())

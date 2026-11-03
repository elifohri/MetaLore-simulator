from __future__ import annotations

import argparse
import json
import math
import sys
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import matplotlib
import numpy as np
import pandas as pd
from stable_baselines3 import PPO
from tqdm import tqdm

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dynamic_mode.schedule import build_load_schedule, dynamic_settings
from intent_adaptation.dynamic_env import DynamicLoadSingleCellEnv, build_dynamic_config
from intent_adaptation.scheduler_profiles import apply_scheduler_profiles

DEFAULT_INTENT = PROJECT_ROOT / "intent_adaptation" / "default_intent.json"
DEFAULT_MODEL = PROJECT_ROOT / "models" / "main_dynamic_ppo_best_199968_steps.zip"


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )


def _scheduler_settings(config: Mapping[str, Any]) -> dict[str, Any]:
    raw = config.get("scheduler", {})
    if not isinstance(raw, Mapping):
        raise ValueError("scheduler must be a JSON object")
    return {
        "radio_profile": str(raw.get("radio_profile", "load_aware")),
        "mec_profile": str(raw.get("mec_profile", "mec_load_aware")),
        "radio_parameters": deepcopy(dict(raw.get("radio_parameters", {}))),
        "mec_parameters": deepcopy(dict(raw.get("mec_parameters", {}))),
    }


def _phase_intent(
    template: Mapping[str, Any],
    config: Mapping[str, Any],
    scheduler: Mapping[str, Any],
    *,
    ues: int,
    sensors: int,
    phase_id: int,
) -> dict[str, Any]:
    intent = deepcopy(dict(template))
    intent["name"] = f"simple_phase_{phase_id:03d}_{ues}ue_{sensors}sensor"
    intent["description"] = (
        f"Independent dynamic phase with {ues} UEs and {sensors} sensors using "
        "the original general PPO plus fixed per-device load-aware scheduling."
    )
    intent["load"] = {"num_ues": int(ues), "num_sensors": int(sensors)}
    intent["targets"] = {
        key: float(value) for key, value in config["targets"].items()
    }
    intent["operator_priority"] = deepcopy(config.get("operator_priority", []))
    intent["scheduler"] = deepcopy(dict(scheduler))
    return intent


def _build_env_config(
    template: Mapping[str, Any],
    config: Mapping[str, Any],
    scheduler: Mapping[str, Any],
    *,
    ues: int,
    sensors: int,
    phase_id: int,
    phase_steps: int,
    seed: int,
) -> tuple[dict[str, Any], dict[str, Any], str, str]:
    intent = _phase_intent(
        template,
        config,
        scheduler,
        ues=ues,
        sensors=sensors,
        phase_id=phase_id,
    )
    station = intent["base_station"]
    env_config = build_dynamic_config(
        eta=float(intent["base_reward"]["eta"]),
        c2=float(intent["base_reward"]["c2"]),
        episode_steps=int(phase_steps),
        load_hold_steps=int(phase_steps),
        seed=int(seed),
        support_total=int(station["practical_supported_total_devices"]),
        train_max_ues=int(station["train_max_ues"]),
        train_max_sensors=int(station["train_max_sensors"]),
        pool_max_ues=int(station["pool_max_ues"]),
        pool_max_sensors=int(station["pool_max_sensors"]),
        fixed_schedule=[(int(ues), int(sensors))],
        bandwidth_hz=float(station.get("bandwidth_hz", 600e6)),
        compute_capacity=float(station.get("compute_capacity", 800.0)),
    )
    # Keep the original PPO policy. These values affect reporting/reward only;
    # no training is performed in this runner.
    env_config["reward"].update(
        {key: float(value) for key, value in config["targets"].items()}
    )
    radio_name, mec_name = apply_scheduler_profiles(env_config, intent)
    return env_config, intent, radio_name, mec_name


def _proc_queue_series(env: DynamicLoadSingleCellEnv, metric: str) -> np.ndarray:
    count = env.metrics.num_steps
    values = np.zeros(count, dtype=float)
    for series in env.metrics.step_per_bs[metric].values():
        values += np.asarray(series[:count], dtype=float)
    return values


def _queue_summary(env: DynamicLoadSingleCellEnv) -> dict[str, float]:
    st = env.metrics.step_totals
    ue_tx = np.asarray(st["ue_tx_queue_jobs"], dtype=float)
    sensor_tx = np.asarray(st["sensor_tx_queue_jobs"], dtype=float)
    ue_mec = _proc_queue_series(env, "ue_proc_queue_jobs")
    sensor_mec = _proc_queue_series(env, "sensor_proc_queue_jobs")

    def mean(x: np.ndarray) -> float:
        return float(np.mean(x)) if x.size else 0.0

    def maximum(x: np.ndarray) -> float:
        return float(np.max(x)) if x.size else 0.0

    return {
        "mean_ue_tx_queue": mean(ue_tx),
        "mean_sensor_tx_queue": mean(sensor_tx),
        "mean_ue_mec_queue": mean(ue_mec),
        "mean_sensor_mec_queue": mean(sensor_mec),
        "max_ue_tx_queue": maximum(ue_tx),
        "max_sensor_tx_queue": maximum(sensor_tx),
        "max_ue_mec_queue": maximum(ue_mec),
        "max_sensor_mec_queue": maximum(sensor_mec),
    }


def _aggregate_phase(env: DynamicLoadSingleCellEnv, steps: int) -> dict[str, float]:
    final = env.metrics.finalize(env.job_tracker)
    generated = float(final.get("jobs_generated", 0.0) or 0.0)
    processed = float(final.get("jobs_processed", 0.0) or 0.0)
    completion = processed / generated if generated > 0.0 else 0.0
    completed_ue = [
        job for job in env.job_tracker.completed_jobs if job.entity_type == "UE"
    ]
    aori = [float(job.aori) for job in completed_ue if job.aori is not None]
    aosi = [float(job.aosi) for job in completed_ue if job.aosi is not None]
    st = env.metrics.step_totals
    result = {
        "job_completion_rate": float(completion),
        "throughput_jobs_per_step": processed / max(1, int(steps)),
        "mean_aori": float(np.mean(aori)) if aori else float("inf"),
        "mean_aosi": float(np.mean(aosi)) if aosi else float("inf"),
        "jobs_generated": generated,
        "jobs_processed": processed,
        "mean_rho_C": float(np.mean(st["bw_split"])) if st["bw_split"] else float("nan"),
        "mean_rho_P": float(np.mean(st["comp_split"])) if st["comp_split"] else float("nan"),
    }
    result.update(_queue_summary(env))
    return result


def _window_metrics(
    env: DynamicLoadSingleCellEnv,
    *,
    start_step: int,
    end_step: int,
) -> dict[str, float]:
    st = env.metrics.step_totals
    generated = float(sum(st["jobs_generated"][start_step:end_step]))
    processed = float(sum(st["jobs_processed"][start_step:end_step]))
    ue_jobs = [
        job
        for job in env.job_tracker.completed_jobs
        if job.entity_type == "UE"
        and job.proc_end_at is not None
        and start_step <= int(job.proc_end_at) < end_step
    ]
    aori = [float(job.aori) for job in ue_jobs if job.aori is not None]
    aosi = [float(job.aosi) for job in ue_jobs if job.aosi is not None]
    ratio = processed / generated if generated > 0.0 else 0.0
    return {
        "job_completion_rate": min(1.0, ratio),
        "throughput_jobs_per_step": processed / max(1, end_step - start_step),
        "mean_aori": float(np.mean(aori)) if aori else float("inf"),
        "mean_aosi": float(np.mean(aosi)) if aosi else float("inf"),
        "mean_rho_C": float(np.mean(st["bw_split"][start_step:end_step])),
        "mean_rho_P": float(np.mean(st["comp_split"][start_step:end_step])),
    }


def _intent_pass(metrics: Mapping[str, Any], targets: Mapping[str, Any]) -> bool:
    values = [
        float(metrics["job_completion_rate"]),
        float(metrics["throughput_jobs_per_step"]),
        float(metrics["mean_aori"]),
        float(metrics["mean_aosi"]),
    ]
    if not all(math.isfinite(value) for value in values):
        return False
    return (
        float(metrics["job_completion_rate"]) >= float(targets["job_completion_rate_min"])
        and float(metrics["throughput_jobs_per_step"]) >= float(targets["throughput_jobs_per_step_min"])
        and float(metrics["mean_aori"]) <= float(targets["mean_aori_max"])
        and float(metrics["mean_aosi"]) <= float(targets["mean_aosi_max"])
    )


def _plot_results(
    phases: pd.DataFrame,
    targets: Mapping[str, Any],
    output_dir: Path,
) -> list[Path]:
    plot_dir = output_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []
    x = phases["phase_id"]

    fig, axis = plt.subplots(figsize=(12, 5))
    axis.plot(x, phases["num_ues"], marker="o", label="UEs")
    axis.plot(x, phases["num_sensors"], marker="o", label="Sensors")
    axis.plot(x, phases["total_devices"], marker="o", label="Total")
    axis.set_xlabel("Phase")
    axis.set_ylabel("Devices")
    axis.set_title("Dynamic UE / sensor loads")
    axis.grid(alpha=0.25)
    axis.legend()
    fig.tight_layout()
    path = plot_dir / "dynamic_load.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    created.append(path)

    fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharex=True)
    series = [
        ("job_completion_rate", "Completion", float(targets["job_completion_rate_min"]), ">="),
        ("throughput_jobs_per_step", "Throughput (jobs/step)", float(targets["throughput_jobs_per_step_min"]), ">="),
        ("mean_aori", "Mean AoRI (steps)", float(targets["mean_aori_max"]), "<="),
        ("mean_aosi", "Mean AoSI (steps)", float(targets["mean_aosi_max"]), "<="),
    ]
    for axis, (column, title, target, comparator) in zip(axes.flat, series):
        axis.plot(x, phases[column], marker="o", label=title)
        axis.axhline(target, linestyle="--", label=f"Target {comparator} {target:g}")
        axis.set_title(title)
        axis.grid(alpha=0.25)
        axis.legend()
    axes[1, 0].set_xlabel("Phase")
    axes[1, 1].set_xlabel("Phase")
    fig.suptitle("KPI results with fixed load-aware scheduling")
    fig.tight_layout()
    path = plot_dir / "kpis.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    created.append(path)

    fig, axis = plt.subplots(figsize=(12, 5))
    axis.plot(x, phases["mean_rho_C"], marker="o", label="rho_C: UE radio share")
    axis.plot(x, phases["mean_rho_P"], marker="o", label="rho_P: UE MEC share")
    axis.set_ylim(0.0, 1.0)
    axis.set_xlabel("Phase")
    axis.set_ylabel("Mean PPO class share")
    axis.set_title("Original PPO class-level resource decisions")
    axis.grid(alpha=0.25)
    axis.legend()
    fig.tight_layout()
    path = plot_dir / "ppo_splits.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    created.append(path)

    fig, axis = plt.subplots(figsize=(12, 5))
    for column, label in (
        ("mean_ue_tx_queue", "UE TX"),
        ("mean_sensor_tx_queue", "Sensor TX"),
        ("mean_ue_mec_queue", "UE MEC"),
        ("mean_sensor_mec_queue", "Sensor MEC"),
    ):
        axis.plot(x, phases[column], marker="o", label=label)
    axis.set_xlabel("Phase")
    axis.set_ylabel("Mean pending jobs")
    axis.set_title("Queue backlog by load")
    axis.grid(alpha=0.25)
    axis.legend(ncol=4)
    fig.tight_layout()
    path = plot_dir / "queue_backlog.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    created.append(path)
    return created


def _write_report(
    phases: pd.DataFrame,
    windows: pd.DataFrame,
    targets: Mapping[str, Any],
    scheduler: Mapping[str, Any],
    plots: list[Path],
    output_dir: Path,
) -> None:
    pass_count = int(phases["intent_satisfied"].sum()) if not phases.empty else 0
    lines = [
        "# MetaLore load-aware scheduler run",
        "",
        f"- Phases: {len(phases)}",
        f"- Passing phases: {pass_count}/{len(phases)}",
        f"- Radio scheduler: `{scheduler['radio_profile']}`",
        f"- MEC scheduler: `{scheduler['mec_profile']}`",
        "- PPO model and action space are unchanged.",
        "- Each phase uses a fresh environment; backlog is not carried between different loads.",
        "",
        "## Scheduler principle",
        "",
        "Radio: devices with more queued bits receive more of their PPO-defined class bandwidth; a small oldest-job-age term and a fairness floor protect AoRI/AoSI.",
        "",
        "MEC: devices with more ready CPU-cycle backlog receive more of their PPO-defined class compute capacity; a small oldest-ready-job-age term and a fairness floor protect delay/freshness. Unready UE jobs do not block ready jobs.",
        "",
        "## Phase results",
        "",
        "| Phase | UEs | Sensors | Completion | Throughput | AoRI | AoSI | rho_C | rho_P | Intent |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for row in phases.itertuples(index=False):
        lines.append(
            f"| {int(row.phase_id)} | {int(row.num_ues)} | {int(row.num_sensors)} | "
            f"{row.job_completion_rate:.4f} | {row.throughput_jobs_per_step:.3f} | "
            f"{row.mean_aori:.3f} | {row.mean_aosi:.3f} | {row.mean_rho_C:.3f} | "
            f"{row.mean_rho_P:.3f} | {'PASS' if row.intent_satisfied else 'FAIL'} |"
        )
    lines += ["", "## Targets", ""]
    for key, value in targets.items():
        lines.append(f"- `{key}` = {value}")
    lines += ["", "## Plots", ""]
    lines.extend(f"- `{path.name}`" for path in plots)
    (output_dir / "final_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run simple fixed load-aware MetaLore scheduling.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config_path = Path(args.config).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    config = _read_json(config_path)
    template = _read_json(DEFAULT_INTENT)
    settings = dynamic_settings(config)
    scheduler = _scheduler_settings(config)
    mode = str(config.get("mode", "dynamic")).strip().lower()

    if mode == "single":
        schedule = [(int(config["num_ues"]), int(config["num_sensors"]))]
        settings["number_of_phases"] = 1
    else:
        schedule = build_load_schedule(settings)

    model_path = Path(config.get("base_model", DEFAULT_MODEL)).expanduser()
    if not model_path.is_absolute():
        model_path = (PROJECT_ROOT / model_path).resolve()
    if not model_path.exists():
        raise FileNotFoundError(f"Base PPO not found: {model_path}")

    print("\n=== SIMPLE LOAD-AWARE METALORE ===")
    print("PPO: unchanged general model")
    print("Radio scheduler:", scheduler["radio_profile"])
    print("MEC scheduler:", scheduler["mec_profile"])
    print("Phase environments: independent/fresh (no backlog carry-over)")
    print("Phases:", len(schedule))
    print("Steps per phase:", settings["phase_steps"])
    print("KPI window:", settings["monitor_window_steps"])
    print("Load schedule:", " -> ".join(f"{u}UE/{s}S" for u, s in schedule))
    print("Base PPO:", model_path)

    model = PPO.load(str(model_path), device=str(config.get("device", "cpu")))
    phase_rows: list[dict[str, Any]] = []
    window_rows: list[dict[str, Any]] = []
    targets = config["targets"]

    for phase_index, (ues, sensors) in enumerate(schedule, start=1):
        phase_seed = int(settings["random_seed"]) + (phase_index - 1) * 1009
        env_config, intent, radio_name, mec_name = _build_env_config(
            template,
            config,
            scheduler,
            ues=int(ues),
            sensors=int(sensors),
            phase_id=phase_index,
            phase_steps=int(settings["phase_steps"]),
            seed=phase_seed,
        )
        env = DynamicLoadSingleCellEnv(config=env_config)
        observation, _ = env.reset()
        if model.observation_space != env.observation_space or model.action_space != env.action_space:
            raise ValueError("Base PPO spaces do not match the evaluation environment")

        print(
            f"\n=== PHASE {phase_index}/{len(schedule)}: {ues} UEs / {sensors} sensors "
            f"(total={ues+sensors}) ==="
        )
        print(f"Controller: PPO + radio={radio_name} + MEC={mec_name}")

        window_start = 0
        window_id = 0
        with tqdm(
            total=int(settings["phase_steps"]),
            desc=f"phase {phase_index:02d}",
            unit="step",
            dynamic_ncols=True,
        ) as progress:
            for step in range(int(settings["phase_steps"])):
                action, _ = model.predict(observation, deterministic=True)
                observation, _, terminated, truncated, _ = env.step(action)
                progress.update(1)

                completed_steps = step + 1
                if (
                    completed_steps % int(settings["monitor_window_steps"]) == 0
                    or terminated
                    or truncated
                ):
                    window_id += 1
                    metrics = _window_metrics(
                        env,
                        start_step=window_start,
                        end_step=completed_steps,
                    )
                    passed = _intent_pass(metrics, targets)
                    window_rows.append(
                        {
                            "phase_id": phase_index,
                            "window_id": window_id,
                            "step_start": window_start,
                            "step_end": completed_steps,
                            "num_ues": int(ues),
                            "num_sensors": int(sensors),
                            **metrics,
                            "intent_satisfied": bool(passed),
                        }
                    )
                    progress.set_postfix_str(
                        f"AoRI={metrics['mean_aori']:.2f} AoSI={metrics['mean_aosi']:.2f} "
                        f"Comp={metrics['job_completion_rate']:.3f}"
                    )
                    window_start = completed_steps

                if terminated or truncated:
                    break

        phase_metrics = _aggregate_phase(env, env.metrics.num_steps)
        passed = _intent_pass(phase_metrics, targets)
        row = {
            "phase_id": phase_index,
            "num_ues": int(ues),
            "num_sensors": int(sensors),
            "total_devices": int(ues + sensors),
            "seed": phase_seed,
            "radio_scheduler": radio_name,
            "mec_scheduler": mec_name,
            **phase_metrics,
            "intent_satisfied": bool(passed),
        }
        phase_rows.append(row)
        print(
            f"Final: completion={phase_metrics['job_completion_rate']:.4f}, "
            f"throughput={phase_metrics['throughput_jobs_per_step']:.3f}, "
            f"AoRI={phase_metrics['mean_aori']:.3f}, AoSI={phase_metrics['mean_aosi']:.3f} "
            f"=> {'PASS' if passed else 'FAIL'}"
        )
        print(
            f"Mean PPO split: rho_C={phase_metrics['mean_rho_C']:.3f}, "
            f"rho_P={phase_metrics['mean_rho_P']:.3f}"
        )
        print(
            "Mean queues: "
            f"UE-TX={phase_metrics['mean_ue_tx_queue']:.1f}, "
            f"Sensor-TX={phase_metrics['mean_sensor_tx_queue']:.1f}, "
            f"UE-MEC={phase_metrics['mean_ue_mec_queue']:.1f}, "
            f"Sensor-MEC={phase_metrics['mean_sensor_mec_queue']:.1f}"
        )
        env.close()

    phases = pd.DataFrame(phase_rows)
    windows = pd.DataFrame(window_rows)
    phases.to_csv(output_dir / "phase_summary.csv", index=False)
    windows.to_csv(output_dir / "window_metrics.csv", index=False)
    _write_json(
        output_dir / "run_metadata.json",
        {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "model": str(model_path),
            "scheduler": scheduler,
            "targets": config["targets"],
            "dynamic": settings,
            "schedule": schedule,
        },
    )
    plots = _plot_results(phases, targets, output_dir)
    _write_report(phases, windows, targets, scheduler, plots, output_dir)

    passing = int(phases["intent_satisfied"].sum()) if not phases.empty else 0
    print("\n=== FINAL SUMMARY ===")
    print(f"Passing phases: {passing}/{len(phases)}")
    print("Phase CSV:", output_dir / "phase_summary.csv")
    print("Window CSV:", output_dir / "window_metrics.csv")
    print("Report:", output_dir / "final_report.md")
    print("Plots:", output_dir / "plots")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

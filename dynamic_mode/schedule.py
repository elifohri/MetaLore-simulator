"""Dynamic two-dimensional UE/sensor load schedule helpers."""
from __future__ import annotations

import secrets
from typing import Any, Mapping

import numpy as np


def dynamic_settings(config: Mapping[str, Any]) -> dict[str, Any]:
    raw = config.get("dynamic", {})
    if not isinstance(raw, Mapping):
        raise ValueError("dynamic must be a JSON object")
    configured_seed = raw.get("random_seed")
    random_seed = (
        secrets.randbits(32)
        if configured_seed is None
        or str(configured_seed).strip().lower() in {"auto", "random"}
        else int(configured_seed)
    )
    settings = {
        "max_total_devices": int(raw.get("max_total_devices", 100)),
        "min_ues": int(raw.get("min_ues", 20)),
        "max_ues": int(raw.get("max_ues", 80)),
        "min_sensors": int(raw.get("min_sensors", 10)),
        "max_sensors": int(raw.get("max_sensors", 40)),
        "number_of_phases": int(raw.get("number_of_phases", 20)),
        "phase_steps": int(raw.get("phase_steps", 5000)),
        "monitor_window_steps": int(raw.get("monitor_window_steps", 500)),
        "sampling": str(raw.get("sampling", "balanced_total_load")),
        "random_seed": random_seed,
        "continue_after_failure": bool(raw.get("continue_after_failure", True)),
    }
    if not 8 <= settings["max_total_devices"] <= 100:
        raise ValueError("dynamic.max_total_devices must be between 8 and 100")
    if not 4 <= settings["min_ues"] <= settings["max_ues"] <= 100:
        raise ValueError("dynamic UE range must satisfy 4 <= min_ues <= max_ues <= 100")
    if not 4 <= settings["min_sensors"] <= settings["max_sensors"] <= 50:
        raise ValueError(
            "dynamic sensor range must satisfy 4 <= min_sensors <= max_sensors <= 50"
        )
    if settings["min_ues"] + settings["min_sensors"] > settings["max_total_devices"]:
        raise ValueError("Minimum UE+sensor load already exceeds max_total_devices")
    if settings["number_of_phases"] < 1:
        raise ValueError("dynamic.number_of_phases must be positive")
    if settings["phase_steps"] < 100:
        raise ValueError("dynamic.phase_steps must be at least 100")
    if not 10 <= settings["monitor_window_steps"] <= settings["phase_steps"]:
        raise ValueError(
            "dynamic.monitor_window_steps must be between 10 and phase_steps"
        )
    return settings


def build_load_schedule(settings: Mapping[str, Any]) -> list[tuple[int, int]]:
    """Generate reproducible low/medium/high load phases in two dimensions."""
    min_u = int(settings["min_ues"])
    max_u = int(settings["max_ues"])
    min_s = int(settings["min_sensors"])
    max_s = int(settings["max_sensors"])
    cap = int(settings["max_total_devices"])
    phases = int(settings["number_of_phases"])
    rng = np.random.default_rng(int(settings["random_seed"]))

    feasible = [
        (u, s)
        for u in range(min_u, max_u + 1)
        for s in range(min_s, max_s + 1)
        if u + s <= cap
    ]
    if not feasible:
        raise ValueError("No feasible dynamic UE/sensor pair exists under the device cap")

    totals = np.asarray([u + s for u, s in feasible], dtype=float)
    q1, q2 = np.quantile(totals, [1 / 3, 2 / 3])
    bands = [
        [pair for pair in feasible if pair[0] + pair[1] <= q1],
        [pair for pair in feasible if q1 < pair[0] + pair[1] <= q2],
        [pair for pair in feasible if pair[0] + pair[1] > q2],
    ]
    bands = [band for band in bands if band]
    band_order: list[int] = []
    while len(band_order) < phases:
        band_order.extend(int(x) for x in rng.permutation(len(bands)))

    schedule: list[tuple[int, int]] = []
    used: set[tuple[int, int]] = set()
    previous: tuple[int, int] | None = None
    for band_index in band_order[:phases]:
        candidates = list(bands[band_index])
        preferred = [
            pair
            for pair in candidates
            if pair not in used
            and (previous is None or (pair[0] != previous[0] and pair[1] != previous[1]))
        ]
        if not preferred:
            preferred = [pair for pair in candidates if pair not in used]
        if not preferred and previous is not None:
            preferred = [
                pair
                for pair in candidates
                if pair[0] != previous[0] and pair[1] != previous[1]
            ]
        if not preferred:
            preferred = candidates
        pair = preferred[int(rng.integers(0, len(preferred)))]
        schedule.append((int(pair[0]), int(pair[1])))
        used.add(pair)
        previous = pair

    if any(u + s > cap for u, s in schedule):
        raise AssertionError("Generated dynamic load exceeds max_total_devices")
    return schedule

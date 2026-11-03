"""Simple scheduler profiles for the final MetaLore experiment.

The PPO action space is unchanged:
- rho_C splits BS bandwidth between UE and sensor classes.
- rho_P splits MEC capacity between UE and sensor classes.

The proposed schedulers only divide those class pools between individual devices.
"""
from __future__ import annotations

from copy import deepcopy
from typing import Any, Mapping

from metalore.core.schedulers.resource_fair import ResourceFair
from metalore.core.schedulers.load_aware import LoadAwareScheduler
from metalore.core.jobs.mec_scheduler import MECFifoScheduler, MECLoadAwareScheduler

RADIO_PROFILE_NAMES = ("resource_fair", "load_aware")
MEC_PROFILE_NAMES = ("fifo", "mec_load_aware")
PROFILE_NAMES = RADIO_PROFILE_NAMES


def scheduler_profile(name: str, overrides: Mapping[str, Any] | None = None):
    normalized = str(name).strip().lower()
    if normalized == "resource_fair":
        cls = ResourceFair
        params: dict[str, Any] = {}
    elif normalized == "load_aware":
        cls = LoadAwareScheduler
        params = {
            "bits_weight": 1.0,
            "age_weight": 0.25,
            "floor_fraction": 0.10,
            "sensor_age_multiplier": 1.0,
        }
    else:
        raise ValueError(f"Unknown radio scheduler {name!r}; expected {RADIO_PROFILE_NAMES}")
    if isinstance(overrides, Mapping):
        params.update(deepcopy(dict(overrides)))
    return cls, params


def mec_scheduler_profile(name: str, overrides: Mapping[str, Any] | None = None):
    normalized = str(name).strip().lower()
    if normalized == "fifo":
        cls = MECFifoScheduler
        params: dict[str, Any] = {}
    elif normalized == "mec_load_aware":
        cls = MECLoadAwareScheduler
        params = {
            "cycle_weight": 1.0,
            "age_weight": 0.25,
            "floor_fraction": 0.10,
        }
    else:
        raise ValueError(f"Unknown MEC scheduler {name!r}; expected {MEC_PROFILE_NAMES}")
    if isinstance(overrides, Mapping):
        params.update(deepcopy(dict(overrides)))
    return cls, params


def apply_scheduler_profiles(config: dict[str, Any], intent: Mapping[str, Any]) -> tuple[str, str]:
    scheduler_cfg = intent.get("scheduler", intent.get("architecture", {}))

    radio_name = str(
        scheduler_cfg.get("radio_profile", scheduler_cfg.get("active_scheduler_profile", "load_aware"))
    ).strip().lower()
    radio_parameters = scheduler_cfg.get("radio_parameters", scheduler_cfg.get("scheduler_parameters", {}))
    if isinstance(radio_parameters, Mapping) and radio_name in radio_parameters:
        radio_overrides = radio_parameters[radio_name]
    else:
        radio_overrides = radio_parameters if isinstance(radio_parameters, Mapping) else {}
    radio_cls, radio_params = scheduler_profile(radio_name, radio_overrides)
    config["environment"]["scheduler_ue"] = radio_cls
    config["environment"]["scheduler_sensor"] = radio_cls
    config["scheduler_ue_params"] = deepcopy(radio_params)
    config["scheduler_sensor_params"] = deepcopy(radio_params)

    mec_name = str(
        scheduler_cfg.get("mec_profile", scheduler_cfg.get("active_mec_scheduler_profile", "mec_load_aware"))
    ).strip().lower()
    mec_parameters = scheduler_cfg.get("mec_parameters", scheduler_cfg.get("mec_scheduler_parameters", {}))
    if isinstance(mec_parameters, Mapping) and mec_name in mec_parameters:
        mec_overrides = mec_parameters[mec_name]
    else:
        mec_overrides = mec_parameters if isinstance(mec_parameters, Mapping) else {}
    mec_cls, mec_params = mec_scheduler_profile(mec_name, mec_overrides)
    config["environment"]["mec_scheduler_ue"] = mec_cls
    config["environment"]["mec_scheduler_sensor"] = mec_cls
    config["mec_scheduler_ue_params"] = deepcopy(mec_params)
    config["mec_scheduler_sensor_params"] = deepcopy(mec_params)

    return radio_name, mec_name


def apply_scheduler_profile(config: dict[str, Any], intent: Mapping[str, Any]) -> str:
    radio, _ = apply_scheduler_profiles(config, intent)
    return radio

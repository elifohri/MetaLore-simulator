from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ============================================================
# Helpers
# ============================================================

def find_column(df: pd.DataFrame, candidates, required=True):
    """Find the first matching column name, case-insensitive."""
    lower_map = {str(c).lower(): c for c in df.columns}

    for candidate in candidates:
        if candidate in df.columns:
            return candidate

        candidate_lower = candidate.lower()
        if candidate_lower in lower_map:
            return lower_map[candidate_lower]

    if required:
        raise KeyError(
            f"Could not find any of these columns: {candidates}\n"
            f"Available columns: {list(df.columns)}"
        )

    return None


def load_json_if_exists(path: Path):
    if not path.exists():
        return {}

    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def get_targets(metadata):
    targets = metadata.get("targets", {})

    return {
        "completion": float(
            targets.get("job_completion_rate_min", 0.98)
        ),
        "throughput": float(
            targets.get("throughput_jobs_per_step_min", 20.0)
        ),
        "aori": float(
            targets.get("mean_aori_max", 1.8)
        ),
        "aosi": float(
            targets.get("mean_aosi_max", 2.5)
        ),
    }


def prepare_dataframe(csv_path: Path):
    df = pd.read_csv(csv_path)

    phase_col = find_column(
        df,
        ["phase", "phase_id", "phase_number"]
    )

    ue_col = find_column(
        df,
        ["ues", "ue_count", "num_ues", "n_ues"]
    )

    sensor_col = find_column(
        df,
        ["sensors", "sensor_count", "num_sensors", "n_sensors"]
    )

    completion_col = find_column(
        df,
        [
            "completion",
            "job_completion_rate",
            "completion_rate",
        ],
    )

    throughput_col = find_column(
        df,
        [
            "throughput",
            "throughput_jobs_per_step",
        ],
    )

    aori_col = find_column(
        df,
        [
            "aori",
            "mean_aori",
            "mean_aori_steps",
        ],
    )

    aosi_col = find_column(
        df,
        [
            "aosi",
            "mean_aosi",
            "mean_aosi_steps",
        ],
    )

    rho_c_col = find_column(
        df,
        ["rho_C", "rho_c", "mean_rho_C", "mean_rho_c"],
        required=False,
    )

    rho_p_col = find_column(
        df,
        ["rho_P", "rho_p", "mean_rho_P", "mean_rho_p"],
        required=False,
    )

    ue_tx_col = find_column(
        df,
        [
            "ue_tx",
            "ue_tx_queue",
            "mean_ue_tx",
            "mean_ue_tx_queue",
        ],
        required=False,
    )

    sensor_tx_col = find_column(
        df,
        [
            "sensor_tx",
            "sensor_tx_queue",
            "mean_sensor_tx",
            "mean_sensor_tx_queue",
        ],
        required=False,
    )

    ue_mec_col = find_column(
        df,
        [
            "ue_mec",
            "ue_mec_queue",
            "mean_ue_mec",
            "mean_ue_mec_queue",
        ],
        required=False,
    )

    sensor_mec_col = find_column(
        df,
        [
            "sensor_mec",
            "sensor_mec_queue",
            "mean_sensor_mec",
            "mean_sensor_mec_queue",
        ],
        required=False,
    )

    mapping = {
        "phase": phase_col,
        "ues": ue_col,
        "sensors": sensor_col,
        "completion": completion_col,
        "throughput": throughput_col,
        "aori": aori_col,
        "aosi": aosi_col,
        "rho_c": rho_c_col,
        "rho_p": rho_p_col,
        "ue_tx": ue_tx_col,
        "sensor_tx": sensor_tx_col,
        "ue_mec": ue_mec_col,
        "sensor_mec": sensor_mec_col,
    }

    return df, mapping


def build_load_labels(df, cols):
    """
    X-axis labels:

    P1
    58UE/36S

    P2
    39UE/23S
    """

    labels = []

    for phase, ues, sensors in zip(
        df[cols["phase"]],
        df[cols["ues"]],
        df[cols["sensors"]],
    ):
        labels.append(
            f"P{int(phase)}\n{int(ues)}UE/{int(sensors)}S"
        )

    return labels


def apply_load_axis(ax, x, labels):
    ax.set_xticks(x)

    ax.set_xticklabels(
        labels,
        rotation=45,
        ha="right",
        fontsize=8,
    )

    ax.set_xlabel("Dynamic network load")
    ax.grid(True, alpha=0.25)


def add_point_labels(
    ax,
    x,
    values,
    decimals=2,
    y_offset=7,
    fontsize=7.5,
):
    """
    Add the numerical value above each plotted point.

    Example:
        1.11
          ●
    """

    for xi, value in zip(x, values):

        if pd.isna(value):
            continue

        ax.annotate(
            f"{float(value):.{decimals}f}",
            xy=(xi, value),
            xytext=(0, y_offset),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=fontsize,
            clip_on=False,
        )


def save_figure(fig, path):
    fig.tight_layout()

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Saved: {path}")


# ============================================================
# Plot 1 — Dynamic load
# ============================================================

def plot_dynamic_load(
    df,
    cols,
    labels,
    out_dir,
    max_devices=None,
):
    x = np.arange(len(df))

    ues = df[cols["ues"]].to_numpy()
    sensors = df[cols["sensors"]].to_numpy()
    total = ues + sensors

    fig, ax = plt.subplots(
        figsize=(16, 7)
    )

    ax.plot(
        x,
        ues,
        marker="o",
        label="UEs",
    )

    ax.plot(
        x,
        sensors,
        marker="o",
        label="Sensors",
    )

    ax.plot(
        x,
        total,
        marker="o",
        label="Total devices",
    )

    if max_devices is not None:
        ax.axhline(
            max_devices,
            linestyle="--",
            label=f"Maximum total = {max_devices}",
        )

    ax.set_title(
        "Dynamic UE / sensor loads"
    )

    ax.set_ylabel(
        "Number of active devices"
    )

    apply_load_axis(
        ax,
        x,
        labels,
    )

    ax.legend()

    save_figure(
        fig,
        out_dir / "01_dynamic_load.png",
    )


# ============================================================
# Plot 2 — Four KPI panels
# ============================================================

def plot_kpis(
    df,
    cols,
    labels,
    targets,
    out_dir,
):
    x = np.arange(len(df))

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(21, 12),
    )

    fig.suptitle(
        "KPI results with fixed load-aware scheduling",
        fontsize=16,
    )

    # ========================================================
    # Completion
    # ========================================================

    ax = axes[0, 0]

    completion = (
        df[cols["completion"]]
        .astype(float)
        .to_numpy()
    )

    ax.plot(
        x,
        completion,
        marker="o",
        label="Completion",
    )

    add_point_labels(
        ax,
        x,
        completion,
        decimals=4,
        y_offset=8,
    )

    ax.axhline(
        targets["completion"],
        linestyle="--",
        label=(
            f"Target >= "
            f"{targets['completion']}"
        ),
    )

    ax.set_title("Completion")
    ax.set_ylabel("Completion rate")

    apply_load_axis(
        ax,
        x,
        labels,
    )

    # Extra vertical room for point labels
    ax.margins(y=0.15)

    ax.legend()

    # ========================================================
    # Throughput
    # ========================================================

    ax = axes[0, 1]

    throughput = (
        df[cols["throughput"]]
        .astype(float)
        .to_numpy()
    )

    ax.plot(
        x,
        throughput,
        marker="o",
        label="Throughput",
    )

    add_point_labels(
        ax,
        x,
        throughput,
        decimals=2,
        y_offset=8,
    )

    ax.axhline(
        targets["throughput"],
        linestyle="--",
        label=(
            f"Target >= "
            f"{targets['throughput']}"
        ),
    )

    ax.set_title(
        "Throughput (jobs/step)"
    )

    ax.set_ylabel(
        "Jobs / step"
    )

    apply_load_axis(
        ax,
        x,
        labels,
    )

    ax.margins(y=0.15)

    ax.legend()

    # ========================================================
    # AoRI
    # ========================================================

    ax = axes[1, 0]

    aori = (
        df[cols["aori"]]
        .astype(float)
        .to_numpy()
    )

    ax.plot(
        x,
        aori,
        marker="o",
        label="Mean AoRI",
    )

    add_point_labels(
        ax,
        x,
        aori,
        decimals=2,
        y_offset=8,
    )

    ax.axhline(
        targets["aori"],
        linestyle="--",
        label=(
            f"Target <= "
            f"{targets['aori']}"
        ),
    )

    ax.set_title(
        "Mean AoRI (steps)"
    )

    ax.set_ylabel(
        "AoRI (steps)"
    )

    apply_load_axis(
        ax,
        x,
        labels,
    )

    ax.margins(y=0.15)

    ax.legend()

    # ========================================================
    # AoSI
    # ========================================================

    ax = axes[1, 1]

    aosi = (
        df[cols["aosi"]]
        .astype(float)
        .to_numpy()
    )

    ax.plot(
        x,
        aosi,
        marker="o",
        label="Mean AoSI",
    )

    add_point_labels(
        ax,
        x,
        aosi,
        decimals=2,
        y_offset=8,
    )

    ax.axhline(
        targets["aosi"],
        linestyle="--",
        label=(
            f"Target <= "
            f"{targets['aosi']}"
        ),
    )

    ax.set_title(
        "Mean AoSI (steps)"
    )

    ax.set_ylabel(
        "AoSI (steps)"
    )

    apply_load_axis(
        ax,
        x,
        labels,
    )

    ax.margins(y=0.15)

    ax.legend()

    save_figure(
        fig,
        out_dir / "02_dynamic_kpis.png",
    )


# ============================================================
# Plot 3 — Normalized KPI compliance
# ============================================================

def plot_normalized_kpis(
    df,
    cols,
    labels,
    targets,
    out_dir,
):
    x = np.arange(len(df))

    completion = (
        df[cols["completion"]]
        .astype(float)
        .to_numpy()
    )

    throughput = (
        df[cols["throughput"]]
        .astype(float)
        .to_numpy()
    )

    aori = (
        df[cols["aori"]]
        .astype(float)
        .to_numpy()
    )

    aosi = (
        df[cols["aosi"]]
        .astype(float)
        .to_numpy()
    )

    # Everything <= 1 means acceptable.
    #
    # Minimum KPI:
    # target / measured
    #
    # Maximum KPI:
    # measured / target

    completion_ratio = (
        targets["completion"]
        / np.maximum(completion, 1e-12)
    )

    throughput_ratio = (
        targets["throughput"]
        / np.maximum(throughput, 1e-12)
    )

    aori_ratio = (
        aori / targets["aori"]
    )

    aosi_ratio = (
        aosi / targets["aosi"]
    )

    fig, ax = plt.subplots(
        figsize=(18, 8)
    )

    ax.plot(
        x,
        completion_ratio,
        marker="o",
        label="Completion",
    )

    ax.plot(
        x,
        throughput_ratio,
        marker="o",
        label="Throughput",
    )

    ax.plot(
        x,
        aori_ratio,
        marker="o",
        label="AoRI",
    )

    ax.plot(
        x,
        aosi_ratio,
        marker="o",
        label="AoSI",
    )

    ax.axhline(
        1.0,
        linestyle="--",
        label="Intent boundary",
    )

    ax.axhspan(
        0,
        1.0,
        alpha=0.08,
    )

    ax.set_title(
        "Normalized KPI compliance — "
        "accepted region at or below 1.0"
    )

    ax.set_ylabel(
        "KPI / threshold ratio"
    )

    apply_load_axis(
        ax,
        x,
        labels,
    )

    ax.legend(
        ncol=5
    )

    save_figure(
        fig,
        out_dir
        / "03_normalized_kpi_compliance.png",
    )


# ============================================================
# Plot 4 — PPO rho_C / rho_P
# ============================================================

def plot_ppo_splits(
    df,
    cols,
    labels,
    out_dir,
):
    if (
        cols["rho_c"] is None
        or cols["rho_p"] is None
    ):
        print(
            "Skipping PPO resource plot: "
            "rho_C / rho_P columns were not found."
        )
        return

    x = np.arange(len(df))

    rho_c = (
        df[cols["rho_c"]]
        .astype(float)
        .to_numpy()
    )

    rho_p = (
        df[cols["rho_p"]]
        .astype(float)
        .to_numpy()
    )

    fig, ax = plt.subplots(
        figsize=(17, 7)
    )

    ax.plot(
        x,
        rho_c,
        marker="o",
        label="rho_C: UE radio share",
    )

    ax.plot(
        x,
        rho_p,
        marker="o",
        label="rho_P: UE MEC share",
    )

    ax.set_title(
        "Original PPO class-level resource decisions"
    )

    ax.set_ylabel(
        "Mean PPO class share"
    )

    ax.set_ylim(
        0,
        1,
    )

    apply_load_axis(
        ax,
        x,
        labels,
    )

    ax.legend()

    save_figure(
        fig,
        out_dir
        / "04_ppo_resource_actions.png",
    )


# ============================================================
# Plot 5 — Queue backlog
# ============================================================

def plot_queues(
    df,
    cols,
    labels,
    out_dir,
):
    required = [
        "ue_tx",
        "sensor_tx",
        "ue_mec",
        "sensor_mec",
    ]

    if any(
        cols[name] is None
        for name in required
    ):
        print(
            "Skipping queue backlog plot: "
            "some queue columns were not found."
        )
        return

    x = np.arange(len(df))

    fig, ax = plt.subplots(
        figsize=(17, 7)
    )

    ax.plot(
        x,
        df[cols["ue_tx"]],
        marker="o",
        label="UE TX",
    )

    ax.plot(
        x,
        df[cols["sensor_tx"]],
        marker="o",
        label="Sensor TX",
    )

    ax.plot(
        x,
        df[cols["ue_mec"]],
        marker="o",
        label="UE MEC",
    )

    ax.plot(
        x,
        df[cols["sensor_mec"]],
        marker="o",
        label="Sensor MEC",
    )

    ax.set_title(
        "Queue backlog by network load"
    )

    ax.set_ylabel(
        "Mean pending jobs"
    )

    apply_load_axis(
        ax,
        x,
        labels,
    )

    ax.legend(
        ncol=4
    )

    save_figure(
        fig,
        out_dir
        / "05_queue_backlog.png",
    )


# ============================================================
# Plot 6 — Per-phase pass/fail
# ============================================================

def plot_pass_fail(
    df,
    cols,
    labels,
    targets,
    out_dir,
):
    completion = (
        df[cols["completion"]]
        .astype(float)
        .to_numpy()
    )

    throughput = (
        df[cols["throughput"]]
        .astype(float)
        .to_numpy()
    )

    aori = (
        df[cols["aori"]]
        .astype(float)
        .to_numpy()
    )

    aosi = (
        df[cols["aosi"]]
        .astype(float)
        .to_numpy()
    )

    passed = (
        (
            completion
            >= targets["completion"]
        )
        &
        (
            throughput
            >= targets["throughput"]
        )
        &
        (
            aori
            <= targets["aori"]
        )
        &
        (
            aosi
            <= targets["aosi"]
        )
    )

    x = np.arange(len(df))

    fig, ax = plt.subplots(
        figsize=(17, 6)
    )

    values = passed.astype(int)

    bars = ax.bar(
        x,
        values,
    )

    for bar, is_pass in zip(
        bars,
        passed,
    ):
        ax.text(
            bar.get_x()
            + bar.get_width() / 2,
            0.5,
            "PASS"
            if is_pass
            else "FAIL",
            ha="center",
            va="center",
            rotation=90,
            fontsize=9,
        )

    ax.set_ylim(
        0,
        1.1,
    )

    ax.set_yticks(
        [0, 1]
    )

    ax.set_yticklabels(
        ["FAIL", "PASS"]
    )

    ax.set_title(
        f"Intent result by load — "
        f"{int(passed.sum())}/"
        f"{len(passed)} phases pass"
    )

    apply_load_axis(
        ax,
        x,
        labels,
    )

    save_figure(
        fig,
        out_dir
        / "06_pass_fail_by_load.png",
    )


# ============================================================
# Optional baseline comparison
# ============================================================

def plot_baseline_comparison(
    proposed_df,
    proposed_cols,
    baseline_df,
    baseline_cols,
    labels,
    targets,
    out_dir,
):
    if (
        len(proposed_df)
        != len(baseline_df)
    ):
        print(
            "Skipping baseline comparison: "
            "baseline and proposed runs "
            "have different phase counts."
        )
        return

    x = np.arange(
        len(proposed_df)
    )

    metric_info = [
        (
            "completion",
            "Completion",
            targets["completion"],
            "min",
            4,
        ),
        (
            "throughput",
            "Throughput (jobs/step)",
            targets["throughput"],
            "min",
            2,
        ),
        (
            "aori",
            "Mean AoRI (steps)",
            targets["aori"],
            "max",
            2,
        ),
        (
            "aosi",
            "Mean AoSI (steps)",
            targets["aosi"],
            "max",
            2,
        ),
    ]

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(21, 12),
    )

    fig.suptitle(
        "Original scheduling vs "
        "load-aware scheduling",
        fontsize=16,
    )

    for ax, (
        key,
        title,
        target,
        direction,
        decimals,
    ) in zip(
        axes.flat,
        metric_info,
    ):

        baseline_values = (
            baseline_df[
                baseline_cols[key]
            ]
            .astype(float)
            .to_numpy()
        )

        proposed_values = (
            proposed_df[
                proposed_cols[key]
            ]
            .astype(float)
            .to_numpy()
        )

        ax.plot(
            x,
            baseline_values,
            marker="o",
            label="Baseline",
        )

        ax.plot(
            x,
            proposed_values,
            marker="o",
            label="Load-aware",
        )

        ax.axhline(
            target,
            linestyle="--",
            label=(
                f"Target >= {target}"
                if direction == "min"
                else
                f"Target <= {target}"
            ),
        )

        ax.set_title(
            title
        )

        apply_load_axis(
            ax,
            x,
            labels,
        )

        ax.margins(
            y=0.15
        )

        ax.legend()

    save_figure(
        fig,
        out_dir
        / "07_baseline_vs_loadaware_kpis.png",
    )

    # ========================================================
    # Queue comparison
    # ========================================================

    queue_keys = [
        (
            "ue_tx",
            "UE TX",
        ),
        (
            "sensor_tx",
            "Sensor TX",
        ),
        (
            "ue_mec",
            "UE MEC",
        ),
        (
            "sensor_mec",
            "Sensor MEC",
        ),
    ]

    if any(
        proposed_cols[key] is None
        or baseline_cols[key] is None
        for key, _ in queue_keys
    ):
        print(
            "Skipping baseline queue comparison: "
            "queue columns missing."
        )
        return

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(20, 12),
    )

    fig.suptitle(
        "Queue backlog: original vs "
        "load-aware scheduling",
        fontsize=16,
    )

    for ax, (
        key,
        title,
    ) in zip(
        axes.flat,
        queue_keys,
    ):
        ax.plot(
            x,
            baseline_df[
                baseline_cols[key]
            ],
            marker="o",
            label="Baseline",
        )

        ax.plot(
            x,
            proposed_df[
                proposed_cols[key]
            ],
            marker="o",
            label="Load-aware",
        )

        ax.set_title(
            title
        )

        ax.set_ylabel(
            "Mean pending jobs"
        )

        apply_load_axis(
            ax,
            x,
            labels,
        )

        ax.legend()

    save_figure(
        fig,
        out_dir
        / "08_baseline_vs_loadaware_queues.png",
    )


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Create report-quality plots for "
            "MetaLore load-aware scheduler experiments."
        )
    )

    parser.add_argument(
        "--run-dir",
        required=True,
        help=(
            "Path to the load-aware run directory."
        ),
    )

    parser.add_argument(
        "--baseline-run-dir",
        default=None,
        help=(
            "Optional path to a baseline "
            "resource_fair/fifo run directory."
        ),
    )

    parser.add_argument(
        "--out-dir",
        default=None,
        help=(
            "Optional output directory. "
            "Default: <run-dir>/report_plots"
        ),
    )

    args = parser.parse_args()

    run_dir = Path(
        args.run_dir
    )

    phase_csv = (
        run_dir
        / "phase_summary.csv"
    )

    if not phase_csv.exists():
        raise FileNotFoundError(
            f"Cannot find:\n"
            f"{phase_csv}"
        )

    metadata_path = (
        run_dir
        / "run_metadata.json"
    )

    metadata = (
        load_json_if_exists(
            metadata_path
        )
    )

    targets = (
        get_targets(
            metadata
        )
    )

    df, cols = (
        prepare_dataframe(
            phase_csv
        )
    )

    # Sort explicitly by phase
    df = (
        df
        .sort_values(
            cols["phase"]
        )
        .reset_index(
            drop=True
        )
    )

    labels = (
        build_load_labels(
            df,
            cols,
        )
    )

    if args.out_dir:
        out_dir = Path(
            args.out_dir
        )
    else:
        out_dir = (
            run_dir
            / "report_plots"
        )

    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    max_devices = (
        metadata
        .get(
            "dynamic",
            {},
        )
        .get(
            "max_total_devices"
        )
    )

    print()
    print(
        "=== METALORE REPORT PLOTS ==="
    )

    print(
        f"Run: {run_dir}"
    )

    print(
        f"Phases: {len(df)}"
    )

    print(
        f"Output: {out_dir}"
    )

    print()

    plot_dynamic_load(
        df,
        cols,
        labels,
        out_dir,
        max_devices=max_devices,
    )

    plot_kpis(
        df,
        cols,
        labels,
        targets,
        out_dir,
    )

    plot_normalized_kpis(
        df,
        cols,
        labels,
        targets,
        out_dir,
    )

    plot_ppo_splits(
        df,
        cols,
        labels,
        out_dir,
    )

    plot_queues(
        df,
        cols,
        labels,
        out_dir,
    )

    plot_pass_fail(
        df,
        cols,
        labels,
        targets,
        out_dir,
    )

    # ========================================================
    # Optional baseline comparison
    # ========================================================

    if args.baseline_run_dir:

        baseline_dir = Path(
            args.baseline_run_dir
        )

        baseline_csv = (
            baseline_dir
            / "phase_summary.csv"
        )

        if not baseline_csv.exists():
            raise FileNotFoundError(
                f"Cannot find baseline CSV:\n"
                f"{baseline_csv}"
            )

        baseline_df, baseline_cols = (
            prepare_dataframe(
                baseline_csv
            )
        )

        baseline_df = (
            baseline_df
            .sort_values(
                baseline_cols["phase"]
            )
            .reset_index(
                drop=True
            )
        )

        plot_baseline_comparison(
            df,
            cols,
            baseline_df,
            baseline_cols,
            labels,
            targets,
            out_dir,
        )

    print()
    print("Finished.")

    print(
        f"Plots saved in:\n"
        f"{out_dir}"
    )


if __name__ == "__main__":
    main()
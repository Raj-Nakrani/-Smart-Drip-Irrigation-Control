"""
Execute Mean-to-Max Soil Moisture Irrigation Replay Simulation & Generate All Evaluation Figures.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.irrigation import HistoricalIrrigationSimulator


def generate_figures(
    raw_df: pd.DataFrame,
    timeline_df: pd.DataFrame,
    events_df: pd.DataFrame,
    episodes_df: pd.DataFrame,
    summary: dict,
    figures_dir: Path,
) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)
    mean_th = summary["mean_threshold"]
    max_th = summary["max_threshold"]

    valid_mask = timeline_df["is_valid"].astype(bool)
    valid_sm = timeline_df.loc[valid_mask, "soil_moisture"].astype(float)
    invalid_mask = ~valid_mask

    # 1. Soil moisture distribution (valid vs invalid synthetic spike)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.hist(valid_sm, bins=40, color="#1976D2", alpha=0.85, edgecolor="white")
    ax1.axvline(mean_th, color="#E65100", linestyle="--", lw=2.2, label=f"Mean Threshold M = {mean_th:.2f}%")
    ax1.axvline(max_th, color="#2E7D32", linestyle="--", lw=2.2, label=f"Max Threshold X = {max_th:.2f}%")
    ax1.set_title("Valid Soil_Moisture Distribution (N = {:,})".format(len(valid_sm)), fontweight="bold")
    ax1.set_xlabel("Soil Moisture (VWC %)")
    ax1.set_ylabel("Record Count")
    ax1.legend()
    ax1.grid(True, alpha=0.25)

    all_sm = raw_df["Soil_Moisture"].astype(float)
    ax2.hist(all_sm, bins=40, color="#546E7A", alpha=0.85, edgecolor="white")
    ax2.axvline(91.109284, color="#C62828", linestyle=":", lw=2.2, label="Disconnected Artifact (91.11%, N=1,751)")
    ax2.set_title("Unfiltered Raw Soil_Moisture (All N = {:,})".format(len(all_sm)), fontweight="bold")
    ax2.set_xlabel("Soil Moisture (VWC %)")
    ax2.set_ylabel("Record Count")
    ax2.legend()
    ax2.grid(True, alpha=0.25)
    plt.tight_layout()
    fig.savefig(figures_dir / "01_soil_moisture_distribution.png", dpi=200)
    plt.close(fig)

    # 2. Chronological soil moisture trend with Mean & Max thresholds
    fig, ax = plt.subplots(figsize=(15, 5.5))
    ax.plot(
        timeline_df.loc[valid_mask, "timestamp"],
        valid_sm,
        color="#1565C0",
        lw=1.1,
        label="Valid Soil_Moisture (VWC %)",
    )
    ax.axhline(mean_th, color="#E65100", linestyle="--", lw=2.0, label=f"Mean Threshold M = {mean_th:.2f}% (PUMP ON <= M)")
    ax.axhline(max_th, color="#2E7D32", linestyle="--", lw=2.0, label=f"Max Threshold X = {max_th:.2f}% (PUMP OFF >= X)")
    ax.set_title("Chronological Soil Moisture Trend (March - September 2023)", fontweight="bold")
    ax.set_xlabel("DateTime")
    ax.set_ylabel("Soil Moisture (VWC %)")
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.25)
    plt.tight_layout()
    fig.savefig(figures_dir / "02_soil_moisture_chronological_trend.png", dpi=200)
    plt.close(fig)

    # 3. Pump ON/OFF timeline overlaid on Soil Moisture
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 7.5), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    ax1.plot(timeline_df.loc[valid_mask, "timestamp"], valid_sm, color="#1565C0", lw=1.0, label="Valid Soil_Moisture")
    ax1.axhline(mean_th, color="#E65100", linestyle="--", lw=1.8, label=f"Mean Threshold ({mean_th:.2f}%)")
    ax1.axhline(max_th, color="#2E7D32", linestyle="--", lw=1.8, label=f"Max Threshold ({max_th:.2f}%)")
    ax1.set_ylabel("Soil Moisture (VWC %)", fontweight="bold")
    ax1.set_title("Mean-to-Max Hysteresis Controller Replay & Pump Timeline", fontweight="bold")
    ax1.legend(loc="upper left")
    ax1.grid(True, alpha=0.25)

    pump_binary = (timeline_df["pump_state"] == "ON").astype(int)
    ax2.step(timeline_df["timestamp"], pump_binary, where="post", color="#00897B", lw=1.8, label="Simulated Pump (1=ON, 0=OFF)")
    ax2.fill_between(timeline_df["timestamp"], pump_binary, step="post", color="#00897B", alpha=0.22)
    fault_ts = timeline_df.loc[invalid_mask, "timestamp"]
    if len(fault_ts) > 0:
        ax2.scatter(fault_ts, np.zeros(len(fault_ts)) + 0.04, color="#C62828", marker="|", s=45, label="SENSOR_FAULT (Forced OFF)")
    ax2.set_yticks([0, 1])
    ax2.set_yticklabels(["OFF", "ON"])
    ax2.set_ylabel("Pump State", fontweight="bold")
    ax2.set_xlabel("DateTime", fontweight="bold")
    ax2.legend(loc="upper right")
    ax2.grid(True, alpha=0.25)
    plt.tight_layout()
    fig.savefig(figures_dir / "03_pump_on_off_timeline.png", dpi=200)
    plt.close(fig)

    # 4. Irrigation event frequency (transitions by month)
    fig, ax = plt.subplots(figsize=(10, 5))
    if not events_df.empty:
        ev = events_df.copy()
        ev["month"] = pd.to_datetime(ev["timestamp"]).dt.to_period("M").astype(str)
        counts = ev.groupby(["month", "event_type"]).size().unstack(fill_value=0)
        counts.plot(kind="bar", ax=ax, color={"PUMP_ON": "#00897B", "PUMP_OFF": "#E65100"}, width=0.6)
    ax.set_title("Monthly Pump State Transition Event Frequency", fontweight="bold")
    ax.set_xlabel("Month")
    ax.set_ylabel("Transition Count")
    ax.tick_params(axis="x", rotation=0)
    ax.grid(True, alpha=0.25, axis="y")
    plt.tight_layout()
    fig.savefig(figures_dir / "04_irrigation_event_frequency.png", dpi=200)
    plt.close(fig)

    # 5. Irrigation duration analysis
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    if not episodes_df.empty:
        ep_labels = [f"Ep {int(e)}\n({str(s)[:10]})" for e, s in zip(episodes_df["episode_id"], episodes_df["start_time"])]
        obs_hrs = episodes_df["observed_active_minutes"] / 60.0
        ax1.bar(ep_labels, obs_hrs, color="#1976D2", width=0.55)
        for i, v in enumerate(obs_hrs):
            ax1.text(i, v + max(obs_hrs) * 0.02, f"{v:.1f}h", ha="center", fontsize=8.5, fontweight="bold")
        ax1.set_title("Observed Telemetry Active Duration per Episode", fontweight="bold")
        ax1.set_ylabel("Hours (Capped Outage Gaps)")
        ax1.tick_params(axis="x", rotation=20)
        ax1.grid(True, alpha=0.25, axis="y")

        ax2.plot(
            timeline_df["timestamp"],
            timeline_df["cumulative_observed_active_minutes"] / 60.0,
            color="#00897B",
            lw=2.0,
        )
        ax2.set_title("Cumulative Simulated Irrigation Duration Over Season", fontweight="bold")
        ax2.set_xlabel("DateTime")
        ax2.set_ylabel("Cumulative Active Hours")
        ax2.grid(True, alpha=0.25)
    plt.tight_layout()
    fig.savefig(figures_dir / "05_irrigation_duration_analysis.png", dpi=200)
    plt.close(fig)

    # 6. Valid vs Invalid sensor records
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [1, 2]})
    counts = [int(valid_mask.sum()), int(invalid_mask.sum())]
    ax1.bar(["Valid\n(Sensor > 0)", "Invalid\n(Disconnected / 91.11%)"], counts, color=["#2E7D32", "#C62828"], width=0.5)
    for i, v in enumerate(counts):
        ax1.text(i, v + 80, f"{v:,}\n({100*v/len(timeline_df):.1f}%)", ha="center", fontweight="bold")
    ax1.set_title("Valid vs Invalid Sensor Records", fontweight="bold")
    ax1.set_ylabel("Number of Observations")
    ax1.grid(True, alpha=0.25, axis="y")

    tl_month = timeline_df.copy()
    tl_month["month"] = pd.to_datetime(tl_month["timestamp"]).dt.to_period("M").astype(str)
    m_tab = tl_month.groupby(["month", "is_valid"]).size().unstack(fill_value=0)
    m_tab.columns = ["Invalid (Fault)" if c is False else "Valid" for c in m_tab.columns]
    m_tab.plot(kind="bar", stacked=True, ax=ax2, color={"Valid": "#2E7D32", "Invalid (Fault)": "#C62828"})
    ax2.set_title("Monthly Sensor Health Breakdown", fontweight="bold")
    ax2.set_xlabel("Month")
    ax2.set_ylabel("Records")
    ax2.tick_params(axis="x", rotation=0)
    ax2.grid(True, alpha=0.25, axis="y")
    plt.tight_layout()
    fig.savefig(figures_dir / "06_valid_vs_invalid_sensor_records.png", dpi=200)
    plt.close(fig)

    # 7. Zoomed August transition window showing Maximum Threshold PUMP OFF
    fig, ax = plt.subplots(figsize=(14, 5))
    aug_mask = (timeline_df["timestamp"] >= "2023-08-01") & (timeline_df["timestamp"] <= "2023-08-12") & valid_mask
    aug_df = timeline_df.loc[aug_mask]
    if not aug_df.empty:
        ax.plot(aug_df["timestamp"], aug_df["soil_moisture"], color="#1565C0", lw=1.6, label="Soil Moisture S(t)")
        ax.axhline(mean_th, color="#E65100", linestyle="--", lw=2.0, label=f"Mean Threshold M = {mean_th:.2f}%")
        ax.axhline(max_th, color="#2E7D32", linestyle="--", lw=2.0, label=f"Max Threshold X = {max_th:.2f}%")
        on_pts = aug_df[aug_df["pump_state"] == "ON"]
        off_pts = aug_df[aug_df["pump_state"] == "OFF"]
        ax.scatter(on_pts["timestamp"], on_pts["soil_moisture"], color="#00897B", s=16, label="Pump State = ON", zorder=5)
        ax.scatter(off_pts["timestamp"], off_pts["soil_moisture"], color="#C62828", s=22, label="Pump State = OFF", zorder=6)
        ax.set_title(
            f"Hysteresis Window Example (Aug 1-12, 2023): ON at Mean -> OFF at Max ({max_th:.2f}%)",
            fontweight="bold",
        )
        ax.set_xlabel("DateTime")
        ax.set_ylabel("Soil Moisture (VWC %)")
        ax.legend(loc="upper left")
        ax.grid(True, alpha=0.25)
    plt.tight_layout()
    fig.savefig(figures_dir / "07_thresholds_and_pump_state_comparison.png", dpi=200)
    plt.close(fig)


def main() -> None:
    cfg_path = PROJECT_ROOT / "config" / "irrigation_config.yaml"
    sim = HistoricalIrrigationSimulator.from_yaml(
        cfg_path,
        log_dir=PROJECT_ROOT / "results" / "irrigation" / "logs",
    )
    csv_path = (PROJECT_ROOT / sim.config["irrigation"]["simulation_settings"]["dataset_csv"]).resolve()
    raw_df = sim.load_and_sort_dataset(csv_path)

    timeline_df, events_df, episodes_df, summary = sim.run_replay(
        raw_df,
        save_outputs=True,
        project_root=PROJECT_ROOT,
    )

    figures_dir = PROJECT_ROOT / sim.config["paths"]["figures_dir"]
    generate_figures(raw_df, timeline_df, events_df, episodes_df, summary, figures_dir)

    print("\n=== MEAN-TO-MAX SIMULATION SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print("\n=== COMPLETED IRRIGATION EPISODES ===")
    print(episodes_df.to_string(index=False))


if __name__ == "__main__":
    main()

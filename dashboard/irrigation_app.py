"""
Unified Streamlit Web Application:
1. Smart Irrigation (Mean-to-Maximum Soil Moisture Automatic Drip Control)
2. AI Disease Detection (Fine-Tuned Hugging Face MobileNetV2 Jamun Leaf Classifier)

IMPORTANT:
- Smart Irrigation uses historical sensor data (hybrid_17_vwc_inf_zero.csv) and software-based
  pump simulation. No live IoT sensors, ESP32, or physical pumps are connected.
- Both modules operate strictly independently: disease predictions NEVER alter irrigation logic.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.disease_detection import render_disease_detection_page
from src.irrigation import (
    HistoricalIrrigationSimulator,
    MeanMaxIrrigationController,
    PumpSimulator,
    PumpState,
    SensorValidator,
    load_irrigation_config,
)

st.set_page_config(
    page_title="Jamun Smart Irrigation & AI Disease Detection",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def load_config_and_data():
    cfg_path = PROJECT_ROOT / "config" / "irrigation_config.yaml"
    cfg = load_irrigation_config(cfg_path)
    csv_path = (PROJECT_ROOT / cfg["irrigation"]["simulation_settings"]["dataset_csv"]).resolve()
    sim = HistoricalIrrigationSimulator(cfg)
    raw_df = sim.load_and_sort_dataset(csv_path)
    stats = sim.compute_dataset_statistics(raw_df)
    return cfg, raw_df, stats


@st.cache_data
def get_full_replay(_cfg: dict, _raw_df: pd.DataFrame, flow_rate: float | None):
    sim = HistoricalIrrigationSimulator(_cfg, flow_rate_lph_override=flow_rate)
    timeline_df, events_df, episodes_df, summary = sim.run_replay(_raw_df, save_outputs=False)
    return timeline_df, events_df, episodes_df, summary


def render_smart_irrigation_page() -> None:
    """Render the existing Mean-to-Maximum Smart Drip Irrigation dashboard unchanged."""
    cfg, raw_df, stats = load_config_and_data()
    irrig_cfg = cfg["irrigation"]

    mean_th = float(irrig_cfg["mean_threshold"])
    max_th = float(irrig_cfg["max_threshold"])

    # Sidebar settings
    st.sidebar.title("💧 Irrigation Controls")
    st.sidebar.info(
        "**SIMULATION MODE ACTIVE**\n\n"
        "Running on historical CSV replay (`hybrid_17_vwc_inf_zero.csv`) and software `PumpSimulator`. "
        "No physical ESP32 or pump is connected."
    )

    flow_enabled = st.sidebar.checkbox("Configure Emitter Flow Rate (Optional)", value=False)
    flow_rate_lph = None
    if flow_enabled:
        flow_rate_lph = st.sidebar.number_input(
            "Total Emitter Flow Rate (Liters / Hour)",
            min_value=0.1,
            max_value=500.0,
            value=16.0,
            step=1.0,
        )

    # Initialize session state for step-by-step Historical Simulation (Section E)
    if "sim_idx" not in st.session_state:
        st.session_state.sim_idx = 0
    if "sim_running" not in st.session_state:
        st.session_state.sim_running = False
    if "manual_override" not in st.session_state:
        st.session_state.manual_override = None  # None=Auto, "ON", "OFF"

    timeline_df, events_df, episodes_df, summary = get_full_replay(cfg, raw_df, flow_rate_lph)

    # Replay & Speed controls in Sidebar (Section E & F)
    st.sidebar.markdown("---")
    st.sidebar.subheader("⏯️ Historical Replay (Section E)")
    replay_speed = st.sidebar.selectbox("Replay Speed (records/tick)", [1, 10, 50, 100], index=2)
    c_start, c_pause, c_reset = st.sidebar.columns(3)
    if c_start.button("▶ Start"):
        st.session_state.sim_running = True
    if c_pause.button("⏸ Pause"):
        st.session_state.sim_running = False
    if c_reset.button("⏮ Reset"):
        st.session_state.sim_running = False
        st.session_state.sim_idx = 0

    st.session_state.sim_idx = st.sidebar.slider(
        "Current Record Indicator",
        min_value=0,
        max_value=len(timeline_df) - 1,
        value=st.session_state.sim_idx,
    )

    # Section F: Manual Simulation Control (cannot bypass sensor safety validation)
    st.sidebar.markdown("---")
    st.sidebar.subheader("🕹️ Manual Simulation Control (Section F)")
    manual_choice = st.sidebar.radio(
        "Actuator Mode",
        ["Automatic (Mean-to-Max)", "Manual Pump ON (Demo)", "Manual Pump OFF (Demo)"],
        index=0,
    )
    st.session_state.manual_override = (
        None if manual_choice.startswith("Automatic") else ("ON" if "ON" in manual_choice else "OFF")
    )

    # Current record row
    cur_row = timeline_df.iloc[st.session_state.sim_idx]
    cur_valid = bool(cur_row["is_valid"])
    cur_sm = cur_row["soil_moisture"]

    # Enforce rule: Manual control must NOT bypass sensor safety validation
    effective_pump = cur_row["pump_state"]
    manual_note = None
    if st.session_state.manual_override is not None:
        if not cur_valid:
            effective_pump = "OFF"
            manual_note = "⚠️ Manual ON blocked by sensor safety validator: sensor reading is INVALID (`SENSOR_FAULT`)."
        else:
            effective_pump = st.session_state.manual_override
            manual_note = f"Manual demonstration mode forcing Pump {effective_pump} (sensor valid)."

    effective_valve = "OPEN" if effective_pump == "ON" else "CLOSED"

    # ==================== HEADER ====================
    st.title("🌱 Smart Drip Irrigation Control (Mean-to-Max Soil Moisture)")
    st.caption(
        f"Purely Soil_Moisture-driven hysteresis control: **Pump ON ≤ Mean Threshold ({mean_th:.2f}%)** → "
        f"**Pump OFF ≥ Maximum Threshold ({max_th:.2f}%)** | Historical Dataset Replay & Simulated Actuators"
    )

    if manual_note:
        if not cur_valid:
            st.error(manual_note)
        else:
            st.warning(manual_note)

    # ==================== A. SYSTEM OVERVIEW ====================
    st.header("A. System Overview")
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Mean Threshold (M)", f"{mean_th:.2f}%")
    m2.metric("Maximum Threshold (X)", f"{max_th:.2f}%")
    m3.metric("Current Soil Moisture", f"{cur_sm:.2f}%" if pd.notna(cur_sm) else "N/A")
    m4.metric("Soil Condition", cur_row["soil_condition"])
    m5.metric("Pump Status (Sim)", effective_pump)
    m6.metric("Valve Status (Sim)", effective_valve)

    st.write(
        f"**System Status:** `{cur_row['control_status']}` | **Record:** `{st.session_state.sim_idx + 1:,} / {len(timeline_df):,}` | "
        f"**Timestamp:** `{cur_row['timestamp']}` | **Sensor Valid:** `{cur_valid}`"
    )

    # ==================== B. AUTOMATIC IRRIGATION MONITORING ====================
    st.header("B. Automatic Irrigation Monitoring")
    col_b1, col_b2 = st.columns([2, 1])

    with col_b1:
        start_w = max(0, st.session_state.sim_idx - 200)
        win_df = timeline_df.iloc[start_w : st.session_state.sim_idx + 1]
        win_valid = win_df[win_df["is_valid"]]

        fig_b, ax_b = plt.subplots(figsize=(10, 3.6))
        if not win_valid.empty:
            ax_b.plot(win_valid["timestamp"], win_valid["soil_moisture"], color="#1565C0", lw=1.6, label="Soil Moisture S(t)")
        ax_b.axhline(mean_th, color="#E65100", linestyle="--", lw=1.8, label=f"Mean Threshold M ({mean_th:.2f}%)")
        ax_b.axhline(max_th, color="#2E7D32", linestyle="--", lw=1.8, label=f"Max Threshold X ({max_th:.2f}%)")
        if cur_valid and pd.notna(cur_sm):
            ax_b.scatter([cur_row["timestamp"]], [cur_sm], color="#00897B" if effective_pump == "ON" else "#C62828", s=70, zorder=6)
        ax_b.set_title("Live Replay Window (Last 200 Readings)")
        ax_b.set_ylabel("Soil Moisture (VWC %)")
        ax_b.legend(loc="upper left", fontsize=8)
        ax_b.grid(True, alpha=0.25)
        st.pyplot(fig_b)
        plt.close(fig_b)

    with col_b2:
        st.subheader("Latest Decision Output")
        st.write(f"**Action:** `{cur_row['control_status']}`")
        st.write(f"**Pump Target:** `{effective_pump}` (`Valve: {effective_valve}`)")
        st.write(f"**Validation Code:** `{cur_row['validation_status']}`")
        st.info(f"**Reason:** {cur_row['reason']}")
        st.metric("Valid Records", f"{summary['valid_records']:,}")
        st.metric("Invalid Records (91.11% / Raw=0)", f"{summary['invalid_records']:,}")

    # ==================== C. HISTORICAL SENSOR ANALYSIS ====================
    st.header("C. Historical Sensor Analysis")
    c1, c2 = st.columns(2)

    with c1:
        fig_h, ax_h = plt.subplots(figsize=(7, 4))
        valid_all = timeline_df.loc[timeline_df["is_valid"], "soil_moisture"].astype(float)
        ax_h.hist(valid_all, bins=35, color="#1976D2", alpha=0.85, edgecolor="white")
        ax_h.axvline(mean_th, color="#E65100", linestyle="--", lw=2, label=f"Mean M = {mean_th:.2f}%")
        ax_h.axvline(max_th, color="#2E7D32", linestyle="--", lw=2, label=f"Max X = {max_th:.2f}%")
        ax_h.set_title("Valid Soil Moisture Histogram (N=4,465)")
        ax_h.set_xlabel("Soil Moisture (%)")
        ax_h.set_ylabel("Frequency")
        ax_h.legend()
        ax_h.grid(True, alpha=0.25)
        st.pyplot(fig_h)
        plt.close(fig_h)

    with c2:
        fig_t, (axt1, axt2) = plt.subplots(2, 1, figsize=(8, 4.5), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
        valid_tl = timeline_df[timeline_df["is_valid"]]
        axt1.plot(valid_tl["timestamp"], valid_tl["soil_moisture"], color="#1565C0", lw=0.9)
        axt1.axhline(mean_th, color="#E65100", linestyle="--", lw=1.4, label=f"M={mean_th:.2f}%")
        axt1.axhline(max_th, color="#2E7D32", linestyle="--", lw=1.4, label=f"X={max_th:.2f}%")
        axt1.set_ylabel("VWC %")
        axt1.set_title("Full Season Soil Moisture & Pump Timeline")
        axt1.legend(loc="upper left", fontsize=7.5)
        axt1.grid(True, alpha=0.25)

        p_bin = (timeline_df["pump_state"] == "ON").astype(int)
        axt2.step(timeline_df["timestamp"], p_bin, where="post", color="#00897B", lw=1.3)
        axt2.set_yticks([0, 1])
        axt2.set_yticklabels(["OFF", "ON"])
        axt2.set_ylabel("Pump")
        axt2.grid(True, alpha=0.25)
        st.pyplot(fig_t)
        plt.close(fig_t)

    # ==================== D. IRRIGATION HISTORY ====================
    st.header("D. Irrigation History & Simulated Metrics")
    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Total Pump ON Events", summary["pump_on_events"])
    d2.metric("Total Pump OFF Events", summary["pump_off_events"])
    d3.metric("Observed Active Duration", f"{summary['total_observed_irrigation_hours']:.2f} hrs")
    if summary["estimated_water_liters_simulated"] is not None:
        d4.metric("Simulated Water Consumed", f"{summary['estimated_water_liters_simulated']:,.1f} L")
    else:
        d4.metric("Simulated Water Consumed", "Flow rate not set")

    if not episodes_df.empty:
        st.dataframe(episodes_df, use_container_width=True)
    else:
        st.info("No completed irrigation episodes recorded.")

    # Advance step if auto-replay is running
    if st.session_state.sim_running:
        if st.session_state.sim_idx < len(timeline_df) - 1:
            st.session_state.sim_idx = min(len(timeline_df) - 1, st.session_state.sim_idx + replay_speed)
            time.sleep(0.15)
            st.rerun()
        else:
            st.session_state.sim_running = False


def main() -> None:
    st.sidebar.markdown("### Navigation")
    active_section = st.sidebar.radio(
        "Module Navigation",
        ["Smart Irrigation", "AI Disease Detection"],
        index=0,
        key="app_navigation_section",
        label_visibility="collapsed",
    )
    st.sidebar.markdown("---")

    if active_section == "AI Disease Detection":
        if st.session_state.get("sim_running"):
            st.session_state.sim_running = False
        render_disease_detection_page()
    else:
        render_smart_irrigation_page()


if __name__ == "__main__":
    main()

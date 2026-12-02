# Mean-to-Maximum Soil Moisture Irrigation Evaluation Results

**Dataset:** `hybrid_17_vwc_inf_zero.csv` (`2023-03-15 21:22:03` to `2023-09-20 17:14:44`)  
**Controller:** Stateful Mean-to-Max Hysteresis (`MeanMaxIrrigationController`)  
**Disease Coupling:** None (100% independent of Leaf Spot / Anthracnose / Healthy predictions)

---

## 1. Threshold Definitions & Dataset Audit

| Quantity | Value | Basis / Source |
| :--- | :---: | :--- |
| **Total Historical Records** | `6,216` | Chronological records in `hybrid_17_vwc_inf_zero.csv` |
| **Valid `Soil_Moisture` Records** | `4,465` (`71.8%`) | `Soil_Moisture_Sensor > 0` and finite physical VWC in `[0%, 60%]` |
| **Invalid / Fault Records** | `1,751` (`28.2%`) | `Soil_Moisture_Sensor == 0.0` (mapped to synthetic `91.109284%` artifact) |
| **Negative Humidity Rows** | `15` | Calibration drift (`Ambient_Humidity < 0%`), all overlapping with the 1,751 disconnected rows |
| **Valid Minimum VWC** | `3.88%` (`3.8802%`) | Minimum across 4,465 valid records |
| **Mean Threshold ($M$)** | **`11.69%`** | Configured lower trigger (**PUMP ON** when $S(t) \le M$) |
| **Maximum Threshold ($X$)** | **`23.10%`** | Configured upper target (**PUMP OFF** when $S(t) \ge X$) |
| **Configured Emitter Flow Rate** | `Not Set (null)` | No invented flow rate; optional configurable input in YAML/dashboard |

---

## 2. Historical Replay Simulation Summary

| Metric | Observed Simulation Value | Notes |
| :--- | :---: | :--- |
| **Pump ON Events** | `6` | Genuine `OFF -> ON` transitions |
| **Pump OFF Events** | `6` | All `6` reached Max Threshold `>= 23.10%` (`0` fault-forced stops) |
| **Completed Irrigation Episodes** | `6` | Recorded in `results/irrigation/metrics/irrigation_episodes.csv` |
| **Sensor Fault Forced-OFF Transitions** | `0` | No probe disconnection occurred during an active cycle |
| **Observed Telemetry Active Duration** | `861.84 hours` (`51,710.23 min`) | Outage gaps >120 min capped (`18` gaps capped) |
| **Wall-Clock Episode Span** | `981.41 hours` (`58,884.65 min`) | Sum of raw `(stop_time - start_time)` across the 6 open-loop episodes |
| **Estimated Water Consumption** | `Not Claimed (flow_rate_lph = null)` | Configurable via `config/irrigation_config.yaml` or Streamlit sidebar |

---

## 3. Completed Episode Summary

All `6` completed episodes (all `6` normal threshold-reached stops at `>= 23.10%`) are logged in `results/irrigation/metrics/irrigation_episodes.csv`.

---

## 4. Physical Interpretation of Open-Loop Replay Behavior

Because `hybrid_17_vwc_inf_zero.csv` is an **open-loop historical recording** collected in 2023 without a closed-loop drip pump adding moisture back into the soil, turning the simulated pump ON does not retroactively increase the recorded historical `Soil_Moisture` values in the CSV. Consequently:
1. With the updated `11.69%` Mean Threshold and `23.10%` Maximum Threshold, the stateful controller triggers `PUMP_ON` only on deeper dry events (`<= 11.69%`) and cleanly turns `PUMP_OFF` whenever moisture reaches or exceeds `23.10%` (`6 / 6` normal threshold-reached completions).
2. In real physical closed-loop ESP32 operation, applying water while `Pump = ON` physically raises root-zone moisture up to `23.10%` much sooner, terminating irrigation cycles rapidly without approaching saturation (`40.24%`).

---

## 5. Generated Visualizations & Logs

- Figures (`results/irrigation/figures/`):
  - `01_soil_moisture_distribution.png`
  - `02_soil_moisture_chronological_trend.png`
  - `03_pump_on_off_timeline.png`
  - `04_irrigation_event_frequency.png`
  - `05_irrigation_duration_analysis.png`
  - `06_valid_vs_invalid_sensor_records.png`
  - `07_thresholds_and_pump_state_comparison.png`
- Metrics & Logs:
  - `results/irrigation/metrics/simulation_summary.json`
  - `results/irrigation/metrics/soil_moisture_stats.json`
  - `results/irrigation/metrics/irrigation_episodes.csv`
  - `results/irrigation/metrics/simulation_timeline.csv`
  - `results/irrigation/logs/irrigation_events.csv`
  - `results/irrigation/logs/irrigation_events.log`

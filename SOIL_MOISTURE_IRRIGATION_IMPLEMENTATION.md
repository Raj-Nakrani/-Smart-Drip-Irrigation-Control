# Mean-to-Maximum Soil Moisture Irrigation Implementation Plan

**Project:** Jamun Crop Disease Detection + Automatic Mean-to-Max Drip Irrigation Control  
**Workspace:** `D:\DAU\Minor_Project\Project\`  
**Dataset:** `D:\DAU\Minor_Project\hybrid_17_vwc_inf_zero.csv`  
**Backup Location:** `D:\DAU\Minor_Project\Project\backups\pre_mean_max_irrigation\`

---

## 1. Repository Inspection Findings

### Existing Disease Detection Pipeline (Preserved Untouched)
- **`train_hf_mobilenetv2.py` & `models/hf_mobilenetv2_jamun/`**: Fine-tuned Hugging Face MobileNetV2 classifying `Leaf Spot`, `Anthracnose`, and `Healthy` (**94.16%** test accuracy on 839 test images).
- **`predict.py`**: Standalone inference CLI supporting single images and folders across Keras and Hugging Face models.
- **`src/` (`data_loader.py`, `preprocessing.py`, `feature_engineering.py`, `model.py`, `train.py`, `evaluate.py`, `visualization.py`) & `main.py`**: Research paper reproduction pipeline and sensor baselines (LR, SVM, FFNN, MLP, LSTM, GRU).
- **Notebooks `01`–`06`**: Existing data inspection, EDA, preprocessing, feature engineering, model training, and evaluation notebooks.
- **Policy Enforcement**: Disease predictions (`Anthracnose`, `Leaf Spot`, `Healthy`) remain completely decoupled from irrigation actuation. Irrigation depends **strictly** on validated `Soil_Moisture` and the Mean & Maximum thresholds.

### Dataset Audit (`hybrid_17_vwc_inf_zero.csv`)
- **Total Records:** `6,216` chronological timestamps (`2023-03-15 21:22:03` to `2023-09-20 17:14:44`).
- **Invalid / Disconnected Sensor Records:** `1,751` rows where `Soil_Moisture_Sensor == 0.0` (`INF -> 0` outage replacement), producing a synthetic constant `Soil_Moisture = 91.10928364%`. All `15` rows with `Ambient_Humidity < 0` also fall strictly within these `1,751` disconnected rows.
- **Valid `Soil_Moisture` Observations (`Soil_Moisture_Sensor > 0`):** `4,465` rows.
  - **Minimum:** `3.8802%`
  - **25th Percentile:** `11.7427%`
  - **Median (50%):** `14.8351%`
  - **Arithmetic Mean ($M$):** **`17.781529%`** (`17.78%`)
  - **75th Percentile:** `25.5591%`
  - **Maximum ($X$):** **`40.236697%`** (`40.24%`)

---

## 2. Clarified & Approved Control Thresholds

Following user clarification after repository inspection:
- **Mean Threshold ($M$):** `17.781529%` VWC (valid arithmetic mean across `4,465` valid observations, excluding `1,751` disconnected `91.109%` rows).
- **Maximum Threshold ($X$):** `40.236697%` VWC (valid dataset maximum across `4,465` valid observations).
- **Strict Validation Rule:** `mean_threshold < max_threshold` verified at startup; configuration raises an explicit error if violated (never silently swapped).
- **Emitter Flow Rate:** Unset (`null`) by default so no flow rate is invented; duration and ON/OFF transitions are reported primarily, with optional configurable `flow_rate_lph` calculation (`Flow Rate × Hours`) when supplied by the user.

---

## 3. Target Module Architecture (`src/irrigation/`)

1. **`config/irrigation_config.yaml`**: Externalized YAML configuration for `mean_threshold`, `max_threshold`, column names, validation bounds, optional `flow_rate_lph`, and replay settings.
2. **`src/irrigation/irrigation_logger.py`**: File + console logger writing transition logs to `results/irrigation/logs/`.
3. **`src/irrigation/sensor_validator.py`**: Timestamp, NaN/Inf, zero raw sensor (`Soil_Moisture_Sensor <= 0`), synthetic `91.109284%` artifact, and physical VWC bounds validation.
4. **`src/irrigation/irrigation_controller.py`**: Stateful Mean-to-Max hysteresis controller:
   $$P(t) = \begin{cases} \text{OFF} \text{ (SENSOR\_FAULT)}, & \text{if sensor invalid} \\ \text{ON}, & \text{if } S(t) \le M \\ \text{OFF}, & \text{if } S(t) \ge X \\ P(t-1), & \text{if } M < S(t) < X \end{cases}$$
5. **`src/irrigation/pump_simulator.py`**: Hardware-independent `AbstractActuatorController`, `PumpSimulator` (logs only genuine state transitions), and future `ESP32HardwareController` standby adapter.
6. **`src/irrigation/irrigation_simulator.py`**: Chronological sequential replay simulator (zero look-ahead bias) saving full timelines, transition events, and summary metrics.
7. **`dashboard/irrigation_app.py`**: Streamlit dashboard covering System Overview, Automatic Monitoring, Historical Analysis, Irrigation History, Step Replay Simulation, and Safe Manual Control.
8. **`tests/test_irrigation.py`**: Unit tests covering all 10 required boundary, hysteresis, fault, replay, logging, and config-error scenarios.
9. **`notebooks/07_Soil_Moisture_Irrigation_Analysis.ipynb` & `08_Automatic_Irrigation_Simulation.ipynb`**: Executed analysis and simulation notebooks.

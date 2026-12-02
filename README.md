# Multimodal Jamun Crop Disease Detection & Mean-to-Max Smart Drip Irrigation System

End-to-end research implementation combining:
1. **Jamun Leaf Disease Detection** (Garg et al., IEEE TAFE 2025 + Fine-Tuned Hugging Face MobileNetV2 achieving **94.16%** accuracy across `Leaf Spot`, `Anthracnose`, and `Healthy`).
2. **Mean-to-Maximum Soil Moisture Automatic Drip Irrigation Simulation** (independent soil-moisture hysteresis controller replayed over 6,216 historical sensor observations with software pump simulation and future ESP32 hardware readiness).

> **Important Independence Guarantee:** Disease predictions (`Leaf Spot`, `Anthracnose`, `Healthy`) do **not** trigger or alter irrigation decisions. The irrigation controller uses **only** validated `Soil_Moisture` and the configured Mean & Maximum thresholds.

---

## 1. Repository Structure

```text
Project/
├── config/
│   ├── config.yaml                       # Disease detection configuration
│   └── irrigation_config.yaml            # Mean (11.69%) & Max (23.10%) thresholds & validation rules
├── src/
│   ├── disease_inference.py              # Shared MobileNetV2 validation, model loading & inference helper
│   ├── ...                               # Existing disease detection modules (data_loader, model, train, evaluate)
│   └── irrigation/
│       ├── __init__.py
│       ├── sensor_validator.py           # Rejects NaN, Inf, raw<=0 disconnected probes, and 91.11% artifact
│       ├── irrigation_controller.py      # Stateful Mean-to-Max hysteresis controller
│       ├── pump_simulator.py             # AbstractActuatorController, PumpSimulator, ESP32HardwareController stub
│       ├── irrigation_simulator.py       # Sequential chronological replay simulator (zero look-ahead)
│       └── irrigation_logger.py          # Transition & event logging
├── dashboard/
│   ├── irrigation_app.py                 # Unified Streamlit app (Smart Irrigation + AI Disease Detection)
│   └── disease_detection.py              # AI-Powered Jamun Leaf Disease Detection UI page
├── tests/
│   ├── test_irrigation.py                # 10 unit tests covering rules, faults, replay, and config validation
│   └── test_disease_detection.py         # Smoke, validation, parity, and Streamlit integration tests
├── notebooks/
│   ├── 01..06_*.ipynb                    # Disease detection EDA, preprocessing, feature engineering, training
│   ├── 07_Soil_Moisture_Irrigation_Analysis.ipynb
│   └── 08_Automatic_Irrigation_Simulation.ipynb
├── models/
│   └── hf_mobilenetv2_jamun/             # Fine-tuned 3-class MobileNetV2 disease classifier (94.16% acc)
├── predict.py                            # Unseen leaf image disease inference CLI
├── train_hf_mobilenetv2.py               # Fine-tuning script for HF MobileNetV2
└── run_irrigation_simulation.py          # Runs historical replay and generates 7 evaluation figures
```

---

## 2. How to Run

### A. Run Mean-to-Max Historical Irrigation Simulation
```powershell
D:\DAU\Minor_Project\Project\.venv\Scripts\python.exe "D:\DAU\Minor_Project\Project\run_irrigation_simulation.py"
```

### B. Launch the Unified Streamlit Web Application (Smart Irrigation & AI Disease Detection)
```powershell
D:\DAU\Minor_Project\Project\.venv\Scripts\python.exe -m streamlit run "D:\DAU\Minor_Project\Project\dashboard\irrigation_app.py"
```
Use the top-left **Navigation** switcher in the sidebar to move between:
1. **Smart Irrigation** — Mean-to-Maximum soil moisture historical replay, charts, and simulated pump/valve controls (100% preserved).
2. **AI Disease Detection** — Upload a Jamun leaf image (`.jpg`, `.jpeg`, `.png`) and click **Analyze Leaf Image** to run fine-tuned Hugging Face MobileNetV2 inference (`Healthy`, `Leaf Spot`, `Anthracnose`) with confidence scores, class probability breakdown, downloadable summary, and verified test evaluation metrics (`94.16%` test accuracy).

### C. Run Unit & Integration Tests (Irrigation + Disease Detection)
```powershell
D:\DAU\Minor_Project\Project\.venv\Scripts\python.exe -m pytest "D:\DAU\Minor_Project\Project\tests" -v
```

### D. Run Unseen Leaf Disease Classification (Preserved Independent Pipeline)
```powershell
D:\DAU\Minor_Project\Project\.venv\Scripts\python.exe "D:\DAU\Minor_Project\Project\predict.py" --image "D:\DAU\Minor_Project\Anthracnose\Anthracnose\20230313_181117.jpg" --model "models/hf_mobilenetv2_jamun"
```

---

## 3. Threshold Summary (Simulated Software Mode)
- **Mean Threshold ($M$):** `11.69%` (Configured lower trigger) $\rightarrow$ **PUMP ON** when $S(t) \le M$
- **Maximum Threshold ($X$):** `23.10%` (Configured upper target) $\rightarrow$ **PUMP OFF** when $S(t) \ge X$
- **Hysteresis Band:** Maintain previous pump state $P(t-1)$ when $M < S(t) < X$
- **Fault Safety:** `1,751` disconnected rows (`Soil_Moisture_Sensor == 0` / `91.109%` artifact) immediately force `Pump = OFF` and emit `SENSOR_FAULT`.

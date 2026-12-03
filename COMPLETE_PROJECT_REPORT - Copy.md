# Comprehensive Technical Project Documentation & Report Reference

**Project Title:** AI-Based Jamun (*Syzygium cumini*) Crop Leaf Disease Detection, IoT Environmental Modeling, and Mean-to-Maximum Soil Moisture Smart Drip Irrigation System  
**Workspace Root:** `D:\DAU\Minor_Project\Project\`  
**Primary Dataset Root:** `D:\DAU\Minor_Project\`  
**Report Compilation Date:** December 2, 2026  

---

## Table of Contents
1. [Executive Summary & Abstract](#1-executive-summary--abstract)
2. [Problem Statement, Objectives & Scope](#2-problem-statement-objectives--scope)
3. [System Architecture & Module Inventory](#3-system-architecture--module-inventory)
4. [Datasets, Quality Audits & Exploratory Analysis](#4-datasets-quality-audits--exploratory-analysis)
5. [Computer Vision Pipeline: Jamun Leaf Disease Detection](#5-computer-vision-pipeline-jamun-leaf-disease-detection)
6. [IoT Sensor Machine Learning Pipeline & Multimodal Research Status](#6-iot-sensor-machine-learning-pipeline--multimodal-research-status)
7. [Smart Drip Irrigation Control System (Mean-to-Max Hysteresis)](#7-smart-drip-irrigation-control-system-mean-to-max-hysteresis)
8. [Unified Streamlit Web Application & CLI Workflows](#8-unified-streamlit-web-application--cli-workflows)
9. [Software Testing, Verification & Quality Assurance](#9-software-testing-verification--quality-assurance)
10. [Complete Artifact & Figure Directory for Report Writing](#10-complete-artifact--figure-directory-for-report-writing)
11. [Limitations, Engineering Findings & Future Scope](#11-limitations-engineering-findings--future-scope)
12. [Reproducible Execution Commands](#12-reproducible-execution-commands)

---

## 1. Executive Summary & Abstract

This project delivers an end-to-end Precision Agriculture platform for Jamun (*Syzygium cumini*) cultivation integrating three verified, modular engineering tracks built on real agricultural datasets:

1. **Computer Vision Leaf Disease Diagnostics (`HF_MobileNetV2` — Production Active):**  
   A fine-tuned Hugging Face `MobileNetV2ForImageClassification` model (`models/hf_mobilenetv2_jamun/`, `2,227,715` parameters) trained in two stages on `4,195` smartphone leaf photographs across three classes (**Leaf Spot**, **Anthracnose**, and **Healthy**). On the held-out stratified test split (`N = 839`), the model achieves **94.16% Accuracy**, **0.9265 Macro Precision**, **0.9532 Macro Recall**, **0.9388 Macro F1-score**, **0.9418 Weighted F1-score**, and **0.9930 Macro One-vs-Rest ROC-AUC**. A systematic 6-phase audit and controlled ablation study (Experiments A–D) further analyzed dataset duplicates (`112` exact SHA-256 clusters), preprocessing geometry mismatches, and class-weighting trade-offs, confirming retention of the baseline production checkpoint (`94.15%` accuracy on the leakage-filtered clean test subset `N = 804`).

2. **IoT Microclimate & Soil Sensor Disease Benchmarking (`MLP`, `GRU`, `SVM`, `LSTM`, `FFNN`, `LogReg`):**  
   Six tabular and sequence classifiers were trained and benchmarked across `6,216` chronological IoT sensor logs (`hybrid_17_vwc_inf_zero.csv`, expanded via multi-label unpacking to `7,022` single-label instances; test `N = 1,405`). Using standardized core microclimate readings (`Ambient_Temperature`, `Ambient_Humidity`, `Leaf_Wetness_Duration`, `Soil_Temperature`, `Soil_Moisture`), the **Multi-Layer Perceptron (`MLP`)** achieved the highest sensor-only performance (**84.13% Accuracy**, **0.7416 Macro F1**, **0.9498 ROC-AUC**), followed by **GRU (`83.35%`)** and **RBF-SVM (`82.92%`)**. Additional ablations quantified calendar-date temporal autocorrelation leakage (`StratifiedGroupKFold`) and domain-engineered features (`VPD_kPa`, temperature gradient, humidity-wetness interaction, sensor validity flag, and cyclical hour encoding).

3. **Mean-to-Maximum Soil Moisture Automatic Drip Irrigation Controller (Active Simulation & Dashboard):**  
   Because physical ESP32 controllers and solenoid valves are not currently connected, an isolated, hardware-ready control and software replay framework (`src/irrigation/`) operates over the historical `Soil_Moisture` telemetry stream (`4,465` valid observations; `1,751` disconnected-probe faults rejected). The stateful hysteresis engine activates irrigation (`Pump = ON`, `Valve = OPEN`) when valid soil moisture drops to or below the configured Mean Threshold (**$M = 11.69\%$**) and terminates irrigation (`Pump = OFF`, `Valve = CLOSED`) when moisture rises to or exceeds the configured Maximum Threshold (**$X = 23.10\%$**), immediately forcing fail-safe shutdown (`SENSOR_FAULT`) on invalid probe states. Full seasonal replay produces **`6` completed irrigation episodes** (`6` normal threshold-reached stops $\ge 23.10\%$ and `0` fault-forced stops during active cycles) across **`861.84` observed active hours** (with `18` multi-day sensor outage gaps capped at `120` minutes).

4. **Unified Modular Streamlit Web Platform (`dashboard/irrigation_app.py`):**  
   Combines **Smart Irrigation** and **AI Disease Detection** behind a sidebar navigation switcher while guaranteeing **strict architectural isolation**: disease predictions never modify pump or valve state, switching tabs automatically pauses live simulation replay, and all unit and UI integration checks pass (**17/17 pytest tests passing**).

> **Important Methodological Integrity Note (Decoupled Design):**  
> In `hybrid_17_vwc_inf_zero.csv` and the orchard photo folders, sensor observations (`~30`-min loggers, `Mar 15 – Sep 20, 2023`) and leaf images (`4,195` photos) are **unpaired**. While [model.py](file:///D:/DAU/Minor_Project/Project/src/model.py) defines a Keras `Hybrid_MLP_CNN` fusion architecture matching Garg et al. (*IEEE TAFE, 2025*), **no hybrid fusion checkpoint was trained or saved in `models/`, and no runtime multimodal fusion runs in deployment**. In production, vision-based disease classification (`HF_MobileNetV2`) and soil-moisture-based drip irrigation operate as strictly decoupled, verified modules.

---

## 2. Problem Statement, Objectives & Scope

### 2.1 Agricultural & Technical Motivation
Jamun orchards suffer yield and fruit quality losses from two primary stressors:
- **Foliar fungal diseases:** Principally **Anthracnose** (*Colletotrichum* spp.) and **Leaf Spot**, which reduce photosynthetic area and spread to panicles and fruit under warm, humid canopies.
- **Sub-optimal water management & faulty sensor risk:** Manual or timer-based drip schedules waste water or fail to prevent drought stress, while naive single-threshold soil moisture automation chatters pumps on and off or triggers hazardous flooding if a disconnected soil probe produces bogus extreme readings (`raw = 0` mapped to `91.11%` VWC in raw logger equations).

### 2.2 Project Objectives
1. Perform exhaustive audit and cleaning of both field leaf photographs (`4,195` images) and IoT microclimate telemetry (`6,216` rows).
2. Fine-tune and evaluate a lightweight, deployable MobileNetV2 vision classifier for 3-class Jamun leaf disease identification (**Healthy**, **Leaf Spot**, **Anthracnose**).
3. Conduct controlled dataset leakage audits and single-variable ablation experiments (`Experiments A–D`) to diagnose classification errors and verify true out-of-sample generalization.
4. Benchmark classical and deep tabular/sequence machine learning models (`Logistic Regression`, `SVM`, `FFNN`, `MLP`, `LSTM`, `GRU`) on raw, engineered, and date-grouped IoT environmental telemetry.
5. Design, implement, and simulate an independent **Mean-to-Maximum Soil Moisture Hysteresis Controller** with strict sensor validation, transition-only logging, and an abstract actuator layer ready for future ESP32 GPIO/relay integration.
6. Unify both operational modules (**Smart Irrigation** and **AI Disease Detection**) in a clean, user-friendly Streamlit web dashboard with automated regression testing.

---

## 3. System Architecture & Module Inventory

Two publication-grade architecture diagrams were generated programmatically from the verified codebase and stored in `Project/reports/`:

- **Research Paper Overall Architecture (EndoSmoke-Net Layout Style, `6060 × 3434` px):**  
  [paper_overall_architecture.png](file:///D:/DAU/Minor_Project/Project/reports/paper_overall_architecture.png) | [paper_overall_architecture.svg](file:///D:/DAU/Minor_Project/Project/reports/paper_overall_architecture.svg) | Script: [generate_paper_architecture.py](file:///D:/DAU/Minor_Project/Project/scripts/generate_paper_architecture.py)
- **Implemented Modular Pipeline & Firewall Architecture:**  
  [system_architecture_implemented.png](file:///D:/DAU/Minor_Project/Project/reports/system_architecture_implemented.png) | [system_architecture_implemented.svg](file:///D:/DAU/Minor_Project/Project/reports/system_architecture_implemented.svg) | Script: [generate_system_architecture.py](file:///D:/DAU/Minor_Project/Project/scripts/generate_system_architecture.py)

### 3.1 Repository Architecture

```text
D:\DAU\Minor_Project\
├── hybrid_17_vwc_inf_zero.csv                 # 6,216-row historical IoT sensor dataset
├── 01_EDA_Plant_Disease.ipynb                 # Initial sensor EDA notebook (55 cells)
├── Anthracnose/Anthracnose/*.jpg              # 2,389 Anthracnose leaf images (4624x2084)
├── Healthy/Healthy/*.jpg                      # 1,148 Healthy leaf images (4624x2084)
├── leaf_spot/leaf_spot/*.jpg                  # 658 Leaf Spot leaf images (4624x2084)
├── Multimodal_..._Jamun_Crop_Disease_...pdf   # Reference IEEE TAFE (2025) paper
├── supp1-3585065.docx                         # Supplementary material
└── Project\
    ├── config\
    │   ├── config.yaml                        # Disease ML splits, paths, and Hybrid config
    │   └── irrigation_config.yaml             # Irrigation Mean (17.781529%) & Max (30.48%) rules
    ├── data_cache\
    │   ├── images_224x224_uint8.dat           # 631 MB binary uint8 memmap (4195x224x224x3)
    │   ├── image_index_224x224.csv            # Indexed image metadata & capture timestamps
    │   └── .hf_cache\                         # Local writable Hugging Face cache
    ├── src\
    │   ├── data_loader.py                     # Ingestion, multi-label unpacking, memmap, splits
    │   ├── preprocessing.py                   # Leak-free StandardScaler, batch sequences
    │   ├── feature_engineering.py             # Tetens VPD, gradients, cyclical hour encoding
    │   ├── model.py                           # Focal loss, sensor NNs, image CNNs, Hybrid def
    │   ├── train.py                           # Training loops for sensor/image/hybrid scripts
    │   ├── evaluate.py                        # Metrics, ROC-AUC, CIs, permutation importance
    │   ├── visualization.py                   # EDA, CM, training curve, importance plots
    │   ├── disease_inference.py               # Shared PIL validator, HF model loader & softmax
    │   └── irrigation\
    │       ├── sensor_validator.py            # NaN/Inf, raw<=0, synthetic 91.11% fault guard
    │       ├── irrigation_controller.py       # Stateful Mean-to-Max hysteresis state machine
    │       ├── pump_simulator.py              # AbstractActuatorController, PumpSimulator, ESP32 stub
    │       ├── irrigation_simulator.py        # Chronological zero-look-ahead replay engine
    │       └── irrigation_logger.py           # Transition event logging (CSV + text log)
    ├── dashboard\
    │   ├── irrigation_app.py                  # Unified Streamlit entrypoint & Smart Irrigation UI
    │   └── disease_detection.py               # AI Jamun Leaf Disease Detection UI page
    ├── models\
    │   ├── hf_mobilenetv2_jamun\              # Production fine-tuned HF MobileNetV2 (94.16% acc)
    │   ├── experiments\                       # Controlled ablation models (B, C, D)
    │   ├── sensor_*.keras / .joblib           # 6 raw + 6 FE + 6 temporal-audit sensor models
    │   └── image_*.keras                      # Archived Keras image baseline weights
    ├── notebooks\
    │   ├── 01_Data_Inspection.ipynb           # Sensor & image inspection (executed)
    │   ├── 02_EDA.ipynb                       # Exploratory visual suite (executed)
    │   ├── 03_Preprocessing.ipynb             # Scaling & memmap verification (executed)
    │   ├── 04_Feature_Engineering.ipynb       # Sensor FE & irrigation target audit (executed)
    │   ├── 05_Model_Training.ipynb            # Unexecuted Keras training template (0 outputs)
    │   ├── 06_Model_Evaluation.ipynb          # Unexecuted evaluation template (0 outputs)
    │   ├── 07_Soil_Moisture_Irrigation_Analysis.ipynb   # Soil moisture stats & fault analysis
    │   └── 08_Automatic_Irrigation_Simulation.ipynb     # Replay execution & figures
    ├── tests\
    │   ├── test_irrigation.py                 # 10 unit/integration tests for hysteresis & faults
    │   └── test_disease_detection.py          # 7 validation, parity & Streamlit AppTest cases
    ├── scripts\
    │   ├── generate_paper_architecture.py     # EndoSmoke-Net style paper architecture diagram
    │   ├── generate_system_architecture.py    # 7-stage modular platform architecture diagram
    │   └── show_evaluation_matrix.ps1         # PowerShell evaluation matrix printer
    ├── main.py                                # Modular sensor/image/hybrid research runner
    ├── train_hf_mobilenetv2.py                # 2-stage HF MobileNetV2 fine-tuning pipeline
    ├── experiments_audit.py                   # Phase 1 dataset audit + Phase 2 baseline repro
    ├── run_disease_experiments.py             # Phase 3-5 controlled ablations B, C, D
    ├── run_irrigation_simulation.py           # Replay driver producing 7 figures + CSVs/JSONs
    └── predict.py                             # Standalone CLI leaf image (+ optional sensor) script
```

---

## 4. Datasets, Quality Audits & Exploratory Analysis

### 4.1 Leaf Image Dataset (`N = 4,195`)

All leaf photographs were collected in natural orchard conditions using smartphone cameras and verified in [dataset_audit.json](file:///D:/DAU/Minor_Project/Project/results/metrics/dataset_audit.json) and [dataset_audit_summary.json](file:///D:/DAU/Minor_Project/Project/results/experiments/audit/dataset_audit_summary.json):

| Disease Class | Folder Path | Total Images | Dataset Share | Train (`64%`) | Val (`16%`) | Test (`20%`) | Copy-Suffix `(*).jpg` | Mean Brightness | Contrast (SD) | Median Sharpness (LapVar) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Anthracnose** (`anthracnose`) | `Anthracnose/Anthracnose/` | `2,389` | `56.95%` | `1,528` | `383` | `478` | `9` | `152.09` | `29.51` | `136.97` |
| **Healthy** (`healthy`) | `Healthy/Healthy/` | `1,148` | `27.37%` | `735` | `184` | `229` | `36` | `150.86` | `30.24` | `103.91` |
| **Leaf Spot** (`leaf_spot`) | `leaf_spot/leaf_spot/` | `658` | `15.69%` | `421` | `105` | `132` | `108` | `157.90` | `29.35` | `112.50` |
| **Total** | — | **`4,195`** | **`100.00%`** | **`2,684`** | **`672`** | **`839`** | **`153`** | — | — | — |

- **Native Resolution & Integrity:** Every single file (`4,195 / 4,195`) has uniform landscape dimensions **`4,624 × 2,084` pixels** (`2.22:1` aspect ratio) with **zero corrupted images** (`0` unreadable files).
- **Quality Outliers:** `0` overexposed images (`brightness > 210`), `19` low-light images (`brightness < 50`), and `20` low-sharpness images (`Laplacian variance < 30`).
- **Imbalance Ratio:** Anthracnose outnumbers Leaf Spot by **`3.63×`** (`2,389` vs. `658`).
- **Memory-Mapped Acceleration:** All `4,195` images were decoded once and bilinearly resized to `224 × 224 × 3` `uint8` in `data_cache/images_224x224_uint8.dat` (`631 MB`), eliminating repetitive `4624×2084` JPEG decoding overhead during training.

### 4.2 Deep Image Audit & Split Leakage Findings (`experiments_audit.py`)
Inspecting `stratified_train_val_test_split(..., seed=42)` uncovered three critical dataset properties essential for honest reporting:
1. **Exact Byte Duplicates (`SHA-256`):** `112` exact duplicate clusters (`224` total files).
2. **Confirmed Cross-Class Mislabeling (`1` exact conflict):** `20230922_094916.jpg` (`img_idx = 2858`, `train`) is labeled `anthracnose`, whereas its byte-identical duplicate `20230922_094916 (1).jpg` (`img_idx = 4146`, `train`) is labeled `healthy`.
3. **Train/Val-to-Test Overlap:** `31` test images (`3.7%`) share an identical `SHA-256` hash with train/val images, and `35` test images (`4.2%`) have perceptual 64-bit `dHash` Hamming distance $\le 4$ (`near_duplicate_test_trainval_pairs.csv`), while `131 / 132` unique test capture dates appear in training. All Phase 3–5 experiments therefore report metrics on **both** the standard `N = 839` test set and the **leakage-filtered clean test subset (`N = 804`)**.

### 4.3 IoT Environmental & Soil Sensor Dataset (`hybrid_17_vwc_inf_zero.csv`)
- **Dimensions & Span:** `6,216` rows × `12` raw CSV columns (`13` after adding derived `Date` during loading), spanning **`2023-03-15 21:22:03` to `2023-09-20 17:14:44`** (`165` unique dates, `~30`-minute intervals).
- **Columns:** `DateTime`, `Ambient_Temperature` (°C), `Ambient_Humidity` (%), `Soil_Temperature` (°C), `Leaf_Wetness_Duration` (hr), `Soil_Moisture_Sensor` (raw ADC count), `Soil_Moisture` (VWC %), `Month`, `Hours`, plus binary disease flags `anthracnose`, `leaf_spot`, `Healthy`.
- **Anomaly & Fault Audit:**
  - `0` missing (`NaN`) values and `0` duplicate rows.
  - **`1,751` disconnected sensor rows (`28.17%`):** Whenever raw `Soil_Moisture_Sensor == 0.0` (originating from `INF` probe readouts replaced with `0`), the calibration curve maps `0.0` to a constant synthetic artifact **`Soil_Moisture = 91.10928364167549%`**.
  - **`15` negative humidity anomalies:** Calibration drift where `Ambient_Humidity < 0.0%` (minimum `-19.34876%`); all `15` coincide with `Soil_Moisture_Sensor == 0.0` rows.

#### A. Multi-Label Disease Expansion (For Sensor Classification)
Raw label combinations in the `6,216` rows:
- Healthy only `(0, 0, 1)`: `4,372`
- Leaf Spot only `(0, 1, 0)`: `569`
- Anthracnose only `(1, 0, 0)`: `469`
- Overlapping Anthracnose + Leaf Spot `(1, 1, 0)`: `806`

Unpacking the `806` dual-infected rows via `expand_multilabel_sensor_rows()` expands the table to **`7,022` discrete single-label instances** (`leaf_spot = 1,375`, `anthracnose = 1,275`, `healthy = 4,372`), split cleanly 64/16/20 (`seed = 42`) into **`4,493` train / `1,124` validation / `1,405` test** (`leaf_spot = 275`, `anthracnose = 255`, `healthy = 875`).

#### B. Valid `Soil_Moisture` Statistical Summary (For Smart Irrigation Control)
Computed strictly across the **`4,465` valid physical readings** (`Soil_Moisture_Sensor > 0` and finite `Soil_Moisture` in `[0%, 60%]`) in [soil_moisture_stats.json](file:///D:/DAU/Minor_Project/Project/results/irrigation/metrics/soil_moisture_stats.json):

| Statistic | Valid Records (`N = 4,465`) | Raw Unfiltered (`N = 6,216`) |
| :--- | :---: | :---: |
| **Minimum** | `3.8802%` | `3.8802%` |
| **25th Percentile (`Q25`)** | `11.7427%` | — |
| **Median (`Q50`)** | `14.8351%` | — |
| **Arithmetic Mean ($M$)** | **`17.781529%`** | `38.4374%` *(skewed by artifact)* |
| **Standard Deviation** | `8.0034%` | — |
| **75th Percentile (`Q75`)** | `25.5591%` | — |
| **90th Percentile (`P90`, Target $X$)** | **`30.48%`** | — |
| **Maximum** | `40.2367%` | `91.1093%` *(synthetic fault artifact)* |

---

## 5. Computer Vision Pipeline: Jamun Leaf Disease Detection

### 5.1 Production Model Architecture (`HF_MobileNetV2`)
The active deployed vision classifier is stored at [models/hf_mobilenetv2_jamun](file:///D:/DAU/Minor_Project/Project/models/hf_mobilenetv2_jamun) and initialized from Hugging Face pretrained plant-disease checkpoint **`linkanjarad/mobilenet_v2_1.0_224-plant-disease-identification`**. Verifying the saved PyTorch tensor graph (`config.json` with `first_layer_is_expansion: true`, `expand_ratio: 6`, `hidden_act: relu6`, `classifier_dropout_prob: 0.8`) yields exact layer dimensions:

1. **Input Tensor:** $\tilde{I} \in \mathbb{R}^{3 \times 224 \times 224}$
2. **`conv_stem`:** `Conv2d` $(3 \to 16, 112 \times 112)$
3. **`mobilenet_v2.layer` (16 Inverted Residual Bottlenecks with Depthwise-Separable Convolutions, ReLU6, expand=6):**
   - Blocks `0–1`: $(24, 56 \times 56)$
   - Blocks `2–4`: $(32, 28 \times 28)$
   - Blocks `5–8`: $(64, 14 \times 14)$
   - Blocks `9–11`: $(96, 14 \times 14)$
   - Blocks `12–14`: $(160, 7 \times 7)$
   - Block `15`: $(320, 7 \times 7)$
4. **`conv_1x1` Projection:** $(320 \to 1280, 7 \times 7)$
5. **Global Average Pooling (GAP):** Feature embedding $\mathbf{f}_{\text{vis}} \in \mathbb{R}^{1280}$
6. **Classification Head:** `Dropout(p = 0.8)` $\to$ `Linear(1280 -> 3)` logits $\mathbf{z}_v \in \mathbb{R}^3$
7. **Probability Output:** $\hat{\mathbf{p}}_v = \mathrm{softmax}(\mathbf{z}_v)$ mapped via `id2label = {0: "Leaf Spot", 1: "Anthracnose", 2: "Healthy"}`
- **Total Parameters:** **`2,227,715`** (`~2.23M`).

*(Note: Four Keras baseline checkpoints—`image_Xception.keras`, `image_MobileNetV2.keras`, `image_NASNetMobile.keras`, and `image_CNN_deeper.keras`—also exist in `models/` from `main.py`, without a corresponding saved JSON metrics file in `results/metrics/`.)*

### 5.2 Two-Stage Training Pipeline (`train_hf_mobilenetv2.py`)
- **Dataset Split:** `2,684` train / `672` validation / `839` test from the `224×224` memmap (`seed = 42`).
- **Training-Only Augmentation:** Random horizontal flip ($p=0.5$), random vertical flip ($p=0.3$), rescaling to $[0,1]$, and channel standardization using MobileNetV2 statistics ($\mu = [0.5, 0.5, 0.5], \sigma = [0.5, 0.5, 0.5]$).
- **Weighted Cross-Entropy Loss:** Inverse-frequency balanced weights computed strictly on `y_train`:
  $$\mathcal{L}_{\mathrm{CE}} = -\sum_{c=0}^{2} w_c \, y_c \log(\hat{p}_c), \quad w = [2.1251\ (\text{Leaf Spot}),\ 0.5855\ (\text{Anthracnose}),\ 1.2172\ (\text{Healthy})]$$
- **Stage 1 (Classifier Head Warmup):** Backbone frozen; `5` epochs, `AdamW(lr = 1e-3, weight_decay = 1e-4)`, `batch_size = 32`.
- **Stage 2 (End-to-End Fine-Tuning):** Entire network unfrozen; `6` epochs, `AdamW(lr = 5e-5, weight_decay = 1e-4)` with `CosineAnnealingLR(T_max = 6)`. Best weights selected strictly by minimum `val_loss`.

### 5.3 Verified Held-Out Test Results (`HF_MobileNetV2`, `N = 839`)

Source: [hf_mobilenetv2_metrics.json](file:///D:/DAU/Minor_Project/Project/results/metrics/hf_mobilenetv2_metrics.json)

| Overall Metric | Score |
| :--- | :---: |
| **Test Accuracy** | **`94.16%`** (`0.9416`) |
| **Macro Precision** | **`0.9265`** |
| **Macro Recall** | **`0.9532`** |
| **Macro F1-Score** | **`0.9388`** |
| **Weighted Precision** | **`0.9440`** |
| **Weighted F1-Score** | **`0.9418`** |
| **Macro ROC-AUC (OvR)** | **`0.9930`** (`0.993`) |

**Per-Class Classification Report (`N = 839`):**

| Class | Precision | Recall | F1-Score | OvR ROC-AUC | Test Support |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Leaf Spot** (`leaf_spot`) | `0.9014` (`90.14%`) | `0.9697` (`96.97%`) | `0.9343` | `0.9981` | `132` |
| **Anthracnose** (`anthracnose`) | `0.9756` (`97.56%`) | `0.9205` (`92.05%`) | `0.9473` | `0.9886` | `478` |
| **Healthy** (`healthy`) | `0.9024` (`90.24%`) | `0.9694` (`96.94%`) | `0.9347` | `0.9923` | `229` |

**Confusion Matrix (`N = 839` — Rows = Actual, Cols = Predicted):**

| Actual \ Predicted | Leaf Spot | Anthracnose | Healthy | Total |
| :--- | :---: | :---: | :---: | :---: |
| **Leaf Spot** | **`128`** | `4` | `0` | `132` |
| **Anthracnose** | `14` | **`440`** | `24` | `478` |
| **Healthy** | `0` | `7` | **`222`** | `229` |

- **Total Misclassifications:** `49 / 839` (`5.84%`). **Anthracnose $\leftrightarrow$ Healthy** accounts for **`31 / 49` (`63.3%`)** of all test errors (`24` Anthracnose $\to$ Healthy + `7` Healthy $\to$ Anthracnose).

### 5.4 Diagnostic Root Causes & Controlled Experiments (Phase 1–6 Study)
Detailed in [DISEASE_DETECTION_IMPROVEMENT_REPORT.md](file:///D:/DAU/Minor_Project/Project/DISEASE_DETECTION_IMPROVEMENT_REPORT.md) and executed via [run_disease_experiments.py](file:///D:/DAU/Minor_Project/Project/run_disease_experiments.py):

1. **Key Diagnostic Findings:**
   - **Low-Light Bias:** `Anthracnose -> Healthy` false negatives had noticeably dimmer mean brightness (`137.93` on `224×224` / `133.81` full-res vs. `149.55` for correctly detected Anthracnose), commonly late-evening captures (`18:50–19:18`) where dark lesions blend with shadowed foliage.
   - **Aggressive Linear Class Weights:** Weighting Healthy at `1.2172` vs. Anthracnose at `0.5855` gave Healthy **`2.08×`** higher penalty, pushing borderline lesions toward Healthy.
   - **Critical Resize-vs-Crop Discovery:** Full-resolution evaluation using HF `AutoImageProcessor` (`shortest_edge=256` + `center_crop=224`) on `4624×2084` (`2.22:1`) field images achieved **`75.57%`** Accuracy (`0.6799` Macro F1) vs. **`94.16%`** on full-leaf `224×224` bilinear resize, because `center_crop` truncates peripheral leaf margin lesions.

2. **Controlled Single-Variable Experiments (`N = 839` & Clean `N = 804`):**

| Exp | Saved Artifact (`models/`) | Single Variable Isolated | Acc (`N=839`) | Macro P | Macro R | Macro F1 | Weighted F1 | ROC-AUC | Leaf Spot R | Anth R | Healthy R | Anth→Hlth | Hlth→Anth | Clean Acc (`N=804`) | Clean MF1 (`N=804`) | Time |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A** | `hf_mobilenetv2_jamun` *(Retained)* | **Baseline** (H/V-flip, full FT, linear CW) | **0.9416** | 0.9265 | **0.9532** | 0.9388 | **0.9418** | **0.9930** | 0.9697 | 0.9205 | **0.9694** | 24 | **7** | **0.9415** | 0.9371 | — |
| **B** | `experiments/mobilenetv2_augmented` | **Train-Only Aug** ($\pm 15^\circ$ rot, crop 0.8–1.0, bright/contrast) | 0.9309 | 0.9090 | 0.9520 | 0.9277 | 0.9312 | 0.9916 | **1.0000** | 0.8996 | 0.9563 | 27 | 9 | 0.9291 | 0.9235 | `2,408.7s` |
| **C** | `experiments/mobilenetv2_finetuned` | **Partial Backbone FT** (`blocks 11–17`, `lr=2.5e-5`, `1.80M`) | 0.8939 | 0.8725 | 0.9159 | 0.8909 | 0.8947 | 0.9811 | 0.9621 | 0.8598 | 0.9258 | 46 | 14 | 0.8930 | 0.8873 | **`1,541.9s`** |
| **D** | `experiments/mobilenetv2_classweighted` | **Smoothed $\sqrt{\text{inv}}$ Weights** `[1.315, 0.690, 0.995]` | **0.9416** | **0.9343** | 0.9479 | **0.9408** | 0.9417 | 0.9912 | 0.9697 | **0.9351** | 0.9389 | **22** | 14 | 0.9403 | **0.9374** | `2,375.6s` |

- **Selection Rationale (Phase 5 Criterion):** Baseline **Model A** remains the active production checkpoint because it preserves the highest **Macro Recall (`0.9532`)**, **Macro ROC-AUC (`0.9930`)**, **Weighted F1 (`0.9418`)**, **Healthy Recall (`96.94%`)**, and **Leakage-Free Clean Test Accuracy (`94.15%`)**. Candidate D (`0.9408` Macro F1) traded `+2` fewer `Anth->Healthy` errors for `+7` more `Healthy->Anth` false alarms.

---

## 6. IoT Sensor Machine Learning Pipeline & Multimodal Research Status

### 6.1 Preprocessing, Scaling & Engineered Features
Implemented in [preprocessing.py](file:///D:/DAU/Minor_Project/Project/src/preprocessing.py) and [feature_engineering.py](file:///D:/DAU/Minor_Project/Project/src/feature_engineering.py):
- **Core Input Vector ($\mathbf{x}_s \in \mathbb{R}^5$):** `Ambient_Temperature`, `Ambient_Humidity`, `Leaf_Wetness_Duration`, `Soil_Temperature`, `Soil_Moisture`.
- **Leak-Free Standardization:** `StandardScaler` ($z = (x - \mu_{\text{train}}) / \sigma_{\text{train}}$) fit strictly on training rows (`N = 4,493`) and saved to `models/sensor_standard_scaler.joblib`.
- **Domain Feature Engineering Ablation ($\mathbf{x}_{\text{fe}} \in \mathbb{R}^{11}$):**
  1. `VPD_kPa`: Vapor Pressure Deficit computed via Tetens equation ($e_s = 0.6108 \exp\frac{17.27 T_a}{T_a + 237.3}$, $\mathrm{VPD} = e_s - e_s \cdot \frac{\mathrm{RH}}{100}$).
  2. `Temp_Gradient`: $T_{\text{ambient}} - T_{\text{soil}}$.
  3. `Humidity_LWD_Interaction`: $\mathrm{AH}_{\text{clipped}} \cdot \ln(1 + \max(\mathrm{LWD}, 0))$.
  4. `SM_Sensor_Valid`: Binary indicator $\mathbb{I}(\mathrm{Soil\_Moisture\_Sensor} > 0)$.
  5. `Hour_Sin` & `Hour_Cos`: Cyclical temporal encoding $\sin(2\pi \cdot \mathrm{Hours}/24)$ and $\cos(2\pi \cdot \mathrm{Hours}/24)$.

### 6.2 Trained Sensor Model Architectures ([model.py](file:///D:/DAU/Minor_Project/Project/src/model.py))
- **`LogisticRegression`:** Balanced class weights, `max_iter = 1000`.
- **`RBF-SVM`:** `SVC(kernel="rbf", C=1.0, gamma="scale", probability=True, class_weight="balanced")`.
- **`FFNN`:** `Input(5) -> Dense(16, ReLU) -> Dense(8, ReLU) -> Dense(3, Softmax)` (`Categorical Cross-Entropy`, `Adam lr=1e-3`).
- **`MLP`:** `Input(5) -> Dense(8, ReLU) -> Dense(16, ReLU) -> Dense(32, ReLU) -> Dropout(0.3) -> Dense(8, ReLU) -> Dense(3, Softmax)`.
- **`LSTM`:** `Input(5) -> Reshape(5, 1) -> LSTM(32, return_sequences=True) -> LSTM(16) -> Dropout(0.3) -> Dense(8, ReLU) -> Dense(3, Softmax)`.
- **`GRU`:** `Input(5) -> Reshape(5, 1) -> GRU(32, return_sequences=True) -> GRU(16) -> Dropout(0.3) -> Dense(8, ReLU) -> Dense(3, Softmax)`.

Neural models trained up to `40` epochs (`batch_size = 32`) with balanced `class_weight`, `EarlyStopping(patience=7, restore_best_weights=True)`, and `ReduceLROnPlateau(factor=0.5, patience=3)`.

### 6.3 Verified Sensor Evaluation Results (`N = 1,405` Test Set)

#### A. Standard 5-Feature Benchmark ([sensor_baselines_metrics.json](file:///D:/DAU/Minor_Project/Project/results/metrics/sensor_baselines_metrics.json))

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 | Macro ROC-AUC | Train Time (`s`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MLP (`Sensor_MLP`)** *(Best)* | **`84.13%`** | **`0.7681`** | **`0.7609`** | **`0.7416`** | **`0.8379`** | **`0.9498`** | `17.97` |
| **GRU (`Sensor_GRU`)** | `83.35%` | `0.7565` | `0.7565` | `0.7308` | `0.8303` | `0.9486` | `37.92` |
| **RBF-SVM (`Sensor_SVM`)** | `82.92%` | `0.7418` | `0.7439` | `0.7325` | `0.8284` | `0.9373` | `1.50` |
| **LSTM (`Sensor_LSTM`)** | `82.56%` | `0.7461` | `0.7416` | `0.7243` | `0.8227` | `0.9444` | `34.39` |
| **FFNN (`Sensor_FFNN`)** | `82.21%` | `0.7387` | `0.7524` | `0.7255` | `0.8231` | `0.9382` | `15.39` |
| **Logistic Regression** | `61.21%` | `0.5477` | `0.5851` | `0.5469` | `0.6357` | `0.7970` | `0.02` |

**`Sensor_MLP` Confusion Matrix (`N = 1,405`) & Permutation Importance (`Sensor_SVM`):**
- `Leaf Spot` (`275`): Precision `0.7455`, Recall `0.4473`, F1 `0.5591`, ROC-AUC `0.9295` (`[123, 142, 10]`)
- `Anthracnose` (`255`): Precision `0.5799`, Recall `0.8824`, F1 `0.6998`, ROC-AUC `0.9290` (`[22, 225, 8]`)
- `Healthy` (`875`): Precision `0.9789`, Recall `0.9531`, F1 `0.9658`, ROC-AUC `0.9910` (`[20, 21, 834]`)
- **Permutation Importance Order ([sensor_svm_permutation_importance.csv](file:///D:/DAU/Minor_Project/Project/results/metrics/sensor_svm_permutation_importance.csv)):** `Ambient_Temperature` (`0.2446`) $>$ `Soil_Temperature` (`0.1238`) $>$ `Ambient_Humidity` (`0.0838`) $>$ `Soil_Moisture` (`0.0464`) $>$ `Leaf_Wetness_Duration` (`0.0035`).

#### B. Engineered Features (`11`-dim) vs. Temporal Date-Group Split Leakage Audit

| Model | Standard (`5`-feat) Acc / MF1 | Engineered (`11`-feat) Acc / MF1 | Date-Grouped Split (`StratifiedGroupKFold`) Acc / MF1 |
| :--- | :---: | :---: | :---: |
| **MLP** | `84.13%` / `0.7416` | `83.84%` / `0.7382` (`0.9488` AUC) | `79.60%` / `0.6910` (`0.9155` AUC) |
| **GRU** | `83.35%` / `0.7308` | `81.85%` / `0.7228` (`0.9421` AUC) | `77.96%` / `0.6665` (`0.9198` AUC) |
| **RBF-SVM** | `82.92%` / `0.7325` | `82.14%` / `0.7208` (`0.9304` AUC) | `79.53%` / `0.6932` (`0.9185` AUC) |
| **FFNN** | `82.21%` / `0.7255` | `81.78%` / `0.7166` (`0.9387` AUC) | `79.53%` / `0.6901` (`0.9183` AUC) |
| **LSTM** | `82.56%` / `0.7243` | `80.14%` / `0.6913` (`0.9335` AUC) | `67.83%` / `0.5765` (`0.8701` AUC) |
| **Logistic Regression** | `61.21%` / `0.5469` | **`68.40%` / `0.6015`** (`0.8277` AUC) | `54.14%` / `0.4654` (`0.7024` AUC) |

*(Key scientific insight: Grouping splits by calendar date reduces accuracies across every model—for example, `LSTM` drops `-14.73%` and `MLP` drops `-4.53%`—proving that random 30-minute splitting inflates tabular sensor metrics through same-day autocorrelation.)*

### 6.4 Status of Multimodal Hybrid MLP-CNN Code Definition
In [model.py](file:///D:/DAU/Minor_Project/Project/src/model.py) (`build_hybrid_mlp_cnn`) and [config.yaml](file:///D:/DAU/Minor_Project/Project/config/config.yaml) (`Model_1`–`Model_9`), a feature-level fusion model architecture (`Sensor MLP 5→8→16→32→8` + `4-block Conv2D 16→32→64→128 → Flatten(18,432) → FC(32→8→4)` concatenated via `Concatenate([y^m, y^c]) -> Dense(4) -> Dense(3, sigmoid)` with `BinarySigmoidFocalLoss`, $\gamma=2.0$) is implemented in source code alongside `BalancedMultimodalSequence`. However, per the saved filesystem inventory in `Project/models/` and `Project/results/metrics/` (and [PROJECT_IMPLEMENTATION_REPORT.md](file:///D:/DAU/Minor_Project/Project/PROJECT_IMPLEMENTATION_REPORT.md)), **the hybrid fusion models were not trained/saved (`Model_*.keras` and `hybrid_models_metrics.json` do not exist)**, so no hybrid fusion accuracy is claimed or deployed.

---

## 7. Smart Drip Irrigation Control System (Mean-to-Max Hysteresis)

### 7.1 Control Rules & Mathematical Formulation
Configured in [irrigation_config.yaml](file:///D:/DAU/Minor_Project/Project/config/irrigation_config.yaml) and executed by [irrigation_controller.py](file:///D:/DAU/Minor_Project/Project/src/irrigation/irrigation_controller.py):

Let $S(t)$ denote the current `Soil_Moisture` reading (VWC %) at step $t$, $P(t-1) \in \{\mathrm{ON}, \mathrm{OFF}\}$ the previous pump state (initialized to `OFF`), $M = \mathbf{11.69\%}$ the configured Mean Threshold, and $X = \mathbf{23.10\%}$ the configured Maximum Threshold:

$$P(t) = \begin{cases} \mathrm{OFF}\ (\mathrm{SENSOR\_FAULT}), & \text{if } S(t) \text{ is invalid or } \mathrm{raw}(t) \le 0 \\ \mathrm{ON}\ (\mathrm{PUMP\_ON}/\mathrm{MAINTAIN\_ON}), & \text{if } S(t) \le M\ (11.69\%) \\ \mathrm{OFF}\ (\mathrm{PUMP\_OFF}/\mathrm{MAINTAIN\_OFF}), & \text{if } S(t) \ge X\ (23.10\%) \\ P(t-1)\ (\text{Hysteresis Band}), & \text{if } M < S(t) < X \end{cases}$$

**Threshold Calibration Note (`11.69%` / `23.10%`):** Updating $M = 11.69\%$ (near the valid `Q25 = 11.74%`) and $X = 23.10\%$ (below `Q75 = 25.56%`) triggers irrigation strictly during genuine dry-soil excursions and terminates all cycles cleanly well before seasonal saturation (`40.24%`), achieving **`6 / 6` normal threshold-reached completions** (`0` fault-interrupted episodes).

### 7.2 Hardware-Ready Validation & Actuation Modules
- **`SensorValidator` ([sensor_validator.py](file:///D:/DAU/Minor_Project/Project/src/irrigation/sensor_validator.py)):** Validates timestamps, rejects `NaN`/`Inf`, rejects `Soil_Moisture_Sensor <= 0`, filters synthetic `91.109284%` artifacts (`tol = 1e-3`), and enforces physical bounds `[0.0%, 60.0%]`. Disconnected probes never masquerade as dry soil.
- **`AbstractActuatorController` & `PumpSimulator` ([pump_simulator.py](file:///D:/DAU/Minor_Project/Project/src/irrigation/pump_simulator.py)):** Software simulator coupling `Pump = ON/OFF` with `Valve = OPEN/CLOSED`, optional `flow_rate_lph` (`null` by default unless configured), strict transition-only event logging, and an `ESP32HardwareController` drop-in abstraction for GPIO relay control.
- **`HistoricalIrrigationSimulator` ([irrigation_simulator.py](file:///D:/DAU/Minor_Project/Project/src/irrigation/irrigation_simulator.py)):** Chronological `mergesort` streaming with zero future look-ahead and a `120.0`-minute continuous gap cap (`29` sensor outage gaps capped) so multi-day disconnects are not falsely billed as active watering.

### 7.3 Historical Replay & Benchmarking Results

Source: [simulation_summary.json](file:///D:/DAU/Minor_Project/Project/results/irrigation/metrics/simulation_summary.json), [IRRIGATION_RESULTS.md](file:///D:/DAU/Minor_Project/Project/IRRIGATION_RESULTS.md), [irrigation_episodes.csv](file:///D:/DAU/Minor_Project/Project/results/irrigation/metrics/irrigation_episodes.csv)

| Simulation Metric | Observed Value |
| :--- | :---: |
| **Total Historical Records Replayed** | `6,216` (`4,465` valid / `1,751` faulted) |
| **Mean Threshold ($M$) / Max Threshold ($X$)** | `11.69%` / `23.10%` |
| **Pump ON Events (`OFF -> ON`)** | **`6`** |
| **Pump OFF Events (`ON -> OFF`)** | **`6`** (All `6` reached $\ge 23.10\%$, `0` forced by `SENSOR_FAULT`) |
| **Completed Irrigation Episodes** | **`6`** |
| **Observed Active Irrigation Duration** | **`861.84 hours`** (`51,710.23 min`, `18` outage gaps capped at `120 min`) |
| **Wall-Clock Episode Span** | `981.41 hours` (`58,884.65 min`) |
| **Configured `flow_rate_lph`** | `null` (Optional interactive setting in YAML/UI) |

**Completed Episode Outcomes (`6` Episodes):**  
- **Normal Threshold Stops ($\ge 23.10\%$ VWC):** All **`6` episodes** (`Episodes 1–6`), ending between `23.86%` and `39.63%`.
- **Sensor Fault Fail-Safe Shutdowns (`raw = 0.0` / `91.11%`):** `0` active-cycle interruptions (`1,751` fault rows still cleanly suppressed while `OFF`).

**Additional 3-Policy Simulation Benchmark ([policy_comparison_metrics.json](file:///D:/DAU/Minor_Project/Project/results/irrigation/metrics/policy_comparison_metrics.json), evaluated under `flow_rate_lph = 16.0` L/hr across `188` days):**

| Simulated Policy | Active Hours | Simulated Water (`L`) | Switching Events | Safety Shutdowns (`SENSOR_FAULT`) |
| :--- | :---: | :---: | :---: | :---: |
| **`fixed_schedule`** | `69.5` | `1,112.0` | `278` | `0` |
| **`naive_threshold`** | `622.5` | `9,960.0` | `28` | `0` |
| **`intelligent_hysteresis`** | `312.0` | `4,992.0` | `646` | `322` |

*(Note: Relative to the `naive_threshold` replay under identical `16.0 LPH` parameters, `intelligent_hysteresis` reduced simulated water usage from `9,960 L` to `4,992 L` [`49.88%` lower] while executing `322` explicit fault shutdown guards.)*

---

## 8. Unified Streamlit Web Application & CLI Workflows

### 8.1 Unified Streamlit Dashboard ([irrigation_app.py](file:///D:/DAU/Minor_Project/Project/dashboard/irrigation_app.py))
- **Sidebar Navigation:** Top-level radio switch (`"Smart Irrigation"` | `"AI Disease Detection"`). Switching to `"AI Disease Detection"` automatically sets `st.session_state.sim_running = False` so background replay never interferes.
- **Module 1 — Smart Drip Irrigation View:** Preserves all original sections unchanged:
  - **A. System Overview:** 6 live KPIs (`M`, `X`, current VWC, Soil Condition, Pump Status, Valve Status) + validity readout.
  - **B. Automatic Irrigation Monitoring:** Rolling 200-step chronological moisture window with threshold lines and decision/fault telemetry.
  - **C. Historical Sensor Analysis:** Full-season valid VWC histogram (`N = 4,465`) & dual-axis Soil Moisture + Pump State timeline.
  - **D. Irrigation History & Simulated Metrics:** Transition counts, observed active duration, optional flow volume, and complete 6-episode table.
  - **E & F. Sidebar Controls:** Simulation replay slider (`Start / Pause / Reset`, `1/10/50/100` step speed), optional flow rate input (`LPH`), and Manual Simulation Control (safety-locked so `FORCE ON` is blocked whenever `is_valid == False`).

### 8.2 AI Jamun Leaf Disease Detection UI ([disease_detection.py](file:///D:/DAU/Minor_Project/Project/dashboard/disease_detection.py) & [disease_inference.py](file:///D:/DAU/Minor_Project/Project/src/disease_inference.py))
- **In-Memory Input Validation (`validate_uploaded_image`):** Checks filename, allowed extensions (`.jpg`, `.jpeg`, `.png`), non-empty bytes, size limit ($\le 15$ MB), and full PIL decode integrity in `BytesIO` with **zero permanent disk writes**.
- **Cached Model Inference:** Loads `models/hf_mobilenetv2_jamun` once via `@st.cache_resource` (CPU/CUDA auto-detected), renders image preview, and runs inference **only when clicking "Analyze Leaf Image"**.
- **Diagnostic Output & Reporting:**
  - Dynamic result card tailored to **Healthy** (green), **Leaf Spot** (amber), or **Anthracnose** (red) with agronomic guidance and field disclaimer.
  - Clean sorted probability table (`prob_df`), horizontal Matplotlib confidence bar chart, **Remove / Reset Image** action, `.txt` & `.json` downloadable summaries, and an expandable **Verified Model Performance** panel showing the `94.16%` (`N=839`) test metrics.

### 8.3 CLI Inference ([predict.py](file:///D:/DAU/Minor_Project/Project/predict.py))
- Delegates Hugging Face folder inference cleanly to shared `predict_huggingface_paths()` in `src/disease_inference.py`.
- Live smoke verification on sample images produced matching CLI & UI outputs: `Anthracnose` (`99.5%`), `Healthy` (`94.3%`), `Leaf Spot` (`99.6%`).

---

## 9. Software Testing, Verification & Quality Assurance

Verified full automated test run via `pytest Project/tests -v`: **`17 / 17` Passed** (`0` skipped, `0` failed):

- **Irrigation Suite ([test_irrigation.py](file:///D:/DAU/Minor_Project/Project/tests/test_irrigation.py) — `10 / 10` Passed):**
  1. `test_1_soil_moisture_below_mean_threshold`: Triggers `PUMP_ON` when $S(t) < M$.
  2. `test_2_soil_moisture_equal_to_mean_threshold`: Boundary $S(t) = M$ triggers `PUMP_ON`.
  3. `test_3_soil_moisture_between_thresholds_while_pump_on`: Maintains `ON` inside `(11.69%, 23.10%)`.
  4. `test_4_soil_moisture_equal_to_max_threshold`: Boundary $S(t) = 23.10\%$ turns `PUMP_OFF`.
  5. `test_5_soil_moisture_above_max_threshold`: Turns `PUMP_OFF` when $S(t) > 23.10\%$.
  6. `test_6_soil_moisture_between_thresholds_while_pump_off`: Maintains `OFF` inside `(11.69%, 23.10%)`.
  7. `test_7_invalid_sensor_reading_forces_pump_off_and_fault`: Enforces `SENSOR_FAULT` & `OFF` for `raw=0`, `91.11%`, `NaN`, `-5.0%`.
  8. `test_8_chronological_dataset_replay`: Verifies chronological sorting, hysteresis transitions, and episode water calculation.
  9. `test_9_pump_event_logging_only_on_transitions`: Ensures transition-only logging (`PumpSimulator`).
  10. `test_10_invalid_threshold_configuration_raises_error`: Rejects misconfigured `M >= X`.

- **Disease Detection & UI Integration Suite ([test_disease_detection.py](file:///D:/DAU/Minor_Project/Project/tests/test_disease_detection.py) — `7 / 7` Passed):**
  1. `test_smoke_reference_images_and_parity`: Confirms identical probabilities between `predict.py` CLI and `disease_inference.py`.
  2. `test_repeated_sequential_predictions_no_cross_contamination`: Verifies stateless sequential predictions.
  3. `test_validation_rejects_empty_unsupported_oversized_and_corrupted`: Tests empty, `.txt`, `>15 MB`, and corrupt byte guards.
  4. `test_missing_or_incomplete_model_directory_raises_clear_error`: Verifies `ModelLoadError` clarity.
  5. `test_verified_metrics_json_available`: Validates `94.16%` metrics loading.
  6. `test_streamlit_navigation_both_sections_render_cleanly`: Streamlit `AppTest` check rendering both Smart Irrigation and AI Disease Detection sections.
  7. `test_disease_result_section_renders_without_raw_html_block`: Regression guard preventing raw HTML leakage (`dd-prob-row`) in UI rendering.

---

## 10. Complete Artifact & Figure Directory for Report Writing

### 10.1 Architecture & Methodology Diagrams
- [paper_overall_architecture.png](file:///D:/DAU/Minor_Project/Project/reports/paper_overall_architecture.png) *(EndoSmoke-Net style Overall + Training + Inference + Notation + Key Operations, `6060 × 3434` px)*
- [system_architecture_implemented.png](file:///D:/DAU/Minor_Project/Project/reports/system_architecture_implemented.png) *(7-stage operational & firewall diagram)*

### 10.2 EDA & Sensor Machine Learning Figures (`results/figures/`)
- `01_eda_missing_and_anomalies.png` — Sensor data missingness & fault breakdown
- `02_eda_class_distributions.png` — Image & sensor class imbalance comparison
- `03_eda_sensor_distributions_boxplots.png` — Microclimate feature distributions by class
- `04_eda_correlation_heatmap.png` — Feature correlation matrix
- `05_eda_sensor_timeseries.png` — Full seasonal telemetry trajectories
- `06_eda_monthly_disease_distribution.png` — Monthly disease occurrence distribution
- `07_eda_sample_leaf_images.png` — Orchard leaf samples across 3 classes
- `08_sensor_svm_feature_importance.png` — Permutation feature importance bar plot
- `hf_mobilenetv2_curves.png` & `hf_mobilenetv2_cm.png` — Training/validation loss curves and test confusion matrix (`94.16%`)

### 10.3 Controlled Audit & Experiment Figures (`results/experiments/`)
- `audit/dataset_audit_overview.png` — Resolution, duplicate clusters & class balance audit
- `baseline/baseline_memmap_cm.png`, `baseline/baseline_processor_cm.png`, `baseline/baseline_roc_curves.png`, `baseline/anthracnose_healthy_misclassifications.png`
- `experiment_comparison_chart.png` — Controlled comparison of Experiments A, B, C, and D (`experiment_comparison_table.csv`)

### 10.4 Smart Drip Irrigation Simulation Figures (`results/irrigation/figures/`)
- `01_soil_moisture_distribution.png` — Valid `Soil_Moisture` histogram with $M=11.69\%$ and $X=23.10\%$
- `02_soil_moisture_chronological_trend.png` — Full-season VWC trend (`Mar–Sep 2023`)
- `03_pump_on_off_timeline.png` — Binary Pump ON/OFF switching timeline (`6` episodes)
- `04_irrigation_event_frequency.png` — Event frequency breakdown
- `05_irrigation_duration_analysis.png` — Episode active vs. wall-clock durations
- `06_valid_vs_invalid_sensor_records.png` — `4,465` valid vs. `1,751` disconnected fault records
- `07_thresholds_and_pump_state_comparison.png` — Threshold band visualization ($11.69\% \text{ – } 23.10\%$)
- Policy Comparison Plots: `01_historical_soil_moisture_and_faults.png`, `02_cumulative_water_consumption.png`, `03_policy_benchmarking_bars.png`

---

## 11. Limitations, Engineering Findings & Future Scope

1. **Image Preprocessing Alignment (Highest-Leverage Accuracy Bottleneck):**  
   Closing the `94.16%` (`224×224` full-leaf bilinear resize) vs. `75.57%` (`AutoImageProcessor` `shortest_edge=256` + `center_crop=224`) geometry gap on `4624×2084` field photos—either by setting `do_center_crop=false` with full-frame resizing/letterboxing or retraining end-to-end with multi-scale aspect-preserving crops—should be prioritized before deployment revisions.
2. **Dataset Deduplication & Group-Aware Splitting:**  
   Removing the `112` exact `SHA-256` duplicate clusters (`224` files, including conflicting `20230922_094916.jpg` vs `(1).jpg`) and splitting strictly by `dHash` cluster + capture session will eliminate the remaining `4.2%` cross-split image leakage.
3. **Closed-Loop Physical ESP32 Hardware Integration:**  
   Historical CSV replay is **open-loop**—activating the virtual pump cannot physically moisten the 2023 logged soil. Integrating physical capacitive VWC probes, an ESP32 microcontroller (`GPIO` relay + normally-closed solenoid valve), and known field emitter flow rates (`L/hr`) via `AbstractActuatorController` will turn the `30.48%` upper hysteresis cutoff into real closed-loop water savings.
4. **Co-Located Multimodal Field Collection:**  
   Training and evaluating a true runtime multimodal fusion network (`Hybrid_MLP_CNN`) requires **time-synchronized image capture + microclimate sensor logging** on identical trees/dates rather than unpaired historical pools.

---

## 12. Reproducible Execution Commands

```powershell
# 1. Launch Unified Streamlit App (Smart Irrigation + AI Disease Detection)
D:\DAU\Minor_Project\Project\.venv\Scripts\python.exe -m streamlit run "D:\DAU\Minor_Project\Project\dashboard\irrigation_app.py"

# 2. Run Leaf Disease CLI Inference
D:\DAU\Minor_Project\Project\.venv\Scripts\python.exe "D:\DAU\Minor_Project\Project\predict.py" --image "D:\DAU\Minor_Project\Anthracnose\Anthracnose\20230313_181117.jpg" --model "models/hf_mobilenetv2_jamun"

# 3. Run Mean-to-Max Irrigation Simulation & Regenerate 7 Figures
D:\DAU\Minor_Project\Project\.venv\Scripts\python.exe "D:\DAU\Minor_Project\Project\run_irrigation_simulation.py"

# 4. Run Full Automated Verification Test Suite (17 tests)
D:\DAU\Minor_Project\Project\.venv\Scripts\python.exe -m pytest "D:\DAU\Minor_Project\Project\tests" -v

# 5. Print Complete Evaluation Matrix Summary (Vision, Sensor, Irrigation)
powershell -ExecutionPolicy Bypass -File "D:\DAU\Minor_Project\Project\scripts\show_evaluation_matrix.ps1"

# 6. Regenerate Paper Architecture Diagram (6060x3434 PNG + SVG)
D:\DAU\Minor_Project\Project\.venv\Scripts\python.exe "D:\DAU\Minor_Project\Project\scripts\generate_paper_architecture.py"
```

# Comprehensive Project Implementation Report
**Project Title:** Multimodal Jamun Crop Disease Detection using IoT Sensor Data and Computer Vision  
**Based on:** Garg et al., *"Multimodal Data Fusion by Integrating IoT-Enabled Sensors and Images for Jamun Crop Disease Detection With Machine Learning"*, IEEE Transactions on AgriFood Electronics, Vol. 3, No. 2, 2025.  
**Report Date:** November 2026  
**Implementation Directory:** `D:\DAU\Minor_Project\Project\`

---

## 1. Executive Summary

This project implements an end-to-end Machine Learning and Deep Learning system for classifying Jamun (*Syzygium cumini*) leaf conditions into three target classes:
1. **Leaf Spot (`leaf_spot`)**
2. **Anthracnose (`anthracnose`)**
3. **Healthy (`healthy`)**

The pipeline encompasses data ingestion, exploratory data analysis (EDA), sensor preprocessing & feature engineering, baseline sensor modeling, image preprocessing with high-performance disk memory-mapping (`np.memmap`), baseline computer vision models, and fine-tuning state-of-the-art vision models from Hugging Face (`MobileNetV2`).

---

## 2. Dataset Architecture & Audit

### 2.1 IoT Environmental Sensor Data
- **File:** `hybrid_17_vwc_inf_zero.csv`
- **Total Records:** 6,216 rows × 13 columns
- **Timestamp Coverage:** March 15, 2023 to September 20, 2023 (165 unique calendar dates).
- **5 Core Raw Environmental Features:**
  - Ambient Temperature (`Ambient_Temperature`, °C)
  - Ambient Humidity (`Ambient_Humidity`, %)
  - Leaf Wetness Duration (`Leaf_Wetness_Duration`, hours)
  - Soil Temperature (`Soil_Temperature`, °C)
  - Soil Moisture (`Soil_Moisture`, %)
- **Data Quality Findings & Handling:**
  - Multi-label splitting: Overlapping sensor entries (`leaf_spot=1` AND `anthracnose=1`) were unpacked into discrete single-label entries, expanding 6,216 rows into **7,022 single-label training instances** (matching Section IV-D of the paper).
  - Outliers / Faults identified: 1,751 rows with `Soil_Moisture_Sensor = 0` (handled with zero replacement) and 15 sensor recordings with negative humidity values.

### 2.2 Leaf Image Dataset
- **Total Images:** 4,195 smartphone leaf photographs
- **Original Resolution:** 4,624 × 2,084 pixels (0 corrupt files)
- **Class Breakdown:**
  - Anthracnose: 2,389 images (56.9%)
  - Healthy: 1,148 images (27.4%)
  - Leaf Spot: 658 images (15.7%)
- **Caching & Acceleration:** All 4,195 images were resized to 224 × 224 × 3 and stored into a binary memory map (`data_cache/images_224x224_uint8.dat`, 631 MB). This avoids runtime JPEG decoding overhead, reducing disk I/O latency by over 20×.

### 2.3 Splitting Strategy
- **Stratified Split:** 64% Train (2,684 images, 4,493 sensor rows), 16% Validation (672 images, 1,124 sensor rows), and 20% Test (839 images, 1,405 sensor rows).
- **Temporal Group Split:** Implemented via `StratifiedGroupKFold` grouped by calendar date to analyze temporal autocorrelation leakage.

---

## 3. What Has Been Implemented

### 3.1 Exploratory Data Analysis & Visualization
Generated complete graphical suites saved under `Project/results/figures/`:
- `01_eda_missing_and_anomalies.png`: Sensor integrity & missing values analysis.
- `02_eda_class_distributions.png`: Class imbalance overview across both modalities.
- `03_eda_sensor_distributions_boxplots.png`: Distribution and IQR outlier analysis.
- `04_eda_correlation_heatmap.png`: Spearman & Pearson correlation matrices.
- `05_eda_sensor_timeseries.png`: Continuous temporal microclimate trend monitoring.
- `06_eda_monthly_disease_distribution.png`: Seasonal disease incidence breakdown.
- `07_eda_sample_leaf_images.png`: Sample leaf photographs per disease category.
- `00_architecture_diagram.png`: End-to-end multimodal methodology diagram with real leaf photos and layer dimensions.

### 3.2 Sensor Machine Learning Baselines (Trained & Evaluated)
Six distinct tabular models were trained and benchmarked on test data (`1,405` rows):

| Model | Architecture / Spec | Test Accuracy | Macro F1 | ROC-AUC |
| :--- | :--- | :---: | :---: | :---: |
| **Logistic Regression** | Linear classifier, Balanced weights | 61.21% | 0.5469 | 0.7970 |
| **Support Vector Machine (SVM)** | RBF Kernel, C=1.0 | **82.92%** | **0.7325** | **0.9373** |
| **Feed-Forward NN (FFNN)** | Dense(16) -> Dense(8) -> Softmax | 82.21% | 0.7255 | 0.9382 |
| **Multi-Layer Perceptron (MLP)** | Dense(8-16-32) -> Dropout(0.3) -> Dense(8) | **84.13%** | **0.7416** | **0.9498** |
| **LSTM** | Reshape -> LSTM(32) -> LSTM(16) -> Dense(8) | 82.56% | 0.7243 | 0.9444 |
| **GRU** | Reshape -> GRU(32) -> GRU(16) -> Dense(8) | 83.35% | 0.7308 | 0.9486 |

All artifacts saved under `Project/models/sensor_*.joblib` and `sensor_*.keras`.

### 3.3 Sensor Temporal Leakage & Feature Engineering Audits
- **Temporal Group Leakage:** Group-date splitting showed performance drops (SVM dropped to 79.5%, LSTM to 67.3%), validating that chronological autocorrelation inflates random-split evaluations.
- **Engineered Microclimate Features:** Engineered Vapor Pressure Deficit (VPD), Dew Point, Temperature Gradients, and Moisture Status indicators.

### 3.4 Image Classification: Transfer Learning via Hugging Face
Implemented a dedicated PyTorch training pipeline (`train_hf_mobilenetv2.py`) utilizing **`linkanjarad/mobilenet_v2_1.0_224-plant-disease-identification`** pretrained on PlantVillage.

- **Two-Stage Fine-Tuning Strategy:**
  1. *Stage 1 (Head Warmup):* Frozen MobileNetV2 backbone, trained customized 3-class linear projection head.
  2. *Stage 2 (Full Model Fine-Tuning):* Unfrozen backbone with Cosine Annealing learning rate schedule (`5e-5`) and balanced cross-entropy loss.
- **Achieved Test Results (on 839 unseen test images):**
  - **Overall Test Accuracy:** **`94.16%`**
  - **Macro Average F1-Score:** **`0.9388`**
  - **ROC-AUC (One-vs-Rest):** **`0.9930`**
  - Class F1-Scores:
    - Leaf Spot: `0.9343` (Recall: `96.97%`)
    - Anthracnose: `0.9473` (Precision: `97.56%`)
    - Healthy: `0.9347` (Recall: `96.94%`)
- **Saved Model Directory:** `Project/models/hf_mobilenetv2_jamun/`
- **Confusion Matrix:** Saved in `Project/results/figures/hf_mobilenetv2_cm.png`.

### 3.5 Real-Time Inference Script
Created `predict.py` supporting:
- Single image or folder inference.
- Auto-detection between PyTorch Hugging Face directories and Keras `.keras` checkpoints.
- Multimodal inference accepting image input + optional 5 sensor values (`--sensor AT AH LWD ST SM`).

---

## 4. Current File Structure

```text
D:\DAU\Minor_Project\Project\
├── config\
│   └── config.yaml               # Central hyperparameter & path configurations
├── data_cache\
│   ├── images_224x224_uint8.dat  # 631 MB pre-resized fast memmap cache
│   └── image_index_224x224.csv   # Image metadata & error flags
├── models\
│   ├── hf_mobilenetv2_jamun\    # Fine-tuned HF 3-class PyTorch model (94.16% Acc)
│   ├── sensor_*.joblib           # Classical sensor models (SVM, LR, Scaler)
│   └── sensor_*.keras            # Neural sensor baselines (MLP, FFNN, LSTM, GRU)
├── notebooks\
│   ├── 01_Data_Inspection.ipynb  # Executed data audit notebook
│   ├── 02_EDA.ipynb              # Executed visual analytics notebook
│   ├── 03_Preprocessing.ipynb    # Executed preprocessing pipeline
│   └── 04_Feature_Engineering.ipynb # Sensor feature engineering analysis
├── results\
│   ├── figures\                  # Generated plots, diagrams, and confusion matrices
│   └── metrics\                  # Exported JSON & CSV evaluation metrics
├── src\
│   ├── data_loader.py            # Dataset loading, caching, splitting routines
│   ├── preprocessing.py          # Scaling, sequences, class weighting
│   ├── feature_engineering.py    # Agrometeorological sensor feature derivation
│   ├── model.py                  # Keras model definitions & Focal Loss
│   ├── train.py                  # Training loops for baselines & hybrid models
│   ├── evaluate.py               # Evaluation metrics, ROC, Permutation, Grad-CAM
│   └── visualization.py          # Matplotlib/Seaborn rendering utilities
├── main.py                       # Master execution pipeline
├── predict.py                    # Standalone unseen-data inference CLI
└── train_hf_mobilenetv2.py       # PyTorch HF MobileNetV2 fine-tuning pipeline
```

---

## 5. Roadmap for Further Implementation

To extend the research and complete the remaining paper objectives:

1. **Train Multimodal Hybrid Model 9 (Paper Main Objective):**
   - Execute the intermediate feature-fusion architecture fusing the 8-dim MLP sensor output vector with the 4-dim CNN image output vector into a 12-dim fusion layer trained with `BinarySigmoidFocalLoss`.
   - Command:
     ```powershell
     D:\DAU\Minor_Project\Project\.venv\Scripts\python.exe -u "D:\DAU\Minor_Project\Project\main.py" --mode hybrid --hybrid-epochs 50
     ```

2. **Multimodal Late Fusion with the Fine-Tuned HF Model:**
   - Extract 1,280-dimensional embeddings from the fine-tuned `hf_mobilenetv2_jamun` model and concatenate them with the sensor MLP representation to build a hybrid transformer-CNN fusion classifier.

3. **Interpretability & Explainability (XAI):**
   - Run Grad-CAM saliency maps on the leaf images to verify disease lesion localization.
   - Run sensor permutation feature importance to measure microclimatic driving factors.

4. **Web / UI Deployment:**
   - Build a lightweight Streamlit or Gradio dashboard allowing field operators to upload a leaf photograph and input current weather/soil readings for instant diagnosis.

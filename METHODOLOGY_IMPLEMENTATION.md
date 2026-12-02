# Methodology Implementation Documentation

**Project:** Multimodal Data Fusion by Integrating IoT-Enabled Sensors and Images for Jamun Crop Disease Detection  
**Reference Paper:** Garg et al., *IEEE Transactions on Agrifood Electronics*, Vol. 3, No. 2, pp. 582–590, 2025.

---

## 1. Module Architecture & Code Mapping

| Research Component | Paper Section / Equation | Implemented Module & Symbol |
| :--- | :--- | :--- |
| Config & Hyperparameters | Table S.I, Sec. IV-D/E | `config/config.yaml` |
| Sensor Loading & Quality Audit | Sec. III-A, Supp S.2 | `src/data_loader.py` (`load_sensor_data`) |
| Multilabel Sensor Splitting | Sec. IV-D | `src/data_loader.py` (`expand_multilabel_sensor_rows`) |
| Image Indexing & 224x224 Preprocessing | Sec. III-A, III-B | `src/data_loader.py` (`scan_image_dataset`, `build_or_load_image_memmap`) |
| Stratified 64/16/20 Splitting | Sec. IV-D | `src/data_loader.py` (`stratified_train_val_test_split`) |
| Temporal Group-Split Leakage Audit | Experimental Rigor | `src/data_loader.py` (`temporal_group_split`) |
| Leak-Free Scaling (`StandardScaler`) | Sec. IV-D | `src/preprocessing.py` (`fit_and_apply_scaler`) |
| Balanced Multimodal Generator | Sec. IV-D (`balanced_custom_generator`) | `src/preprocessing.py` (`BalancedMultimodalSequence`) |
| Unbalanced Generator (Ablation) | Supp S.4 | `src/preprocessing.py` (`UnbalancedMultimodalSequence`) |
| Engineered Microclimate Features | Feature Ablation | `src/feature_engineering.py` (`engineer_sensor_features`) |
| Focal Loss (Sigmoid) | Sec. IV-E, Eq. (9) | `src/model.py` (`BinarySigmoidFocalLoss`) |
| Sensor Baselines (LR, SVM, FFNN, MLP, LSTM, GRU) | Sec. V, Fig. 6(a) | `src/model.py` (`build_classical_sensor_models`, `build_sensor_nn`) |
| Image Baselines (Xception, MobileNetV2, NASNetMobile, CNN_deeper, CNN_Residual) | Sec. V, Fig. 6(b) | `src/model.py` (`build_image_baseline`) |
| Hybrid MLP-CNN Fusion (Models 1–9) | Sec. IV, Fig. 5, Table S.I | `src/model.py` (`build_hybrid_mlp_cnn`) |
| Metrics, Bootstrap CIs, Grad-CAM, Permutation Importance | Sec. V, Table II, Supp S.3 | `src/evaluate.py` |
| Publication-Quality Figures | Fig. 3, Fig. 6, Fig. 7, Supp | `src/visualization.py` |
| End-to-End Orchestrator | Full Pipeline | `main.py` |

---

## 2. Exact Implementation of Paper Methodology

### 2.1 Sensor Data & Multilabel Expansion
1. Input features are the exact 5 variables specified in Section IV-A:
   - $x_1$: `Ambient_Temperature`
   - $x_2$: `Ambient_Humidity`
   - $x_3$: `Leaf_Wetness_Duration`
   - $x_4$: `Soil_Temperature`
   - $x_5$: `Soil_Moisture`
2. Following Section IV-D (*"Overlapping multilabel sensor data samples are split into distinct instances"*), the 806 rows where both `anthracnose == 1` and `leaf_spot == 1` are split into distinct single-label rows, expanding 6,216 rows into **7,022** single-label instances (`1,375` Leaf Spot, `1,275` Anthracnose, `4,372` Healthy).
3. Stratified splitting yields **64% train / 16% validation / 20% test** for both sensor and image modalities. `StandardScaler` is fit strictly on the training set and applied to validation and test sets to prevent data leakage.

### 2.2 Image Preprocessing & Memory-Mapped Caching
- All **4,195** leaf images (`658` Leaf Spot, `2,389` Anthracnose, `1,148` Healthy) are resized to $224 \times 224 \times 3$ and normalized to $[0, 1]$ (`float32 / 255.0`), matching Paper Section III-A and IV-D.
- To avoid redundant disk I/O and excessive RAM usage during 50-epoch training on local hardware, resized `uint8` images are cached once in a memory-mapped array (`data_cache/images_224x224_uint8.dat`) and streamed per batch on the fly.

### 2.3 Hybrid MLP-CNN Architecture (Fig. 5 & Table S.I)
- **Sensor MLP Branch:** Input `(5,)` $\rightarrow$ ReLU dense hidden layers (Eq. 1) $\rightarrow$ Sigmoid output layer $y^m \in \mathbb{R}^{d_m}$ (Eq. 2). For Model 9 (`8-16-32-8`), $d_m = 8$.
- **Image CNN Branch:** Input `(224, 224, 3)` $\rightarrow$ sequential `Conv2D(filters, (3, 3), padding='valid', activation='relu')` (Eq. 3) + `BatchNormalization` + `MaxPooling2D((2, 2))` (Eq. 4) + `Dropout(rate)`. For 4 conv blocks `[16, 32, 64, 128]`, spatial dimensions shrink as `224 -> 111 -> 54 -> 26 -> 12`, flattening to $12 \times 12 \times 128 = 18,432$ neurons—matching Fig. 5 exactly (`18432 neuron`). Dense FC layers (`32-8-4`) terminate with sigmoid $y^c \in \mathbb{R}^4$ (Eq. 5).
- **Feature Fusion & Classifier:** Concatenation $Y = [y^m, y^c]^T \in \mathbb{R}^{12}$ (Eq. 6) $\rightarrow$ ReLU hidden layer (`4`) $\rightarrow$ Sigmoid output layer (`3`: Leaf Spot, Anthracnose, Healthy) (Eq. 7–8).

### 2.4 Class Imbalance & Loss Function
- `BalancedMultimodalSequence` implements modulo-indexed per-class sampling across sensor and image pools so every batch has equal class representation.
- `BinarySigmoidFocalLoss` implements Paper Eq. (9) with $\gamma = 2.0$ and balanced class weights.
- Optimizer: `Adam(learning_rate=1e-5)` for Model 9; callbacks: `ReduceLROnPlateau`, `EarlyStopping`, and `ModelCheckpoint`.

---

## 3. Documented Deviations & Scientific Additions

1. **Test Pairing Protocol (Natural vs. Balanced-1400):** Because no unique ID maps individual sensor rows to individual leaf photos, we evaluate every trained hybrid model under **both**:
   - **Natural Test Distribution:** Each of the 840 stratified test images paired deterministically with a same-class test sensor row.
   - **Balanced-1400 Test Distribution:** Modulo-balanced 1,400 test pairs matching Paper Table II's `support = 1,400` scale.
2. **Temporal Leakage Audit:** Because adjacent 30-minute IoT readings share strong temporal correlation, we run an additional `StratifiedGroupKFold` split grouped by calendar `Date` to quantify performance without same-day temporal leakage.
3. **Engineered Microclimate Features Ablation:** Alongside the paper's exact 5 features, we test domain-engineered features (`VPD_kPa`, `Temp_Gradient`, `Humidity_LWD_Interaction`, `SM_Sensor_Valid`, `Hour_Sin`, `Hour_Cos`) on sensor baselines.
4. **Hardware-Aware Sweep Budget:** On local CPU hardware, Model 9 (the proposed model) is trained for the full 50 epochs (`batch_size=8`), whereas Models 1–8 comparative sweep and image transfer-learning baselines use early stopping with calibrated epoch budgets documented in `RESULTS_ANALYSIS.md`.
5. **AWS EC2 Cloud Deployment (Supp S.5):** Cloud hosting on AWS EC2/MongoDB is outside local offline reproduction; local model loading and inference verification are provided instead.

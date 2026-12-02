# Research Paper Analysis

**Title:** Multimodal Data Fusion by Integrating IoT-Enabled Sensors and Images for Jamun Crop Disease Detection With Machine Learning  
**Authors:** Pooja Garg, Anusha Mishra, Rameez Raja, Ahlad Kumar, Manjunath V. Joshi, and Vinay S Palaparthy  
**Venue:** IEEE Transactions on Agrifood Electronics, Vol. 3, No. 2, pp. 582–590, September/October 2025 (`DOI: 10.1109/TAFE.2025.3585065`)  
**Supplementary Material:** `supp1-3585065.docx` (Sections S.1–S.5)

---

## 1. Research Objectives & Problem Statement

- **Problem Statement:** Single-modality plant disease detection methods suffer from complementary limitations:
  1. **Image-based methods** (mobile/RGB) only detect diseases after visible leaf symptoms emerge, limiting early warning capability, and struggle under varying lighting or minor healthy-leaf imperfections.
  2. **IoT sensor-based methods** capture environmental/microclimate conditions related to presymptomatic stress, but are vulnerable to sensor failures, missing timestamps, and calibration noise.
  3. **Lab-based methods** (PCR, ELISA, FISH, flow cytometry) are accurate but expensive, slow, and unsuitable for real-time field deployment.
- **Objective:** Design, train, evaluate, and deploy an end-to-end **hybrid multimodal deep learning framework** combining an **MLP** for IoT environmental sensor readings and a **CNN** for leaf images via **feature-level fusion**, classifying Jamun (*Syzygium cumini*) leaves into three health categories: **Leaf Spot (D1)**, **Anthracnose (D2)**, and **Healthy (D3)**.

---

## 2. Research Questions & Hypotheses

1. Does fusing numerical IoT sensor features (via MLP) with spatial leaf image features (via CNN) improve plant disease classification accuracy and robustness over unimodal sensor-only and image-only models?
2. Can class imbalance mitigation (splitting overlapping multi-label sensor rows, modulo-indexed `balanced_custom_generator`, class-weighted loss / random oversampling, and Focal Loss) substantially improve accuracy and minority-class recall compared to training without imbalance handling?
3. Which hybrid architecture depth, learning rate, and dropout combination (Model 1–Model 9 in Table S.I) yields optimal generalization?

---

## 3. Literature Review & Research Gaps (Paper Section I & Supp S.1)

- **Prior Work:** Traditional ML (LR, SVM, RF, NB) on environmental or GLCM features; deep CNN transfer learning (VGG, ResNet, Xception, MobileNet, InceptionResNetV2, EfficientNet); multimodal/hybrid pipelines (DenseNet201-SVM: 87.23%, GLCM-SVM: 90%, DC-GAN-MDFC-ResNet: 88.66%, 3DCNN-RNN: 90%, CNN-ViT: 83.3%, PSO-SVM-KNN: 87%, ResNet101-BiLSTM: 89.7%, ARIMA-LSTM: 2.66 MSE).
- **Identified Gaps:**
  - Lack of validated, synchronized multimodal datasets combining field IoT microclimate sensors and smartphone leaf images for Jamun crop.
  - Unimodal models fail when sensors malfunction or before visual lesions become clear.
  - Most prior studies evaluate on public benchmarks (e.g., PlantVillage) rather than real field-collected multimodal IoT + mobile data with severe class imbalance and sensor faults.

---

## 4. Proposed Methodology & Mathematical Formulation

### 4.1 Architecture Overview (Fig. 4 & Fig. 5)
The hybrid model has five stages:
- **A. Input Data:**
  - Sensor branch input: $x = [x_1, x_2, x_3, x_4, x_5]^T \in \mathbb{R}^5$ representing Ambient Temperature (`AT`), Ambient Humidity (`AH`), Leaf Wetness Duration (`LWD`), Soil Temperature (`ST`), and Soil Moisture (`SM`).
  - Image branch input: RGB leaf image resized to $224 \times 224 \times 3$.
- **B. Sensor MLP Branch:**
  - Hidden layers: ReLU activation $I_i = g\left(\sum_{j=1}^n w_{ij} x_j + b_j\right)$ (Eq. 1).
  - Branch output layer: $y^m = h\left(\sum_{i=1}^m w_{ki} I_i + b_0\right) \in \mathbb{R}^{d_m}$ where $h$ is sigmoid (Eq. 2). For optimal Model 9, configuration is `8-16-32-8` ($d_m = 8$).
- **C. Image CNN Branch:**
  - Convolutional layers with $3 \times 3$ kernels, ReLU activation (Eq. 3), Batch Normalization, $2 \times 2$ Max Pooling (Eq. 4), and Dropout (rate = 0.3 or 0.5).
  - Fig. 5 explicitly illustrates the feature-map progression:
    - Input `(224, 224, 3)` $\rightarrow$ Conv $3\times 3$ `(222, 222, 32)` $\rightarrow$ MaxPool `(109, 109, 64)` (note: after Conv 64 + Pool, yielding 64 channels) $\rightarrow$ Conv `(52, 52, 64)` $\rightarrow$ Conv/Pool `(24, 24, 128)` $\rightarrow$ Pool `(12, 12, 128)` = `18,432` flattened neurons ($12 \times 12 \times 128 = 18,432$! Exact arithmetic match with Fig. 5!).
  - Fully connected dense layers after Flatten: e.g., `32-8-4` (Eq. 5), producing $y^c \in \mathbb{R}^{d_c}$ ($d_c = 4$ in Model 9).
- **D. Feature Fusion:**
  - Concatenation $Y = [y^m, y^c]^T \in \mathbb{R}^{d_m + d_c}$ (Eq. 6). In Model 9: $8 + 4 = 12$ neurons.
- **E. Final Classification MLP:**
  - Hidden layer(s) with ReLU + output layer with **Sigmoid** activation (Eq. 7–8) for 3 classes: `Leaf spot (D1)`, `Anthracnose (D2)`, `Healthy (D3)`. In Model 9: `4-3` layers.

### 4.2 Preprocessing, Splitting, and Class Imbalance Handling (Section III-A, IV-D, IV-E)
1. **Sensor Cleaning:** Replace `INF` values with `0` (already applied in `hybrid_17_vwc_inf_zero.csv`: 1,751 rows).
2. **Multi-label Splitting:** Overlapping multi-label sensor rows (`anthracnose=1` AND `leaf_spot=1`) are split into distinct single-label instances.
3. **Splitting:**
   - Sensor data: stratified 80% train+val / 20% test, then 80/20 of train+val $\rightarrow$ **64% train, 16% val, 20% test**.
   - Image data: stratified **80% train+val / 20% test**, then **80% train / 20% val** (64% / 16% / 20%).
4. **Scaling / Normalization:**
   - Sensor features standardized with `StandardScaler` fit **only on training data** (paper Section III-A also mentions `MinMaxScaler`, while Section IV-D explicitly specifies `StandardScaler` with training statistics to prevent leakage).
   - Image pixels normalized to $[0, 1]$ (`rescale=1./255` via `ImageDataGenerator`).
5. **Multimodal Pairing (`balanced_custom_generator`):**
   - Dynamically pairs sensor rows and images per class using **modulo indexing** so every batch has balanced representation across all 3 classes despite differing counts between sensor and image modalities.
6. **Loss & Optimization:**
   - **Focal Loss:** $\mathrm{FL} = \frac{1}{N}\sum_{i=1}^N (1 - p_i)^\gamma \log(p_i)$ (with negative sign as standard cross-entropy focal loss, Eq. 9) + class-weighted loss / random oversampling.
   - **Optimizer:** Adam with `learning_rate = 0.00001` (`1e-5`) for optimal Model 9.
   - **Training Schedule:** 50 epochs, batch size 8, `ReduceLROnPlateau`, `EarlyStopping`, Dropout 0.3.

---

## 5. Hyperparameter Configurations Evaluated (Supplementary Table S.I & S.II)

| Model | Sensor MLP | Image CNN + FC | Fusion MLP | Learning Rate | Dropout | Reported Loss | Reported Acc |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Model 1 | `8-16-8` | `16-32-64_8-4` | `4-3` | `0.01` | `0.3` | 3% | 78% |
| Model 2 | `8-16-16` | `32-64-64_32-8-4` | `4-3` | `0.001` | `0.3` | 3% | 77% |
| Model 3 | `8-16-16` | `16-32-64_32-8-4` | `4-3` | `0.001` | `0.5` | 2% | 84% |
| Model 4 | `8-16-32` | `16-32-64_8-4` | `4-3` | `0.001` | `0.3` | 2% | 94% |
| Model 5 | `8-16-16-8` | `32-64-64-128_32-8-4` | `4-3` | `0.001` | `0.3` | 3% | 77% |
| Model 6 | `8-16-8` | `16-32-64_8-4` | `4-3` | `0.001` | `0.3` | 3% | 90% |
| Model 7 | `8-16-8` | `16-32-64_8-4` | `4-3` | `0.0001` | `0.3` | 4% | 93% |
| Model 8 | `8-16-32-8` | `16-32-64-128_32-8-4` | `4-3` | `0.00001` | `0.5` | 3% | 80% |
| **Model 9** | **`8-16-32-8`** | **`16-32-64-128_32-8-4`** | **`4-3`** | **`0.00001`** | **`0.3`** | **1%** | **95%** |

Imbalance Ablation (Supp S.4): Without imbalance mitigation $\rightarrow$ loss `0.0985`, accuracy `79.69%`; With mitigation $\rightarrow$ loss `1%` (`0.01`), accuracy `95%`.

---

## 6. Reported Experimental Results (Paper Section V, Fig. 6, Fig. 7, Table II)

- **Sensor-Only Baselines (Fig. 6a):** Logistic Regression: `73%`, SVM: `83%`, FFNN: `82%`, MLP: `84%`, LSTM: `80%`, GRU: `80%`.
- **Image-Only Baselines (Fig. 6b):** Xception: `84%`, MobileNetV2: `83%`, NASNetMobile: `81%`, CNN_deeper: `77%`, CNN_Residual: `78%`.
- **Proposed Hybrid Model 9 (Table II & Fig. 7):**
  - Overall Accuracy: `95%` (1,321 / 1,400 from Fig. 7 confusion matrix = `94.36%`, rounded to `95%` in Table II/text).
  - Leaf Spot: Precision `0.93`, Recall `0.92`, F1 `0.92`, Support `432` (CM: `[396, 29, 7]`).
  - Anthracnose: Precision `0.93`, Recall `0.95`, F1 `0.94`, Support `529` (CM: `[25, 502, 2]`).
  - Healthy: Precision `0.98`, Recall `0.96`, F1 `0.97`, Support `439` (CM: `[5, 11, 423]`).
  - Bootstrap 95% CI: Precision `[0.93, 0.95]`, Recall `[0.93, 0.95]`, F1 `[0.93, 0.95]`.

---

## 7. Reproducibility Gaps, Missing Details & Documented Assumptions

1. **Sensor-to-Image Pairing Mechanism:** The dataset does not contain a direct sample ID linking a specific `.jpg` image to a specific sensor row. Paper Section IV-D resolves this during training using `balanced_custom_generator` (class-conditioned sampling with modulo indexing). **Important subtlety for evaluation:** Paper Table II reports `Support = 432 + 529 + 439 = 1,400` on test evaluation, which implies class-conditioned balanced/oversampled test pair construction rather than natural raw test proportions (where raw test images are 478 Anthracnose, 230 Healthy, 132 Leaf spot = 840 images). We will evaluate and report **both** (a) natural stratified test distribution pairing and (b) balanced modulo-paired test evaluation (matching the paper's protocol), plus **temporal/date-aware splitting** to diagnose autocorrelation leakage!
2. **CSV Row Count Difference:** Paper states 6,227 sensor rows; `hybrid_17_vwc_inf_zero.csv` contains 6,216 rows (11 rows difference). Exact `1,751` zeroed `Soil_Moisture_Sensor` rows match.
3. **CNN Channel Progression Detail:** Fig. 5 shows `(222,222,32) -> (109,109,64) -> (52,52,64) -> (24,24,128)` and `18432` flattened neurons ($12\times 12\times 128 = 18432$), which corresponds to `Conv(16)`/`Conv(32)`/`Conv(64)`/`Conv(128)` blocks with `3x3` valid convolutions and `2x2` max pooling. We will implement the exact `16-32-64-128` Conv + `32-8-4` Dense architecture (and verify flattened dimension).
4. **Scaler Mention:** Section III-A mentions `MinMaxScaler`, whereas Section IV-D specifies `StandardScaler` fit on training data. We follow Section IV-D (`StandardScaler` fit strictly on training split) and compare/document this clearly.
5. **AWS EC2 Cloud Deployment (Section S.5):** Cloud hosting on AWS EC2 / MongoDB is an infrastructure deployment aspect outside local offline ML reproduction; we can provide a clean local inference script/API wrapper for loading the saved model without claiming AWS benchmarking.
6. **Hardware Constraint Note:** Local GPU is an NVIDIA GeForce MX330 (2 GB VRAM) with 8 CPU cores; batch size 8 at $224 \times 224$ fits comfortably in CPU/RAM or 2 GB GPU, though training 9 models + 5 image baselines for 50 epochs each must be carefully timed and optimized (e.g., pre-loading/caching resized $224 \times 224$ images in RAM/memmap so disk JPEG decoding of 4624x2084 images doesn't bottleneck 50 epochs!).

# Dataset Analysis & Exploratory Data Audit

**Project:** Multimodal Data Fusion by Integrating IoT-Enabled Sensors and Images for Jamun Crop Disease Detection  
**Audit Sources:** `hybrid_17_vwc_inf_zero.csv`, `Anthracnose/Anthracnose/*.jpg`, `Healthy/Healthy/*.jpg`, `leaf_spot/leaf_spot/*.jpg`, and `01_EDA_Plant_Disease.ipynb`

---

## 1. Sensor Dataset Overview (`hybrid_17_vwc_inf_zero.csv`)

- **Dimensions:** `6,216` rows $\times$ `12` columns (plus parsed `Date` column during loading).
- **Temporal Span:** `2023-03-15 21:22:03` to `2023-09-20 17:14:44` across `165` unique calendar dates (sampled ~every 30 minutes).
- **Missing Values (`NaN`) & Duplicates:** `0` missing (`NaN`) cells and `0` exact duplicate rows (`results/figures/01_eda_missing_and_anomalies.png`).
- **Paper Alignment:** Paper Section III-A reports `6,227` retained readings (out of `8,880` raw timestamps after removing `2,637` sensor outages and `16` outliers) and `1,751` `INF` soil-moisture values replaced with `0`. Our CSV has `6,216` rows (11 fewer than 6,227) and **exactly `1,751` rows** where `Soil_Moisture_Sensor == 0.0`.

### 1.1 Schema & Data Types
| Column | Dtype | Role | Domain / Range Notes |
| :--- | :--- | :--- | :--- |
| `DateTime` | `datetime64` | Timestamp | 30-minute sampling intervals with multi-day sensor outage gaps |
| `Ambient_Temperature` | `float64` | Model Input ($x_1$) | Ambient air temperature (°C) |
| `Ambient_Humidity` | `float64` | Model Input ($x_2$) | Relative humidity (%); 15 negative fault rows observed |
| `Soil_Temperature` | `float64` | Model Input ($x_4$) | Root-zone soil temperature (°C) |
| `Leaf_Wetness_Duration` | `float64` | Model Input ($x_3$) | Derived wetness duration (hours) |
| `Soil_Moisture_Sensor` | `float64` | Raw Capacitance Signal | `0.0` in 1,751 rows (`INF->0` replacement); monotonic inverse to VWC (`Spearman = -1.0`) |
| `Soil_Moisture` | `float64` | Model Input ($x_5$) | Calibrated Volumetric Water Content (VWC %); constant `91.109%` when raw sensor = `0.0` |
| `Month` | `object` | Calendar Month | March–September 2023 |
| `Hours` | `int64` | Hour of Day | `0` to `23` |
| `anthracnose` | `int64` | Target Flag | Binary indicator (`0` or `1`) |
| `leaf_spot` | `int64` | Target Flag | Binary indicator (`0` or `1`) |
| `Healthy` | `int64` | Target Flag | Binary indicator (`0` or `1`) |

---

## 2. Statistical Summary & Outlier Audit

| Feature | Mean | Std | Min | 25% | 50% | 75% | Max | IQR Outliers |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Ambient_Temperature` (°C) | 33.308 | 6.066 | 14.475 | 30.438 | 33.400 | 36.795 | 55.848 | 408 (6.6%) |
| `Ambient_Humidity` (%) | 74.829 | 24.783 | -19.349 | 55.145 | 80.266 | 100.000 | 100.000 | 2 (0.0%) |
| `Leaf_Wetness_Duration` (hr) | 2.086 | 5.929 | 0.000 | 0.000 | 0.000 | 0.000 | 67.824 | 1,375 (22.1%) |
| `Soil_Temperature` (°C) | 22.266 | 3.937 | 9.132 | 20.397 | 23.259 | 24.847 | 29.446 | 390 (6.3%) |
| `Soil_Moisture` (%) | 38.437 | 33.677 | 3.880 | 12.455 | 19.108 | 91.109 | 91.109 | 0 (0.0%) |
| `Soil_Moisture_Sensor` (raw) | 2233.815 | 1560.874 | 0.000 | 0.000 | 2599.071 | 3184.650 | 7098.651 | 0 (0.0%) |

### Key Data Quality Findings
1. **Physically Impossible Humidity (`15` rows):** `Ambient_Humidity` drops below `0%` (down to `-19.349%`) in 15 late-August/September records (`results/figures/01_eda_missing_and_anomalies.png`).
2. **Piecewise Soil Moisture Artifact (`1,751` rows):** Wherever `Soil_Moisture_Sensor == 0.0` (from `INF -> 0` replacement), `Soil_Moisture` maps to an identical constant `91.109284%`, creating the bimodal spike visible in `results/figures/03_eda_sensor_distributions_boxplots.png` and `05_eda_sensor_timeseries.png`.
3. **Zero-Inflated `Leaf_Wetness_Duration`:** More than 75% of 30-minute readings are `0.0` hours, so all non-zero wetness events appear as IQR statistical "outliers" (22.1%)—physically representing true dew/rain wetness episodes rather than errors, so they must **not** be removed.

---

## 3. Target Variable & Multi-Label Analysis

- **Raw Multi-Label Combinations (`n = 6,216`):**
  - `Healthy` only `(0, 0, 1)`: **4,372** (70.33%)
  - `Anthracnose + Leaf Spot` `(1, 1, 0)`: **806** (12.97%)
  - `Leaf Spot` only `(0, 1, 0)`: **569** (9.15%)
  - `Anthracnose` only `(1, 0, 0)`: **469** (7.55%)
- **Expanded Single-Label Format (Paper Section IV-D, `n = 7,022`):**
  - Splitting the 806 co-occurring disease rows produces **1,375** `leaf_spot` (19.58%), **1,275** `anthracnose` (18.16%), and **4,372** `Healthy` (62.26%) instances (`results/figures/02_eda_class_distributions.png`).

---

## 4. Correlation, Feature Relationships & Class Separability

- **Feature Correlations (`results/figures/04_eda_correlation_heatmap.png`):**
  - Strong physical coupling between `Ambient_Temperature` and `Soil_Temperature` ($r = +0.86$).
  - Strong inverse relationship between raw `Soil_Moisture_Sensor` and calibrated `Soil_Moisture` ($r = -0.95$ Pearson, $-1.00$ Spearman), confirming `Soil_Moisture_Sensor` is redundant if calibrated `Soil_Moisture` is retained (matching the paper's selection of the 5 calibrated physical features).
  - `Ambient_Humidity` exhibits the highest linear correlation with disease flags (`+0.36` with `anthracnose`, `+0.29` with `leaf_spot`, `-0.32` with `Healthy`).
- **Kruskal-Wallis Non-Parametric Separability (`01_EDA_Plant_Disease.ipynb`):**
  - All 5 sensor features differ significantly across disease combinations ($p < 10^{-18}$ for all 5; `Ambient_Temperature` $H=1246.65$, `Ambient_Humidity` $H=1229.28$, `Soil_Temperature` $H=769.48$, `Leaf_Wetness_Duration` $H=527.60$, `Soil_Moisture` $H=90.75$).
- **Monthly Seasonality (`results/figures/06_eda_monthly_disease_distribution.png`):**
  - March has only Healthy labels (`633`). Disease occurrences surge in June and peak in **August 2023** (`427` co-occurring, `136` leaf spot only, `111` anthracnose only), aligning with Paper Section III-B and Supp Fig. S.2.

---

## 5. Data Leakage & Temporal Structure Audit

- **30-Minute Autocorrelation Risk:** Chronological analysis shows labels persist in contiguous multi-hour/multi-day episodes (392 contiguous runs across 165 dates). Consequently, random row-level `train_test_split` places adjacent 30-minute readings from the same day in both train and test splits—inflating sensor-only accuracy relative to a strict calendar-day `StratifiedGroupKFold` split. Both splits are evaluated and compared in `RESULTS_ANALYSIS.md`.
- **Scaling Leakage Prevention:** `StandardScaler` is fit exclusively on the 64% training split before transforming validation and test sets.

---

## 6. Image Dataset Overview (`4,195` Leaf Images)

| Class | Folder Path | Image Count | Share (%) | Capture Date Span | Resolution | Corrupt Files |
| :--- | :--- | ---: | ---: | :--- | :--- | ---: |
| `anthracnose` | `../Anthracnose/Anthracnose` | 2,389 | 56.95% | 2023-03-13 to 2023-09-27 | 4624 $\times$ 2084 | 0 |
| `healthy` | `../Healthy/Healthy` | 1,148 | 27.37% | 2023-03-13 to 2023-10-02 | 4624 $\times$ 2084 | 0 |
| `leaf_spot` | `../leaf_spot/leaf_spot` | 658 | 15.69% | 2023-03-17 to 2023-09-27 | 4624 $\times$ 2084 | 0 |
| **Total** | — | **4,195** | **100.00%** | **2023-03-13 to 2023-10-02** | **4624 $\times$ 2084** | **0** |

### Key Image Findings
1. **Exact Paper Match:** Image counts (`2,389 / 1,148 / 658 = 4,195`) match Paper Section III-B identically.
2. **Modality Class-Imbalance Inversion:** Sensor data is dominated by `Healthy` (62.3%), whereas image data is dominated by `Anthracnose` (56.9%) with `Leaf Spot` as the minority (15.7%). Modulo-indexed balanced batching (`BalancedMultimodalSequence`) directly resolves this dual imbalance.
3. **Visual Quality (`results/figures/07_eda_sample_leaf_images.png`):** Field-captured smartphone images show natural lighting variations, soil backgrounds, and occasional black vertical letterbox padding on portrait-oriented photos.

---

## 7. Generated EDA Figures

All visualizations are saved in `results/figures/`:
- `01_eda_missing_and_anomalies.png` — Missing-value heatmap & sensor anomaly counts
- `02_eda_class_distributions.png` — Multi-label, expanded sensor, and image class distributions
- `03_eda_sensor_distributions_boxplots.png` — Histograms, KDEs, and boxplots of all 5 sensor inputs
- `04_eda_correlation_heatmap.png` — Feature & target correlation matrix
- `05_eda_sensor_timeseries.png` — Six-month chronological sensor trajectories
- `06_eda_monthly_disease_distribution.png` — Monthly disease prevalence (March–September 2023)
- `07_eda_sample_leaf_images.png` — Representative 224 $\times$ 224 leaf samples per class

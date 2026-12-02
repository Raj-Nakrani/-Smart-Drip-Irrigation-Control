# Project Audit & Repository Inventory

**Workspace Root:** `D:\DAU\Minor_Project`  
**Audit Date:** 2026-11-26  

---

## 1. Complete Folder Structure

```text
D:\DAU\Minor_Project\
├── 01_EDA_Plant_Disease.ipynb
├── hybrid_17_vwc_inf_zero.csv
├── Multimodal_Data_Fusion_by_Integrating_IoT-Enabled_Sensors_and_Images_for_Jamun_Crop_Disease_Detection_With_Machine_Learning.pdf
├── pairplot.png
├── supp1-3585065.docx
├── Anthracnose\
│   └── Anthracnose\
│       └── [2,389 .jpg images: 20230313_181117.jpg ... 20230927_*.jpg]
├── Healthy\
│   └── Healthy\
│       └── [1,148 .jpg images: 20230313_180333.jpg ... 20231002_*.jpg]
└── leaf_spot\
    └── leaf_spot\
        └── [658 .jpg images: 20230317_113933.jpg ... 20230927_*.jpg]
```

No hidden files, configuration files, `src/` modules, `requirements.txt`, or trained model artifacts exist at the time of inspection.

---

## 2. Inventory & Description of All Relevant Files

| Path | Type | Size / Count | Description & Role |
| :--- | :--- | :--- | :--- |
| `Multimodal_Data_Fusion_by_Integrating_IoT-Enabled_Sensors_and_Images_for_Jamun_Crop_Disease_Detection_With_Machine_Learning.pdf` | Research Paper (PDF) | 3,092,385 bytes (9 pages) | Primary IEEE TAFE (Vol. 3, No. 2, Sep/Oct 2025) paper by Garg et al. defining the multimodal MLP-CNN fusion methodology. |
| `supp1-3585065.docx` | Supplementary Material (DOCX) | 3,073,425 bytes | Supplementary Sections S.1–S.5 containing 9 hybrid model configurations (Table S.I), ablation accuracies/losses (Table S.II), imbalance mitigation comparison, and deployment notes. |
| `hybrid_17_vwc_inf_zero.csv` | Tabular Sensor Dataset (CSV) | 592,484 bytes (6,216 rows, 12 cols) | IoT sensor dataset recorded ~every 30 min (2023-03-15 to 2023-09-20) with `INF` replaced by `0` and VWC `Soil_Moisture` computed. |
| `Anthracnose/Anthracnose/*.jpg` | Leaf Image Dataset | 2,389 `.jpg` files | Smartphone-captured Jamun leaf images labeled Anthracnose (2023-03-13 to 2023-09-27, 4624x2084 sample resolution). |
| `Healthy/Healthy/*.jpg` | Leaf Image Dataset | 1,148 `.jpg` files | Smartphone-captured Jamun leaf images labeled Healthy (2023-03-13 to 2023-10-02, 4624x2084 sample resolution). |
| `leaf_spot/leaf_spot/*.jpg` | Leaf Image Dataset | 658 `.jpg` files | Smartphone-captured Jamun leaf images labeled Leaf Spot (2023-03-17 to 2023-09-27, 4624x2084 sample resolution). |
| `01_EDA_Plant_Disease.ipynb` | Jupyter Notebook | 1,470,282 bytes (55 cells) | Existing partial EDA notebook analyzing `hybrid_17_vwc_inf_zero.csv` (summary stats, class counts, distributions, correlations, data quality, temporal runs, and auxiliary irrigation targets). |
| `pairplot.png` | Image Artifact | 373,724 bytes | Seaborn pairplot of the 6 numerical columns from `hybrid_17_vwc_inf_zero.csv`. |

---

## 3. Research Documents Discovered

1. **Main Paper:** *Multimodal Data Fusion by Integrating IoT-Enabled Sensors and Images for Jamun Crop Disease Detection With Machine Learning* (Pooja Garg, Anusha Mishra, Rameez Raja, Ahlad Kumar, Manjunath V. Joshi, Vinay S Palaparthy; IEEE Transactions on Agrifood Electronics, Vol. 3, No. 2, Sep/Oct 2025, DOI `10.1109/TAFE.2025.3585065`).
2. **Supplementary Material (`supp1-3585065.docx`):** Sections S.1 (Literature), S.2 (Data Preprocessing details), S.3 (Table S.I: 9 Hybrid MLP-CNN model configurations + equations for P/R/F1), S.4 (Table S.II: results across 9 models + imbalance vs. no-imbalance comparison), S.5 (AWS EC2 deployment benchmarks).

---

## 4. Dataset Files Discovered

1. **Sensor Dataset (`hybrid_17_vwc_inf_zero.csv`):**
   - **Dimensions:** 6,216 rows x 12 columns (`DateTime`, `Ambient_Temperature`, `Ambient_Humidity`, `Soil_Temperature`, `Leaf_Wetness_Duration`, `Soil_Moisture_Sensor`, `Soil_Moisture`, `Month`, `Hours`, `anthracnose`, `leaf_spot`, `Healthy`).
   - **Paper Alignment:** Paper Section III-A reports 6,227 rows after excluding 2,637 missing timestamps and 16 outliers from 8,880 raw rows; our CSV has 6,216 rows (11 rows difference). Crucially, it has **exactly 1,751 rows** where `Soil_Moisture_Sensor == 0.0`, matching the paper's statement: *"1751 INF values are identified and replaced with 0"*.
   - **Data Quality Findings (verified in `01_EDA_Plant_Disease.ipynb` & CSV inspection):**
     - Zero missing (`NaN`) values and zero duplicate rows.
     - 15 rows have negative `Ambient_Humidity` (min `-19.34876%`), physically impossible for relative humidity.
     - When `Soil_Moisture_Sensor == 0.0` (1,751 rows), `Soil_Moisture` equals a constant `91.10928364167549` (piecewise VWC artifact).
     - Labels are multi-label binary flags: Healthy only `(0,0,1)` = 4,372; Anthracnose only `(1,0,0)` = 469; Leaf Spot only `(0,1,0)` = 569; Anthracnose + Leaf Spot `(1,1,0)` = 806.
2. **Image Dataset (`Anthracnose/Anthracnose`, `Healthy/Healthy`, `leaf_spot/leaf_spot`):**
   - **Counts:** 2,389 Anthracnose + 1,148 Healthy + 658 Leaf Spot = **4,195 images total**.
   - **Paper Alignment:** **Exact 100% count match** with Paper Section III-B ("2389 images of anthracnose, 1148 healthy photos, and 658 pictures of leaf spots").
   - **Structure Note:** Each class folder has a nested folder of the same name (`Anthracnose/Anthracnose/*.jpg`).

---

## 5. Existing Code, Notebooks, and Implementations

- **`01_EDA_Plant_Disease.ipynb`:**
  - **Completed:** Basic CSV loading, `.info()`, `.describe()`, null/duplicate checks, class and label-combination counts, histograms, KDEs, boxplots, correlation heatmap, pairplot, time-series plot of `Ambient_Temperature`, physically impossible humidity audit, Kruskal-Wallis separability tests across disease classes, Paper Table I rule-consistency check, temporal episode/run-length leakage check, Spearman correlation between raw `Soil_Moisture_Sensor` and calibrated `Soil_Moisture` (`-1.0`), and exploratory irrigation target definitions.
  - **Inconsistencies Identified:**
    1. Cell 0 states *"MLP for sensor-based irrigation scheduling"*, whereas the research paper uses **MLP for sensor-based disease feature extraction** fused with CNN image features for **3-class disease classification** (`Leaf spot`, `Anthracnose`, `Healthy`).
    2. Cells 52–53 define irrigation targets (`Soil_Moisture < 30` and `< q25`) not present in the paper.
    3. The existing notebook performs **no image EDA**, **no preprocessing pipelines**, **no model training**, and **no evaluation**.
- **Missing Components:**
  - Modular Python codebase (`src/`), configuration (`config/config.yaml`), `requirements.txt`, `main.py`.
  - Complete image EDA & quality verification.
  - Preprocessing pipelines (overlapping multilabel splitting, stratified 64/16/20 & 80/20 splits, leak-free `StandardScaler`, image resizing to 224x224 & normalization, `balanced_custom_generator` with modulo indexing).
  - Sensor-only baselines (Logistic Regression, SVM, FFNN, MLP, LSTM, GRU).
  - Image-only baselines (Xception, MobileNetV2, NASNetMobile, CNN_deeper, CNN_Residual).
  - Hybrid MLP-CNN models (Model 1–Model 9 configurations from Table S.I, Focal Loss + Adam, ReduceLROnPlateau, EarlyStopping, imbalance vs. no-imbalance ablation).
  - Evaluation metrics, bootstrap confidence intervals, ROC-AUC, confusion matrices, interpretability (feature importance / SHAP / Grad-CAM), and full documentation.

---

## 6. Dependencies and Environment Information

- **OS:** Windows 11 (`Windows-11-10.0.26340-SP0`), `AMD64`, 8 logical CPUs.
- **GPU:** NVIDIA GeForce MX330 (2 GB VRAM, CUDA Driver 13.0).
- **Python Found:** `C:\Users\rajna\AppData\Local\Programs\Python\Python313\python.exe` (Python 3.13.6). Currently only Jupyter/IPython core packages are installed (`numpy`, `pandas`, `scikit-learn`, `tensorflow`/`torch`, `matplotlib`, `seaborn`, `pillow` are NOT yet installed).
- **Package Compatibility Verified:** PyPI indexes `tensorflow` (2.20.0, 2.21.0), `torch` (2.6.0–2.15.0), and `scikit-learn` (up to 1.9.1) for Python 3.13.

---

## 7. Recommended Implementation Strategy & Architecture

To preserve all original files untouched (`D:\DAU\Minor_Project\*`), all new code, configs, notebooks, models, results, and documentation will be organized cleanly under `D:\DAU\Minor_Project\Project\`:

```text
D:\DAU\Minor_Project\Project\
├── config/config.yaml
├── src/
│   ├── __init__.py
│   ├── data_loader.py          # Load sensor CSV + image paths, split multilabel, stratified splits
│   ├── preprocessing.py        # Leak-free scaling, image preprocessing, balanced multimodal generator
│   ├── feature_engineering.py  # Feature selection, cleaning options, temporal/domain features
│   ├── model.py                # Sensor baselines, Image baselines, Hybrid MLP-CNN (Models 1-9)
│   ├── train.py                # Training loops, Focal Loss, callbacks, checkpointing, seeding
│   ├── evaluate.py             # Accuracy, P/R/F1, ROC-AUC, confusion matrix, bootstrap CIs, XAI
│   └── visualization.py        # Publication-quality EDA, training curves, comparison, XAI plots
├── notebooks/
│   ├── 01_Data_Inspection.ipynb
│   ├── 02_EDA.ipynb
│   ├── 03_Preprocessing.ipynb
│   ├── 04_Feature_Engineering.ipynb
│   ├── 05_Model_Training.ipynb
│   └── 06_Model_Evaluation.ipynb
├── models/                     # Saved trained models & scalers
├── results/
│   ├── figures/
│   ├── metrics/
│   ├── predictions/
│   └── logs/
├── reports/
│   └── TECHNICAL_REPORT.md
├── main.py
├── requirements.txt
├── README.md
├── PROJECT_AUDIT.md
├── RESEARCH_ANALYSIS.md
├── DATASET_ANALYSIS.md
├── METHODOLOGY_IMPLEMENTATION.md
├── RESULTS_ANALYSIS.md
└── .gitignore
```

### Task Checklist
- [x] Phase 0: Complete recursive repository inspection & `PROJECT_AUDIT.md`
- [ ] Phase 1: Deep research paper & supplementary analysis (`RESEARCH_ANALYSIS.md`)
- [ ] Phase 2: Environment setup (`venv` inside `Project/.venv` or Python 3.13 packages + `requirements.txt`)
- [ ] Phase 3: Complete sensor + image dataset audit & EDA (`DATASET_ANALYSIS.md` + figures)
- [ ] Phase 4: Implement modular pipeline (`src/`, `config/config.yaml`, `main.py`, `METHODOLOGY_IMPLEMENTATION.md`)
- [ ] Phase 5: Train & evaluate sensor baselines, image baselines, and Hybrid MLP-CNN (Model 1–9 + ablation)
- [ ] Phase 6: Interpretability, visualizations, and comparison with paper (`RESULTS_ANALYSIS.md`)
- [ ] Phase 7: Create & execute all 6 Jupyter notebooks end-to-end
- [ ] Phase 8: Final documentation (`README.md`, `reports/TECHNICAL_REPORT.md`) and full verification

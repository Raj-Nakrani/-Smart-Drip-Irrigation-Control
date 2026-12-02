# Research-Based Improvement Study: Jamun Leaf Disease Detection (Hugging Face MobileNetV2)

**Date:** December 1, 2026  
**Original Production Model (Preserved Untouched):** `models/hf_mobilenetv2_jamun`  
**Irrigation System Impact:** None (Smart Drip Irrigation modules and thresholds remain 100% isolated and unchanged)

---

## Executive Summary & Final Model Selection Decision

Four controlled configurations (**Experiments A, B, C, and D**) were audited, trained, and evaluated on the exact same held-out stratified test split (**N = 839 images**, plus an additional **N = 804** leakage-filtered subset excluding exact/near-duplicates across splits):

- **Baseline Model A (`models/hf_mobilenetv2_jamun`)** was reproduced identically: **`94.16%` Accuracy**, **`0.9265` Macro Precision**, **`0.9532` Macro Recall**, **`0.9388` Macro F1**, **`0.9418` Weighted F1**, **`0.9930` Macro ROC-AUC** (`49` test errors: `24` Anthracnose $\rightarrow$ Healthy, `14` Anthracnose $\rightarrow$ Leaf Spot, `7` Healthy $\rightarrow$ Anthracnose, `4` Leaf Spot $\rightarrow$ Anthracnose).
- **Candidate D (`models/experiments/mobilenetv2_classweighted`)** matched `94.16%` Accuracy (`790/839`), achieved the highest **Macro F1 (`0.9408`, +0.0020)** and **Macro Precision (`0.9343`, +0.0078)**, lifted **Leaf Spot F1** (`0.9343` $\rightarrow$ `0.9517`), and improved **Anthracnose Recall** (`92.05%` $\rightarrow$ `93.51%`, cutting `Anth->LeafSpot` `14` $\rightarrow$ `9` and `Anth->Healthy` `24` $\rightarrow$ `22`) in **`39.6 min`**. However, this traded **Healthy Recall** (`96.94%` $\rightarrow$ `93.89%`, increasing `Healthy->Anthracnose` `7` $\rightarrow$ `14`), lowered **Macro Recall** (`0.9532` $\rightarrow$ `0.9479`), lowered **Macro ROC-AUC** (`0.9930` $\rightarrow$ `0.9912`), and slipped slightly on the leakage-filtered clean test set (`94.15%` $\rightarrow$ `94.03%`).
- **Decision (Phase 5 Criterion):** **Retain the existing `models/hf_mobilenetv2_jamun` as the active Streamlit production model**, while preserving all three candidate checkpoints under `models/experiments/` as reproducible ablation artifacts. None of Experiments B, C, or D demonstrated a strictly dominant generalization improvement across both the full test set (`N=839`) and the deduplicated clean test set (`N=804`).
- **Critical Deployment Discovery:** The largest single real-world accuracy bottleneck is **not** model weights—it is an **aspect-ratio preprocessing mismatch** between training (`224x224` full-leaf resize $\rightarrow$ **`94.16%`**) and `AutoImageProcessor` (`shortest_edge=256` + `center_crop=224` on `4624x2084` field images $\rightarrow$ **`75.57%`**, losing `18.59%` accuracy by cropping off leaf margins). Fixing that alignment in an explicit future version offers the highest-leverage improvement.

---

## 1. Phase 1: Dataset Audit Findings

Audit script: [experiments_audit.py](file:///D:/DAU/Minor_Project/Project/experiments_audit.py) | Outputs: [dataset_audit_summary.json](file:///D:/DAU/Minor_Project/Project/results/experiments/audit/dataset_audit_summary.json), [dataset_audit_overview.png](file:///D:/DAU/Minor_Project/Project/results/experiments/audit/dataset_audit_overview.png)

### 1.1 Class Distribution, Quality, and Resolution
All **4,195** smartphone field photographs share uniform native landscape/high-res geometry (**`4624 x 2084` px** across every single image) with **zero corrupted files**:

| Class | Total Images | Share (%) | Train (64%) | Val (16%) | Test (20%) | Copy-Suffix Files `(*).jpg` | Mean Brightness | Mean Contrast (SD) | Median Sharpness (LapVar) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Leaf Spot** (`leaf_spot`) | `658` | `15.69%` | `421` | `105` | `132` | `108` | `157.90` | `29.35` | `112.50` |
| **Anthracnose** (`anthracnose`) | `2,389` | `56.95%` | `1,528` | `383` | `478` | `9` | `152.09` | `29.51` | `136.97` |
| **Healthy** (`healthy`) | `1,148` | `27.37%` | `735` | `184` | `229` | `36` | `150.86` | `30.24` | `103.91` |
| **Total** | **`4,195`** | **`100.0%`** | **`2,684`** | **`672`** | **`839`** | **`153`** | — | — | — |

Quality outliers were minimal (`0` overexposed images `>210`; `19` low-light images `<50`; `20` low-sharpness images `<30`). However, **Anthracnose dominates at `56.95%` (`3.63x` larger than `Leaf Spot` at `15.69%`)**.

### 1.2 Duplicate, Label Consistency, and Split Leakage Audit
Inspecting `stratified_train_val_test_split(..., seed=42)` in [data_loader.py](file:///D:/DAU/Minor_Project/Project/src/data_loader.py#L196-L220) revealed random row-level splitting without duplicate grouping:

- **Exact Byte Duplicates (`SHA-256`):** **`112` duplicate clusters (`224` files)** across the folders.
- **Exact Cross-Class Label Conflict (`1` confirmed mislabel/conflict):**
  - `20230922_094916.jpg` (`img_idx = 2858`, split=`train`) is labeled **`anthracnose`**, while the byte-identical copy `20230922_094916 (1).jpg` (`img_idx = 4146`, split=`train`, `SHA-256: dfa961aeb033...`) is labeled **`healthy`**.
- **Train/Val-to-Test Leakage:**
  - **`31` test images (`3.7%` of test split)** have **byte-for-byte identical SHA-256 duplicates** in `train` or `val`.
  - **`35` test images (`4.2%`)** have perceptual **64-bit `dHash` Hamming distance $\le 4$** (including `33` exact `dHash = 0` matches and `2` cross-class near-duplicates) recorded in [near_duplicate_test_trainval_pairs.csv](file:///D:/DAU/Minor_Project/Project/results/experiments/audit/near_duplicate_test_trainval_pairs.csv).
  - **`131 / 132`** unique test capture dates also appear in `train` because smartphone field sessions photographed multiple angles of the same orchard canopy on the same days.
- **Methodology Consequence:** While all experiments were evaluated on the exact `N = 839` test set for direct baseline comparison, we **also evaluated every experiment on the leakage-filtered `N = 804` subset** (`839 - 35`) to measure true unseen generalization honestly.

---

## 2. Phase 2: Baseline Reproduction & Error Investigation

Outputs: [baseline_reproduction_summary.json](file:///D:/DAU/Minor_Project/Project/results/experiments/baseline/baseline_reproduction_summary.json), [baseline_test_misclassifications.csv](file:///D:/DAU/Minor_Project/Project/results/experiments/baseline/baseline_test_misclassifications.csv), [baseline_memmap_cm.png](file:///D:/DAU/Minor_Project/Project/results/experiments/baseline/baseline_memmap_cm.png), [hf_mobilenetv2_curves.png](file:///D:/DAU/Minor_Project/Project/results/figures/hf_mobilenetv2_curves.png)

### 2.1 Reproduced Metrics & Pipeline Mismatch Discovery
- **Memmap `224x224` Eval Pipeline** (matches `train_hf_mobilenetv2.py` & [hf_mobilenetv2_metrics.json](file:///D:/DAU/Minor_Project/Project/results/metrics/hf_mobilenetv2_metrics.json)):
  - **Accuracy:** `0.9416` (`94.16%`) | **Macro P:** `0.9265` | **Macro R:** `0.9532` | **Macro F1:** `0.9388` | **Weighted F1:** `0.9418` | **Macro ROC-AUC:** `0.9930`
  - **Confusion Matrix** (`rows = True [Leaf Spot, Anthracnose, Healthy]`, `cols = Pred`):
    - Leaf Spot (`132`): `[128, 4, 0]` (`96.97%` recall, `90.14%` precision, `F1 = 0.9343`)
    - Anthracnose (`478`): `[14, 440, 24]` (`92.05%` recall, `97.56%` precision, `F1 = 0.9473`)
    - Healthy (`229`): `[0, 7, 222]` (`96.94%` recall, `90.24%` precision, `F1 = 0.9347`)
- **HF `AutoImageProcessor` Eval Pipeline** (`shortest_edge=256 -> center_crop 224x224` as used by `predict.py`):
  - **Accuracy:** `0.7557` (`75.57%`) | **Macro F1:** `0.6799` | **Leaf Spot Recall:** `39.39%` | **Healthy Recall:** `53.28%`
  - **Cause:** Because field photos are `4624x2084` (`2.22:1`), `shortest_edge=256` followed by `224x224` center crop trims off peripheral leaf edges and lesion clusters (`78/132` Leaf Spot and `107/229` Healthy misclassified as Anthracnose).

### 2.2 Investigation of Anthracnose $\leftrightarrow$ Healthy Misclassifications
Out of **49** total baseline test errors (`N=839`), **31 (`63.3%`)** occurred between **Anthracnose** and **Healthy** (`24` Anthracnose $\rightarrow$ Healthy + `7` Healthy $\rightarrow$ Anthracnose):
1. **Lighting / Shadow Suppression:** Misclassified `Anthracnose -> Healthy` images were noticeably dimmer (`mean brightness = 137.93` on `224x224` memmap / `133.81` full-res vs `149.55` for correctly classified Anthracnose), often late-evening captures (`18:50–19:18`, e.g., `20230822_185447.jpg` predicted Healthy at `99.64%`, `20230428_181952.jpg`, `20230401_191852.jpg`) where dark lesions blend into shadowed leaf lamina.
2. **Aggressive Linear Class Weighting Bias:** `train_hf_mobilenetv2.py` weighted classes at `[2.1251, 0.5855, 1.2172]`, giving `Healthy` **`2.08x`** the misclassification penalty of `Anthracnose` and making borderline anthracnose lesions lean toward `Healthy`.
3. **Conflicting Duplicate Label in Train:** `20230922_094916.jpg` (`anthracnose`) vs `20230922_094916 (1).jpg` (`healthy`) introduces ambiguous class supervision right along the Anthracnose/Healthy boundary.

---

## 3. Phase 3: Controlled Experiment Configurations

Experiment script: [run_disease_experiments.py](file:///D:/DAU/Minor_Project/Project/run_disease_experiments.py) | All runs use identical split (`seed=42`), base HF checkpoint (`linkanjarad/mobilenet_v2_1.0_224-plant-disease-identification`), `batch_size=32`, Stage 1 head warmup + Stage 2 fine-tuning with CosineAnnealingLR, and best validation-loss checkpoint restoration.

| Exp | Saved Artifact Directory | Isolated Single Variable Changed | Aug Mode (Train Only) | Stage 2 Scope & LR | Loss Class Weights `[Leaf Spot, Anthracnose, Healthy]` | Epochs (Best / Completed) |
| :---: | :--- | :--- | :--- | :--- | :--- | :---: |
| **A** | `models/hf_mobilenetv2_jamun` | **Baseline** (unchanged production model) | H-flip `0.5`, V-flip `0.3` | Full (`2.23M`), `lr=5e-5` | Linear balanced `[2.1251, 0.5855, 1.2172]` | Best @ `11` (`5h + 6ft`) |
| **B** | [mobilenetv2_augmented](file:///D:/DAU/Minor_Project/Project/models/experiments/mobilenetv2_augmented) | **Training-Only Augmentation** | H-flip `0.5`, Rot $\pm 15^\circ$, Crop `0.8-1.0`, Brightness `0.82-1.18`, Contrast `0.85-1.20` | Full (`2.23M`), `lr=5e-5` | Linear balanced `[2.1251, 0.5855, 1.2172]` | Best @ `8` (`3h + 6ft`, val loss `0.1855`) |
| **C** | [mobilenetv2_finetuned](file:///D:/DAU/Minor_Project/Project/models/experiments/mobilenetv2_finetuned) | **Partial Backbone + Low LR** | H-flip `0.5`, V-flip `0.3` | Partial blocks `11-17` + `conv_1x1` + head (`1.80M`), `lr=2.5e-5` | Linear balanced `[2.1251, 0.5855, 1.2172]` | Best @ `8` (`3h + 6ft`, val loss `0.2873`) |
| **D** | [mobilenetv2_classweighted](file:///D:/DAU/Minor_Project/Project/models/experiments/mobilenetv2_classweighted) | **Calibrated $\sqrt{\text{Inverse}}$ Class Weights** | H-flip `0.5`, V-flip `0.3` | Full (`2.23M`), `lr=5e-5` | Smoothed $\sqrt{\text{inv}}$ `[1.3148, 0.6901, 0.9951]` | Best @ `8` (`3h + 6ft`, val loss `0.1896`) |

**Artifacts & Curves per Experiment:**
- **Baseline A:** [hf_mobilenetv2_curves.png](file:///D:/DAU/Minor_Project/Project/results/figures/hf_mobilenetv2_curves.png) | [baseline_memmap_cm.png](file:///D:/DAU/Minor_Project/Project/results/experiments/baseline/baseline_memmap_cm.png)
- **Experiment B:** [training_curves.png](file:///D:/DAU/Minor_Project/Project/results/experiments/mobilenetv2_augmented/training_curves.png) | [confusion_matrix.png](file:///D:/DAU/Minor_Project/Project/results/experiments/mobilenetv2_augmented/confusion_matrix.png)
- **Experiment C:** [training_curves.png](file:///D:/DAU/Minor_Project/Project/results/experiments/mobilenetv2_finetuned/training_curves.png) | [confusion_matrix.png](file:///D:/DAU/Minor_Project/Project/results/experiments/mobilenetv2_finetuned/confusion_matrix.png)
- **Experiment D:** [training_curves.png](file:///D:/DAU/Minor_Project/Project/results/experiments/mobilenetv2_classweighted/training_curves.png) | [confusion_matrix.png](file:///D:/DAU/Minor_Project/Project/results/experiments/mobilenetv2_classweighted/confusion_matrix.png)

---

## 4. Phase 4: Comparative Evaluation Results

Table source: [experiment_comparison_table.csv](file:///D:/DAU/Minor_Project/Project/results/experiments/experiment_comparison_table.csv) | Visual chart: [experiment_comparison_chart.png](file:///D:/DAU/Minor_Project/Project/results/experiments/experiment_comparison_chart.png)

### 4.1 Independent Test Set Comparison (`N = 839` + Clean `N = 804`)

| Experiment | Accuracy (`N=839`) | Macro Prec | Macro Recall | Macro F1 | Weighted F1 | Macro ROC-AUC | Leaf Spot Recall | Anthracnose Recall | Healthy Recall | Anth $\rightarrow$ Healthy | Healthy $\rightarrow$ Anth | Clean Test Acc (`N=804`) | Clean Macro F1 (`N=804`) | Train Time (s) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A (Baseline)** | **0.9416** | 0.9265 | **0.9532** | 0.9388 | **0.9418** | **0.9930** | 0.9697 | 0.9205 | **0.9694** | 24 | **7** | **0.9415** | 0.9371 | 27,895.6* |
| **B (Augment)** | 0.9309 | 0.9090 | 0.9520 | 0.9277 | 0.9312 | 0.9916 | **1.0000** | 0.8996 | 0.9563 | 27 | 9 | 0.9291 | 0.9235 | 2,408.7 |
| **C (Partial FT)** | 0.8939 | 0.8725 | 0.9159 | 0.8909 | 0.8947 | 0.9811 | 0.9621 | 0.8598 | 0.9258 | 46 | 14 | 0.8930 | 0.8873 | **1,541.9** |
| **D (Class-Wt)** | **0.9416** | **0.9343** | 0.9479 | **0.9408** | 0.9417 | 0.9912 | 0.9697 | **0.9351** | 0.9389 | **22** | 14 | 0.9403 | **0.9374** | 2,375.6 |

*\*Baseline A wall-clock timestamp spanned an interrupted/idle system interval in an earlier run; equivalent `3h + 6ft` full fine-tuning runs took ~`2,375–2,409 s` (`~40 min`) continuously on 4 CPU threads.*

### 4.2 Confusion Matrices Side-by-Side (`rows = True [Leaf Spot, Anthracnose, Healthy]`)

- **Baseline A:** `[[128, 4, 0], [14, 440, 24], [0, 7, 222]]` (`49` total errors)
- **Experiment B:** `[[132, 0, 0], [21, 430, 27], [1, 9, 219]]` (`58` total errors; perfect `132/132` Leaf Spot recall, but brightness/crop augmentation pushed `21` Anthracnose toward Leaf Spot and `27` toward Healthy)
- **Experiment C:** `[[127, 4, 1], [21, 411, 46], [3, 14, 212]]` (`89` total errors; freezing blocks `0..10` prevented PlantVillage studio-leaf features from adapting to natural orchard backgrounds)
- **Experiment D:** `[[128, 4, 0], [9, 447, 22], [0, 14, 215]]` (`49` total errors; Leaf Spot F1 jumped from `0.9343 -> 0.9517`, Anthracnose F1 edged `0.9473 -> 0.9480`, Anthracnose recall rose `+1.46%` to `93.51%`, while Healthy recall dropped `-3.05%` to `93.89%`)

---

## 5. Phase 5: Selection Rationale

Per the strict selection policy (*"Select a new final model only if it demonstrates a meaningful improvement on independent test data; if no experiment improves generalization, retain the existing model"*):

1. **Production Decision — Retain Existing `models/hf_mobilenetv2_jamun`:**
   - **Baseline A** retains the highest **Macro Recall (`0.9532`)**, **Macro ROC-AUC (`0.9930`)**, **Weighted F1 (`0.9418`)**, **Healthy Recall (`96.94%`)**, and **Leakage-Free Clean Test Accuracy (`94.15%`)**.
   - **Experiment D (`mobilenetv2_classweighted`)** is the strongest alternative candidate (`94.16%` acc, `0.9408` Macro F1, `0.9343` Macro Precision, `95.17%` Leaf Spot F1, `93.51%` Anthracnose recall), but did **not** meaningfully beat Baseline A's generalization (`94.03%` vs `94.15%` clean-test acc, `0.9912` vs `0.9930` ROC-AUC)—instead shifting the `Anthracnose <-> Healthy` operating threshold (`-2` Anth$\rightarrow$Healthy errors at the cost of `+7` Healthy$\rightarrow$Anth errors).
   - **Experiments B & C** both lowered overall test Accuracy and Macro F1 (`93.09%` and `89.39%`).
2. **Streamlit Application Continuity:** [disease_detection.py](file:///D:/DAU/Minor_Project/Project/dashboard/disease_detection.py) continues loading `models/hf_mobilenetv2_jamun` untouched, and Smart Drip Irrigation remains 100% isolated.

---

## 6. Limitations & Evidence-Based Future Improvements

1. **Fix Training vs. Inference Resize Geometry (Priority #1):** Re-align `preprocessor_config.json` (`do_center_crop: false`, direct `224x224` or letterbox resize matching training memmap) or retrain the classifier end-to-end with aspect-preserving multi-scale random crops. Closing the `94.16% -> 75.57%` crop mismatch is far larger than any single loss or LR tweak.
2. **Clean Dataset & Enforce Group-Aware Splitting:**
   - Remove the `112` exact SHA-256 duplicate clusters (`224` images, including conflicting `20230922_094916.jpg` vs `20230922_094916 (1).jpg`), and re-split by perceptual `dHash` cluster + capture session so zero train/val images leak into test.
   - Audit low-light/subtle Anthracnose leaves misclassified at high Healthy confidence (`20230822_185447.jpg`, `20230514_122139.jpg`, `20230615_095521.jpg`) with an agronomist to verify ground-truth labels.
3. **Mild Contrast-Preserving Augmentation + Focal/Label-Smoothed Loss:** If augmenting field photos with lesions, keep rotations small ($\pm 10^\circ$) and avoid strong contrast washout/aggressive random crops (which dropped Anthracnose recall in Experiment B); test higher input resolution (`320x320` or `384x384` tiles) so tiny necrotic specks remain visible without full-image shrinkage.

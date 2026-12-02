"""
Phase 1 & Phase 2: Complete Dataset Audit, Leakage Analysis, and Baseline Reproduction
for Jamun Leaf Disease Detection (Hugging Face MobileNetV2).

Does NOT modify `models/hf_mobilenetv2_jamun` or any irrigation components.
Outputs structured artifacts under `results/experiments/audit/`.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

_hf_home = PROJECT_ROOT / "data_cache" / ".hf_cache"
_hf_home.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("HF_HOME", str(_hf_home))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification

from src.data_loader import (
    build_or_load_image_memmap,
    load_config,
    scan_image_dataset,
    stratified_train_val_test_split,
)
from src.evaluate import compute_classification_metrics, save_json
from src.visualization import plot_confusion_matrix

AUDIT_DIR = PROJECT_ROOT / "results" / "experiments" / "audit"
BASELINE_DIR = PROJECT_ROOT / "results" / "experiments" / "baseline"


def compute_dhash_64(rgb_arr: np.ndarray) -> int:
    """Compute 64-bit difference hash (dHash) on a 9x8 grayscale downsample."""
    pil_small = Image.fromarray(rgb_arr).convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    gray = np.asarray(pil_small, dtype=np.int16)
    diff = gray[:, 1:] > gray[:, :-1]
    bits = diff.flatten()
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return val


def hamming_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def run_dataset_audit(cfg: Dict[str, Any]) -> Tuple[pd.DataFrame, np.memmap, Dict[str, np.ndarray], Dict[str, Any]]:
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)

    class_names: List[str] = cfg["project"]["class_names"]
    seed = int(cfg["project"]["seed"])
    img_size = tuple(cfg["data"]["image_size"])
    cache_dir = PROJECT_ROOT / cfg["paths"]["cache_dir"]

    img_raw_df = scan_image_dataset(cfg["paths"]["image_dirs"], class_names, PROJECT_ROOT)
    image_mm, img_df = build_or_load_image_memmap(img_raw_df, cache_dir, image_size=img_size)

    y_all = img_df["label"].to_numpy()
    idx_tr, idx_va, idx_te = stratified_train_val_test_split(
        img_df["img_idx"].to_numpy(),
        y_all,
        test_size=float(cfg["data"]["test_size"]),
        val_size_of_trainval=float(cfg["data"]["val_size_of_trainval"]),
        seed=seed,
    )

    split_map = np.empty(len(img_df), dtype=object)
    split_map[idx_tr] = "train"
    split_map[idx_va] = "val"
    split_map[idx_te] = "test"
    img_df = img_df.copy()
    img_df["split"] = split_map

    # 1. Exact SHA-256 hashes + image quality statistics
    sha_hashes: List[str] = []
    dhashes: List[int] = []
    brightness: List[float] = []
    contrast_std: List[float] = []
    laplacian_var: List[float] = []
    copy_suffix_flag: List[bool] = []
    stem_normalized: List[str] = []

    for i, row in img_df.iterrows():
        fpath = Path(row["filepath"])
        h = hashlib.sha256(fpath.read_bytes()).hexdigest()
        sha_hashes.append(h)

        arr = np.asarray(image_mm[i], dtype=np.uint8)
        dhashes.append(compute_dhash_64(arr))

        gray = (0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]).astype(np.float32)
        brightness.append(float(gray.mean()))
        contrast_std.append(float(gray.std()))

        # Discrete 4-neighbor Laplacian variance as sharpness metric
        lap = (
            -4.0 * gray[1:-1, 1:-1]
            + gray[:-2, 1:-1]
            + gray[2:, 1:-1]
            + gray[1:-1, :-2]
            + gray[1:-1, 2:]
        )
        laplacian_var.append(float(lap.var()))

        stem = Path(row["filename"]).stem
        has_copy = bool(re.search(r"\s*\(\d+\)$", stem))
        copy_suffix_flag.append(has_copy)
        stem_normalized.append(re.sub(r"\s*\(\d+\)$", "", stem).strip())

    img_df["sha256"] = sha_hashes
    img_df["dhash"] = dhashes
    img_df["brightness"] = brightness
    img_df["contrast_std"] = contrast_std
    img_df["sharpness_lapvar"] = laplacian_var
    img_df["has_copy_suffix"] = copy_suffix_flag
    img_df["norm_stem"] = stem_normalized

    # 2. Exact byte duplicates analysis
    sha_groups = defaultdict(list)
    for idx, sh in enumerate(sha_hashes):
        sha_groups[sh].append(idx)

    exact_dup_clusters = {k: v for k, v in sha_groups.items() if len(v) > 1}
    exact_dup_images = sum(len(v) for v in exact_dup_clusters.values())
    exact_cross_class_clusters = 0
    exact_test_leakage_count = 0
    for idxs in exact_dup_clusters.values():
        classes = {img_df.loc[i, "class_name"] for i in idxs}
        splits = {img_df.loc[i, "split"] for i in idxs}
        if len(classes) > 1:
            exact_cross_class_clusters += 1
        if "test" in splits and ("train" in splits or "val" in splits):
            exact_test_leakage_count += sum(1 for i in idxs if img_df.loc[i, "split"] == "test")

    # 3. Filename-stem duplicate analysis (e.g. 'foo.jpg' vs 'foo (1).jpg')
    stem_groups = defaultdict(list)
    for idx, st_name in enumerate(stem_normalized):
        stem_groups[st_name].append(idx)
    stem_dup_clusters = {k: v for k, v in stem_groups.items() if len(v) > 1}
    stem_cross_class_clusters = 0
    stem_test_overlap = 0
    for idxs in stem_dup_clusters.values():
        classes = {img_df.loc[i, "class_name"] for i in idxs}
        splits = {img_df.loc[i, "split"] for i in idxs}
        if len(classes) > 1:
            stem_cross_class_clusters += 1
        if "test" in splits and ("train" in splits or "val" in splits):
            stem_test_overlap += sum(1 for i in idxs if img_df.loc[i, "split"] == "test")

    # 4. Near-duplicate perceptual dHash analysis (Hamming distance <= 4)
    # Use vectorized uint64 XOR against test indices vs train+val indices
    dhash_arr = np.array(dhashes, dtype=np.uint64)
    trainval_idx = np.concatenate([idx_tr, idx_va])
    tv_hashes = dhash_arr[trainval_idx]
    te_hashes = dhash_arr[idx_te]

    near_dup_test_leaks = []
    exact_dhash_test_leaks = 0
    for te_pos, te_i in enumerate(idx_te):
        xor = tv_hashes ^ te_hashes[te_pos]
        # Fast vectorized popcount using uint8 view
        pop = np.unpackbits(xor.view(np.uint8)).reshape(-1, 64).sum(axis=1)
        min_dist = int(pop.min())
        min_tv_i = int(trainval_idx[int(np.argmin(pop))])
        if min_dist == 0:
            exact_dhash_test_leaks += 1
        if min_dist <= 4:
            near_dup_test_leaks.append(
                {
                    "test_img_idx": int(te_i),
                    "test_file": img_df.loc[te_i, "filename"],
                    "test_class": img_df.loc[te_i, "class_name"],
                    "nearest_trainval_idx": min_tv_i,
                    "nearest_trainval_file": img_df.loc[min_tv_i, "filename"],
                    "nearest_trainval_class": img_df.loc[min_tv_i, "class_name"],
                    "nearest_trainval_split": img_df.loc[min_tv_i, "split"],
                    "dhash_hamming_dist": min_dist,
                }
            )

    near_dup_df = pd.DataFrame(near_dup_test_leaks)
    if not near_dup_df.empty:
        near_dup_df.sort_values(["dhash_hamming_dist", "test_class"]).to_csv(
            AUDIT_DIR / "near_duplicate_test_trainval_pairs.csv", index=False
        )

    # 5. Summarize class distribution & quality metrics
    class_summary = {}
    for cls_name in class_names:
        sub = img_df[img_df["class_name"] == cls_name]
        res_counts = (sub["orig_width"].astype(str) + "x" + sub["orig_height"].astype(str)).value_counts().to_dict()
        class_summary[cls_name] = {
            "total": int(len(sub)),
            "pct_of_dataset": round(100.0 * len(sub) / len(img_df), 2),
            "train_count": int((sub["split"] == "train").sum()),
            "val_count": int((sub["split"] == "val").sum()),
            "test_count": int((sub["split"] == "test").sum()),
            "corrupt_count": int(sub["is_corrupt"].sum()),
            "copy_suffix_files": int(sub["has_copy_suffix"].sum()),
            "mean_brightness": round(float(sub["brightness"].mean()), 2),
            "mean_contrast_std": round(float(sub["contrast_std"].mean()), 2),
            "median_sharpness_lapvar": round(float(sub["sharpness_lapvar"].median()), 2),
            "low_sharpness_lt30_count": int((sub["sharpness_lapvar"] < 30.0).sum()),
            "dark_images_lt50_count": int((sub["brightness"] < 50.0).sum()),
            "overexposed_gt210_count": int((sub["brightness"] > 210.0).sum()),
            "top_resolutions": dict(list(res_counts.items())[:5]),
        }

    # Check capture-date overlap between splits
    tr_dates = set(img_df.loc[idx_tr, "capture_date"].dropna())
    te_dates = set(img_df.loc[idx_te, "capture_date"].dropna())

    audit_summary = {
        "total_images": int(len(img_df)),
        "split_sizes": {
            "train": int(len(idx_tr)),
            "val": int(len(idx_va)),
            "test": int(len(idx_te)),
        },
        "split_method": "Random stratified (img_idx) 64% train / 16% val / 20% test, seed=42",
        "class_distribution_and_quality": class_summary,
        "corrupt_images_total": int(img_df["is_corrupt"].sum()),
        "duplicate_and_leakage_audit": {
            "exact_sha256_duplicate_clusters": int(len(exact_dup_clusters)),
            "exact_sha256_duplicate_images": int(exact_dup_images),
            "exact_sha256_cross_class_clusters": int(exact_cross_class_clusters),
            "exact_sha256_test_leakage_images": int(exact_test_leakage_count),
            "filename_copy_suffix_total": int(img_df["has_copy_suffix"].sum()),
            "shared_filename_stem_clusters": int(len(stem_dup_clusters)),
            "shared_stem_cross_class_clusters": int(stem_cross_class_clusters),
            "shared_stem_test_overlap_images": int(stem_test_overlap),
            "dhash_exact_match_test_images": int(exact_dhash_test_leaks),
            "dhash_near_dup_dist_le4_test_images": int(len(near_dup_df)),
            "dhash_near_dup_cross_class_test_images": int(
                (near_dup_df["test_class"] != near_dup_df["nearest_trainval_class"]).sum()
            )
            if not near_dup_df.empty
            else 0,
            "shared_capture_dates_train_test": int(len(tr_dates & te_dates)),
            "total_unique_capture_dates_test": int(len(te_dates)),
        },
    }

    img_df.to_csv(AUDIT_DIR / "audited_image_metadata.csv", index=False)
    save_json(audit_summary, AUDIT_DIR / "dataset_audit_summary.json")

    # Plot class distribution & quality comparison
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    cls_labels = [cfg["project"]["display_names"][c] for c in class_names]
    tr_c = [class_summary[c]["train_count"] for c in class_names]
    va_c = [class_summary[c]["val_count"] for c in class_names]
    te_c = [class_summary[c]["test_count"] for c in class_names]
    x = np.arange(len(class_names))
    axes[0].bar(x, tr_c, label="Train (64%)", color="#2D6A4F")
    axes[0].bar(x, va_c, bottom=tr_c, label="Val (16%)", color="#52B788")
    axes[0].bar(x, te_c, bottom=np.array(tr_c) + np.array(va_c), label="Test (20%)", color="#95D5B2")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(cls_labels)
    axes[0].set_ylabel("Image Count")
    axes[0].set_title("Class & Split Distribution (N = 4,193)")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.25)

    for c_idx, cls_name in enumerate(class_names):
        sub_b = img_df.loc[img_df["class_name"] == cls_name, "brightness"].to_numpy()
        axes[1].hist(sub_b, bins=25, alpha=0.55, label=cfg["project"]["display_names"][cls_name])
    axes[1].set_title("Grayscale Brightness Distribution by Class")
    axes[1].set_xlabel("Mean Pixel Brightness (0-255)")
    axes[1].set_ylabel("Count")
    axes[1].legend()
    axes[1].grid(alpha=0.25)
    plt.tight_layout()
    fig.savefig(AUDIT_DIR / "dataset_audit_overview.png", dpi=180)
    plt.close(fig)

    split_indices = {"train": idx_tr, "val": idx_va, "test": idx_te}
    return img_df, image_mm, split_indices, audit_summary


@torch.no_grad()
def reproduce_baseline_and_inspect_errors(
    cfg: Dict[str, Any],
    img_df: pd.DataFrame,
    image_mm: np.memmap,
    idx_te: np.ndarray,
) -> Dict[str, Any]:
    BASELINE_DIR.mkdir(parents=True, exist_ok=True)
    class_names: List[str] = cfg["project"]["class_names"]
    display_map: Dict[str, str] = cfg["project"]["display_names"]
    display_names = [display_map[c] for c in class_names]

    model_dir = PROJECT_ROOT / "models" / "hf_mobilenetv2_jamun"
    try:
        processor = AutoImageProcessor.from_pretrained(model_dir)
    except Exception:
        processor = AutoImageProcessor.from_pretrained("google/mobilenet_v2_1.0_224")

    model = AutoModelForImageClassification.from_pretrained(model_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    mean = np.array(getattr(processor, "image_mean", [0.5, 0.5, 0.5]), dtype=np.float32).reshape(3, 1, 1)
    std = np.array(getattr(processor, "image_std", [0.5, 0.5, 0.5]), dtype=np.float32).reshape(3, 1, 1)

    y_te = img_df["label"].to_numpy()[idx_te]

    # Mode A: Exact training/eval memmap preprocessing (224x224 direct resize, matching hf_mobilenetv2_metrics.json)
    t0 = time.time()
    probs_memmap_list = []
    bs = 64
    for start in range(0, len(idx_te), bs):
        batch_idx = idx_te[start : start + bs]
        imgs = np.asarray(image_mm[batch_idx], dtype=np.float32) / 255.0
        imgs = np.transpose(imgs, (0, 3, 1, 2))
        imgs = (imgs - mean) / std
        xb = torch.from_numpy(imgs).to(device)
        logits = model(pixel_values=xb).logits
        probs_memmap_list.append(torch.softmax(logits, dim=-1).cpu().numpy())
    eval_memmap_sec = time.time() - t0
    y_prob_memmap = np.concatenate(probs_memmap_list, axis=0)
    metrics_memmap = compute_classification_metrics(y_te, y_prob_memmap, class_names)
    metrics_memmap["eval_time_sec"] = round(eval_memmap_sec, 2)

    # Mode B: AutoImageProcessor full-res inference pipeline (shortest_edge=256 + center crop 224, matching predict.py & Streamlit)
    t1 = time.time()
    probs_proc_list = []
    for start in range(0, len(idx_te), bs):
        batch_idx = idx_te[start : start + bs]
        pil_batch = []
        for idx in batch_idx:
            with Image.open(img_df.loc[idx, "filepath"]) as im:
                pil_batch.append(im.convert("RGB"))
        inputs = processor(images=pil_batch, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        logits = model(**inputs).logits
        probs_proc_list.append(torch.softmax(logits, dim=-1).cpu().numpy())
    eval_proc_sec = time.time() - t1
    y_prob_proc = np.concatenate(probs_proc_list, axis=0)
    metrics_proc = compute_classification_metrics(y_te, y_prob_proc, class_names)
    metrics_proc["eval_time_sec"] = round(eval_proc_sec, 2)

    # Inspect Anthracnose <-> Healthy misclassifications (memmap baseline)
    y_pred = np.argmax(y_prob_memmap, axis=1)
    mis_rows = []
    for pos, img_i in enumerate(idx_te):
        yt = int(y_te[pos])
        yp = int(y_pred[pos])
        if yt != yp:
            mis_rows.append(
                {
                    "img_idx": int(img_i),
                    "filename": img_df.loc[img_i, "filename"],
                    "filepath": img_df.loc[img_i, "filepath"],
                    "true_class": display_names[yt],
                    "pred_class": display_names[yp],
                    "prob_leaf_spot": round(float(y_prob_memmap[pos, 0]), 4),
                    "prob_anthracnose": round(float(y_prob_memmap[pos, 1]), 4),
                    "prob_healthy": round(float(y_prob_memmap[pos, 2]), 4),
                    "brightness": round(float(img_df.loc[img_i, "brightness"]), 2),
                    "contrast_std": round(float(img_df.loc[img_i, "contrast_std"]), 2),
                    "sharpness_lapvar": round(float(img_df.loc[img_i, "sharpness_lapvar"]), 2),
                }
            )
    mis_df = pd.DataFrame(mis_rows)
    mis_df.to_csv(BASELINE_DIR / "baseline_test_misclassifications.csv", index=False)

    # Error breakdown summary
    anth_to_healthy = mis_df[(mis_df["true_class"] == "Anthracnose") & (mis_df["pred_class"] == "Healthy")]
    healthy_to_anth = mis_df[(mis_df["true_class"] == "Healthy") & (mis_df["pred_class"] == "Anthracnose")]
    summary = {
        "baseline_memmap_reproduction": metrics_memmap,
        "baseline_processor_pipeline": metrics_proc,
        "total_test_errors_memmap": int(len(mis_df)),
        "anthracnose_to_healthy_count": int(len(anth_to_healthy)),
        "healthy_to_anthracnose_count": int(len(healthy_to_anth)),
        "anthracnose_to_healthy_mean_conf": round(float(anth_to_healthy["prob_healthy"].mean()), 4)
        if not anth_to_healthy.empty
        else None,
        "anthracnose_to_healthy_mean_brightness": round(float(anth_to_healthy["brightness"].mean()), 2)
        if not anth_to_healthy.empty
        else None,
        "healthy_to_anthracnose_mean_brightness": round(float(healthy_to_anth["brightness"].mean()), 2)
        if not healthy_to_anth.empty
        else None,
    }
    save_json(summary, BASELINE_DIR / "baseline_reproduction_summary.json")

    plot_confusion_matrix(
        np.array(metrics_memmap["confusion_matrix"]),
        display_names,
        f"Baseline HF MobileNetV2 (Memmap Eval Acc={metrics_memmap['accuracy']:.4f})",
        BASELINE_DIR / "baseline_memmap_cm.png",
    )
    plot_confusion_matrix(
        np.array(metrics_proc["confusion_matrix"]),
        display_names,
        f"Baseline HF MobileNetV2 (AutoImageProcessor Acc={metrics_proc['accuracy']:.4f})",
        BASELINE_DIR / "baseline_processor_cm.png",
    )

    return summary


def main() -> None:
    os.chdir(PROJECT_ROOT)
    cfg = load_config("config/config.yaml")

    print("=== PHASE 1: DATASET AUDIT ===")
    img_df, image_mm, split_indices, audit_summary = run_dataset_audit(cfg)
    print(json.dumps(audit_summary["split_sizes"], indent=2))
    print(json.dumps(audit_summary["duplicate_and_leakage_audit"], indent=2))

    print("\n=== PHASE 2: BASELINE REPRODUCTION ===")
    base_summary = reproduce_baseline_and_inspect_errors(
        cfg, img_df, image_mm, split_indices["test"]
    )
    m_mm = base_summary["baseline_memmap_reproduction"]
    m_pr = base_summary["baseline_processor_pipeline"]
    print(
        f"Baseline (Memmap 224x224)        | Acc={m_mm['accuracy']:.4f} | MacroP={m_mm['precision_macro']:.4f} "
        f"| MacroR={m_mm['recall_macro']:.4f} | MacroF1={m_mm['f1_macro']:.4f} | AUC={m_mm['roc_auc_macro_ovr']:.4f} | Time={m_mm['eval_time_sec']}s"
    )
    print(
        f"Baseline (AutoImageProcessor)    | Acc={m_pr['accuracy']:.4f} | MacroP={m_pr['precision_macro']:.4f} "
        f"| MacroR={m_pr['recall_macro']:.4f} | MacroF1={m_pr['f1_macro']:.4f} | AUC={m_pr['roc_auc_macro_ovr']:.4f} | Time={m_pr['eval_time_sec']}s"
    )
    print(
        f"Errors: total={base_summary['total_test_errors_memmap']} | "
        f"Anthracnose->Healthy={base_summary['anthracnose_to_healthy_count']} | "
        f"Healthy->Anthracnose={base_summary['healthy_to_anthracnose_count']}"
    )


if __name__ == "__main__":
    main()

"""
Phase 3 & Phase 4: Controlled MobileNetV2 Experiments for Jamun Leaf Disease Detection.

Runs strictly isolated, single-factor experiments starting from the identical pretrained
Hugging Face checkpoint (`linkanjarad/mobilenet_v2_1.0_224-plant-disease-identification`)
and identical stratified 64/16/20 split (`seed=42`, N_train=2684, N_val=672, N_test=839):

  - A (Baseline): Existing `models/hf_mobilenetv2_jamun` reproduced in Phase 2.
  - B (`mobilenetv2_augmented`): Training-only rich augmentation
      (H-flip, +/-15 deg rotation, brightness/contrast jitter, random resized crop).
  - C (`mobilenetv2_finetuned`): Partial backbone fine-tuning
      (freeze blocks 0..10; unfreeze blocks 11..17 + conv_1x1 + classifier at low LR=2.5e-5).
  - D (`mobilenetv2_classweighted`): Calibrated sqrt-inverse class-weighted CrossEntropyLoss
      ([1.441, 0.757, 1.091]) to address 56.9%/27.4%/15.7% class imbalance without hurting Anthracnose recall.

Saves candidate models separately under `models/experiments/<name>/` and never alters
`models/hf_mobilenetv2_jamun` or any Smart Drip Irrigation files.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance
from sklearn.utils.class_weight import compute_class_weight

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

_hf_home = PROJECT_ROOT / "data_cache" / ".hf_cache"
_hf_home.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("HF_HOME", str(_hf_home))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoImageProcessor, AutoModelForImageClassification

from src.data_loader import (
    build_or_load_image_memmap,
    load_config,
    scan_image_dataset,
    stratified_train_val_test_split,
)
from src.evaluate import compute_classification_metrics, save_json
from src.visualization import plot_confusion_matrix, plot_training_curves

HF_MODEL_ID = "linkanjarad/mobilenet_v2_1.0_224-plant-disease-identification"
PROCESSOR_FALLBACK = "google/mobilenet_v2_1.0_224"

EXPERIMENTS_MODELS_DIR = PROJECT_ROOT / "models" / "experiments"
EXPERIMENTS_RESULTS_DIR = PROJECT_ROOT / "results" / "experiments"
AUDIT_DIR = EXPERIMENTS_RESULTS_DIR / "audit"
BASELINE_SUMMARY_PATH = EXPERIMENTS_RESULTS_DIR / "baseline" / "baseline_reproduction_summary.json"


def set_all_seeds(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class ExperimentMemmapDataset(Dataset):
    """Dataset supporting either baseline flips or training-only rich augmentation."""

    def __init__(
        self,
        image_memmap: np.memmap,
        indices: np.ndarray,
        labels: np.ndarray,
        mean: np.ndarray,
        std: np.ndarray,
        aug_mode: str = "none",
        seed: int = 42,
    ) -> None:
        self.image_memmap = image_memmap
        self.indices = np.asarray(indices)
        self.labels = np.asarray(labels, dtype=np.int64)
        self.mean = mean.reshape(3, 1, 1).astype(np.float32)
        self.std = std.reshape(3, 1, 1).astype(np.float32)
        self.aug_mode = aug_mode  # "none" | "basic_flip" | "rich_aug"
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.indices)

    def _apply_rich_augmentation(self, img_arr: np.ndarray) -> np.ndarray:
        """Training-only augmentation: H-flip, small rotation, brightness/contrast, random resized crop."""
        pil_img = Image.fromarray(img_arr)

        # 1. Horizontal flip
        if self.rng.random() < 0.5:
            pil_img = pil_img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

        # 2. Small rotation (-15 to +15 degrees)
        if self.rng.random() < 0.6:
            angle = float(self.rng.uniform(-15.0, 15.0))
            pil_img = pil_img.rotate(
                angle,
                resample=Image.Resampling.BILINEAR,
                fillcolor=(140, 145, 130),
            )

        # 3. Random resized crop (scale 0.80 to 1.00, near-square aspect ratio)
        if self.rng.random() < 0.7:
            w, h = pil_img.size
            scale = float(self.rng.uniform(0.80, 1.0))
            ratio = float(self.rng.uniform(0.90, 1.11))
            area = w * h * scale
            crop_w = int(round(min(w, max(64, (area * ratio) ** 0.5))))
            crop_h = int(round(min(h, max(64, (area / ratio) ** 0.5))))
            left = int(self.rng.integers(0, max(1, w - crop_w + 1)))
            top = int(self.rng.integers(0, max(1, h - crop_h + 1)))
            pil_img = pil_img.crop((left, top, left + crop_w, top + crop_h)).resize(
                (w, h), Image.Resampling.BILINEAR
            )

        # 4. Brightness and contrast jitter
        if self.rng.random() < 0.7:
            b_factor = float(self.rng.uniform(0.82, 1.18))
            pil_img = ImageEnhance.Brightness(pil_img).enhance(b_factor)
        if self.rng.random() < 0.7:
            c_factor = float(self.rng.uniform(0.85, 1.20))
            pil_img = ImageEnhance.Contrast(pil_img).enhance(c_factor)

        return np.asarray(pil_img, dtype=np.uint8)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img = self.image_memmap[self.indices[idx]].copy()
        if self.aug_mode == "basic_flip":
            if self.rng.random() < 0.5:
                img = img[:, ::-1, :]
            if self.rng.random() < 0.3:
                img = img[::-1, :, :]
        elif self.aug_mode == "rich_aug":
            img = self._apply_rich_augmentation(img)

        arr = img.astype(np.float32) / 255.0
        arr = np.transpose(arr, (2, 0, 1))
        arr = (arr - self.mean) / self.std
        return torch.from_numpy(arr), int(self.labels[idx])


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float, np.ndarray]:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    correct = 0
    probs_list: List[np.ndarray] = []

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        logits = model(pixel_values=x).logits
        loss = criterion(logits, y)
        probs = torch.softmax(logits, dim=-1)
        preds = torch.argmax(probs, dim=-1)

        bs = y.size(0)
        total_loss += float(loss.item()) * bs
        total_samples += bs
        correct += int((preds == y).sum().item())
        probs_list.append(probs.cpu().numpy())

    return total_loss / max(total_samples, 1), correct / max(total_samples, 1), np.concatenate(probs_list, axis=0)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    model.train()
    total_loss = 0.0
    total_samples = 0
    correct = 0

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        optimizer.zero_grad()
        logits = model(pixel_values=x).logits
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        preds = torch.argmax(logits, dim=-1)
        bs = y.size(0)
        total_loss += float(loss.item()) * bs
        total_samples += bs
        correct += int((preds == y).sum().item())

    return total_loss / max(total_samples, 1), correct / max(total_samples, 1)


def get_leakage_filtered_test_mask(idx_te: np.ndarray) -> np.ndarray:
    """
    Identify clean test positions excluding any test images flagged in Phase 1 as
    exact/near-duplicate matches (dHash <= 4 or SHA-256) with train/val.
    """
    near_dup_csv = AUDIT_DIR / "near_duplicate_test_trainval_pairs.csv"
    if not near_dup_csv.exists():
        return np.ones(len(idx_te), dtype=bool)
    nd_df = pd.read_csv(near_dup_csv)
    leaked_ids = set(nd_df["test_img_idx"].astype(int).tolist())
    return np.array([int(i) not in leaked_ids for i in idx_te], dtype=bool)


def run_single_experiment(
    exp_key: str,
    cfg: Dict[str, Any],
    image_mm: np.memmap,
    img_df: pd.DataFrame,
    idx_tr: np.ndarray,
    idx_va: np.ndarray,
    idx_te: np.ndarray,
    epochs_head: int = 3,
    epochs_finetune: int = 6,
    patience: int = 3,
    batch_size: int = 32,
) -> Dict[str, Any]:
    specs = {
        "B": {
            "name": "mobilenetv2_augmented",
            "title": "Experiment B: Training-Only Rich Augmentation",
            "aug_mode": "rich_aug",
            "finetune_scope": "full",
            "head_lr": 1e-3,
            "finetune_lr": 5e-5,
            "weight_mode": "balanced_linear",
        },
        "C": {
            "name": "mobilenetv2_finetuned",
            "title": "Experiment C: Partial Backbone Fine-Tuning (Blocks 11-17, Low LR)",
            "aug_mode": "basic_flip",
            "finetune_scope": "partial_11_17",
            "head_lr": 1e-3,
            "finetune_lr": 2.5e-5,
            "weight_mode": "balanced_linear",
        },
        "D": {
            "name": "mobilenetv2_classweighted",
            "title": "Experiment D: Calibrated Sqrt Class-Weighted Loss",
            "aug_mode": "basic_flip",
            "finetune_scope": "full",
            "head_lr": 1e-3,
            "finetune_lr": 5e-5,
            "weight_mode": "balanced_sqrt",
        },
    }
    spec = specs[exp_key]
    seed = int(cfg["project"]["seed"])
    set_all_seeds(seed)

    class_names: List[str] = cfg["project"]["class_names"]
    display_map: Dict[str, str] = cfg["project"]["display_names"]
    display_names = [display_map[c] for c in class_names]

    save_model_dir = EXPERIMENTS_MODELS_DIR / spec["name"]
    save_res_dir = EXPERIMENTS_RESULTS_DIR / spec["name"]
    save_model_dir.mkdir(parents=True, exist_ok=True)
    save_res_dir.mkdir(parents=True, exist_ok=True)

    try:
        processor = AutoImageProcessor.from_pretrained(HF_MODEL_ID)
    except Exception:
        processor = AutoImageProcessor.from_pretrained(PROCESSOR_FALLBACK)

    id2label = {i: display_map[c] for i, c in enumerate(class_names)}
    label2id = {v: k for k, v in id2label.items()}

    model = AutoModelForImageClassification.from_pretrained(
        HF_MODEL_ID,
        num_labels=len(class_names),
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    mean = np.array(getattr(processor, "image_mean", [0.5, 0.5, 0.5]), dtype=np.float32)
    std = np.array(getattr(processor, "image_std", [0.5, 0.5, 0.5]), dtype=np.float32)

    y_all = img_df["label"].to_numpy()
    y_tr, y_va, y_te = y_all[idx_tr], y_all[idx_va], y_all[idx_te]

    tr_ds = ExperimentMemmapDataset(image_mm, idx_tr, y_tr, mean, std, aug_mode=spec["aug_mode"], seed=seed)
    va_ds = ExperimentMemmapDataset(image_mm, idx_va, y_va, mean, std, aug_mode="none", seed=seed)
    te_ds = ExperimentMemmapDataset(image_mm, idx_te, y_te, mean, std, aug_mode="none", seed=seed)

    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    va_loader = DataLoader(va_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    te_loader = DataLoader(te_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    cw_linear = compute_class_weight("balanced", classes=np.arange(len(class_names)), y=y_tr)
    if spec["weight_mode"] == "balanced_sqrt":
        cw_raw = np.sqrt(cw_linear)
        cw = cw_raw / np.mean(cw_raw)
    else:
        cw = cw_linear

    criterion = nn.CrossEntropyLoss(weight=torch.tensor(cw, dtype=torch.float32, device=device))

    print(f"\n====================================================")
    print(f"Starting {spec['title']}")
    print(f"aug={spec['aug_mode']} | scope={spec['finetune_scope']} | cw={np.round(cw, 4).tolist()} | device={device}")
    print(f"====================================================")

    history = {"loss": [], "val_loss": [], "accuracy": [], "val_accuracy": []}
    best_val_loss = float("inf")
    best_epoch = 0
    best_state = None
    t0 = time.time()

    # Stage 1: Classifier head warmup
    for name, param in model.named_parameters():
        param.requires_grad = "classifier" in name
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=spec["head_lr"],
        weight_decay=1e-4,
    )

    total_epoch_idx = 0
    for epoch in range(1, epochs_head + 1):
        total_epoch_idx += 1
        ep_t0 = time.time()
        tr_loss, tr_acc = train_one_epoch(model, tr_loader, optimizer, criterion, device)
        va_loss, va_acc, _ = evaluate_loader(model, va_loader, criterion, device)
        history["loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["accuracy"].append(tr_acc)
        history["val_accuracy"].append(va_acc)
        print(
            f"[{exp_key}] Head Ep {epoch}/{epochs_head} ({time.time()-ep_t0:.1f}s) | "
            f"loss={tr_loss:.4f} acc={tr_acc:.4f} | val_loss={va_loss:.4f} val_acc={va_acc:.4f}",
            flush=True,
        )
        if va_loss < best_val_loss:
            best_val_loss = va_loss
            best_epoch = total_epoch_idx
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    # Stage 2: Fine-tuning with Early Stopping on val_loss
    for name, param in model.named_parameters():
        if spec["finetune_scope"] == "partial_11_17":
            param.requires_grad = (
                ("classifier" in name)
                or ("conv_1x1" in name)
                or any(f"layer.{blk}." in name for blk in range(11, 18))
            )
        else:
            param.requires_grad = True

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"[{exp_key}] Stage 2 trainable params: {trainable_params:,} / {total_params:,}", flush=True)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=spec["finetune_lr"],
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs_finetune)

    no_improve_count = 0
    best_stage2_loss = best_val_loss
    stopped_early_epoch = None
    for epoch in range(1, epochs_finetune + 1):
        total_epoch_idx += 1
        ep_t0 = time.time()
        tr_loss, tr_acc = train_one_epoch(model, tr_loader, optimizer, criterion, device)
        va_loss, va_acc, _ = evaluate_loader(model, va_loader, criterion, device)
        scheduler.step()

        history["loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["accuracy"].append(tr_acc)
        history["val_accuracy"].append(va_acc)
        print(
            f"[{exp_key}] FT Ep {epoch}/{epochs_finetune} ({time.time()-ep_t0:.1f}s) | "
            f"loss={tr_loss:.4f} acc={tr_acc:.4f} | val_loss={va_loss:.4f} val_acc={va_acc:.4f}",
            flush=True,
        )
        if va_loss < best_val_loss - 1e-4:
            best_val_loss = va_loss
            best_stage2_loss = va_loss
            best_epoch = total_epoch_idx
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve_count = 0
        else:
            no_improve_count += 1
            if no_improve_count >= patience:
                stopped_early_epoch = total_epoch_idx
                print(
                    f"[{exp_key}] Early stopping triggered at epoch {total_epoch_idx} "
                    f"(best_val_loss={best_stage2_loss:.4f} at epoch {best_epoch}).",
                    flush=True,
                )
                break

    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)

    train_time_sec = time.time() - t0

    # Evaluate on the exact independent test set (N=839)
    _, _, y_prob_test = evaluate_loader(model, te_loader, criterion, device)
    metrics = compute_classification_metrics(y_te, y_prob_test, class_names)

    # Also compute leakage-filtered test metrics (removing 35 near/exact dup items from eval view only)
    clean_mask = get_leakage_filtered_test_mask(idx_te)
    metrics_clean = compute_classification_metrics(y_te[clean_mask], y_prob_test[clean_mask], class_names)

    metrics["experiment_key"] = exp_key
    metrics["experiment_name"] = spec["name"]
    metrics["title"] = spec["title"]
    metrics["config"] = {
        **spec,
        "epochs_head": epochs_head,
        "epochs_finetune_max": epochs_finetune,
        "epochs_completed": total_epoch_idx,
        "best_epoch": best_epoch,
        "stopped_early_epoch": stopped_early_epoch,
        "best_val_loss": round(best_val_loss, 6),
        "class_weights": [round(float(w), 4) for w in cw],
        "trainable_params_stage2": trainable_params,
        "total_params": total_params,
    }
    metrics["train_time_sec"] = round(train_time_sec, 2)
    metrics["history"] = history
    metrics["leakage_filtered_test_n"] = int(clean_mask.sum())
    metrics["leakage_filtered_metrics"] = {
        "accuracy": metrics_clean["accuracy"],
        "precision_macro": metrics_clean["precision_macro"],
        "recall_macro": metrics_clean["recall_macro"],
        "f1_macro": metrics_clean["f1_macro"],
        "f1_weighted": metrics_clean["f1_weighted"],
        "roc_auc_macro_ovr": metrics_clean["roc_auc_macro_ovr"],
        "confusion_matrix": metrics_clean["confusion_matrix"],
    }

    # Save model checkpoint + processor + metrics + plots
    model.save_pretrained(save_model_dir)
    processor.save_pretrained(save_model_dir)
    save_json(metrics, save_res_dir / "metrics.json")

    plot_training_curves(
        history,
        spec["title"],
        save_res_dir / "training_curves.png",
    )
    plot_confusion_matrix(
        np.array(metrics["confusion_matrix"]),
        display_names,
        f"{spec['title']} (Acc={metrics['accuracy']:.4f})",
        save_res_dir / "confusion_matrix.png",
    )

    print(
        f"[DONE {exp_key}] Acc={metrics['accuracy']:.4f} | MacroF1={metrics['f1_macro']:.4f} "
        f"| MacroR={metrics['recall_macro']:.4f} | AUC={metrics['roc_auc_macro_ovr']:.4f} "
        f"| CleanAcc={metrics_clean['accuracy']:.4f} | Time={train_time_sec:.1f}s",
        flush=True,
    )
    return metrics


def build_comparison_summary(
    cfg: Dict[str, Any],
    img_df: pd.DataFrame,
    image_mm: np.memmap,
    idx_te: np.ndarray,
) -> pd.DataFrame:
    class_names = cfg["project"]["class_names"]
    clean_mask = get_leakage_filtered_test_mask(idx_te)
    rows: List[Dict[str, Any]] = []

    # Load Baseline A
    with open(BASELINE_SUMMARY_PATH, "r", encoding="utf-8") as f:
        base_json = json.load(f)
    m_base = base_json["baseline_memmap_reproduction"]
    with open(PROJECT_ROOT / "results" / "metrics" / "hf_mobilenetv2_metrics.json", "r", encoding="utf-8") as f:
        orig_metrics = json.load(f)

    # Evaluate Baseline A on clean_mask accurately using saved model
    model_dir = PROJECT_ROOT / "models" / "hf_mobilenetv2_jamun"
    processor = AutoImageProcessor.from_pretrained(model_dir)
    model = AutoModelForImageClassification.from_pretrained(model_dir).eval()
    mean = np.array(getattr(processor, "image_mean", [0.5, 0.5, 0.5]), dtype=np.float32).reshape(3, 1, 1)
    std = np.array(getattr(processor, "image_std", [0.5, 0.5, 0.5]), dtype=np.float32).reshape(3, 1, 1)
    y_te = img_df["label"].to_numpy()[idx_te]
    probs_list = []
    with torch.no_grad():
        for start in range(0, len(idx_te), 64):
            b_idx = idx_te[start : start + 64]
            imgs = np.asarray(image_mm[b_idx], dtype=np.float32) / 255.0
            imgs = (np.transpose(imgs, (0, 3, 1, 2)) - mean) / std
            probs_list.append(torch.softmax(model(pixel_values=torch.from_numpy(imgs)).logits, dim=-1).numpy())
    y_prob_base = np.concatenate(probs_list, axis=0)
    base_clean = compute_classification_metrics(y_te[clean_mask], y_prob_base[clean_mask], class_names)

    def _to_row(exp_id: str, label: str, m: Dict[str, Any], clean_acc: float, clean_f1: float, train_sec: Any) -> Dict[str, Any]:
        cr = m["classification_report"]
        cm = m["confusion_matrix"]
        return {
            "experiment": exp_id,
            "model_name": label,
            "accuracy": round(float(m["accuracy"]), 4),
            "macro_precision": round(float(m["precision_macro"]), 4),
            "macro_recall": round(float(m["recall_macro"]), 4),
            "macro_f1": round(float(m["f1_macro"]), 4),
            "weighted_f1": round(float(m["f1_weighted"]), 4),
            "macro_roc_auc": round(float(m["roc_auc_macro_ovr"]), 4),
            "leaf_spot_recall": round(float(cr["leaf_spot"]["recall"]), 4),
            "anthracnose_recall": round(float(cr["anthracnose"]["recall"]), 4),
            "healthy_recall": round(float(cr["healthy"]["recall"]), 4),
            "anth_to_healthy_err": int(cm[1][2]),
            "healthy_to_anth_err": int(cm[2][1]),
            "clean_test_accuracy": round(float(clean_acc), 4),
            "clean_test_macro_f1": round(float(clean_f1), 4),
            "train_time_sec": train_sec,
        }

    rows.append(
        _to_row(
            "A",
            "Baseline (models/hf_mobilenetv2_jamun)",
            m_base,
            base_clean["accuracy"],
            base_clean["f1_macro"],
            orig_metrics.get("train_time_sec", "N/A"),
        )
    )

    for exp_id, folder in [
        ("B", "mobilenetv2_augmented"),
        ("C", "mobilenetv2_finetuned"),
        ("D", "mobilenetv2_classweighted"),
    ]:
        mp = EXPERIMENTS_RESULTS_DIR / folder / "metrics.json"
        if mp.exists():
            with open(mp, "r", encoding="utf-8") as f:
                em = json.load(f)
            lc = em["leakage_filtered_metrics"]
            rows.append(
                _to_row(
                    exp_id,
                    f"{em['title']} ({folder})",
                    em,
                    lc["accuracy"],
                    lc["f1_macro"],
                    em["train_time_sec"],
                )
            )

    comp_df = pd.DataFrame(rows)
    comp_df.to_csv(EXPERIMENTS_RESULTS_DIR / "experiment_comparison_table.csv", index=False)
    save_json({"experiments": rows}, EXPERIMENTS_RESULTS_DIR / "experiment_comparison_table.json")

    # Visual comparison chart
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    x = np.arange(len(comp_df))
    w = 0.25
    axes[0].bar(x - w, comp_df["accuracy"] * 100, width=w, label="Accuracy (%)", color="#1B4332")
    axes[0].bar(x, comp_df["macro_f1"] * 100, width=w, label="Macro F1 (%)", color="#2D6A4F")
    axes[0].bar(x + w, comp_df["clean_test_accuracy"] * 100, width=w, label="Leakage-Free Test Acc (%)", color="#52B788")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f"Exp {r}" for r in comp_df["experiment"]])
    axes[0].set_ylim(85, 100)
    axes[0].set_ylabel("Score (%)")
    axes[0].set_title("Overall Test Performance Comparison (N=839 & Clean N=804)")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].bar(x - w, comp_df["leaf_spot_recall"] * 100, width=w, label="Leaf Spot Recall", color="#D97706")
    axes[1].bar(x, comp_df["anthracnose_recall"] * 100, width=w, label="Anthracnose Recall", color="#C62828")
    axes[1].bar(x + w, comp_df["healthy_recall"] * 100, width=w, label="Healthy Recall", color="#2E7D32")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([f"Exp {r}" for r in comp_df["experiment"]])
    axes[1].set_ylim(85, 100)
    axes[1].set_ylabel("Per-Class Recall (%)")
    axes[1].set_title("Per-Class Recall Across Experiments")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.25)

    plt.tight_layout()
    fig.savefig(EXPERIMENTS_RESULTS_DIR / "experiment_comparison_chart.png", dpi=180)
    plt.close(fig)

    return comp_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Run controlled Phase 3 MobileNetV2 experiments.")
    parser.add_argument(
        "--experiment",
        choices=["B", "C", "D", "all", "compare"],
        default="all",
        help="Which experiment(s) to execute.",
    )
    parser.add_argument("--epochs-head", type=int, default=3)
    parser.add_argument("--epochs-finetune", type=int, default=6)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    os.chdir(PROJECT_ROOT)
    cfg = load_config("config/config.yaml")
    class_names = cfg["project"]["class_names"]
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

    if args.experiment != "compare":
        to_run = ["B", "C", "D"] if args.experiment == "all" else [args.experiment]
        for exp_k in to_run:
            run_single_experiment(
                exp_k,
                cfg,
                image_mm,
                img_df,
                idx_tr,
                idx_va,
                idx_te,
                epochs_head=args.epochs_head,
                epochs_finetune=args.epochs_finetune,
                patience=args.patience,
                batch_size=args.batch_size,
            )

    comp_df = build_comparison_summary(cfg, img_df, image_mm, idx_te)
    print("\n=== EXPERIMENT COMPARISON TABLE ===")
    print(comp_df.to_string(index=False))


if __name__ == "__main__":
    main()

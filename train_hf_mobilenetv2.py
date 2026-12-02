"""Fine-tune Hugging Face MobileNetV2 plant-disease model for 3 Jamun classes."""

from __future__ import annotations

import argparse
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from sklearn.utils.class_weight import compute_class_weight

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Keep Hugging Face cache inside writable workspace directory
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


def set_torch_seeds(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class MemmapImageDataset(Dataset):
    """PyTorch Dataset backed by the cached uint8 (N, 224, 224, 3) memmap."""

    def __init__(
        self,
        image_memmap: np.memmap,
        indices: np.ndarray,
        labels: np.ndarray,
        mean: np.ndarray,
        std: np.ndarray,
        augment: bool = False,
        seed: int = 42,
    ) -> None:
        self.image_memmap = image_memmap
        self.indices = np.asarray(indices)
        self.labels = np.asarray(labels, dtype=np.int64)
        self.mean = mean.reshape(3, 1, 1).astype(np.float32)
        self.std = std.reshape(3, 1, 1).astype(np.float32)
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img = self.image_memmap[self.indices[idx]].copy()  # (224, 224, 3) uint8
        if self.augment:
            if self.rng.random() < 0.5:
                img = img[:, ::-1, :]
            if self.rng.random() < 0.3:
                img = img[::-1, :, :]
        arr = img.astype(np.float32) / 255.0
        arr = np.transpose(arr, (2, 0, 1))  # CHW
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
    probs_list: List[np.ndarray] = []
    correct = 0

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

    avg_loss = total_loss / max(total_samples, 1)
    acc = correct / max(total_samples, 1)
    return avg_loss, acc, np.concatenate(probs_list, axis=0)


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


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fine-tune Hugging Face MobileNetV2 plant-disease model on Jamun 3 classes."
    )
    parser.add_argument("--epochs-head", type=int, default=5, help="Head-only warmup epochs.")
    parser.add_argument("--epochs-finetune", type=int, default=6, help="Full/partial fine-tune epochs.")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size.")
    parser.add_argument("--head-lr", type=float, default=1e-3, help="Learning rate for classifier head.")
    parser.add_argument("--finetune-lr", type=float, default=5e-5, help="Learning rate for fine-tuning.")
    args = parser.parse_args()

    os.chdir(PROJECT_ROOT)
    cfg = load_config("config/config.yaml")
    seed = int(cfg["project"]["seed"])
    set_torch_seeds(seed)

    class_names: List[str] = cfg["project"]["class_names"]
    display_map: Dict[str, str] = cfg["project"]["display_names"]
    display_names = [display_map[c] for c in class_names]
    img_size = tuple(cfg["data"]["image_size"])

    cache_dir = Path(cfg["paths"]["cache_dir"])
    models_dir = Path(cfg["paths"]["models_dir"])
    metrics_dir = Path(cfg["paths"]["metrics_dir"])
    figures_dir = Path(cfg["paths"]["figures_dir"])
    save_dir = models_dir / "hf_mobilenetv2_jamun"
    for d in (models_dir, metrics_dir, figures_dir, save_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Load cached image memmap and exact stratified 64/16/20 split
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
    y_tr, y_va, y_te = y_all[idx_tr], y_all[idx_va], y_all[idx_te]
    print(f"Dataset split | train={len(idx_tr)} | val={len(idx_va)} | test={len(idx_te)}")

    # 2. Load Hugging Face pretrained processor & 3-class model
    print(f"Loading pretrained model: {HF_MODEL_ID}")
    # linkanjarad model config is missing image_processor_type key → fall back to
    # the standard Google MobileNetV2 processor (identical normalization stats).
    PROCESSOR_FALLBACK = "google/mobilenet_v2_1.0_224"
    try:
        processor = AutoImageProcessor.from_pretrained(HF_MODEL_ID)
    except Exception as e:
        print(f"[warn] Cannot load processor from {HF_MODEL_ID} ({e}). Using {PROCESSOR_FALLBACK}.")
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
    print(f"Running on device: {device}")

    mean = np.array(getattr(processor, "image_mean", [0.485, 0.456, 0.406]), dtype=np.float32)
    std = np.array(getattr(processor, "image_std", [0.229, 0.224, 0.225]), dtype=np.float32)

    tr_ds = MemmapImageDataset(image_mm, idx_tr, y_tr, mean, std, augment=True, seed=seed)
    va_ds = MemmapImageDataset(image_mm, idx_va, y_va, mean, std, augment=False, seed=seed)
    te_ds = MemmapImageDataset(image_mm, idx_te, y_te, mean, std, augment=False, seed=seed)

    tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    va_loader = DataLoader(va_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    te_loader = DataLoader(te_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    cw = compute_class_weight("balanced", classes=np.arange(len(class_names)), y=y_tr)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(cw, dtype=torch.float32, device=device))

    history = {"loss": [], "val_loss": [], "accuracy": [], "val_accuracy": []}
    best_val_loss = float("inf")
    best_state = None
    t0 = time.time()

    # Stage 1: Freeze backbone, train 3-class classifier head
    for name, param in model.named_parameters():
        param.requires_grad = "classifier" in name

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=args.head_lr, weight_decay=1e-4
    )
    print(f"\n--- Stage 1: Training 3-class classifier head ({args.epochs_head} epochs) ---")
    for epoch in range(1, args.epochs_head + 1):
        tr_loss, tr_acc = train_one_epoch(model, tr_loader, optimizer, criterion, device)
        va_loss, va_acc, _ = evaluate_loader(model, va_loader, criterion, device)
        history["loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["accuracy"].append(tr_acc)
        history["val_accuracy"].append(va_acc)
        print(f"Head Epoch {epoch}/{args.epochs_head} | loss={tr_loss:.4f} acc={tr_acc:.4f} | val_loss={va_loss:.4f} val_acc={va_acc:.4f}")
        if va_loss < best_val_loss:
            best_val_loss = va_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    # Stage 2: Unfreeze entire model for gentle end-to-end fine-tuning
    if args.epochs_finetune > 0:
        for param in model.parameters():
            param.requires_grad = True
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.finetune_lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs_finetune)
        print(f"\n--- Stage 2: Fine-tuning full network ({args.epochs_finetune} epochs) ---")
        for epoch in range(1, args.epochs_finetune + 1):
            tr_loss, tr_acc = train_one_epoch(model, tr_loader, optimizer, criterion, device)
            va_loss, va_acc, _ = evaluate_loader(model, va_loader, criterion, device)
            scheduler.step()
            history["loss"].append(tr_loss)
            history["val_loss"].append(va_loss)
            history["accuracy"].append(tr_acc)
            history["val_accuracy"].append(va_acc)
            print(f"Finetune Epoch {epoch}/{args.epochs_finetune} | loss={tr_loss:.4f} acc={tr_acc:.4f} | val_loss={va_loss:.4f} val_acc={va_acc:.4f}")
            if va_loss < best_val_loss:
                best_val_loss = va_loss
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)

    elapsed = time.time() - t0
    _, _, y_prob = evaluate_loader(model, te_loader, criterion, device)
    metrics = compute_classification_metrics(y_te, y_prob, class_names)
    metrics["train_time_sec"] = round(elapsed, 2)
    metrics["base_hf_model"] = HF_MODEL_ID

    model.save_pretrained(save_dir)
    processor.save_pretrained(save_dir)
    save_json(metrics, metrics_dir / "hf_mobilenetv2_metrics.json")

    plot_training_curves(
        history,
        "HF MobileNetV2 Plant-Disease Fine-Tuning (3 Jamun Classes)",
        figures_dir / "hf_mobilenetv2_curves.png",
    )
    plot_confusion_matrix(
        np.array(metrics["confusion_matrix"]),
        display_names,
        f"HF MobileNetV2 Test Confusion Matrix (Acc={metrics['accuracy']:.4f})",
        figures_dir / "hf_mobilenetv2_cm.png",
    )

    print(f"\n[DONE] Saved fine-tuned HF model -> {save_dir}")
    print(f"Test Accuracy: {metrics['accuracy']:.4f} | Macro F1: {metrics['f1_macro']:.4f} | Time: {elapsed:.1f}s")


if __name__ == "__main__":
    main()

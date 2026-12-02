"""Preprocessing pipelines, scaling, balanced multimodal generator, and test pairing."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from tensorflow import keras


def clean_sensor_dataframe(
    df: pd.DataFrame,
    clip_negative_humidity: bool = False,
) -> pd.DataFrame:
    """Clean sensor readings while keeping original data untouched."""
    cleaned = df.copy()
    if clip_negative_humidity and "Ambient_Humidity" in cleaned.columns:
        cleaned["Ambient_Humidity"] = cleaned["Ambient_Humidity"].clip(lower=0.0, upper=100.0)
    return cleaned


def fit_and_apply_scaler(
    X_train: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray,
    method: str = "standard",
    save_path: str | Path | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, object]:
    """Fit scaler strictly on training split to prevent data leakage (Paper Section IV-D)."""
    if method == "standard":
        scaler = StandardScaler()
    elif method == "minmax":
        scaler = MinMaxScaler()
    else:
        raise ValueError(f"Unsupported scaler method: {method}")

    X_train_s = scaler.fit_transform(X_train).astype(np.float32)
    X_val_s = scaler.transform(X_val).astype(np.float32)
    X_test_s = scaler.transform(X_test).astype(np.float32)

    if save_path is not None:
        save_p = Path(save_path)
        save_p.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(scaler, save_p)

    return X_train_s, X_val_s, X_test_s, scaler


def compute_balanced_class_weights(labels: np.ndarray, num_classes: int = 3) -> Dict[int, float]:
    """Compute balanced per-class weights from training labels."""
    classes = np.arange(num_classes)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=labels)
    return {int(c): float(w) for c, w in zip(classes, weights)}


class BalancedMultimodalSequence(keras.utils.Sequence):
    """
    Balanced multimodal data generator matching Paper Section IV-D (`balanced_custom_generator`).

    Uses modulo indexing per class across both sensor and image splits so every batch
    contains balanced representation across all classes despite differing dataset sizes.
    """

    def __init__(
        self,
        X_sensor: np.ndarray,
        y_sensor: np.ndarray,
        image_memmap: np.memmap,
        image_indices: np.ndarray,
        y_image: np.ndarray,
        batch_size: int = 8,
        num_classes: int = 3,
        steps_per_epoch: Optional[int] = None,
        augment: bool = False,
        seed: int = 42,
        shuffle_each_epoch: bool = True,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.X_sensor = X_sensor
        self.y_sensor = y_sensor
        self.image_memmap = image_memmap
        self.image_indices = image_indices
        self.y_image = y_image
        self.batch_size = batch_size
        self.num_classes = num_classes
        self.augment = augment
        self.shuffle_each_epoch = shuffle_each_epoch
        self.rng = np.random.default_rng(seed)

        self.sensor_pools = {
            c: np.where(y_sensor == c)[0] for c in range(num_classes)
        }
        self.image_pools = {
            c: image_indices[y_image == c] for c in range(num_classes)
        }
        for c in range(num_classes):
            if len(self.sensor_pools[c]) == 0 or len(self.image_pools[c]) == 0:
                raise ValueError(f"Empty class pool for class {c}")

        if steps_per_epoch is None:
            max_samples = max(len(X_sensor), len(image_indices))
            self.steps = int(np.ceil(max_samples / batch_size))
        else:
            self.steps = int(steps_per_epoch)

        self._build_epoch_schedule()

    def _build_epoch_schedule(self) -> None:
        total = self.steps * self.batch_size
        per_class = int(np.ceil(total / self.num_classes))

        s_list, i_list, lbl_list = [], [], []
        for c in range(self.num_classes):
            s_pool = self.sensor_pools[c].copy()
            i_pool = self.image_pools[c].copy()
            if self.shuffle_each_epoch:
                self.rng.shuffle(s_pool)
                self.rng.shuffle(i_pool)
            pos = np.arange(per_class)
            s_list.append(s_pool[pos % len(s_pool)])
            i_list.append(i_pool[pos % len(i_pool)])
            lbl_list.append(np.full(per_class, c, dtype=np.int32))

        self.epoch_s_idx = np.concatenate(s_list)[:total]
        self.epoch_i_idx = np.concatenate(i_list)[:total]
        self.epoch_labels = np.concatenate(lbl_list)[:total]

        if self.shuffle_each_epoch:
            perm = self.rng.permutation(total)
            self.epoch_s_idx = self.epoch_s_idx[perm]
            self.epoch_i_idx = self.epoch_i_idx[perm]
            self.epoch_labels = self.epoch_labels[perm]

    def on_epoch_end(self) -> None:
        if self.shuffle_each_epoch:
            self._build_epoch_schedule()

    def __len__(self) -> int:
        return self.steps

    def __getitem__(self, idx: int) -> Tuple[Tuple[np.ndarray, np.ndarray], np.ndarray]:
        start = idx * self.batch_size
        end = min(start + self.batch_size, len(self.epoch_labels))
        s_idx = self.epoch_s_idx[start:end]
        i_idx = self.epoch_i_idx[start:end]
        y = self.epoch_labels[start:end]

        x_s = self.X_sensor[s_idx]
        x_i = self.image_memmap[i_idx].astype(np.float32) / 255.0

        if self.augment:
            flip_mask = self.rng.random(len(x_i)) < 0.5
            x_i[flip_mask] = x_i[flip_mask, :, ::-1, :]

        y_onehot = keras.utils.to_categorical(y, num_classes=self.num_classes).astype(np.float32)
        return (x_s, x_i), y_onehot


class UnbalancedMultimodalSequence(keras.utils.Sequence):
    """
    Natural-distribution multimodal generator without class balancing (Supp S.4 ablation).
    """

    def __init__(
        self,
        X_sensor: np.ndarray,
        y_sensor: np.ndarray,
        image_memmap: np.memmap,
        image_indices: np.ndarray,
        y_image: np.ndarray,
        batch_size: int = 8,
        num_classes: int = 3,
        seed: int = 42,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.X_sensor = X_sensor
        self.y_sensor = y_sensor
        self.image_memmap = image_memmap
        self.image_indices = image_indices
        self.y_image = y_image
        self.batch_size = batch_size
        self.num_classes = num_classes
        self.rng = np.random.default_rng(seed)

        self.sensor_pools = {c: np.where(y_sensor == c)[0] for c in range(num_classes)}
        self.steps = int(np.ceil(len(image_indices) / batch_size))
        self._build_epoch_schedule()

    def _build_epoch_schedule(self) -> None:
        perm = self.rng.permutation(len(self.image_indices))
        self.epoch_i_idx = self.image_indices[perm]
        self.epoch_labels = self.y_image[perm]
        self.epoch_s_idx = np.empty(len(perm), dtype=np.int64)
        for idx_pos, lbl in enumerate(self.epoch_labels):
            pool = self.sensor_pools[int(lbl)]
            self.epoch_s_idx[idx_pos] = self.rng.choice(pool)

    def on_epoch_end(self) -> None:
        self._build_epoch_schedule()

    def __len__(self) -> int:
        return self.steps

    def __getitem__(self, idx: int) -> Tuple[Tuple[np.ndarray, np.ndarray], np.ndarray]:
        start = idx * self.batch_size
        end = min(start + self.batch_size, len(self.epoch_labels))
        x_s = self.X_sensor[self.epoch_s_idx[start:end]]
        x_i = self.image_memmap[self.epoch_i_idx[start:end]].astype(np.float32) / 255.0
        y_onehot = keras.utils.to_categorical(
            self.epoch_labels[start:end], num_classes=self.num_classes
        ).astype(np.float32)
        return (x_s, x_i), y_onehot


class ImageOnlySequence(keras.utils.Sequence):
    """Memory-efficient batch sequence for image-only CNN and transfer-learning models."""

    def __init__(
        self,
        image_memmap: np.memmap,
        image_indices: np.ndarray,
        labels: np.ndarray,
        batch_size: int = 16,
        num_classes: int = 3,
        preprocess_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        shuffle: bool = False,
        augment: bool = False,
        seed: int = 42,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.image_memmap = image_memmap
        self.image_indices = np.asarray(image_indices)
        self.labels = np.asarray(labels)
        self.batch_size = batch_size
        self.num_classes = num_classes
        self.preprocess_fn = preprocess_fn
        self.shuffle = shuffle
        self.augment = augment
        self.rng = np.random.default_rng(seed)
        self.order = np.arange(len(self.image_indices))
        if self.shuffle:
            self.rng.shuffle(self.order)

    def on_epoch_end(self) -> None:
        if self.shuffle:
            self.rng.shuffle(self.order)

    def __len__(self) -> int:
        return int(np.ceil(len(self.image_indices) / self.batch_size))

    def __getitem__(self, idx: int) -> Tuple[np.ndarray, np.ndarray]:
        start = idx * self.batch_size
        end = min(start + self.batch_size, len(self.order))
        sel = self.order[start:end]
        imgs = self.image_memmap[self.image_indices[sel]].astype(np.float32)
        if self.augment:
            flip_mask = self.rng.random(len(imgs)) < 0.5
            imgs[flip_mask] = imgs[flip_mask, :, ::-1, :]
        if self.preprocess_fn is not None:
            imgs = self.preprocess_fn(imgs)
        else:
            imgs = imgs / 255.0
        y_onehot = keras.utils.to_categorical(
            self.labels[sel], num_classes=self.num_classes
        ).astype(np.float32)
        return imgs, y_onehot


def build_deterministic_paired_eval_sequence(
    X_sensor: np.ndarray,
    y_sensor: np.ndarray,
    image_memmap: np.memmap,
    image_indices: np.ndarray,
    y_image: np.ndarray,
    mode: str = "natural_image",
    balanced_total: int = 1400,
    batch_size: int = 16,
    num_classes: int = 3,
    seed: int = 42,
) -> Tuple[keras.utils.Sequence, np.ndarray]:
    """
    Construct deterministic evaluation pairs for multimodal testing.

    Modes:
      - 'natural_image': iterate once over every test image paired deterministically with a
        same-class test sensor row (exact natural image distribution, n=len(image_indices)).
      - 'balanced_1400': modulo-balanced pairing matching Paper Table II support (~1,400).
    """
    rng = np.random.default_rng(seed)
    sensor_pools = {c: np.where(y_sensor == c)[0] for c in range(num_classes)}
    image_pools = {c: image_indices[y_image == c] for c in range(num_classes)}

    if mode == "natural_image":
        s_idx = np.empty(len(image_indices), dtype=np.int64)
        for pos, c in enumerate(y_image):
            pool = sensor_pools[int(c)]
            s_idx[pos] = pool[pos % len(pool)]
        i_idx = image_indices.copy()
        y_eval = y_image.copy()
    elif mode == "balanced_1400":
        per_class = balanced_total // num_classes
        rem = balanced_total - per_class * num_classes
        s_list, i_list, y_list = [], [], []
        for c in range(num_classes):
            n_c = per_class + (1 if c < rem else 0)
            s_pool = sensor_pools[c].copy()
            i_pool = image_pools[c].copy()
            rng.shuffle(s_pool)
            rng.shuffle(i_pool)
            pos = np.arange(n_c)
            s_list.append(s_pool[pos % len(s_pool)])
            i_list.append(i_pool[pos % len(i_pool)])
            y_list.append(np.full(n_c, c, dtype=np.int32))
        s_idx = np.concatenate(s_list)
        i_idx = np.concatenate(i_list)
        y_eval = np.concatenate(y_list)
    else:
        raise ValueError(f"Unknown pairing mode: {mode}")

    class _FixedEvalSeq(keras.utils.Sequence):
        def __len__(self) -> int:
            return int(np.ceil(len(y_eval) / batch_size))

        def __getitem__(self, idx: int):
            start = idx * batch_size
            end = min(start + batch_size, len(y_eval))
            x_s = X_sensor[s_idx[start:end]]
            x_i = image_memmap[i_idx[start:end]].astype(np.float32) / 255.0
            y_oh = keras.utils.to_categorical(y_eval[start:end], num_classes=num_classes).astype(
                np.float32
            )
            return (x_s, x_i), y_oh

    return _FixedEvalSeq(), y_eval

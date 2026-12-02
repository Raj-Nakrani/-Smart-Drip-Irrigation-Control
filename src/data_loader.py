"""Data loading, multilabel splitting, image indexing, and caching utilities."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import yaml
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold, train_test_split


def load_config(config_path: str | Path = "config/config.yaml") -> Dict[str, Any]:
    """Load YAML project configuration."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_project_path(rel_path: str | Path, project_root: str | Path = ".") -> Path:
    """Resolve a path relative to the Project root directory."""
    p = Path(rel_path)
    if p.is_absolute():
        return p
    return (Path(project_root) / p).resolve()


def load_sensor_data(csv_path: str | Path) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Load IoT sensor CSV, parse timestamps, sort chronologically, and audit quality."""
    df = pd.read_csv(csv_path)
    df["DateTime"] = pd.to_datetime(df["DateTime"])
    df = df.sort_values("DateTime").reset_index(drop=True)
    df["Date"] = df["DateTime"].dt.date.astype(str)

    audit = {
        "total_rows": int(len(df)),
        "total_cols": int(df.shape[1]),
        "missing_values": int(df.isnull().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "zero_soil_moisture_sensor_rows": int((df["Soil_Moisture_Sensor"] == 0.0).sum()),
        "negative_humidity_rows": int((df["Ambient_Humidity"] < 0.0).sum()),
        "datetime_min": str(df["DateTime"].min()),
        "datetime_max": str(df["DateTime"].max()),
        "unique_dates": int(df["Date"].nunique()),
    }
    return df, audit


def expand_multilabel_sensor_rows(
    df: pd.DataFrame,
    class_names: List[str] | None = None,
) -> pd.DataFrame:
    """
    Split overlapping multi-label sensor rows into distinct single-label instances.

    Matches Section IV-D of the paper: rows with both anthracnose=1 and leaf_spot=1
    are expanded into separate labeled rows (one per active disease label).
    """
    if class_names is None:
        class_names = ["leaf_spot", "anthracnose", "healthy"]

    label_col_map = {
        "leaf_spot": "leaf_spot",
        "anthracnose": "anthracnose",
        "healthy": "Healthy",
    }

    parts = []
    df_indexed = df.copy()
    df_indexed["orig_row_id"] = np.arange(len(df_indexed))

    for label_idx, cls_name in enumerate(class_names):
        col = label_col_map[cls_name]
        sub = df_indexed[df_indexed[col] == 1].copy()
        sub["class_name"] = cls_name
        sub["label"] = label_idx
        parts.append(sub)

    expanded = pd.concat(parts, ignore_index=True)
    expanded = expanded.sort_values(["DateTime", "label"]).reset_index(drop=True)
    return expanded


def _parse_image_timestamp(filename: str) -> Tuple[str | None, int | None]:
    """Extract YYYY-MM-DD date and hour from smartphone filename YYYYMMDD_HHMMSS*.jpg."""
    m = re.match(r"^(\d{4})(\d{2})(\d{2})_(\d{2})\d{4}", filename)
    if not m:
        return None, None
    yyyy, mm, dd, hh = m.groups()
    return f"{yyyy}-{mm}-{dd}", int(hh)


def scan_image_dataset(
    image_dirs: Dict[str, str | Path],
    class_names: List[str] | None = None,
    project_root: str | Path = ".",
) -> pd.DataFrame:
    """Scan class folders and build an indexed dataframe of all leaf images."""
    if class_names is None:
        class_names = ["leaf_spot", "anthracnose", "healthy"]

    records: List[Dict[str, Any]] = []
    for label_idx, cls_name in enumerate(class_names):
        folder = resolve_project_path(image_dirs[cls_name], project_root)
        if not folder.exists():
            raise FileNotFoundError(f"Image directory not found: {folder}")
        files = sorted(
            f for f in os.listdir(folder) if f.lower().endswith((".jpg", ".jpeg", ".png"))
        )
        for fname in files:
            fpath = folder / fname
            cap_date, cap_hour = _parse_image_timestamp(fname)
            records.append(
                {
                    "filepath": str(fpath),
                    "filename": fname,
                    "class_name": cls_name,
                    "label": label_idx,
                    "capture_date": cap_date,
                    "capture_hour": cap_hour,
                    "file_size_bytes": fpath.stat().st_size,
                }
            )

    img_df = pd.DataFrame(records)
    img_df["img_idx"] = np.arange(len(img_df))
    return img_df


def build_or_load_image_memmap(
    img_df: pd.DataFrame,
    cache_dir: str | Path,
    image_size: Tuple[int, int] = (224, 224),
    verify_all: bool = True,
) -> Tuple[np.memmap, pd.DataFrame]:
    """
    Pre-resize all images once to uint8 (N, H, W, 3) in a disk-backed memmap.

    Keeps peak RAM low (<200 MB) while accelerating training by >20x compared to
    decoding 4624x2084 JPEGs on every epoch.
    """
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    h, w = image_size
    memmap_file = cache_path / f"images_{h}x{w}_uint8.dat"
    meta_file = cache_path / f"image_index_{h}x{w}.csv"
    n = len(img_df)
    shape = (n, h, w, 3)

    if memmap_file.exists() and meta_file.exists():
        cached_meta = pd.read_csv(meta_file)
        if len(cached_meta) == n and memmap_file.stat().st_size == n * h * w * 3:
            mm = np.memmap(memmap_file, dtype=np.uint8, mode="r", shape=shape)
            return mm, cached_meta

    mm = np.memmap(memmap_file, dtype=np.uint8, mode="w+", shape=shape)
    widths, heights, modes, corrupt_flags = [], [], [], []

    for i, fpath in enumerate(img_df["filepath"]):
        try:
            with Image.open(fpath) as im:
                widths.append(im.width)
                heights.append(im.height)
                modes.append(im.mode)
                rgb = im.convert("RGB").resize((w, h), Image.Resampling.BILINEAR)
                mm[i] = np.asarray(rgb, dtype=np.uint8)
                corrupt_flags.append(False)
        except Exception:
            widths.append(-1)
            heights.append(-1)
            modes.append("ERR")
            mm[i] = 0
            corrupt_flags.append(True)

        if (i + 1) % 500 == 0:
            mm.flush()

    mm.flush()
    del mm

    meta = img_df.copy()
    if verify_all:
        meta["orig_width"] = widths
        meta["orig_height"] = heights
        meta["orig_mode"] = modes
        meta["is_corrupt"] = corrupt_flags
    meta.to_csv(meta_file, index=False)

    mm_read = np.memmap(memmap_file, dtype=np.uint8, mode="r", shape=shape)
    return mm_read, meta


def stratified_train_val_test_split(
    indices: np.ndarray,
    labels: np.ndarray,
    test_size: float = 0.20,
    val_size_of_trainval: float = 0.20,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Perform stratified 64% train / 16% validation / 20% test split (Paper Section IV-D).
    """
    idx_trainval, idx_test, y_trainval, _ = train_test_split(
        indices,
        labels,
        test_size=test_size,
        stratify=labels,
        random_state=seed,
    )
    idx_train, idx_val = train_test_split(
        idx_trainval,
        test_size=val_size_of_trainval,
        stratify=y_trainval,
        random_state=seed,
    )
    return idx_train, idx_val, idx_test


def temporal_group_split(
    indices: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Group-stratified split by calendar date to prevent temporal leakage across adjacent
    30-minute IoT readings (used for leakage audit vs random stratified split).
    """
    sgkf_test = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    trainval_pos, test_pos = next(sgkf_test.split(indices, labels, groups))
    idx_trainval = indices[trainval_pos]
    y_trainval = labels[trainval_pos]
    g_trainval = groups[trainval_pos]
    idx_test = indices[test_pos]

    sgkf_val = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    tr_pos, va_pos = next(sgkf_val.split(idx_trainval, y_trainval, g_trainval))
    return idx_trainval[tr_pos], idx_trainval[va_pos], idx_test

"""Publication-quality visualization helpers for EDA, training, evaluation, and XAI."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 200,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "font.size": 9.5,
    }
)


def _save(fig: plt.Figure, out_path: str | Path) -> None:
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)


def plot_sensor_eda_suite(
    df: pd.DataFrame,
    img_df: pd.DataFrame,
    sensor_cols: Sequence[str],
    figures_dir: str | Path,
) -> None:
    """Generate comprehensive EDA figures for sensor and image datasets."""
    fig_dir = Path(figures_dir)

    # 1. Missing values & sensor fault heatmap / summary
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sns.heatmap(df[list(sensor_cols)].isnull(), cbar=False, cmap="viridis", ax=axes[0])
    axes[0].set_title("Sensor Dataset Missing (NaN) Values Heatmap")
    axes[0].set_xlabel("Sensor Features")
    axes[0].set_ylabel("Chronological Row Index")

    fault_counts = pd.Series(
        {
            "Valid Sensor Rows": int(((df["Soil_Moisture_Sensor"] > 0) & (df["Ambient_Humidity"] >= 0)).sum()),
            "INF->0 Soil Moisture": int((df["Soil_Moisture_Sensor"] == 0).sum()),
            "Negative Humidity (<0%)": int((df["Ambient_Humidity"] < 0).sum()),
        }
    )
    fault_counts.plot(kind="bar", color=["#2ca02c", "#ff7f0e", "#d62728"], edgecolor="black", ax=axes[1])
    axes[1].set_title("Sensor Data Quality & Anomaly Counts (n=6,216)")
    axes[1].set_ylabel("Row Count")
    axes[1].tick_params(axis="x", rotation=15)
    for patch in axes[1].patches:
        axes[1].annotate(
            str(int(patch.get_height())),
            (patch.get_x() + patch.get_width() / 2.0, patch.get_height()),
            ha="center",
            va="bottom",
        )
    _save(fig, fig_dir / "01_eda_missing_and_anomalies.png")

    # 2. Class distributions: Sensor raw combinations, Expanded sensor, and Images
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    combo = (
        df[["leaf_spot", "anthracnose", "Healthy"]]
        .astype(str)
        .agg("-".join, axis=1)
        .map(
            {
                "0-0-1": "Healthy",
                "0-1-0": "Anthracnose only",
                "1-0-0": "Leaf Spot only",
                "1-1-0": "Anthracnose + Leaf Spot",
            }
        )
        .value_counts()
    )
    combo.plot(kind="bar", color="#4c72b0", edgecolor="black", ax=axes[0])
    axes[0].set_title("Raw Sensor Multi-Label Combinations")
    axes[0].set_ylabel("Samples")
    axes[0].tick_params(axis="x", rotation=20)
    for p in axes[0].patches:
        axes[0].annotate(str(int(p.get_height())), (p.get_x() + p.get_width() / 2, p.get_height()), ha="center", va="bottom")

    exp_counts = pd.Series(
        {
            "Leaf Spot": int(df["leaf_spot"].sum()),
            "Anthracnose": int(df["anthracnose"].sum()),
            "Healthy": int(df["Healthy"].sum()),
        }
    )
    exp_counts.plot(kind="bar", color=["#ff7f0e", "#d62728", "#2ca02c"], edgecolor="black", ax=axes[1])
    axes[1].set_title("Expanded Single-Label Sensor Counts (n=7,022)")
    axes[1].set_ylabel("Samples")
    axes[1].tick_params(axis="x", rotation=0)
    for p in axes[1].patches:
        axes[1].annotate(str(int(p.get_height())), (p.get_x() + p.get_width() / 2, p.get_height()), ha="center", va="bottom")

    img_counts = img_df["class_name"].value_counts().reindex(["leaf_spot", "anthracnose", "healthy"])
    img_counts.index = ["Leaf Spot", "Anthracnose", "Healthy"]
    img_counts.plot(kind="bar", color=["#ff7f0e", "#d62728", "#2ca02c"], edgecolor="black", ax=axes[2])
    axes[2].set_title(f"Leaf Image Class Distribution (n={len(img_df)})")
    axes[2].set_ylabel("Images")
    axes[2].tick_params(axis="x", rotation=0)
    for p in axes[2].patches:
        axes[2].annotate(str(int(p.get_height())), (p.get_x() + p.get_width() / 2, p.get_height()), ha="center", va="bottom")
    _save(fig, fig_dir / "02_eda_class_distributions.png")

    # 3. Feature histograms & boxplots
    fig, axes = plt.subplots(2, 5, figsize=(18, 7))
    for i, col in enumerate(sensor_cols):
        sns.histplot(df[col], kde=True, bins=30, ax=axes[0, i], color="#1f77b4")
        axes[0, i].set_title(f"{col} Dist.")
        sns.boxplot(y=df[col], ax=axes[1, i], color="#ff9896")
        axes[1, i].set_title(f"{col} Boxplot")
    _save(fig, fig_dir / "03_eda_sensor_distributions_boxplots.png")

    # 4. Correlation heatmap
    num_cols = list(sensor_cols) + ["Soil_Moisture_Sensor", "Hours", "leaf_spot", "anthracnose", "Healthy"]
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(df[num_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", linewidths=0.5, ax=ax)
    ax.set_title("Correlation Heatmap: IoT Sensor Features & Disease Labels")
    _save(fig, fig_dir / "04_eda_correlation_heatmap.png")

    # 5. Time-series plot matching Paper Fig. 3(a)
    fig, axes = plt.subplots(len(sensor_cols), 1, figsize=(14, 10), sharex=True)
    for i, col in enumerate(sensor_cols):
        axes[i].plot(df["DateTime"], df[col], linewidth=0.7, color="#2b5c8f")
        axes[i].set_ylabel(col.replace("_", "\n"), fontsize=8.5)
        axes[i].grid(alpha=0.3)
    axes[0].set_title("IoT Sensor Readings Over Time (March–September 2023)")
    axes[-1].set_xlabel("DateTime")
    _save(fig, fig_dir / "05_eda_sensor_timeseries.png")

    # 6. Monthly disease prevalence matching Supp Fig. S.2
    month_order = ["March", "April", "May", "June", "July", "August", "September"]
    m_df = df.groupby("Month")[["leaf_spot", "anthracnose", "Healthy"]].sum().reindex(month_order)
    fig, ax = plt.subplots(figsize=(10, 5))
    m_df.plot(kind="bar", ax=ax, color=["#ff7f0e", "#d62728", "#2ca02c"], edgecolor="black")
    ax.set_title("Monthly Distribution of Sensor Disease & Healthy Labels (2023)")
    ax.set_xlabel("Month")
    ax.set_ylabel("30-Minute Sensor Records")
    ax.tick_params(axis="x", rotation=15)
    _save(fig, fig_dir / "06_eda_monthly_disease_distribution.png")


def plot_sample_leaf_images(
    image_memmap: np.memmap,
    img_df: pd.DataFrame,
    class_names: Sequence[str],
    out_path: str | Path,
) -> None:
    """Plot a 3x4 grid of representative resized (224x224) leaf images across classes."""
    fig, axes = plt.subplots(len(class_names), 4, figsize=(10, 7.5))
    for r, cls in enumerate(class_names):
        sub = img_df[img_df["class_name"] == cls]
        picks = np.linspace(0, len(sub) - 1, 4, dtype=int)
        for c_idx, pos in enumerate(picks):
            idx = int(sub.iloc[pos]["img_idx"])
            axes[r, c_idx].imshow(image_memmap[idx])
            axes[r, c_idx].axis("off")
            if c_idx == 0:
                axes[r, c_idx].set_title(f"{cls.replace('_', ' ').title()} (Sample)")
    fig.suptitle("Representative Jamun Leaf Images (224x224) Across Three Classes", fontsize=13)
    _save(fig, out_path)


def plot_training_curves(
    history: Dict[str, List[float]],
    title: str,
    out_path: str | Path,
) -> None:
    """Plot training and validation loss and accuracy curves (Paper Fig. 6c-d)."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    epochs = np.arange(1, len(history["loss"]) + 1)

    axes[0].plot(epochs, history["loss"], label="Train Loss", linewidth=1.8)
    if "val_loss" in history:
        axes[0].plot(epochs, history["val_loss"], label="Val Loss", linewidth=1.8)
    axes[0].set_title(f"{title} — Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, np.array(history["accuracy"]) * 100, label="Train Accuracy", linewidth=1.8)
    if "val_accuracy" in history:
        axes[1].plot(epochs, np.array(history["val_accuracy"]) * 100, label="Val Accuracy", linewidth=1.8)
    axes[1].set_title(f"{title} — Accuracy (%)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    _save(fig, out_path)


def plot_confusion_matrix(
    cm: np.ndarray | List[List[int]],
    class_names: Sequence[str],
    title: str,
    out_path: str | Path,
) -> None:
    """Plot formatted confusion matrix heatmap (Paper Fig. 7)."""
    cm_arr = np.asarray(cm)
    labels = [c.replace("_", " ").title() for c in class_names]
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    sns.heatmap(
        cm_arr,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        cbar=True,
        ax=ax,
    )
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(title)
    _save(fig, out_path)


def plot_roc_curves(
    curves: Dict[str, Tuple[np.ndarray, np.ndarray, float]],
    title: str,
    out_path: str | Path,
) -> None:
    """Plot multi-class one-vs-rest ROC curves."""
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    for cls_name, (fpr, tpr, auc_val) in curves.items():
        ax.plot(fpr, tpr, linewidth=2, label=f"{cls_name.replace('_', ' ').title()} (AUC = {auc_val:.3f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random Chance")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    _save(fig, out_path)


def plot_model_comparison(
    comparison_df: pd.DataFrame,
    out_path: str | Path,
) -> None:
    """Plot bar chart comparing sensor baselines, image baselines, and hybrid models."""
    fig, ax = plt.subplots(figsize=(12, 5.5))
    palette = {
        "Sensor Baseline": "#4c72b0",
        "Image Baseline": "#dd8452",
        "Hybrid MLP-CNN": "#2ca02c",
        "Ablation": "#9467bd",
    }
    colors = [palette.get(m, "#7f7f7f") for m in comparison_df["modality"]]
    bars = ax.bar(comparison_df["model"], comparison_df["accuracy"] * 100.0, color=colors, edgecolor="black")
    ax.set_ylim(0, 108)
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_title("Model Performance Comparison Across Modalities and Architectures")
    ax.tick_params(axis="x", rotation=30)
    ax.grid(axis="y", alpha=0.3)

    for bar in bars:
        h = bar.get_height()
        ax.annotate(f"{h:.1f}%", (bar.get_x() + bar.get_width() / 2.0, h), ha="center", va="bottom", fontsize=8.5)

    handles = [plt.Rectangle((0, 0), 1, 1, color=col) for col in palette.values()]
    ax.legend(handles, list(palette.keys()), loc="lower right")
    _save(fig, out_path)


def plot_feature_importance(
    imp_df: pd.DataFrame,
    title: str,
    out_path: str | Path,
) -> None:
    """Plot horizontal bar chart of permutation feature importances with std error bars."""
    df_s = imp_df.sort_values("importance_mean", ascending=True)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(
        df_s["feature"],
        df_s["importance_mean"],
        xerr=df_s["importance_std"],
        color="#2b5c8f",
        edgecolor="black",
        capsize=3,
    )
    ax.set_xlabel("Mean Accuracy Drop on Permutation")
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.3)
    _save(fig, out_path)


def plot_gradcam_grid(
    examples: List[Tuple[np.ndarray, np.ndarray, str, str, float]],
    out_path: str | Path,
) -> None:
    """Visualize Grad-CAM overlays on test leaf images."""
    n = len(examples)
    fig, axes = plt.subplots(n, 3, figsize=(9, 3 * n))
    if n == 1:
        axes = np.expand_dims(axes, axis=0)

    for r, (orig_img, heatmap, true_lbl, pred_lbl, conf) in enumerate(examples):
        hm_resized = np.array(
            plt.cm.jet(heatmap)[:, :, :3]
        )
        # Upsample heatmap to 224x224 via nearest/bilinear
        from PIL import Image
        hm_img = Image.fromarray((heatmap * 255).astype(np.uint8)).resize(
            (orig_img.shape[1], orig_img.shape[0]), Image.Resampling.BILINEAR
        )
        hm_arr = np.asarray(hm_img, dtype=np.float32) / 255.0
        hm_rgb = plt.cm.jet(hm_arr)[:, :, :3]
        overlay = np.clip(0.6 * orig_img + 0.4 * hm_rgb, 0, 1)

        axes[r, 0].imshow(orig_img)
        axes[r, 0].set_title(f"Original ({true_lbl})")
        axes[r, 0].axis("off")

        axes[r, 1].imshow(hm_arr, cmap="jet")
        axes[r, 1].set_title("Grad-CAM Saliency")
        axes[r, 1].axis("off")

        axes[r, 2].imshow(overlay)
        axes[r, 2].set_title(f"Pred: {pred_lbl} ({conf:.2%})")
        axes[r, 2].axis("off")

    fig.suptitle("Grad-CAM Visual Interpretability of Hybrid CNN Branch", fontsize=12)
    _save(fig, out_path)

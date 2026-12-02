"""Evaluation metrics, bootstrap confidence intervals, error analysis, and interpretability."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    class_names: Sequence[str],
) -> Dict[str, Any]:
    """Compute accuracy, per-class & macro/weighted P/R/F1, confusion matrix, and ROC-AUC."""
    y_pred = np.argmax(y_prob, axis=1)
    acc = float(accuracy_score(y_true, y_pred))
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(class_names))),
        target_names=list(class_names),
        output_dict=True,
        zero_division=0,
    )

    # Normalize probabilities across classes for multi-class ROC-AUC
    prob_sum = np.clip(y_prob.sum(axis=1, keepdims=True), 1e-8, None)
    y_prob_norm = y_prob / prob_sum
    try:
        macro_auc = float(roc_auc_score(y_true, y_prob_norm, multi_class="ovr", average="macro"))
        per_class_auc = {}
        for i, name in enumerate(class_names):
            y_bin = (y_true == i).astype(int)
            per_class_auc[name] = float(roc_auc_score(y_bin, y_prob_norm[:, i]))
    except ValueError:
        macro_auc = float("nan")
        per_class_auc = {name: float("nan") for name in class_names}

    return {
        "accuracy": acc,
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision_weighted": float(
            precision_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "recall_weighted": float(
            recall_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "roc_auc_macro_ovr": macro_auc,
        "roc_auc_per_class": per_class_auc,
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
    }


def bootstrap_confidence_intervals(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_iterations: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> Dict[str, List[float]]:
    """
    Compute bootstrap percentile confidence intervals for accuracy, precision, recall, F1
    (Paper Section V, ref [44]).
    """
    rng = np.random.default_rng(seed)
    n = len(y_true)
    accs, precs, recs, f1s = [], [], [], []
    for _ in range(n_iterations):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        yp = y_pred[idx]
        accs.append(accuracy_score(yt, yp))
        precs.append(precision_score(yt, yp, average="macro", zero_division=0))
        recs.append(recall_score(yt, yp, average="macro", zero_division=0))
        f1s.append(f1_score(yt, yp, average="macro", zero_division=0))

    alpha = (1.0 - confidence) / 2.0
    lo_q, hi_q = 100 * alpha, 100 * (1.0 - alpha)

    def _ci(arr: List[float]) -> List[float]:
        return [
            round(float(np.percentile(arr, lo_q)), 4),
            round(float(np.percentile(arr, hi_q)), 4),
            round(float(np.mean(arr)), 4),
        ]

    return {
        "accuracy_ci": _ci(accs),
        "precision_macro_ci": _ci(precs),
        "recall_macro_ci": _ci(recs),
        "f1_macro_ci": _ci(f1s),
    }


def compute_roc_curves(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    class_names: Sequence[str],
) -> Dict[str, Tuple[np.ndarray, np.ndarray, float]]:
    """Compute per-class ROC curves (FPR, TPR, AUC)."""
    prob_sum = np.clip(y_prob.sum(axis=1, keepdims=True), 1e-8, None)
    y_prob_norm = y_prob / prob_sum
    curves = {}
    for i, name in enumerate(class_names):
        y_bin = (y_true == i).astype(int)
        fpr, tpr, _ = roc_curve(y_bin, y_prob_norm[:, i])
        auc_val = float(roc_auc_score(y_bin, y_prob_norm[:, i]))
        curves[name] = (fpr, tpr, auc_val)
    return curves


def compute_sensor_permutation_importance(
    predict_fn,
    X_sensor_test: np.ndarray,
    y_sensor_test: np.ndarray,
    feature_names: Sequence[str],
    n_repeats: int = 10,
    seed: int = 42,
) -> pd.DataFrame:
    """Compute permutation feature importance for sensor models."""

    class _Wrapper(BaseEstimator, ClassifierMixin):
        def fit(self, X, y):
            return self

        def predict(self, X):
            return predict_fn(X)

    res = permutation_importance(
        _Wrapper(),
        X_sensor_test,
        y_sensor_test,
        scoring="accuracy",
        n_repeats=n_repeats,
        random_state=seed,
    )
    df_imp = pd.DataFrame(
        {
            "feature": list(feature_names),
            "importance_mean": res.importances_mean,
            "importance_std": res.importances_std,
        }
    ).sort_values("importance_mean", ascending=False)
    return df_imp.reset_index(drop=True)


def compute_hybrid_sensor_permutation_importance(
    hybrid_model,
    X_sensor_eval: np.ndarray,
    X_img_eval: np.ndarray,
    y_eval: np.ndarray,
    feature_names: Sequence[str],
    n_repeats: int = 5,
    seed: int = 42,
) -> pd.DataFrame:
    """Measure accuracy drop when permuting each sensor feature in the fused Hybrid MLP-CNN."""
    rng = np.random.default_rng(seed)
    base_probs = hybrid_model.predict([X_sensor_eval, X_img_eval], batch_size=32, verbose=0)
    base_acc = float(accuracy_score(y_eval, np.argmax(base_probs, axis=1)))

    rows = []
    for col_idx, feat in enumerate(feature_names):
        drops = []
        for _ in range(n_repeats):
            X_perm = X_sensor_eval.copy()
            X_perm[:, col_idx] = rng.permutation(X_perm[:, col_idx])
            p = hybrid_model.predict([X_perm, X_img_eval], batch_size=32, verbose=0)
            acc = float(accuracy_score(y_eval, np.argmax(p, axis=1)))
            drops.append(base_acc - acc)
        rows.append(
            {
                "feature": feat,
                "baseline_accuracy": base_acc,
                "importance_mean": float(np.mean(drops)),
                "importance_std": float(np.std(drops)),
            }
        )
    return pd.DataFrame(rows).sort_values("importance_mean", ascending=False).reset_index(drop=True)


def compute_gradcam_saliency(
    hybrid_model,
    sensor_sample: np.ndarray,
    image_sample: np.ndarray,
    last_conv_layer_name: str = "cnn_conv_4",
) -> Tuple[np.ndarray, int, np.ndarray]:
    """Compute Grad-CAM heatmap over the last CNN conv layer for a multimodal input pair."""
    import tensorflow as tf

    grad_model = tf.keras.models.Model(
        inputs=hybrid_model.inputs,
        outputs=[
            hybrid_model.get_layer(last_conv_layer_name).output,
            hybrid_model.output,
        ],
    )
    s_batch = np.expand_dims(sensor_sample, axis=0).astype(np.float32)
    i_batch = np.expand_dims(image_sample, axis=0).astype(np.float32)

    with tf.GradientTape() as tape:
        conv_outputs, preds = grad_model([s_batch, i_batch], training=False)
        pred_class = int(tf.argmax(preds[0]).numpy())
        class_channel = preds[:, pred_class]

    grads = tape.gradient(class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]
    heatmap = tf.reduce_sum(conv_outputs * pooled_grads, axis=-1).numpy()
    heatmap = np.maximum(heatmap, 0)
    if np.max(heatmap) > 0:
        heatmap /= np.max(heatmap)
    return heatmap, pred_class, preds[0].numpy()


def save_json(data: Any, path: str | Path) -> None:
    """Persist metrics dictionary to JSON."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

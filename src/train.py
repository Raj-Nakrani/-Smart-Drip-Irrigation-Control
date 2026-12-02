"""Training pipelines for sensor baselines, image baselines, and Hybrid MLP-CNN models."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras

from src.evaluate import (
    bootstrap_confidence_intervals,
    compute_classification_metrics,
    save_json,
)
from src.model import (
    build_classical_sensor_models,
    build_hybrid_mlp_cnn,
    build_image_baseline,
    build_sensor_nn,
)
from src.preprocessing import (
    BalancedMultimodalSequence,
    ImageOnlySequence,
    UnbalancedMultimodalSequence,
    build_deterministic_paired_eval_sequence,
    compute_balanced_class_weights,
)


def set_global_seeds(seed: int = 42) -> None:
    """Set deterministic random seeds and CPU thread configuration."""
    np.random.seed(seed)
    tf.random.set_seed(seed)
    try:
        tf.config.threading.set_intra_op_parallelism_threads(8)
        tf.config.threading.set_inter_op_parallelism_threads(4)
    except RuntimeError:
        pass


def train_and_evaluate_sensor_baselines(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    class_names: List[str],
    models_dir: str | Path,
    metrics_dir: str | Path,
    epochs: int = 40,
    batch_size: int = 32,
    seed: int = 42,
    prefix: str = "sensor",
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Train and evaluate LR, SVM, FFNN, MLP, LSTM, and GRU on sensor features."""
    set_global_seeds(seed)
    m_dir = Path(models_dir)
    m_dir.mkdir(parents=True, exist_ok=True)

    results_rows: List[Dict[str, Any]] = []
    all_metrics: Dict[str, Any] = {}
    class_weights = compute_balanced_class_weights(y_train, num_classes=len(class_names))

    # 1. Classical ML baselines
    for name, clf in build_classical_sensor_models(seed=seed).items():
        t0 = time.time()
        clf.fit(X_train, y_train)
        y_prob = clf.predict_proba(X_test)
        elapsed = time.time() - t0
        joblib.dump(clf, m_dir / f"{prefix}_{name}.joblib")

        metrics = compute_classification_metrics(y_test, y_prob, class_names)
        metrics["train_time_sec"] = round(elapsed, 2)
        all_metrics[name] = metrics
        results_rows.append(
            {
                "modality": "Sensor Baseline",
                "model": f"Sensor_{name}",
                "accuracy": metrics["accuracy"],
                "precision_macro": metrics["precision_macro"],
                "recall_macro": metrics["recall_macro"],
                "f1_macro": metrics["f1_macro"],
                "roc_auc_macro": metrics["roc_auc_macro_ovr"],
                "train_time_sec": round(elapsed, 2),
            }
        )

    # 2. Neural sensor baselines
    y_tr_oh = keras.utils.to_categorical(y_train, num_classes=len(class_names))
    y_va_oh = keras.utils.to_categorical(y_val, num_classes=len(class_names))

    for arch in ["FFNN", "MLP", "LSTM", "GRU"]:
        keras.backend.clear_session()
        set_global_seeds(seed)
        t0 = time.time()
        model = build_sensor_nn(
            arch_type=arch,
            input_dim=X_train.shape[1],
            num_classes=len(class_names),
            learning_rate=1e-3,
            dropout=0.3,
        )
        cbs = [
            keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=7, restore_best_weights=True
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6
            ),
        ]
        hist = model.fit(
            X_train,
            y_tr_oh,
            validation_data=(X_val, y_va_oh),
            epochs=epochs,
            batch_size=batch_size,
            class_weight=class_weights,
            callbacks=cbs,
            verbose=0,
        )
        y_prob = model.predict(X_test, batch_size=256, verbose=0)
        elapsed = time.time() - t0
        model.save(m_dir / f"{prefix}_{arch}.keras")

        metrics = compute_classification_metrics(y_test, y_prob, class_names)
        metrics["train_time_sec"] = round(elapsed, 2)
        metrics["epochs_trained"] = len(hist.history["loss"])
        all_metrics[arch] = metrics
        results_rows.append(
            {
                "modality": "Sensor Baseline",
                "model": f"Sensor_{arch}",
                "accuracy": metrics["accuracy"],
                "precision_macro": metrics["precision_macro"],
                "recall_macro": metrics["recall_macro"],
                "f1_macro": metrics["f1_macro"],
                "roc_auc_macro": metrics["roc_auc_macro_ovr"],
                "train_time_sec": round(elapsed, 2),
            }
        )

    save_json(all_metrics, Path(metrics_dir) / f"{prefix}_baselines_metrics.json")
    return pd.DataFrame(results_rows), all_metrics


def train_and_evaluate_image_baselines(
    image_memmap: np.memmap,
    train_idx: np.ndarray,
    y_train: np.ndarray,
    val_idx: np.ndarray,
    y_val: np.ndarray,
    test_idx: np.ndarray,
    y_test: np.ndarray,
    class_names: List[str],
    models_dir: str | Path,
    metrics_dir: str | Path,
    arch_names: Optional[List[str]] = None,
    epochs: int = 12,
    batch_size: int = 32,
    seed: int = 42,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Train and evaluate image-only baselines (Paper Fig. 6b)."""
    if arch_names is None:
        arch_names = ["Xception", "MobileNetV2", "NASNetMobile", "CNN_deeper", "CNN_Residual"]

    m_dir = Path(models_dir)
    m_dir.mkdir(parents=True, exist_ok=True)
    class_weights = compute_balanced_class_weights(y_train, num_classes=len(class_names))

    results_rows: List[Dict[str, Any]] = []
    all_metrics: Dict[str, Any] = {}

    for arch in arch_names:
        keras.backend.clear_session()
        set_global_seeds(seed)
        t0 = time.time()
        lr = 2e-4 if arch in ("Xception", "MobileNetV2", "NASNetMobile") else 5e-4
        model, preprocess_fn = build_image_baseline(
            arch_name=arch,
            input_shape=(224, 224, 3),
            num_classes=len(class_names),
            learning_rate=lr,
            dropout=0.3,
            use_pretrained=True,
        )

        tr_seq = ImageOnlySequence(
            image_memmap, train_idx, y_train, batch_size=batch_size,
            num_classes=len(class_names), preprocess_fn=preprocess_fn,
            shuffle=True, augment=True, seed=seed,
        )
        va_seq = ImageOnlySequence(
            image_memmap, val_idx, y_val, batch_size=batch_size,
            num_classes=len(class_names), preprocess_fn=preprocess_fn,
            shuffle=False, augment=False, seed=seed,
        )
        te_seq = ImageOnlySequence(
            image_memmap, test_idx, y_test, batch_size=batch_size,
            num_classes=len(class_names), preprocess_fn=preprocess_fn,
            shuffle=False, augment=False, seed=seed,
        )

        if arch in ("Xception", "MobileNetV2", "NASNetMobile"):
            # Extract frozen GAP features once, train head quickly, and transfer weights to full model
            feat_extractor = keras.Model(inputs=model.input, outputs=model.get_layer("gap").output)
            tr_feat_seq = ImageOnlySequence(
                image_memmap, train_idx, y_train, batch_size=batch_size,
                num_classes=len(class_names), preprocess_fn=preprocess_fn,
                shuffle=False, augment=False, seed=seed,
            )
            va_feat_seq = ImageOnlySequence(
                image_memmap, val_idx, y_val, batch_size=batch_size,
                num_classes=len(class_names), preprocess_fn=preprocess_fn,
                shuffle=False, augment=False, seed=seed,
            )
            te_feat_seq = ImageOnlySequence(
                image_memmap, test_idx, y_test, batch_size=batch_size,
                num_classes=len(class_names), preprocess_fn=preprocess_fn,
                shuffle=False, augment=False, seed=seed,
            )
            X_tr_f = feat_extractor.predict(tr_feat_seq, verbose=0)
            X_va_f = feat_extractor.predict(va_feat_seq, verbose=0)
            X_te_f = feat_extractor.predict(te_feat_seq, verbose=0)

            feat_dim = X_tr_f.shape[1]
            h_in = keras.layers.Input(shape=(feat_dim,))
            h_x = keras.layers.Dropout(0.3)(h_in)
            h_x = keras.layers.Dense(64, activation="relu", name="h_dense")(h_x)
            h_out = keras.layers.Dense(len(class_names), activation="softmax", name="h_out")(h_x)
            head_model = keras.Model(h_in, h_out)
            head_model.compile(
                optimizer=keras.optimizers.Adam(learning_rate=lr),
                loss="categorical_crossentropy",
                metrics=["accuracy"],
            )
            y_tr_oh = keras.utils.to_categorical(y_train, num_classes=len(class_names))
            y_va_oh = keras.utils.to_categorical(y_val, num_classes=len(class_names))
            head_cbs = [
                keras.callbacks.EarlyStopping(
                    monitor="val_loss", patience=8, restore_best_weights=True
                ),
                keras.callbacks.ReduceLROnPlateau(
                    monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6
                ),
            ]
            hist = head_model.fit(
                X_tr_f, y_tr_oh,
                validation_data=(X_va_f, y_va_oh),
                epochs=40,
                batch_size=batch_size,
                class_weight=class_weights,
                callbacks=head_cbs,
                verbose=0,
            )
            model.get_layer("head_dense").set_weights(head_model.get_layer("h_dense").get_weights())
            model.get_layer("head_out").set_weights(head_model.get_layer("h_out").get_weights())
            y_prob = head_model.predict(X_te_f, batch_size=64, verbose=0)
        else:
            cbs = [
                keras.callbacks.EarlyStopping(
                    monitor="val_loss", patience=4, restore_best_weights=True
                ),
                keras.callbacks.ReduceLROnPlateau(
                    monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6
                ),
            ]
            hist = model.fit(
                tr_seq,
                validation_data=va_seq,
                epochs=epochs,
                class_weight=class_weights,
                callbacks=cbs,
                verbose=2,
            )
            y_prob = model.predict(te_seq, verbose=0)
        elapsed = time.time() - t0
        model.save(m_dir / f"image_{arch}.keras")

        metrics = compute_classification_metrics(y_test, y_prob, class_names)
        metrics["train_time_sec"] = round(elapsed, 2)
        metrics["epochs_trained"] = len(hist.history["loss"])
        all_metrics[arch] = metrics
        results_rows.append(
            {
                "modality": "Image Baseline",
                "model": f"Image_{arch}",
                "accuracy": metrics["accuracy"],
                "precision_macro": metrics["precision_macro"],
                "recall_macro": metrics["recall_macro"],
                "f1_macro": metrics["f1_macro"],
                "roc_auc_macro": metrics["roc_auc_macro_ovr"],
                "train_time_sec": round(elapsed, 2),
            }
        )
        print(f"[Image Baseline] {arch}: acc={metrics['accuracy']:.4f}, f1={metrics['f1_macro']:.4f}, time={elapsed:.1f}s")

    save_json(all_metrics, Path(metrics_dir) / "image_baselines_metrics.json")
    return pd.DataFrame(results_rows), all_metrics


def train_and_evaluate_hybrid_model(
    model_name: str,
    model_cfg: Dict[str, Any],
    X_s_train: np.ndarray,
    y_s_train: np.ndarray,
    X_s_val: np.ndarray,
    y_s_val: np.ndarray,
    X_s_test: np.ndarray,
    y_s_test: np.ndarray,
    image_memmap: np.memmap,
    img_tr_idx: np.ndarray,
    y_img_tr: np.ndarray,
    img_va_idx: np.ndarray,
    y_img_va: np.ndarray,
    img_te_idx: np.ndarray,
    y_img_te: np.ndarray,
    class_names: List[str],
    models_dir: str | Path,
    epochs: int = 50,
    batch_size: int = 8,
    steps_per_epoch: Optional[int] = None,
    val_steps: Optional[int] = None,
    use_imbalance_mitigation: bool = True,
    focal_gamma: float = 2.0,
    early_stopping_patience: int = 10,
    reduce_lr_patience: int = 4,
    balanced_test_size: int = 1400,
    bootstrap_iters: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Train one Hybrid MLP-CNN configuration and evaluate on natural & balanced test sets."""
    keras.backend.clear_session()
    set_global_seeds(seed)
    t0 = time.time()

    num_classes = len(class_names)
    if use_imbalance_mitigation:
        cw_dict = compute_balanced_class_weights(y_img_tr, num_classes=num_classes)
        cw_list = [cw_dict[c] for c in range(num_classes)]
        train_seq = BalancedMultimodalSequence(
            X_s_train, y_s_train, image_memmap, img_tr_idx, y_img_tr,
            batch_size=batch_size, num_classes=num_classes,
            steps_per_epoch=steps_per_epoch, augment=True, seed=seed,
        )
        val_seq = BalancedMultimodalSequence(
            X_s_val, y_s_val, image_memmap, img_va_idx, y_img_va,
            batch_size=batch_size, num_classes=num_classes,
            steps_per_epoch=val_steps, augment=False, seed=seed + 1,
            shuffle_each_epoch=False,
        )
    else:
        cw_list = None
        train_seq = UnbalancedMultimodalSequence(
            X_s_train, y_s_train, image_memmap, img_tr_idx, y_img_tr,
            batch_size=batch_size, num_classes=num_classes, seed=seed,
        )
        val_seq = UnbalancedMultimodalSequence(
            X_s_val, y_s_val, image_memmap, img_va_idx, y_img_va,
            batch_size=batch_size, num_classes=num_classes, seed=seed + 1,
        )

    model = build_hybrid_mlp_cnn(
        sensor_dim=X_s_train.shape[1],
        image_shape=(224, 224, 3),
        mlp_layers=model_cfg["mlp_layers"],
        conv_filters=model_cfg["conv_filters"],
        cnn_fc_layers=model_cfg["cnn_fc_layers"],
        fusion_mlp_layers=model_cfg["fusion_mlp_layers"],
        learning_rate=model_cfg["learning_rate"],
        dropout=model_cfg["dropout"],
        focal_gamma=focal_gamma,
        class_weights=cw_list,
        use_focal_loss=use_imbalance_mitigation,
        model_name=model_name,
    )

    m_dir = Path(models_dir)
    m_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = m_dir / f"{model_name}.keras"

    cbs = [
        keras.callbacks.ModelCheckpoint(
            filepath=str(ckpt_path),
            monitor="val_loss",
            save_best_only=True,
            verbose=0,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=early_stopping_patience,
            restore_best_weights=True,
            verbose=0,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=reduce_lr_patience,
            min_lr=1e-7,
            verbose=0,
        ),
    ]

    hist = model.fit(
        train_seq,
        validation_data=val_seq,
        epochs=epochs,
        callbacks=cbs,
        verbose=2,
    )
    elapsed = time.time() - t0
    model.save(ckpt_path)

    # Evaluate on (a) natural stratified test distribution and (b) balanced 1400 test pairs
    nat_seq, y_nat_true = build_deterministic_paired_eval_sequence(
        X_s_test, y_s_test, image_memmap, img_te_idx, y_img_te,
        mode="natural_image", batch_size=32, num_classes=num_classes, seed=seed,
    )
    y_nat_prob = model.predict(nat_seq, verbose=0)
    nat_metrics = compute_classification_metrics(y_nat_true, y_nat_prob, class_names)
    nat_ci = bootstrap_confidence_intervals(
        y_nat_true, np.argmax(y_nat_prob, axis=1), n_iterations=bootstrap_iters, seed=seed
    )

    bal_seq, y_bal_true = build_deterministic_paired_eval_sequence(
        X_s_test, y_s_test, image_memmap, img_te_idx, y_img_te,
        mode="balanced_1400", balanced_total=balanced_test_size,
        batch_size=32, num_classes=num_classes, seed=seed,
    )
    y_bal_prob = model.predict(bal_seq, verbose=0)
    bal_metrics = compute_classification_metrics(y_bal_true, y_bal_prob, class_names)
    bal_ci = bootstrap_confidence_intervals(
        y_bal_true, np.argmax(y_bal_prob, axis=1), n_iterations=bootstrap_iters, seed=seed
    )

    history_clean = {k: [float(v) for v in vals] for k, vals in hist.history.items()}
    return {
        "model_name": model_name,
        "config": model_cfg,
        "use_imbalance_mitigation": use_imbalance_mitigation,
        "epochs_trained": len(history_clean["loss"]),
        "final_train_loss": history_clean["loss"][-1],
        "final_val_loss": history_clean["val_loss"][-1],
        "best_val_loss": float(min(history_clean["val_loss"])),
        "best_val_accuracy": float(max(history_clean["val_accuracy"])),
        "train_time_sec": round(elapsed, 2),
        "natural_test_metrics": nat_metrics,
        "natural_test_ci": nat_ci,
        "balanced_test_metrics": bal_metrics,
        "balanced_test_ci": bal_ci,
        "history": history_clean,
        "y_nat_true": y_nat_true,
        "y_nat_prob": y_nat_prob,
        "y_bal_true": y_bal_true,
        "y_bal_prob": y_bal_prob,
    }

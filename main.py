"""End-to-end executable pipeline for Multimodal Jamun Crop Disease Detection."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

# Ensure Project root is importable regardless of launch location
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import (
    build_or_load_image_memmap,
    expand_multilabel_sensor_rows,
    load_config,
    load_sensor_data,
    resolve_project_path,
    scan_image_dataset,
    stratified_train_val_test_split,
    temporal_group_split,
)
from src.evaluate import (
    compute_gradcam_saliency,
    compute_hybrid_sensor_permutation_importance,
    compute_roc_curves,
    compute_sensor_permutation_importance,
    save_json,
)
from src.feature_engineering import engineer_sensor_features
from src.preprocessing import (
    clean_sensor_dataframe,
    fit_and_apply_scaler,
)
from src.train import (
    set_global_seeds,
    train_and_evaluate_hybrid_model,
    train_and_evaluate_image_baselines,
    train_and_evaluate_sensor_baselines,
)
from src.visualization import (
    plot_confusion_matrix,
    plot_feature_importance,
    plot_gradcam_grid,
    plot_model_comparison,
    plot_roc_curves,
    plot_sample_leaf_images,
    plot_sensor_eda_suite,
    plot_training_curves,
)


def setup_logging(logs_dir: Path) -> logging.Logger:
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_file = logs_dir / "pipeline_execution.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(log_file, mode="w", encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )
    return logging.getLogger("jamun_pipeline")


def run_pipeline(args: argparse.Namespace) -> None:
    os.chdir(PROJECT_ROOT)
    cfg = load_config("config/config.yaml")
    seed = int(cfg["project"]["seed"])
    set_global_seeds(seed)

    paths_cfg = cfg["paths"]
    figures_dir = Path(paths_cfg["figures_dir"])
    metrics_dir = Path(paths_cfg["metrics_dir"])
    models_dir = Path(paths_cfg["models_dir"])
    preds_dir = Path(paths_cfg["predictions_dir"])
    logs_dir = Path(paths_cfg["logs_dir"])
    cache_dir = Path(paths_cfg["cache_dir"])

    for d in (figures_dir, metrics_dir, models_dir, preds_dir, logs_dir, cache_dir):
        d.mkdir(parents=True, exist_ok=True)

    logger = setup_logging(logs_dir)
    logger.info("Starting Multimodal Jamun Crop Disease Detection Pipeline")

    class_names: List[str] = cfg["project"]["class_names"]
    sensor_cols: List[str] = cfg["data"]["sensor_features"]
    img_size = tuple(cfg["data"]["image_size"])

    # 1. Load Sensor & Image Datasets
    csv_path = resolve_project_path(paths_cfg["sensor_csv"], PROJECT_ROOT)
    raw_df, sensor_audit = load_sensor_data(csv_path)
    img_raw_df = scan_image_dataset(paths_cfg["image_dirs"], class_names, PROJECT_ROOT)
    image_mm, img_df = build_or_load_image_memmap(img_raw_df, cache_dir, image_size=img_size)

    image_audit = {
        "total_images": int(len(img_df)),
        "class_counts": img_df["class_name"].value_counts().to_dict(),
        "corrupt_images": int(img_df["is_corrupt"].sum()) if "is_corrupt" in img_df else 0,
        "unique_resolutions": (
            img_df.groupby(["orig_width", "orig_height"]).size().to_dict()
            if "orig_width" in img_df
            else {}
        ),
    }
    image_audit["unique_resolutions"] = {str(k): int(v) for k, v in image_audit["unique_resolutions"].items()}
    save_json({"sensor_audit": sensor_audit, "image_audit": image_audit}, metrics_dir / "dataset_audit.json")
    logger.info("Sensor audit: %s", sensor_audit)
    logger.info("Image audit: %s", image_audit)

    # 2. EDA Figures
    if args.mode in ("full", "eda"):
        logger.info("Generating EDA visualizations...")
        plot_sensor_eda_suite(raw_df, img_df, sensor_cols, figures_dir)
        plot_sample_leaf_images(image_mm, img_df, class_names, figures_dir / "07_eda_sample_leaf_images.png")
        if args.mode == "eda":
            logger.info("EDA complete.")
            return

    # 3. Preprocessing & Stratified 64/16/20 Splitting
    cleaned_df = clean_sensor_dataframe(
        raw_df, clip_negative_humidity=bool(cfg["data"].get("clip_negative_humidity", False))
    )
    expanded_df = expand_multilabel_sensor_rows(cleaned_df, class_names=class_names)
    logger.info(
        "Expanded multilabel sensor dataset: %d -> %d single-label instances",
        len(cleaned_df),
        len(expanded_df),
    )

    s_indices = np.arange(len(expanded_df))
    s_labels = expanded_df["label"].to_numpy(dtype=np.int32)
    s_tr_idx, s_va_idx, s_te_idx = stratified_train_val_test_split(
        s_indices,
        s_labels,
        test_size=cfg["data"]["test_size"],
        val_size_of_trainval=cfg["data"]["val_size_of_trainval"],
        seed=seed,
    )

    X_s_raw = expanded_df[sensor_cols].to_numpy(dtype=np.float32)
    X_s_tr, X_s_va, X_s_te, _ = fit_and_apply_scaler(
        X_s_raw[s_tr_idx],
        X_s_raw[s_va_idx],
        X_s_raw[s_te_idx],
        method="standard",
        save_path=models_dir / "sensor_standard_scaler.joblib",
    )
    y_s_tr, y_s_va, y_s_te = s_labels[s_tr_idx], s_labels[s_va_idx], s_labels[s_te_idx]

    i_indices = img_df["img_idx"].to_numpy(dtype=np.int64)
    i_labels = img_df["label"].to_numpy(dtype=np.int32)
    i_tr_idx, i_va_idx, i_te_idx = stratified_train_val_test_split(
        i_indices,
        i_labels,
        test_size=cfg["data"]["test_size"],
        val_size_of_trainval=cfg["data"]["val_size_of_trainval"],
        seed=seed,
    )
    y_i_tr, y_i_va, y_i_te = i_labels[i_tr_idx], i_labels[i_va_idx], i_labels[i_te_idx]

    logger.info(
        "Splits | Sensor train=%d val=%d test=%d | Image train=%d val=%d test=%d",
        len(s_tr_idx), len(s_va_idx), len(s_te_idx),
        len(i_tr_idx), len(i_va_idx), len(i_te_idx),
    )

    comparison_frames: List[pd.DataFrame] = []

    # 4. Sensor-Only Baselines + Temporal Leakage Audit + Feature Engineering Study
    if args.mode in ("full", "baselines"):
        logger.info("Training sensor-only baselines (LR, SVM, FFNN, MLP, LSTM, GRU)...")
        s_df, s_metrics = train_and_evaluate_sensor_baselines(
            X_s_tr, y_s_tr, X_s_va, y_s_va, X_s_te, y_s_te,
            class_names=class_names,
            models_dir=models_dir,
            metrics_dir=metrics_dir,
            epochs=args.baseline_epochs,
            batch_size=32,
            seed=seed,
            prefix="sensor",
        )
        comparison_frames.append(s_df)
        logger.info("Sensor baselines summary:\n%s", s_df.to_string(index=False))

        # Temporal Group-Split Audit (group by Date)
        logger.info("Running temporal group-split leakage audit on sensor models...")
        s_groups = expanded_df["Date"].to_numpy()
        gt_tr, gt_va, gt_te = temporal_group_split(s_indices, s_labels, s_groups, seed=seed)
        X_gt_tr, X_gt_va, X_gt_te, _ = fit_and_apply_scaler(
            X_s_raw[gt_tr], X_s_raw[gt_va], X_s_raw[gt_te], method="standard"
        )
        gt_df, _ = train_and_evaluate_sensor_baselines(
            X_gt_tr, s_labels[gt_tr], X_gt_va, s_labels[gt_va], X_gt_te, s_labels[gt_te],
            class_names=class_names,
            models_dir=models_dir,
            metrics_dir=metrics_dir,
            epochs=args.baseline_epochs,
            batch_size=32,
            seed=seed,
            prefix="sensor_temporal_audit",
        )
        gt_df.to_csv(metrics_dir / "sensor_temporal_audit.csv", index=False)

        # Engineered Sensor Features Study
        logger.info("Running feature-engineering experiment on sensor models...")
        fe_df, eng_cols = engineer_sensor_features(expanded_df)
        X_fe_raw = fe_df[eng_cols].to_numpy(dtype=np.float32)
        X_fe_tr, X_fe_va, X_fe_te, _ = fit_and_apply_scaler(
            X_fe_raw[s_tr_idx], X_fe_raw[s_va_idx], X_fe_raw[s_te_idx],
            method="standard",
            save_path=models_dir / "sensor_fe_scaler.joblib",
        )
        fe_res_df, _ = train_and_evaluate_sensor_baselines(
            X_fe_tr, y_s_tr, X_fe_va, y_s_va, X_fe_te, y_s_te,
            class_names=class_names,
            models_dir=models_dir,
            metrics_dir=metrics_dir,
            epochs=args.baseline_epochs,
            batch_size=32,
            seed=seed,
            prefix="sensor_engineered",
        )
        fe_res_df.to_csv(metrics_dir / "sensor_engineered_results.csv", index=False)

        # Permutation importance for Sensor SVM
        import joblib
        svm_clf = joblib.load(models_dir / "sensor_SVM.joblib")
        svm_imp = compute_sensor_permutation_importance(
            svm_clf.predict, X_s_te, y_s_te, sensor_cols, n_repeats=10, seed=seed
        )
        svm_imp.to_csv(metrics_dir / "sensor_svm_permutation_importance.csv", index=False)
        plot_feature_importance(
            svm_imp,
            "Sensor SVM Permutation Feature Importance",
            figures_dir / "08_sensor_svm_feature_importance.png",
        )

        # 5. Image-Only Baselines
        logger.info("Training image-only baselines (Xception, MobileNetV2, NASNetMobile, CNN_deeper, CNN_Residual)...")
        img_res_df, _ = train_and_evaluate_image_baselines(
            image_mm,
            i_tr_idx, y_i_tr, i_va_idx, y_i_va, i_te_idx, y_i_te,
            class_names=class_names,
            models_dir=models_dir,
            metrics_dir=metrics_dir,
            epochs=args.image_epochs,
            batch_size=32,
            seed=seed,
        )
        comparison_frames.append(img_res_df)
        logger.info("Image baselines summary:\n%s", img_res_df.to_string(index=False))

    # 6. Hybrid MLP-CNN Models (Model 9 + Models 1-8 Sweep + Imbalance Ablation)
    if args.mode in ("full", "hybrid"):
        hybrid_cfgs: Dict[str, Any] = cfg["hybrid_models"]
        sweep_rows = []
        hybrid_summary_json: Dict[str, Any] = {}

        # Train Models 1-8 for Table S.I comparative ablation, then full Model 9
        model_order = [f"Model_{k}" for k in range(1, 10)]
        for m_name in model_order:
            is_best = m_name == "Model_9"
            ep = args.hybrid_epochs if is_best else args.sweep_epochs
            steps = None if is_best else args.sweep_steps
            logger.info("Training Hybrid %s (epochs=%d, steps=%s)...", m_name, ep, steps)
            res = train_and_evaluate_hybrid_model(
                model_name=m_name,
                model_cfg=hybrid_cfgs[m_name],
                X_s_train=X_s_tr, y_s_train=y_s_tr,
                X_s_val=X_s_va, y_s_val=y_s_va,
                X_s_test=X_s_te, y_s_test=y_s_te,
                image_memmap=image_mm,
                img_tr_idx=i_tr_idx, y_img_tr=y_i_tr,
                img_va_idx=i_va_idx, y_img_va=y_i_va,
                img_te_idx=i_te_idx, y_img_te=y_i_te,
                class_names=class_names,
                models_dir=models_dir,
                epochs=ep,
                batch_size=int(cfg["training"]["batch_size"]),
                steps_per_epoch=steps,
                val_steps=None if is_best else 80,
                use_imbalance_mitigation=True,
                focal_gamma=float(cfg["training"]["focal_loss_gamma"]),
                early_stopping_patience=int(cfg["training"]["early_stopping_patience"]),
                reduce_lr_patience=int(cfg["training"]["reduce_lr_patience"]),
                balanced_test_size=int(cfg["evaluation"]["balanced_test_size"]),
                bootstrap_iters=int(cfg["evaluation"]["bootstrap_iterations"]),
                seed=seed,
            )

            nat_m = res["natural_test_metrics"]
            bal_m = res["balanced_test_metrics"]
            sweep_rows.append(
                {
                    "model": m_name,
                    "epochs_trained": res["epochs_trained"],
                    "final_train_loss": res["final_train_loss"],
                    "best_val_loss": res["best_val_loss"],
                    "best_val_accuracy": res["best_val_accuracy"],
                    "natural_test_accuracy": nat_m["accuracy"],
                    "natural_test_f1_macro": nat_m["f1_macro"],
                    "balanced_test_accuracy": bal_m["accuracy"],
                    "balanced_test_f1_macro": bal_m["f1_macro"],
                    "balanced_test_roc_auc": bal_m["roc_auc_macro_ovr"],
                    "train_time_sec": res["train_time_sec"],
                }
            )
            hybrid_summary_json[m_name] = {
                k: v for k, v in res.items()
                if k not in ("y_nat_true", "y_nat_prob", "y_bal_true", "y_bal_prob")
            }

            if is_best:
                # Save full artifacts, curves, confusion matrices, ROC, predictions, XAI for Model 9
                plot_training_curves(
                    res["history"],
                    "Proposed Hybrid MLP-CNN (Model 9)",
                    figures_dir / "09_hybrid_model9_training_curves.png",
                )
                plot_confusion_matrix(
                    nat_m["confusion_matrix"],
                    class_names,
                    f"Hybrid Model 9 — Natural Test Set (n={len(res['y_nat_true'])}, Acc={nat_m['accuracy']:.2%})",
                    figures_dir / "10_hybrid_model9_cm_natural.png",
                )
                plot_confusion_matrix(
                    bal_m["confusion_matrix"],
                    class_names,
                    f"Hybrid Model 9 — Balanced Test Set (n={len(res['y_bal_true'])}, Acc={bal_m['accuracy']:.2%})",
                    figures_dir / "11_hybrid_model9_cm_balanced.png",
                )
                roc_curves = compute_roc_curves(res["y_bal_true"], res["y_bal_prob"], class_names)
                plot_roc_curves(
                    roc_curves,
                    "Hybrid Model 9 — One-vs-Rest ROC Curves (Balanced Test)",
                    figures_dir / "12_hybrid_model9_roc_curves.png",
                )

                pred_df = pd.DataFrame(
                    {
                        "true_label_idx": res["y_bal_true"],
                        "true_class": [class_names[i] for i in res["y_bal_true"]],
                        "pred_label_idx": np.argmax(res["y_bal_prob"], axis=1),
                        "pred_class": [class_names[i] for i in np.argmax(res["y_bal_prob"], axis=1)],
                        "prob_leaf_spot": res["y_bal_prob"][:, 0],
                        "prob_anthracnose": res["y_bal_prob"][:, 1],
                        "prob_healthy": res["y_bal_prob"][:, 2],
                    }
                )
                pred_df.to_csv(preds_dir / "model9_balanced_test_predictions.csv", index=False)

                pred_nat_df = pd.DataFrame(
                    {
                        "true_label_idx": res["y_nat_true"],
                        "true_class": [class_names[i] for i in res["y_nat_true"]],
                        "pred_label_idx": np.argmax(res["y_nat_prob"], axis=1),
                        "pred_class": [class_names[i] for i in np.argmax(res["y_nat_prob"], axis=1)],
                        "prob_leaf_spot": res["y_nat_prob"][:, 0],
                        "prob_anthracnose": res["y_nat_prob"][:, 1],
                        "prob_healthy": res["y_nat_prob"][:, 2],
                    }
                )
                pred_nat_df.to_csv(preds_dir / "model9_natural_test_predictions.csv", index=False)

                # Interpretability on Model 9
                from tensorflow import keras
                loaded_m9 = keras.models.load_model(models_dir / "Model_9.keras")
                from src.preprocessing import build_deterministic_paired_eval_sequence
                eval_seq, y_ev = build_deterministic_paired_eval_sequence(
                    X_s_te, y_s_te, image_mm, i_te_idx, y_i_te,
                    mode="natural_image", batch_size=len(i_te_idx), num_classes=len(class_names), seed=seed
                )
                (X_s_ev, X_i_ev), _ = eval_seq[0]
                hybrid_imp = compute_hybrid_sensor_permutation_importance(
                    loaded_m9, X_s_ev, X_i_ev, y_ev, sensor_cols, n_repeats=5, seed=seed
                )
                hybrid_imp.to_csv(metrics_dir / "hybrid_model9_sensor_importance.csv", index=False)
                plot_feature_importance(
                    hybrid_imp,
                    "Hybrid Model 9 — Sensor Branch Permutation Importance",
                    figures_dir / "13_hybrid_model9_sensor_importance.png",
                )

                # Grad-CAM on 1 representative test sample per class
                gcam_examples = []
                for c_idx, c_name in enumerate(class_names):
                    pos = int(np.where(y_ev == c_idx)[0][0])
                    hm, pred_cls, probs = compute_gradcam_saliency(
                        loaded_m9, X_s_ev[pos], X_i_ev[pos], last_conv_layer_name="cnn_conv_4"
                    )
                    gcam_examples.append(
                        (X_i_ev[pos], hm, c_name, class_names[pred_cls], float(probs[pred_cls]))
                    )
                plot_gradcam_grid(gcam_examples, figures_dir / "14_hybrid_model9_gradcam.png")

                comparison_frames.append(
                    pd.DataFrame(
                        [
                            {
                                "modality": "Hybrid MLP-CNN",
                                "model": "Hybrid_Model_9 (Balanced)",
                                "accuracy": bal_m["accuracy"],
                                "precision_macro": bal_m["precision_macro"],
                                "recall_macro": bal_m["recall_macro"],
                                "f1_macro": bal_m["f1_macro"],
                                "roc_auc_macro": bal_m["roc_auc_macro_ovr"],
                                "train_time_sec": res["train_time_sec"],
                            },
                            {
                                "modality": "Hybrid MLP-CNN",
                                "model": "Hybrid_Model_9 (Natural)",
                                "accuracy": nat_m["accuracy"],
                                "precision_macro": nat_m["precision_macro"],
                                "recall_macro": nat_m["recall_macro"],
                                "f1_macro": nat_m["f1_macro"],
                                "roc_auc_macro": nat_m["roc_auc_macro_ovr"],
                                "train_time_sec": res["train_time_sec"],
                            },
                        ]
                    )
                )

        # Imbalance Mitigation Ablation (Supp S.4: Model 9 WITHOUT imbalance mitigation)
        logger.info("Training Hybrid Model 9 WITHOUT imbalance mitigation (Supp S.4 ablation)...")
        ab_res = train_and_evaluate_hybrid_model(
            model_name="Model_9_No_Imbalance_Mitigation",
            model_cfg=hybrid_cfgs["Model_9"],
            X_s_train=X_s_tr, y_s_train=y_s_tr,
            X_s_val=X_s_va, y_s_val=y_s_va,
            X_s_test=X_s_te, y_s_test=y_s_te,
            image_memmap=image_mm,
            img_tr_idx=i_tr_idx, y_img_tr=y_i_tr,
            img_va_idx=i_va_idx, y_img_va=y_i_va,
            img_te_idx=i_te_idx, y_img_te=y_i_te,
            class_names=class_names,
            models_dir=models_dir,
            epochs=args.sweep_epochs,
            batch_size=int(cfg["training"]["batch_size"]),
            use_imbalance_mitigation=False,
            early_stopping_patience=8,
            reduce_lr_patience=4,
            balanced_test_size=int(cfg["evaluation"]["balanced_test_size"]),
            bootstrap_iters=int(cfg["evaluation"]["bootstrap_iterations"]),
            seed=seed,
        )
        plot_training_curves(
            ab_res["history"],
            "Hybrid Model 9 (No Imbalance Mitigation)",
            figures_dir / "15_hybrid_no_imbalance_curves.png",
        )
        hybrid_summary_json["Model_9_No_Imbalance_Mitigation"] = {
            k: v for k, v in ab_res.items()
            if k not in ("y_nat_true", "y_nat_prob", "y_bal_true", "y_bal_prob")
        }
        comparison_frames.append(
            pd.DataFrame(
                [
                    {
                        "modality": "Ablation",
                        "model": "Hybrid_M9_NoImbalance",
                        "accuracy": ab_res["balanced_test_metrics"]["accuracy"],
                        "precision_macro": ab_res["balanced_test_metrics"]["precision_macro"],
                        "recall_macro": ab_res["balanced_test_metrics"]["recall_macro"],
                        "f1_macro": ab_res["balanced_test_metrics"]["f1_macro"],
                        "roc_auc_macro": ab_res["balanced_test_metrics"]["roc_auc_macro_ovr"],
                        "train_time_sec": ab_res["train_time_sec"],
                    }
                ]
            )
        )

        pd.DataFrame(sweep_rows).to_csv(metrics_dir / "hybrid_models_1_to_9_sweep.csv", index=False)
        save_json(hybrid_summary_json, metrics_dir / "hybrid_models_metrics.json")

    # 7. Overall Comparison Table & Chart
    if comparison_frames:
        all_comp = pd.concat(comparison_frames, ignore_index=True)
        comp_csv = metrics_dir / "all_models_comparison.csv"
        if args.mode == "hybrid" and comp_csv.exists():
            prev_df = pd.read_csv(comp_csv)
            prev_df = prev_df[~prev_df["model"].isin(all_comp["model"])]
            all_comp = pd.concat([prev_df, all_comp], ignore_index=True)
        all_comp.to_csv(comp_csv, index=False)
        plot_model_comparison(all_comp, figures_dir / "16_all_models_comparison.png")
        logger.info("Final Comparison Table:\n%s", all_comp.to_string(index=False))

    logger.info("Pipeline execution finished successfully.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Jamun Crop Multimodal Disease Detection")
    parser.add_argument(
        "--mode",
        choices=["full", "eda", "baselines", "hybrid"],
        default="full",
        help="Pipeline stage(s) to execute.",
    )
    parser.add_argument("--baseline-epochs", type=int, default=40)
    parser.add_argument("--image-epochs", type=int, default=12)
    parser.add_argument("--hybrid-epochs", type=int, default=50)
    parser.add_argument("--sweep-epochs", type=int, default=20)
    parser.add_argument("--sweep-steps", type=int, default=180)
    return parser.parse_args()


if __name__ == "__main__":
    run_pipeline(parse_args())

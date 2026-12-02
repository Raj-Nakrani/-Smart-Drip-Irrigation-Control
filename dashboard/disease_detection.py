"""
Streamlit Page / Module: AI-Powered Jamun Leaf Disease Detection.

Uses the existing fine-tuned Hugging Face MobileNetV2 model (`models/hf_mobilenetv2_jamun`)
and shared inference pipeline (`src/disease_inference.py`).
Strictly independent of the Smart Drip Irrigation module.
"""

from __future__ import annotations

import html
import json
from typing import Optional

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.disease_inference import (
    CLASS_GUIDANCE,
    DEFAULT_HF_MODEL_DIR,
    DEFAULT_METRICS_PATH,
    DISPLAY_ORDER,
    DiseasePredictionResult,
    ImageValidationError,
    MAX_IMAGE_FILE_SIZE_BYTES,
    ModelLoadError,
    load_hf_disease_model,
    load_verified_model_metrics,
    predict_leaf_image,
    validate_uploaded_image,
)

CLASS_BAR_COLORS = {
    "Healthy": "#2E7D32",
    "Leaf Spot": "#D97706",
    "Anthracnose": "#C62828",
}


@st.cache_resource(show_spinner="Loading fine-tuned MobileNetV2 disease model...")
def get_cached_disease_model():
    """Load and cache the Hugging Face MobileNetV2 processor, model, and device once."""
    return load_hf_disease_model(DEFAULT_HF_MODEL_DIR)


@st.cache_data
def get_cached_model_metrics():
    """Load verified held-out test metrics from JSON."""
    return load_verified_model_metrics(DEFAULT_METRICS_PATH)


def _inject_scoped_styles() -> None:
    """Apply clean agricultural AI styling scoped specifically to Disease Detection classes."""
    st.markdown(
        """
        <style>
        .dd-hero {
            background: linear-gradient(135deg, #1B4332 0%, #2D6A4F 100%);
            color: #FFFFFF;
            padding: 1.4rem 1.75rem;
            border-radius: 14px;
            margin-bottom: 1rem;
            box-shadow: 0 4px 14px rgba(27, 67, 50, 0.14);
        }
        .dd-hero h1 {
            margin: 0 0 0.35rem 0;
            font-size: 1.85rem;
            font-weight: 700;
            color: #FFFFFF;
            letter-spacing: -0.01em;
        }
        .dd-hero p {
            margin: 0;
            font-size: 0.98rem;
            color: #E8F5E9;
            line-height: 1.45;
        }
        .dd-info-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 0.75rem;
            margin-bottom: 1.25rem;
        }
        .dd-info-pill {
            background: #F4F9F5;
            border: 1px solid #C8E6C9;
            border-radius: 10px;
            padding: 0.75rem 1rem;
        }
        .dd-info-label {
            font-size: 0.74rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #2D6A4F;
            font-weight: 700;
            margin-bottom: 0.2rem;
        }
        .dd-info-value {
            font-size: 0.96rem;
            font-weight: 600;
            color: #1B4332;
        }
        .dd-result-card {
            border-radius: 14px;
            padding: 1.25rem 1.4rem;
            margin-bottom: 1rem;
            box-shadow: 0 2px 10px rgba(0, 0, 0, 0.05);
        }
        .dd-badge {
            display: inline-block;
            font-size: 0.75rem;
            font-weight: 700;
            letter-spacing: 0.06em;
            padding: 0.25rem 0.65rem;
            border-radius: 999px;
            color: #FFFFFF;
            margin-bottom: 0.55rem;
        }
        .dd-disclaimer {
            background: #F8FAFC;
            border-left: 4px solid #2D6A4F;
            padding: 0.75rem 1rem;
            border-radius: 0 8px 8px 0;
            font-size: 0.88rem;
            color: #374151;
            margin-top: 0.5rem;
        }
        @media (max-width: 768px) {
            .dd-info-grid {
                grid-template-columns: 1fr;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _init_session_state() -> None:
    if "dd_uploader_nonce" not in st.session_state:
        st.session_state.dd_uploader_nonce = 0
    if "dd_last_file_sig" not in st.session_state:
        st.session_state.dd_last_file_sig = None
    if "dd_last_result" not in st.session_state:
        st.session_state.dd_last_result = None


def _reset_upload_state() -> None:
    st.session_state.dd_uploader_nonce += 1
    st.session_state.dd_last_file_sig = None
    st.session_state.dd_last_result = None


def _render_sidebar_info() -> None:
    st.sidebar.title("🌿 Disease Detection Info")
    st.sidebar.markdown(
        "**Supported Classes (3):**\n"
        "- `Healthy`\n"
        "- `Leaf Spot`\n"
        "- `Anthracnose`\n\n"
        f"**Accepted Files:** JPG, JPEG, PNG (max {MAX_IMAGE_FILE_SIZE_BYTES // (1024 * 1024)} MB)\n\n"
        "**Privacy Note:** Uploaded images are processed in memory only and are not saved permanently."
    )


def _render_result_section(validated_img, result: DiseasePredictionResult) -> None:
    guidance = CLASS_GUIDANCE.get(result.predicted_label, CLASS_GUIDANCE["Healthy"])
    safe_label = html.escape(result.predicted_label)
    safe_headline = html.escape(guidance["headline"])
    safe_severity = html.escape(guidance["severity"])
    safe_desc = html.escape(guidance["description"])
    safe_rec = html.escape(guidance["recommendation"])
    safe_filename = html.escape(result.filename)

    st.markdown("---")
    st.subheader("Diagnostic Prediction Results")

    left_col, right_col = st.columns([1.0, 1.35], gap="large")

    with left_col:
        st.image(validated_img, caption=f"Analyzed Leaf: {result.filename}", use_container_width=True)
        st.caption(
            f"**Dimensions:** {result.image_width} x {result.image_height} px  |  "
            f"**Predicted at:** `{result.timestamp}`"
        )

    with right_col:
        result_card_html = (
            f'<div class="dd-result-card" style="background:{guidance["bg_color"]}; border:1.5px solid {guidance["border_color"]};">'
            f'<div class="dd-badge" style="background:{guidance["accent_color"]};">{html.escape(guidance["badge_text"])}</div>'
            f'<h2 style="margin:0 0 0.25rem 0; color:{guidance["accent_color"]}; font-size:1.55rem;">{safe_headline}</h2>'
            f'<div style="font-size:0.9rem; font-weight:600; color:#374151; margin-bottom:0.75rem;">'
            f'{safe_severity} &nbsp;|&nbsp; Confidence: <strong>{result.confidence_pct:.2f}%</strong></div>'
            f'<p style="margin:0 0 0.65rem 0; color:#1F2937; font-size:0.95rem; line-height:1.5;">{safe_desc}</p>'
            f'<p style="margin:0; color:#374151; font-size:0.9rem; line-height:1.45;">'
            f'<strong>Suggested Next Step:</strong> {safe_rec}</p>'
            f"</div>"
        )
        st.markdown(result_card_html, unsafe_allow_html=True)

        k1, k2, k3 = st.columns(3)
        k1.metric("Predicted Class", result.predicted_label)
        k2.metric("Confidence", f"{result.confidence_pct:.2f}%")
        k3.metric("File", result.filename if len(result.filename) <= 18 else result.filename[:15] + "...")

    # Class probability breakdown
    st.markdown("#### Class Probability Breakdown (3 Jamun Classes)")
    prob_col1, prob_col2 = st.columns([1.05, 1.15], gap="large")

    ordered_items = [(lbl, result.probabilities.get(lbl, 0.0)) for lbl in DISPLAY_ORDER]
    sorted_items = sorted(ordered_items, key=lambda kv: kv[1], reverse=True)

    with prob_col1:
        prob_df = pd.DataFrame(
            [
                {
                    "Class": label,
                    "Confidence (%)": round(pct, 2),
                    "Status": "Predicted" if label == result.predicted_label else "Alternative",
                }
                for label, pct in sorted_items
            ]
        )
        st.dataframe(prob_df, use_container_width=True, hide_index=True)

    with prob_col2:
        fig, ax = plt.subplots(figsize=(5.5, 3.0))
        labels = [kv[0] for kv in sorted_items][::-1]
        vals = [kv[1] for kv in sorted_items][::-1]
        colors = [CLASS_BAR_COLORS.get(lbl, "#2D6A4F") for lbl in labels]
        bars = ax.barh(labels, vals, color=colors, height=0.52, edgecolor="none")
        ax.set_xlim(0, 108)
        ax.set_xlabel("Confidence (%)")
        ax.set_title("MobileNetV2 Softmax Probabilities", fontsize=10.5, fontweight="bold")
        ax.grid(axis="x", alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        for bar, v in zip(bars, vals):
            ax.text(
                min(v + 1.5, 100.5),
                bar.get_y() + bar.get_height() / 2,
                f"{v:.1f}%",
                va="center",
                fontsize=9,
                fontweight="bold",
                color="#1F2937",
            )
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    disclaimer_html = (
        '<div class="dd-disclaimer">'
        "<strong>Disclaimer &amp; Traceability:</strong> AI predictions support agricultural decision-making "
        "and should be confirmed visually or by an agronomist in field conditions.<br>"
        f"<span>Evaluated File: <code>{safe_filename}</code> &nbsp;|&nbsp; "
        f"Timestamp: <code>{html.escape(result.timestamp)}</code> &nbsp;|&nbsp; "
        f"Compute Device: <code>{html.escape(result.device)}</code></span>"
        "</div>"
    )
    st.markdown(disclaimer_html, unsafe_allow_html=True)

    # Download Prediction Summary buttons
    st.markdown("#### Export Prediction Summary")
    dl1, dl2, _ = st.columns([1, 1, 2])
    stem = result.filename.rsplit(".", 1)[0]
    dl1.download_button(
        label="Download Summary (.txt)",
        data=result.to_summary_text(),
        file_name=f"{stem}_disease_prediction.txt",
        mime="text/plain",
        use_container_width=True,
    )
    dl2.download_button(
        label="Download Summary (.json)",
        data=json.dumps(result.to_summary_dict(), indent=2),
        file_name=f"{stem}_disease_prediction.json",
        mime="application/json",
        use_container_width=True,
    )


def _render_model_performance_section() -> None:
    metrics = get_cached_model_metrics()
    if not metrics:
        return

    st.markdown("---")
    with st.expander("Model Performance (Verified Held-Out Test Set Evaluation)", expanded=False):
        support = int(metrics.get("classification_report", {}).get("macro avg", {}).get("support", 839))
        st.caption(
            f"Aggregate evaluation metrics measured offline on the stratified held-out Jamun test set "
            f"(**N = {support} images**; separate from single uploaded image prediction confidence)."
        )
        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.metric("Accuracy", f"{metrics['accuracy'] * 100:.2f}%")
        m2.metric("Macro Precision", f"{metrics['precision_macro']:.4f}")
        m3.metric("Macro Recall", f"{metrics['recall_macro']:.4f}")
        m4.metric("Macro F1", f"{metrics['f1_macro']:.4f}")
        m5.metric("Weighted F1", f"{metrics['f1_weighted']:.4f}")
        m6.metric("Macro ROC-AUC", f"{metrics['roc_auc_macro_ovr']:.4f}")

        report = metrics.get("classification_report", {})
        per_class_rows = []
        for raw_key, display_name in [("healthy", "Healthy"), ("leaf_spot", "Leaf Spot"), ("anthracnose", "Anthracnose")]:
            cls_stats = report.get(raw_key, {})
            if cls_stats:
                per_class_rows.append(
                    {
                        "Class": display_name,
                        "Precision": round(float(cls_stats.get("precision", 0.0)), 4),
                        "Recall": round(float(cls_stats.get("recall", 0.0)), 4),
                        "F1-Score": round(float(cls_stats.get("f1-score", 0.0)), 4),
                        "ROC-AUC": round(float(metrics.get("roc_auc_per_class", {}).get(raw_key, 0.0)), 4),
                        "Test Support": int(cls_stats.get("support", 0)),
                    }
                )
        if per_class_rows:
            st.dataframe(pd.DataFrame(per_class_rows), use_container_width=True, hide_index=True)


def render_disease_detection_page() -> None:
    """Render the standalone AI-Powered Jamun Leaf Disease Detection page."""
    _init_session_state()
    _inject_scoped_styles()
    _render_sidebar_info()

    # Hero Banner
    hero_html = (
        '<div class="dd-hero">'
        "<h1>AI-Powered Jamun Leaf Disease Detection</h1>"
        "<p>Upload a Jamun (<em>Syzygium cumini</em>) leaf photograph to classify foliage health into "
        "<strong>Healthy</strong>, <strong>Leaf Spot</strong>, or <strong>Anthracnose</strong> "
        "using our fine-tuned Hugging Face MobileNetV2 deep learning model.</p>"
        "</div>"
    )
    st.markdown(hero_html, unsafe_allow_html=True)

    # Model Metadata Strip
    info_grid_html = (
        '<div class="dd-info-grid">'
        '<div class="dd-info-pill"><div class="dd-info-label">Model Architecture</div>'
        '<div class="dd-info-value">Hugging Face MobileNetV2</div></div>'
        '<div class="dd-info-pill"><div class="dd-info-label">Target Crop</div>'
        '<div class="dd-info-value">Jamun (<em>Syzygium cumini</em>)</div></div>'
        '<div class="dd-info-pill"><div class="dd-info-label">Disease Classes (3)</div>'
        '<div class="dd-info-value">Healthy &middot; Leaf Spot &middot; Anthracnose</div></div>'
        "</div>"
    )
    st.markdown(info_grid_html, unsafe_allow_html=True)

    # Upload Section
    st.subheader("Upload Leaf Image")
    max_mb = MAX_IMAGE_FILE_SIZE_BYTES // (1024 * 1024)
    st.caption(
        f"Supported formats: **JPG, JPEG, PNG** (maximum **{max_mb} MB**). "
        "Capture a well-lit, focused Jamun leaf photo, then click **Analyze Leaf Image**."
    )

    uploaded_file = st.file_uploader(
        "Choose a Jamun leaf image from your computer",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=False,
        key=f"dd_leaf_uploader_{st.session_state.dd_uploader_nonce}",
    )

    if uploaded_file is None:
        st.session_state.dd_last_file_sig = None
        st.session_state.dd_last_result = None
        st.info("No leaf image uploaded yet. Upload a `.jpg`, `.jpeg`, or `.png` file above to begin.")
        _render_model_performance_section()
        return

    file_bytes = uploaded_file.getvalue()
    file_sig = (uploaded_file.name, len(file_bytes), hash(file_bytes[:1024]))

    # Clear previous prediction automatically whenever a different image is uploaded
    if st.session_state.dd_last_file_sig != file_sig:
        st.session_state.dd_last_result = None
        st.session_state.dd_last_file_sig = file_sig

    validated_img = None
    try:
        validated_img = validate_uploaded_image(uploaded_file.name, file_bytes)
    except ImageValidationError as val_err:
        st.error(f"Invalid Image Upload: {val_err}")
        if st.button("Clear Invalid File", key="dd_clear_invalid"):
            _reset_upload_state()
            st.rerun()
        _render_model_performance_section()
        return

    # Preview & Action Controls
    prev_col, ctrl_col = st.columns([1.0, 1.35], gap="large")
    with prev_col:
        st.image(validated_img, caption=f"Preview: {uploaded_file.name}", use_container_width=True)

    with ctrl_col:
        size_kb = len(file_bytes) / 1024.0
        st.markdown("#### Ready for Leaf Analysis")
        st.write(f"**File Name:** `{uploaded_file.name}`")
        st.write(f"**Resolution:** `{validated_img.width} x {validated_img.height}` px")
        st.write(f"**File Size:** `{size_kb:.1f} KB`")
        st.write("**Classification Scope:** `Healthy` | `Leaf Spot` | `Anthracnose`")

        btn_col1, btn_col2 = st.columns(2)
        analyze_clicked = btn_col1.button(
            "Analyze Leaf Image",
            type="primary",
            use_container_width=True,
            key="dd_analyze_btn",
        )
        clear_clicked = btn_col2.button(
            "Remove / Reset Image",
            type="secondary",
            use_container_width=True,
            key="dd_reset_btn",
        )

        if clear_clicked:
            _reset_upload_state()
            st.rerun()

        if analyze_clicked:
            try:
                with st.spinner("Running MobileNetV2 disease inference..."):
                    processor, model, device = get_cached_disease_model()
                    prediction = predict_leaf_image(
                        pil_image=validated_img,
                        processor=processor,
                        model=model,
                        device=device,
                        filename=uploaded_file.name,
                    )
                st.session_state.dd_last_result = prediction
            except ModelLoadError as model_err:
                st.session_state.dd_last_result = None
                st.error(f"Model Loading Failed: {model_err}")
            except Exception as exc:
                st.session_state.dd_last_result = None
                st.error(f"Inference failed unexpectedly: {exc}")

    # Display prediction output only after explicit button click for this image
    last_result: Optional[DiseasePredictionResult] = st.session_state.dd_last_result
    if last_result is not None:
        _render_result_section(validated_img, last_result)

    _render_model_performance_section()

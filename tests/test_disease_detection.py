"""Tests for Jamun Leaf Disease Detection inference, edge cases, and Streamlit app integration."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_ROOT = PROJECT_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.disease_inference import (
    DEFAULT_HF_MODEL_DIR,
    DEFAULT_METRICS_PATH,
    DISPLAY_ORDER,
    ImageValidationError,
    MAX_IMAGE_FILE_SIZE_BYTES,
    ModelLoadError,
    load_hf_disease_model,
    load_verified_model_metrics,
    predict_huggingface_paths,
    predict_leaf_image,
    validate_uploaded_image,
)

SAMPLE_ANTHRACNOSE = DATASET_ROOT / "Anthracnose" / "Anthracnose" / "20230313_181221.jpg"
SAMPLE_HEALTHY = DATASET_ROOT / "Healthy" / "Healthy" / "20230314_111432.jpg"
SAMPLE_LEAF_SPOT = DATASET_ROOT / "leaf_spot" / "leaf_spot" / "20230926_173852.jpg"


@pytest.fixture(scope="module")
def loaded_model_bundle():
    return load_hf_disease_model(DEFAULT_HF_MODEL_DIR)


def test_smoke_reference_images_and_parity(loaded_model_bundle):
    processor, model, device = loaded_model_bundle

    cases = [
        (SAMPLE_ANTHRACNOSE, "Anthracnose", 95.0),
        (SAMPLE_HEALTHY, "Healthy", 90.0),
        (SAMPLE_LEAF_SPOT, "Leaf Spot", 95.0),
    ]

    for img_path, expected_label, min_conf in cases:
        assert img_path.exists(), f"Missing reference image: {img_path}"
        raw_bytes = img_path.read_bytes()
        validated = validate_uploaded_image(img_path.name, raw_bytes)
        res = predict_leaf_image(validated, processor, model, device, filename=img_path.name)

        assert res.predicted_label == expected_label
        assert res.confidence_pct >= min_conf
        assert list(res.probabilities.keys()) == DISPLAY_ORDER
        assert pytest.approx(sum(res.probabilities.values()), abs=0.05) == 100.0
        assert res.confidence_pct == pytest.approx(res.probabilities[expected_label], abs=1e-4)

        # Verify exact numerical parity with CLI batch path helper
        batch_probs = predict_huggingface_paths(DEFAULT_HF_MODEL_DIR, [img_path])[0]
        assert pytest.approx(float(batch_probs.max()) * 100.0, abs=1e-3) == res.confidence_pct


def test_repeated_sequential_predictions_no_cross_contamination(loaded_model_bundle):
    processor, model, device = loaded_model_bundle

    img1 = validate_uploaded_image(SAMPLE_ANTHRACNOSE.name, SAMPLE_ANTHRACNOSE.read_bytes())
    res1 = predict_leaf_image(img1, processor, model, device, filename=SAMPLE_ANTHRACNOSE.name)

    img2 = validate_uploaded_image(SAMPLE_HEALTHY.name, SAMPLE_HEALTHY.read_bytes())
    res2 = predict_leaf_image(img2, processor, model, device, filename=SAMPLE_HEALTHY.name)

    assert res1.predicted_label == "Anthracnose"
    assert res2.predicted_label == "Healthy"
    assert res1.filename != res2.filename


def test_validation_rejects_empty_unsupported_oversized_and_corrupted():
    with pytest.raises(ImageValidationError, match="empty"):
        validate_uploaded_image("leaf.jpg", b"")

    with pytest.raises(ImageValidationError, match="Unsupported file format"):
        validate_uploaded_image("document.pdf", b"%PDF-1.4 fake")

    with pytest.raises(ImageValidationError, match="too large"):
        validate_uploaded_image("huge.jpg", b"x" * (MAX_IMAGE_FILE_SIZE_BYTES + 1))

    with pytest.raises(ImageValidationError, match="Unable to decode"):
        validate_uploaded_image("corrupt.jpg", b"not actually jpeg bytes 12345")


def test_missing_or_incomplete_model_directory_raises_clear_error(tmp_path: Path):
    with pytest.raises(ModelLoadError, match="not found"):
        load_hf_disease_model(tmp_path / "nonexistent_model")

    empty_dir = tmp_path / "broken_model"
    empty_dir.mkdir()
    with pytest.raises(ModelLoadError, match="incomplete"):
        load_hf_disease_model(empty_dir)


def test_verified_metrics_json_available():
    metrics = load_verified_model_metrics(DEFAULT_METRICS_PATH)
    assert metrics is not None
    assert pytest.approx(metrics["accuracy"], abs=1e-4) == 0.9416
    assert pytest.approx(metrics["f1_macro"], abs=1e-4) == 0.9388


def test_streamlit_navigation_both_sections_render_cleanly():
    from streamlit.testing.v1 import AppTest

    st_home = Path(tempfile.gettempdir()) / "st_test_home"
    st_home.mkdir(parents=True, exist_ok=True)
    os.environ["HOME"] = str(st_home)
    os.environ["USERPROFILE"] = str(st_home)

    app_path = str(PROJECT_ROOT / "dashboard" / "irrigation_app.py")
    at = AppTest.from_file(app_path, default_timeout=60)
    at.run()

    assert not at.exception, f"Default Smart Irrigation load threw exception: {at.exception}"
    assert any("Smart Drip Irrigation Control" in t.value for t in at.title)
    metric_labels = [m.label for m in at.metric]
    assert "Mean Threshold (M)" in metric_labels
    assert "Maximum Threshold (X)" in metric_labels

    # Switch to AI Disease Detection module
    nav_radio = at.sidebar.radio[0]
    assert "AI Disease Detection" in nav_radio.options
    nav_radio.set_value("AI Disease Detection").run()

    assert not at.exception, f"AI Disease Detection switch threw exception: {at.exception}"
    assert not any("DIAGNOSTIC MODULE ACTIVE" in s.value for s in at.sidebar.success)
    assert any("Uploaded" in info.value or "No leaf image uploaded" in info.value for info in at.info)

    # Switch back to Smart Irrigation cleanly
    at.sidebar.radio[0].set_value("Smart Irrigation").run()
    assert not at.exception, f"Switching back to Smart Irrigation threw exception: {at.exception}"
    assert any("Smart Drip Irrigation Control" in t.value for t in at.title)


def test_disease_result_section_renders_without_raw_html_block(loaded_model_bundle):
    from streamlit.testing.v1 import AppTest

    st_home = Path(tempfile.gettempdir()) / "st_test_home"
    st_home.mkdir(parents=True, exist_ok=True)
    os.environ["HOME"] = str(st_home)
    os.environ["USERPROFILE"] = str(st_home)

    processor, model, device = loaded_model_bundle
    img = validate_uploaded_image(SAMPLE_ANTHRACNOSE.name, SAMPLE_ANTHRACNOSE.read_bytes())
    res = predict_leaf_image(img, processor, model, device, filename=SAMPLE_ANTHRACNOSE.name)

    script = f"""
import sys
sys.path.insert(0, r"{PROJECT_ROOT}")
from PIL import Image
from dashboard.disease_detection import _render_result_section
from src.disease_inference import DiseasePredictionResult

img = Image.new("RGB", (64, 64), color=(30, 120, 40))
res = DiseasePredictionResult(
    filename={res.filename!r},
    predicted_key={res.predicted_key!r},
    predicted_label={res.predicted_label!r},
    confidence_pct={res.confidence_pct!r},
    probabilities={res.probabilities!r},
    timestamp={res.timestamp!r},
    device={res.device!r},
    image_width=64,
    image_height=64,
)
_render_result_section(img, res)
"""
    at = AppTest.from_string(script, default_timeout=30).run()
    assert not at.exception, f"_render_result_section threw exception: {at.exception}"
    assert len(at.dataframe) >= 1
    assert not any("dd-prob-row" in m.value for m in at.markdown)

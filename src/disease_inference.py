"""
Reusable inference, validation, and model-loading utilities for Jamun Leaf Disease Detection.

Uses the fine-tuned Hugging Face MobileNetV2 model saved at `models/hf_mobilenetv2_jamun`.
Matches the exact preprocessing and softmax inference pipeline used in `predict.py`.
Strictly independent of the Smart Drip Irrigation module.
"""

from __future__ import annotations

import io
import json
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, UnidentifiedImageError

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Keep Hugging Face cache inside a writable workspace directory
_hf_home = PROJECT_ROOT / "data_cache" / ".hf_cache"
_hf_home.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("HF_HOME", str(_hf_home))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

DEFAULT_HF_MODEL_DIR = PROJECT_ROOT / "models" / "hf_mobilenetv2_jamun"
DEFAULT_METRICS_PATH = PROJECT_ROOT / "results" / "metrics" / "hf_mobilenetv2_metrics.json"
PROCESSOR_FALLBACK_ID = "google/mobilenet_v2_1.0_224"

CLASS_NAMES: List[str] = ["leaf_spot", "anthracnose", "healthy"]
DISPLAY_NAMES: Dict[str, str] = {
    "leaf_spot": "Leaf Spot",
    "anthracnose": "Anthracnose",
    "healthy": "Healthy",
}
DISPLAY_ORDER: List[str] = ["Healthy", "Leaf Spot", "Anthracnose"]

ALLOWED_UPLOAD_EXTENSIONS = {".jpg", ".jpeg", ".png"}
MAX_IMAGE_FILE_SIZE_BYTES = 15 * 1024 * 1024  # 15 MB

CLASS_GUIDANCE: Dict[str, Dict[str, str]] = {
    "Healthy": {
        "headline": "Healthy Jamun Leaf",
        "severity": "Normal / No Disease Detected",
        "description": (
            "The uploaded leaf appears healthy with uniform coloration and no visible "
            "fungal lesions or necrotic spots detected by the model."
        ),
        "recommendation": (
            "Continue routine orchard monitoring, balanced nutrition, and regular hygiene. "
            "No targeted fungicide action is indicated from this image alone."
        ),
        "accent_color": "#2E7D32",
        "bg_color": "#ECF7EE",
        "border_color": "#81C784",
        "badge_text": "HEALTHY",
    },
    "Leaf Spot": {
        "headline": "Leaf Spot Detected",
        "severity": "Moderate Warning — Foliar Disease",
        "description": (
            "Characteristic leaf spot lesion patterns were detected on the foliage surface. "
            "Early foliar spotting can reduce photosynthetic area if left unmanaged."
        ),
        "recommendation": (
            "Inspect nearby foliage for spreading circular/irregular spots, prune heavily "
            "infected leaves where practical, improve canopy airflow, and consult an agronomist "
            "regarding appropriate copper-based or recommended fungicide management."
        ),
        "accent_color": "#D97706",
        "bg_color": "#FFFBEB",
        "border_color": "#FCD34D",
        "badge_text": "LEAF SPOT",
    },
    "Anthracnose": {
        "headline": "Anthracnose Detected",
        "severity": "High Alert — Fungal Infection",
        "description": (
            "Anthracnose disease symptoms (dark irregular lesions/blight patterns associated "
            "with Colletotrichum infection) were detected on the uploaded Jamun leaf."
        ),
        "recommendation": (
            "Promptly examine surrounding shoots, panicles, and fruits for dark sunken lesions. "
            "Remove infected plant debris, avoid prolonged overhead leaf wetness, and seek timely "
            "agronomic guidance for targeted anthracnose control."
        ),
        "accent_color": "#C62828",
        "bg_color": "#FEF2F2",
        "border_color": "#FCA5A5",
        "badge_text": "ANTHRACNOSE",
    },
}


@dataclass(frozen=True)
class DiseasePredictionResult:
    """Structured result for a single Jamun leaf disease inference call."""

    filename: str
    predicted_key: str
    predicted_label: str
    confidence_pct: float
    probabilities: Dict[str, float]
    timestamp: str
    device: str
    image_width: int
    image_height: int

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "filename": self.filename,
            "predicted_class": self.predicted_label,
            "confidence_percent": round(self.confidence_pct, 2),
            "class_probabilities_percent": {
                k: round(v, 2) for k, v in self.probabilities.items()
            },
            "timestamp": self.timestamp,
            "model": "Hugging Face MobileNetV2 (models/hf_mobilenetv2_jamun)",
            "crop": "Jamun (Syzygium cumini)",
            "device": self.device,
            "image_dimensions": f"{self.image_width}x{self.image_height}",
            "note": (
                "AI predictions support decision-making and should be confirmed "
                "visually or agronomically in field conditions."
            ),
        }

    def to_summary_text(self) -> str:
        lines = [
            "Jamun Leaf Disease Detection — Prediction Summary",
            "=" * 52,
            f"Timestamp        : {self.timestamp}",
            f"Image File       : {self.filename}",
            f"Image Dimensions : {self.image_width} x {self.image_height} px",
            f"Model            : Hugging Face MobileNetV2 (3-class Jamun classifier)",
            f"Predicted Class  : {self.predicted_label}",
            f"Confidence       : {self.confidence_pct:.2f}%",
            "",
            "Class Probability Breakdown:",
        ]
        for label in DISPLAY_ORDER:
            lines.append(f"  - {label:<12}: {self.probabilities.get(label, 0.0):6.2f}%")
        lines.extend(
            [
                "",
                "Clinical / Agronomic Note:",
                "  AI predictions support decision-making and should be confirmed",
                "  visually or by an agronomist under field conditions.",
                "  (Disease detection does NOT alter Smart Drip Irrigation control.)",
            ]
        )
        return "\n".join(lines)


class ImageValidationError(ValueError):
    """Raised when an uploaded image fails format, size, or integrity validation."""


class ModelLoadError(RuntimeError):
    """Raised when the trained Hugging Face MobileNetV2 model cannot be loaded."""


def validate_uploaded_image(
    filename: str,
    file_bytes: bytes,
    max_size_bytes: int = MAX_IMAGE_FILE_SIZE_BYTES,
) -> Image.Image:
    """
    Validate an uploaded image in memory (no permanent disk writes).

    Checks non-empty payload, supported extension (.jpg/.jpeg/.png), file size limit,
    and full PIL image decode integrity before returning an RGB PIL Image.
    """
    if not filename or not filename.strip():
        raise ImageValidationError("Uploaded file is missing a valid filename.")

    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_UPLOAD_EXTENSIONS:
        allowed_str = ", ".join(sorted(e.lstrip(".").upper() for e in ALLOWED_UPLOAD_EXTENSIONS))
        raise ImageValidationError(
            f"Unsupported file format '{ext or 'unknown'}'. Please upload a {allowed_str} image."
        )

    if not file_bytes or len(file_bytes) == 0:
        raise ImageValidationError("Uploaded image file is empty (0 bytes). Please choose a valid image.")

    if len(file_bytes) > max_size_bytes:
        size_mb = len(file_bytes) / (1024 * 1024)
        max_mb = max_size_bytes / (1024 * 1024)
        raise ImageValidationError(
            f"Image file is too large ({size_mb:.2f} MB). Maximum allowed size is {max_mb:.0f} MB."
        )

    try:
        with Image.open(io.BytesIO(file_bytes)) as probe_img:
            probe_img.verify()
        with Image.open(io.BytesIO(file_bytes)) as decoded_img:
            decoded_img.load()
            rgb_img = decoded_img.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as exc:
        raise ImageValidationError(
            "Unable to decode the uploaded file as a valid image. "
            "The file may be corrupted or not a real JPG/PNG image."
        ) from exc

    if rgb_img.width <= 0 or rgb_img.height <= 0:
        raise ImageValidationError("Decoded image has invalid zero dimensions.")

    return rgb_img


def load_hf_disease_model(
    model_dir: str | Path = DEFAULT_HF_MODEL_DIR,
) -> Tuple[Any, Any, Any]:
    """
    Load the fine-tuned Hugging Face MobileNetV2 processor and model.

    Returns (processor, model, device). Raises ModelLoadError on missing or broken artifacts.
    """
    resolved_dir = Path(model_dir)
    if not resolved_dir.is_absolute():
        resolved_dir = (PROJECT_ROOT / resolved_dir).resolve()

    if not resolved_dir.exists() or not resolved_dir.is_dir():
        raise ModelLoadError(
            f"Trained model directory was not found at '{resolved_dir}'. "
            "Please verify `models/hf_mobilenetv2_jamun` is present."
        )

    config_file = resolved_dir / "config.json"
    has_weights = (resolved_dir / "model.safetensors").exists() or (
        resolved_dir / "pytorch_model.bin"
    ).exists()
    if not config_file.exists() or not has_weights:
        raise ModelLoadError(
            f"Model directory '{resolved_dir}' is incomplete (missing config.json or model weights)."
        )

    try:
        import torch
        from transformers import AutoImageProcessor, AutoModelForImageClassification

        try:
            processor = AutoImageProcessor.from_pretrained(resolved_dir)
        except Exception:
            processor = AutoImageProcessor.from_pretrained(PROCESSOR_FALLBACK_ID)

        model = AutoModelForImageClassification.from_pretrained(resolved_dir)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)
        model.eval()
        return processor, model, device
    except Exception as exc:
        raise ModelLoadError(f"Failed to load MobileNetV2 disease model: {exc}") from exc


def predict_pil_batch(
    pil_images: List[Image.Image],
    processor: Any,
    model: Any,
    device: Any,
) -> np.ndarray:
    """
    Run batch softmax inference on RGB PIL images matching `predict.py` preprocessing.
    """
    import torch

    if not pil_images:
        return np.empty((0, len(CLASS_NAMES)), dtype=np.float32)

    rgb_images = [img.convert("RGB") for img in pil_images]
    inputs = processor(images=rgb_images, return_tensors="pt")
    inputs = {
        k: v.to(device) if hasattr(v, "to") else v
        for k, v in inputs.items()
    }
    with torch.no_grad():
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
    return probs


def predict_huggingface_paths(
    model_dir: str | Path,
    image_paths: List[Path],
) -> np.ndarray:
    """
    Shared path-based batch inference used by `predict.py` CLI.
    """
    processor, model, device = load_hf_disease_model(model_dir)
    pil_images: List[Image.Image] = []
    for p in image_paths:
        with Image.open(p) as im:
            pil_images.append(im.convert("RGB"))
    return predict_pil_batch(pil_images, processor, model, device)


def _resolve_index_labels(model: Any) -> Dict[int, Tuple[str, str]]:
    """Map model output index -> (internal_key, display_label) safely."""
    id2label = getattr(getattr(model, "config", None), "id2label", None) or {}
    mapping: Dict[int, Tuple[str, str]] = {}
    for idx, default_key in enumerate(CLASS_NAMES):
        raw_label = id2label.get(idx, id2label.get(str(idx), DISPLAY_NAMES[default_key]))
        norm = str(raw_label).strip().lower().replace(" ", "_")
        if norm in DISPLAY_NAMES:
            mapping[idx] = (norm, DISPLAY_NAMES[norm])
        else:
            mapping[idx] = (default_key, str(raw_label))
    return mapping


def predict_leaf_image(
    pil_image: Image.Image,
    processor: Any,
    model: Any,
    device: Any,
    filename: str = "uploaded_leaf.jpg",
) -> DiseasePredictionResult:
    """
    Classify a single RGB PIL Jamun leaf image into Healthy, Leaf Spot, or Anthracnose.
    """
    rgb_img = pil_image.convert("RGB")
    probs_arr = predict_pil_batch([rgb_img], processor, model, device)[0]

    idx_map = _resolve_index_labels(model)
    pred_idx = int(np.argmax(probs_arr))
    pred_key, pred_label = idx_map[pred_idx]
    confidence_pct = float(probs_arr[pred_idx]) * 100.0

    prob_dict: Dict[str, float] = {}
    for idx in range(len(probs_arr)):
        _, disp = idx_map[idx]
        prob_dict[disp] = float(probs_arr[idx]) * 100.0

    ordered_probs = {
        label: prob_dict.get(label, 0.0) for label in DISPLAY_ORDER
    }

    return DiseasePredictionResult(
        filename=filename,
        predicted_key=pred_key,
        predicted_label=pred_label,
        confidence_pct=confidence_pct,
        probabilities=ordered_probs,
        timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        device=str(device),
        image_width=rgb_img.width,
        image_height=rgb_img.height,
    )


def load_verified_model_metrics(
    metrics_path: str | Path = DEFAULT_METRICS_PATH,
) -> Optional[Dict[str, Any]]:
    """
    Load verified evaluation metrics JSON produced on the held-out test set.
    Returns None if unavailable rather than inventing metrics.
    """
    p = Path(metrics_path)
    if not p.is_absolute():
        p = (PROJECT_ROOT / p).resolve()
    if not p.exists():
        return None
    try:
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None

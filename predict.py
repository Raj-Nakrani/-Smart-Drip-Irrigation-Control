"""Run inference on unseen leaf image(s) (and optional sensor readings)."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import List, Optional

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
_keras_home = Path(__file__).resolve().parent / "data_cache" / ".keras"
_keras_home.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("KERAS_HOME", str(_keras_home))

import joblib
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

_hf_home = PROJECT_ROOT / "data_cache" / ".hf_cache"
_hf_home.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("HF_HOME", str(_hf_home))

from src.disease_inference import (
    CLASS_NAMES,
    DISPLAY_NAMES,
    predict_huggingface_paths,
)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def get_preprocess_fn(model_name: str, keras_module):
    name = model_name.lower()
    if "xception" in name:
        return keras_module.applications.xception.preprocess_input
    if "mobilenetv2" in name:
        return keras_module.applications.mobilenet_v2.preprocess_input
    if "nasnetmobile" in name:
        return keras_module.applications.nasnet.preprocess_input
    return lambda x: x.astype(np.float32) / 255.0


def load_image_batch(image_paths: List[Path], model_name: str, keras_module) -> np.ndarray:
    preprocess_fn = get_preprocess_fn(model_name, keras_module)
    imgs = []
    for p in image_paths:
        with Image.open(p) as im:
            im_rgb = im.convert("RGB").resize((224, 224), Image.BILINEAR)
            imgs.append(np.asarray(im_rgb, dtype=np.float32))
    batch = np.stack(imgs, axis=0)
    return preprocess_fn(batch)


def predict_huggingface(model_dir: Path, image_paths: List[Path]) -> np.ndarray:
    return predict_huggingface_paths(model_dir=model_dir, image_paths=image_paths)


def collect_images(target: Path) -> List[Path]:
    if target.is_file():
        return [target]
    if target.is_dir():
        files = sorted(
            p for p in target.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )
        if not files:
            raise FileNotFoundError(f"No image files found in {target}")
        return files
    raise FileNotFoundError(f"Path not found: {target}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Test trained model on unseen leaf image(s).")
    parser.add_argument("--image", required=True, help="Path to an image file or folder of images.")
    parser.add_argument(
        "--model",
        default="models/image_MobileNetV2.keras",
        help="Path to saved .keras model (default: models/image_MobileNetV2.keras).",
    )
    parser.add_argument(
        "--sensor",
        nargs=5,
        type=float,
        metavar=("AT", "AH", "LWD", "ST", "SM"),
        default=None,
        help="Optional 5 sensor values (needed only for Hybrid models).",
    )
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.is_absolute():
        model_path = PROJECT_ROOT / model_path
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    image_paths = collect_images(Path(args.image))
    if model_path.is_dir():
        preds = predict_huggingface(model_path, image_paths)
    else:
        from tensorflow import keras
        from src.model import BinarySigmoidFocalLoss  # noqa: F401

        model = keras.models.load_model(model_path, compile=False)
        x_img = load_image_batch(image_paths, model_path.name, keras)

        if len(model.inputs) == 2:
            if args.sensor is None:
                raise ValueError(
                    "Hybrid model requires 5 sensor values via --sensor AT AH LWD ST SM"
                )
            scaler_path = PROJECT_ROOT / "models" / "sensor_standard_scaler.joblib"
            scaler = joblib.load(scaler_path)
            x_sens = scaler.transform(np.array([args.sensor], dtype=np.float32))
            x_sens = np.repeat(x_sens, len(image_paths), axis=0)
            preds = model.predict([x_sens, x_img], verbose=0)
        else:
            preds = model.predict(x_img, verbose=0)

    print(f"\nModel: {model_path.name} | Images tested: {len(image_paths)}\n")
    for p, probs in zip(image_paths, preds):
        pred_idx = int(np.argmax(probs))
        pred_label = DISPLAY_NAMES[CLASS_NAMES[pred_idx]]
        conf = float(probs[pred_idx]) * 100.0
        prob_str = " | ".join(
            f"{DISPLAY_NAMES[c]}: {float(probs[i])*100:.1f}%"
            for i, c in enumerate(CLASS_NAMES)
        )
        print(f"{p.name} -> {pred_label} ({conf:.1f}%)  [{prob_str}]")


if __name__ == "__main__":
    main()

"""Dataset loading and color-preserving preprocessing."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from .config import CLASS_NAMES, DATASET_PATH, IMAGE_SIZE


def load_dataset(path: str | Path | None = None) -> dict[str, np.ndarray]:
    dataset_path = Path(path or DATASET_PATH)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found at {dataset_path}. Run `python scripts/build_dataset.py`.")
    with np.load(dataset_path) as archive:
        data = {key: archive[key] for key in ["x_train", "y_train", "x_test", "y_test"]}
    for split in ["train", "test"]:
        images = data[f"x_{split}"]
        labels = data[f"y_{split}"]
        if images.ndim != 4 or images.shape[1:] != (IMAGE_SIZE, IMAGE_SIZE, 3):
            raise ValueError(f"unexpected {split} image shape: {images.shape}")
        if len(images) != len(labels) or not set(np.unique(labels)).issubset({0, 1, 2, 3}):
            raise ValueError(f"invalid {split} labels")
    return data


def preprocess_array(image: np.ndarray) -> np.ndarray:
    array = np.asarray(image)
    if array.ndim == 2:
        array = np.stack([array] * 3, axis=-1)
    if array.ndim == 3 and array.shape[2] == 1:
        array = np.repeat(array, 3, axis=2)
    if array.ndim == 3 and array.shape[2] >= 4:
        array = array[..., :3]
    array = np.clip(array, 0, 255).astype(np.uint8)
    if array.shape[:2] != (IMAGE_SIZE, IMAGE_SIZE):
        array = np.asarray(
            Image.fromarray(array).resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
        )
    return array


def preprocess_upload(content: bytes) -> np.ndarray:
    image = Image.open(BytesIO(content)).convert("RGB")
    image = image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
    return np.asarray(image, dtype=np.uint8)


def dataset_summary(data: dict[str, np.ndarray]) -> dict:
    counts = np.bincount(data["y_train"], minlength=4)
    return {
        "train_rows": int(len(data["x_train"])),
        "test_rows": int(len(data["x_test"])),
        "image_size": IMAGE_SIZE,
        "classes": [
            {"label": key, "name": CLASS_NAMES[key], "train_rows": int(counts[key])}
            for key in range(4)
        ],
        "train_pixel_mean": round(float(data["x_train"].mean()), 2),
        "train_pixel_std": round(float(data["x_train"].std()), 2),
    }

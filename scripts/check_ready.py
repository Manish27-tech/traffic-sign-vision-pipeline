"""Check that the dataset, features and optional artifact are usable."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src.config import DATASET_PATH, MODEL_PATH
from src.data import load_dataset
from src.features import FEATURE_NAMES, extract_features
from src.predict import load_predictor


def main() -> int:
    failures: list[str] = []

    if DATASET_PATH.exists():
        data = load_dataset(DATASET_PATH)
        expected = ((800, 64, 64, 3), (240, 64, 64, 3))
        shapes = (data["x_train"].shape, data["x_test"].shape)
        if shapes != expected:
            failures.append(f"unexpected dataset shapes: {shapes}")
        else:
            print(f"[ok] dataset {DATASET_PATH.name}: {shapes[0][0]} train / {shapes[1][0]} test")
    else:
        failures.append(f"missing dataset: {DATASET_PATH}")

    feature = extract_features(np.zeros((64, 64, 3), dtype=np.uint8))
    if feature.shape != (len(FEATURE_NAMES),):
        failures.append(f"unexpected feature shape: {feature.shape}")
    else:
        print(f"[ok] feature extraction: {feature.shape[0]} shape/color/gradient signals")

    if MODEL_PATH.exists():
        predictor = load_predictor(MODEL_PATH)
        print(f"[ok] model artifact: {predictor.best_model}")
    else:
        print("[skip] model artifact not found; run `python -m src.train`")

    if failures:
        for failure in failures:
            print(f"[fail] {failure}")
        return 1
    print("[ok] pipeline is ready")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

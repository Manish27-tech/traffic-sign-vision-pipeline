from __future__ import annotations

import numpy as np

from src.data import dataset_summary, load_dataset, preprocess_array
from src.generator import build_dataset, generate_sign


def test_dataset_has_expected_balance(dataset):
    assert dataset["x_train"].shape == (800, 64, 64, 3)
    assert dataset["x_test"].shape == (240, 64, 64, 3)
    assert np.bincount(dataset["y_train"]).tolist() == [200, 200, 200, 200]
    assert np.bincount(dataset["y_test"]).tolist() == [60, 60, 60, 60]


def test_generator_is_deterministic_and_resizable():
    first = build_dataset(per_class_train=2, per_class_test=1, seed=11)
    second = build_dataset(per_class_train=2, per_class_test=1, seed=11)
    assert np.array_equal(first["x_train"], second["x_train"])
    assert first["x_train"].shape == (8, 64, 64, 3)
    assert generate_sign(np.random.default_rng(3), 2).dtype == np.uint8


def test_preprocess_array_handles_gray_and_alpha():
    gray = np.zeros((20, 30), dtype=np.uint8)
    assert preprocess_array(gray).shape == (64, 64, 3)
    rgba = np.zeros((20, 30, 4), dtype=np.uint8)
    assert preprocess_array(rgba).shape == (64, 64, 3)


def test_dataset_summary(dataset):
    summary = dataset_summary(dataset)
    assert summary["train_rows"] == 800
    assert summary["test_rows"] == 240
    assert {item["name"] for item in summary["classes"]} == {"stop", "warning", "speed", "info"}


def test_load_dataset_rejects_missing_file(tmp_path):
    try:
        load_dataset(tmp_path / "missing.npz")
    except FileNotFoundError as exc:
        assert "not found" in str(exc)
    else:
        raise AssertionError("expected FileNotFoundError")

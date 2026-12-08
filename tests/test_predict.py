from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image

from src.predict import load_predictor


def _png_bytes(image: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="PNG")
    return buffer.getvalue()


def test_predict_arrays_returns_ranked_probabilities(model_file, sample):
    _, _, x_test, _ = sample
    predictor = load_predictor(model_file)
    results = predictor.predict_arrays([x_test[0], x_test[5]])
    assert len(results) == 2
    for result in results:
        assert result["sign"] in {"stop", "warning", "speed", "info"}
        assert 0 <= result["confidence"] <= 1
        assert abs(sum(result["probabilities"].values()) - 1.0) < 1e-4
        assert len(result["top_classes"]) == 2
        assert result["top_classes"][0]["probability"] >= result["top_classes"][1]["probability"]
        assert len(result["signals"]) == 3
        assert "dominant_color" in result["diagnostics"]


def test_predict_arrays_handles_empty_input(model_file):
    predictor = load_predictor(model_file)
    assert predictor.predict_arrays([]) == []


def test_predict_bytes_and_base64(model_file, sample):
    _, _, x_test, _ = sample
    predictor = load_predictor(model_file)
    raw = predictor.predict_bytes(_png_bytes(x_test[3]))
    encoded = predictor.predict_base64(predictor.examples[0]["image"])
    assert raw["label"] in {0, 1, 2, 3}
    assert encoded["sign"] in {"stop", "warning", "speed", "info"}


def test_info_exposes_model_context(model_file):
    info = load_predictor(model_file).info()
    assert info["best_model"] == "logistic_regression"
    assert set(info["class_names"]) == {"0", "1", "2", "3"}
    assert info["examples"]


def test_missing_artifact_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="Model artifact not found"):
        load_predictor(tmp_path / "absent.joblib")

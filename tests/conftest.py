"""Shared fixtures for the traffic-sign test suite."""

from __future__ import annotations

import joblib
import numpy as np
import pytest

from src.config import CLASS_NAMES
from src.data import load_dataset
from src.models import build_models
from src.utils import image_to_data_url


@pytest.fixture(scope="session")
def dataset():
    return load_dataset()


@pytest.fixture(scope="session")
def sample(dataset):
    train_indices = np.concatenate([np.where(dataset["y_train"] == label)[0][:100] for label in range(4)])
    test_indices = np.concatenate([np.where(dataset["y_test"] == label)[0][:24] for label in range(4)])
    return (
        dataset["x_train"][train_indices],
        dataset["y_train"][train_indices],
        dataset["x_test"][test_indices],
        dataset["y_test"][test_indices],
    )


@pytest.fixture(scope="session")
def trained_model(sample):
    x_train, y_train, _, _ = sample
    model = build_models()["logistic_regression"]
    return model.fit(x_train, y_train)


@pytest.fixture(scope="session")
def payload(trained_model, sample):
    _, _, x_test, y_test = sample
    probabilities = trained_model.predict_proba(x_test)
    predictions = trained_model.predict(x_test)
    examples = [
        {
            "image": image_to_data_url(x_test[index]),
            "label": int(y_test[index]),
            "class_name": CLASS_NAMES[int(y_test[index])],
            "predicted": int(predictions[index]),
            "predicted_name": CLASS_NAMES[int(predictions[index])],
            "confidence": round(float(probabilities[index, int(predictions[index])]), 4),
        }
        for index in range(4)
    ]
    return {
        "model": trained_model,
        "best_model": "logistic_regression",
        "class_names": CLASS_NAMES,
        "metrics": {"accuracy": 1.0},
        "group_importance": [{"group": "gradient", "importance": 1.0, "share": 1.0}],
        "examples": examples,
        "trained_at": "test",
    }


@pytest.fixture()
def model_file(payload, tmp_path):
    path = tmp_path / "model.joblib"
    joblib.dump(payload, path)
    return path

"""Inference for uploaded or encoded traffic-sign images."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np

from .config import CLASS_NAMES, MODEL_PATH
from .data import preprocess_array, preprocess_upload
from .explain import diagnostics, image_signal_profile
from .utils import decode_base64_image


class TrafficSignPredictor:
    def __init__(self, payload: dict):
        self.model = payload["model"]
        self.best_model = payload.get("best_model", "unknown")
        self.metrics = payload.get("metrics", {})
        self.groups = payload.get("group_importance", [])
        self.examples = payload.get("examples", [])
        self.class_names = {
            int(key): value for key, value in payload.get("class_names", CLASS_NAMES).items()
        }

    @classmethod
    def from_file(cls, path: str | Path = MODEL_PATH) -> "TrafficSignPredictor":
        model_path = Path(path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model artifact not found at {model_path}. Run `python -m src.train` first."
            )
        return cls(joblib.load(model_path))

    def predict_arrays(self, images: list[np.ndarray]) -> list[dict]:
        if not images:
            return []
        prepared = np.stack([preprocess_array(image) for image in images])
        probabilities = self.model.predict_proba(prepared)
        classes = [int(value) for value in self.model.classes_]
        output = []
        for image, row in zip(prepared, probabilities, strict=True):
            order = np.argsort(row)[::-1]
            label = int(classes[int(order[0])])
            output.append(
                {
                    "label": label,
                    "sign": self.class_names[label],
                    "confidence": round(float(row[int(order[0])]), 4),
                    "probabilities": {
                        self.class_names[class_id]: round(float(row[index]), 4)
                        for index, class_id in enumerate(classes)
                    },
                    "top_classes": [
                        {
                            "label": int(classes[int(index)]),
                            "sign": self.class_names[int(classes[int(index)])],
                            "probability": round(float(row[int(index)]), 4),
                        }
                        for index in order[:2]
                    ],
                    "signals": image_signal_profile(self.model, image),
                    "diagnostics": diagnostics(image),
                }
            )
        return output

    def predict_base64(self, payload: str) -> dict:
        return self.predict_arrays([decode_base64_image(payload)])[0]

    def predict_bytes(self, content: bytes) -> dict:
        return self.predict_arrays([preprocess_upload(content)])[0]

    def info(self) -> dict:
        return {
            "best_model": self.best_model,
            "metrics": self.metrics,
            "group_importance": self.groups,
            "examples": self.examples,
            "class_names": {str(key): value for key, value in self.class_names.items()},
        }


def load_predictor(path: str | Path = MODEL_PATH) -> TrafficSignPredictor:
    return TrafficSignPredictor.from_file(path)

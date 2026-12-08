"""Shared persistence, timing and image encoding helpers."""

from __future__ import annotations

import base64
import io
import json
import random
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from PIL import Image


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)


def save_json(payload: Any, path: str | Path) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return output


def load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def image_to_data_url(image: np.ndarray) -> str:
    array = np.clip(image, 0, 255).astype(np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def decode_base64_image(payload: str) -> np.ndarray:
    raw = payload.split(",", 1)[-1]
    image = Image.open(io.BytesIO(base64.b64decode(raw))).convert("RGB")
    return np.asarray(image, dtype=np.uint8)


@contextmanager
def timer(label: str):
    started = perf_counter()
    try:
        yield
    finally:
        print(f"{label}: {perf_counter() - started:.2f}s")

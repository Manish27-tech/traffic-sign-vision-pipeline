"""Deterministic synthetic traffic-sign image generator."""

from __future__ import annotations

import cv2
import numpy as np

IMAGE_SIZE = 64
CLASS_NAMES = ["stop", "warning", "speed", "info"]
CLASS_IDS = [0, 1, 2, 3]
SIGN_COLORS = {
    "stop": (34, 34, 205),
    "warning": (20, 205, 235),
    "speed": (38, 38, 210),
    "info": (190, 95, 30),
}


def _rotate(cx: float, cy: float, x: float, y: float, angle: float) -> tuple[int, int]:
    radians = np.deg2rad(angle)
    dx, dy = x - cx, y - cy
    return int(round(cx + dx * np.cos(radians) - dy * np.sin(radians))), int(
        round(cy + dx * np.sin(radians) + dy * np.cos(radians))
    )


def _polygon(cx: float, cy: float, radius: float, sides: int, offset: float, angle: float):
    points = []
    for index in range(sides):
        theta = np.deg2rad(offset + index * 360.0 / sides)
        points.append(_rotate(cx, cy, cx + radius * np.cos(theta), cy + radius * np.sin(theta), angle))
    return np.asarray(points, dtype=np.int32)


def _rect(cx, cy, half_width, half_height, angle):
    points = [
        (cx - half_width, cy - half_height),
        (cx + half_width, cy - half_height),
        (cx + half_width, cy + half_height),
        (cx - half_width, cy + half_height),
    ]
    return np.asarray([_rotate(cx, cy, x, y, angle) for x, y in points], dtype=np.int32)


def _background(rng: np.random.Generator, size: int) -> np.ndarray:
    base = np.asarray(rng.choice([[182, 187, 190], [128, 144, 118], [154, 143, 122]]), dtype=np.float32)
    ys, xs = np.mgrid[0:size, 0:size]
    image = np.empty((size, size, 3), dtype=np.float32)
    image[:] = base
    image += np.linspace(-12, 12, size)[None, :, None]
    image += np.linspace(10, -10, size)[:, None, None]
    for _ in range(int(rng.integers(3, 8))):
        color = np.clip(base + rng.normal(0, 18, 3), 60, 225).astype(int)
        x1, y1 = int(rng.integers(0, size)), int(rng.integers(0, size))
        if rng.random() < 0.5:
            x2, y2 = int(rng.integers(x1, size)), int(rng.integers(y1, size))
            cv2.rectangle(image, (x1, y1), (x2, y2), color.tolist(), int(rng.integers(1, 3)))
        else:
            x2, y2 = int(rng.integers(0, size)), int(rng.integers(0, size))
            cv2.line(image, (x1, y1), (x2, y2), color.tolist(), int(rng.integers(1, 3)))
    image += rng.normal(0.0, 3.0, image.shape)
    return np.clip(image, 0, 255).astype(np.uint8)


def _draw_sign(image, class_id, cx, cy, radius, angle, rng):
    if class_id == 0:
        cv2.fillPoly(image, [_polygon(cx, cy, radius + 3, 8, 22.5, angle)], (245, 245, 240))
        cv2.fillPoly(image, [_polygon(cx, cy, radius, 8, 22.5, angle)], SIGN_COLORS["stop"])
        cv2.fillPoly(image, [_rect(cx, cy, radius * 0.52, radius * 0.13, angle)], (250, 250, 250))
        cv2.fillPoly(image, [_rect(cx, cy - radius * 0.30, radius * 0.28, radius * 0.07, angle)], (250, 250, 250))
        cv2.fillPoly(image, [_rect(cx, cy + radius * 0.30, radius * 0.40, radius * 0.07, angle)], (250, 250, 250))
    elif class_id == 1:
        outer = _polygon(cx, cy, radius + 3, 3, -90, angle)
        inner = _polygon(cx, cy, radius, 3, -90, angle)
        cv2.fillPoly(image, [outer], (25, 25, 25))
        cv2.fillPoly(image, [inner], SIGN_COLORS["warning"])
        cv2.fillPoly(image, [_rect(cx, cy - radius * 0.08, radius * 0.09, radius * 0.34, angle)], (20, 20, 20))
        cv2.circle(image, _rotate(cx, cy, cx, cy + radius * 0.34, angle), max(2, int(radius * 0.09)), (20, 20, 20), -1)
    elif class_id == 2:
        cv2.circle(image, (int(cx), int(cy)), int(radius + 3), (245, 245, 245), -1)
        cv2.circle(image, (int(cx), int(cy)), int(radius), SIGN_COLORS["speed"], -1)
        cv2.circle(image, (int(cx), int(cy)), int(radius * 0.70), (248, 248, 245), -1)
        cv2.fillPoly(image, [_rect(cx - radius * 0.18, cy, radius * 0.055, radius * 0.32, angle)], (20, 20, 20))
        cv2.fillPoly(image, [_rect(cx + radius * 0.18, cy, radius * 0.055, radius * 0.32, angle)], (20, 20, 20))
        cv2.fillPoly(image, [_rect(cx, cy, radius * 0.23, radius * 0.05, angle)], (20, 20, 20))
    else:
        cv2.fillPoly(image, [_rect(cx, cy, radius * 0.92, radius * 0.92, angle)], (248, 248, 244))
        cv2.fillPoly(image, [_rect(cx, cy, radius * 0.82, radius * 0.82, angle)], SIGN_COLORS["info"])
        cv2.fillPoly(image, [_rect(cx, cy, radius * 0.10, radius * 0.48, angle)], (250, 250, 250))
        tip = _rotate(cx, cy, cx, cy - radius * 0.62, angle)
        left = _rotate(cx, cy, cx - radius * 0.28, cy - radius * 0.24, angle)
        right = _rotate(cx, cy, cx + radius * 0.28, cy - radius * 0.24, angle)
        cv2.fillPoly(image, [np.asarray([tip, left, right], dtype=np.int32)], (250, 250, 250))


def _degrade(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    output = image.astype(np.float32)
    if rng.random() < 0.35:
        sigma = float(rng.uniform(0.4, 1.1))
        output = cv2.GaussianBlur(output, (3, 3), sigma)
    output += rng.normal(0.0, float(rng.uniform(2.0, 6.5)), output.shape)
    output *= float(rng.uniform(0.90, 1.10))
    output += float(rng.uniform(-14, 14))
    if rng.random() < 0.15:
        height, width, _ = output.shape
        x = int(rng.integers(0, width - 8))
        y = int(rng.integers(0, height - 8))
        cv2.rectangle(output, (x, y), (x + int(rng.integers(4, 12)), y + int(rng.integers(4, 12))), (40, 40, 40), -1)
    return np.clip(output, 0, 255).astype(np.uint8)


def generate_sign(rng: np.random.Generator, class_id: int, size: int = IMAGE_SIZE) -> np.ndarray:
    if class_id not in CLASS_IDS:
        raise ValueError(f"unknown traffic sign class: {class_id}")
    image = _background(rng, size)
    center = size / 2 + rng.uniform(-5, 5, 2)
    radius = float(rng.uniform(18, 25))
    angle = float(rng.uniform(-12, 12))
    _draw_sign(image, class_id, float(center[0]), float(center[1]), radius, angle, rng)
    return _degrade(image, rng)


def build_dataset(
    per_class_train: int = 200,
    per_class_test: int = 60,
    size: int = IMAGE_SIZE,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    x_train, y_train, x_test, y_test = [], [], [], []
    for class_id in CLASS_IDS:
        for _ in range(per_class_train):
            x_train.append(generate_sign(rng, class_id, size))
            y_train.append(class_id)
        for _ in range(per_class_test):
            x_test.append(generate_sign(rng, class_id, size))
            y_test.append(class_id)
    return {
        "x_train": np.stack(x_train).astype(np.uint8),
        "y_train": np.asarray(y_train, dtype=np.int64),
        "x_test": np.stack(x_test).astype(np.uint8),
        "y_test": np.asarray(y_test, dtype=np.int64),
    }

"""Color, shape and gradient features for traffic-sign recognition."""

from __future__ import annotations

import cv2
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import IMAGE_SIZE
from .data import preprocess_array

SHAPE_NAMES = [f"hu_{index}" for index in range(7)] + [
    "area_ratio",
    "perimeter_norm",
    "circularity",
    "solidity",
    "extent",
    "aspect_ratio",
    "vertex_count",
    "centroid_dx",
    "centroid_dy",
]
COLOR_HIST_NAMES = (
    [f"hue_{index:02d}" for index in range(12)]
    + [f"saturation_{index:02d}" for index in range(8)]
    + [f"value_{index:02d}" for index in range(8)]
)
COLOR_FRACTION_NAMES = ["red_fraction", "yellow_fraction", "blue_fraction", "white_fraction", "black_fraction"]
HOG_CELLS = 4
HOG_BINS = 8
HOG_NAMES = [f"hog_{index:03d}" for index in range(HOG_CELLS * HOG_CELLS * HOG_BINS)]

FEATURE_NAMES = SHAPE_NAMES + COLOR_HIST_NAMES + COLOR_FRACTION_NAMES + HOG_NAMES
FEATURE_GROUPS = {
    "shape": (0, len(SHAPE_NAMES)),
    "color": (len(SHAPE_NAMES), len(SHAPE_NAMES) + len(COLOR_HIST_NAMES) + len(COLOR_FRACTION_NAMES)),
    "gradient": (
        len(SHAPE_NAMES) + len(COLOR_HIST_NAMES) + len(COLOR_FRACTION_NAMES),
        len(FEATURE_NAMES),
    ),
}


def _sign_mask(hsv: np.ndarray) -> np.ndarray:
    mask = ((hsv[:, :, 1] > 70) & (hsv[:, :, 2] > 45)).astype(np.uint8) * 255
    border = np.zeros_like(mask)
    border[6 : IMAGE_SIZE - 6, 6 : IMAGE_SIZE - 6] = 255
    mask = cv2.bitwise_and(mask, border)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    if int((mask > 0).sum()) < 40:
        mask = np.zeros_like(mask)
        cv2.circle(mask, (IMAGE_SIZE // 2, IMAGE_SIZE // 2), 24, 255, -1)
    return mask


def _shape_features(mask: np.ndarray) -> list[float]:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour = max(contours, key=cv2.contourArea) if contours else np.asarray(
        [[[16, 16]], [[48, 16]], [[48, 48]], [[16, 48]]], dtype=np.int32
    )
    area = float(cv2.contourArea(contour))
    perimeter = float(cv2.arcLength(contour, True))
    x, y, width, height = cv2.boundingRect(contour)
    hull_area = float(cv2.contourArea(cv2.convexHull(contour))) or 1.0
    moments = cv2.moments(mask)
    hu = cv2.HuMoments(moments).ravel()
    hu_values = [-float(np.sign(value) * np.log10(abs(value) + 1e-12)) for value in hu]
    approx = cv2.approxPolyDP(contour, 0.04 * max(perimeter, 1.0), True)
    centroid_x = moments["m10"] / moments["m00"] if moments["m00"] else IMAGE_SIZE / 2
    centroid_y = moments["m01"] / moments["m00"] if moments["m00"] else IMAGE_SIZE / 2
    return hu_values + [
        area / (IMAGE_SIZE * IMAGE_SIZE),
        perimeter / (2 * IMAGE_SIZE),
        float(4 * np.pi * area / (perimeter**2 + 1e-6)),
        area / hull_area,
        area / max(width * height, 1),
        width / max(height, 1),
        len(approx) / 12.0,
        (centroid_x - IMAGE_SIZE / 2) / (IMAGE_SIZE / 2),
        (centroid_y - IMAGE_SIZE / 2) / (IMAGE_SIZE / 2),
    ]


def _color_features(rgb: np.ndarray, mask: np.ndarray) -> list[float]:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hue = cv2.calcHist([hsv], [0], mask, [12], [0, 180]).ravel()
    saturation = cv2.calcHist([hsv], [1], mask, [8], [0, 256]).ravel()
    value = cv2.calcHist([hsv], [2], mask, [8], [0, 256]).ravel()
    histograms = np.concatenate([hue, saturation, value])
    histograms = histograms / max(float(histograms.sum()), 1.0)
    selected = hsv[mask > 0]
    if len(selected) == 0:
        selected = hsv.reshape(-1, 3)
    h, s, v = selected[:, 0], selected[:, 1], selected[:, 2]
    red = ((h <= 10) | (h >= 170)) & (s >= 85) & (v >= 60)
    yellow = (h >= 15) & (h <= 35) & (s >= 85) & (v >= 80)
    blue = (h >= 95) & (h <= 130) & (s >= 70) & (v >= 45)
    white = (s <= 45) & (v >= 190)
    black = v <= 70
    total = float(len(selected))
    fractions = [
        float(red.mean()),
        float(yellow.mean()),
        float(blue.mean()),
        float(white.mean()),
        float(black.mean()),
    ]
    return histograms.tolist() + [value for value in fractions if total > 0]


def _hog(gray: np.ndarray) -> list[float]:
    values = gray.astype(np.float32)
    grad_x = cv2.Sobel(values, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(values, cv2.CV_32F, 0, 1, ksize=3)
    magnitude, angle = cv2.cartToPolar(grad_x, grad_y, angleInDegrees=True)
    bins = (angle % 180.0 // (180.0 / HOG_BINS)).astype(np.int32) % HOG_BINS
    cell = IMAGE_SIZE // HOG_CELLS
    output = []
    for row in range(HOG_CELLS):
        for column in range(HOG_CELLS):
            cell_magnitude = magnitude[row * cell : (row + 1) * cell, column * cell : (column + 1) * cell]
            cell_bins = bins[row * cell : (row + 1) * cell, column * cell : (column + 1) * cell]
            histogram = np.bincount(cell_bins.ravel(), weights=cell_magnitude.ravel(), minlength=HOG_BINS)
            histogram = histogram / (np.sqrt(float(histogram @ histogram)) + 1e-6)
            output.extend(histogram.tolist())
    return output


def extract_features(image: np.ndarray) -> np.ndarray:
    prepared = preprocess_array(image)
    hsv = cv2.cvtColor(prepared, cv2.COLOR_RGB2HSV)
    mask = _sign_mask(hsv)
    gray = cv2.cvtColor(prepared, cv2.COLOR_RGB2GRAY)
    values = _shape_features(mask) + _color_features(prepared, mask) + _hog(gray)
    return np.asarray(values, dtype=np.float32)


def extract_features_batch(images) -> np.ndarray:
    return np.stack([extract_features(image) for image in images]).astype(np.float32)


class SignFeatureExtractor(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return extract_features_batch(X)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(FEATURE_NAMES, dtype=object)


def build_pipeline(classifier) -> Pipeline:
    return Pipeline(
        [
            ("features", SignFeatureExtractor()),
            ("scale", StandardScaler()),
            ("clf", classifier),
        ]
    )


def feature_manifest() -> dict:
    return {
        "image_size": IMAGE_SIZE,
        "feature_count": len(FEATURE_NAMES),
        "feature_groups": {name: list(bounds) for name, bounds in FEATURE_GROUPS.items()},
        "shape_features": SHAPE_NAMES,
        "color_histogram": {"hue_bins": 12, "saturation_bins": 8, "value_bins": 8},
        "color_fractions": COLOR_FRACTION_NAMES,
        "hog": {"cells": HOG_CELLS, "bins": HOG_BINS, "dimensions": len(HOG_NAMES)},
    }

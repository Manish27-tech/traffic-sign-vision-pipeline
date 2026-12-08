"""Permutation importance by feature family and local sign diagnostics."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score

from .features import FEATURE_GROUPS, FEATURE_NAMES, extract_features_batch


def permutation_group_importance(
    model,
    images,
    target,
    n_repeats: int = 5,
    random_state: int = 42,
) -> tuple[list[dict], list[dict]]:
    extractor = model.named_steps["features"]
    scaler = model.named_steps["scale"]
    classifier = model.named_steps["clf"]
    names = extractor.get_feature_names_out()
    raw = extract_features_batch(images)
    scaled = scaler.transform(raw)
    baseline = accuracy_score(target, classifier.predict(scaled))
    rng = np.random.default_rng(random_state)
    rows = []
    for index, name in enumerate(names):
        drops = []
        for _ in range(n_repeats):
            shuffled = scaled.copy()
            column = shuffled[:, index].copy()
            rng.shuffle(column)
            shuffled[:, index] = column
            drops.append(baseline - accuracy_score(target, classifier.predict(shuffled)))
        rows.append({"feature": str(name), "importance": round(float(np.mean(drops)), 4)})
    groups = []
    for group, (start, end) in FEATURE_GROUPS.items():
        values = [max(row["importance"], 0.0) for row in rows[start:end]]
        groups.append({"group": group, "importance": round(float(sum(values)), 4)})
    total = sum(item["importance"] for item in groups) or 1.0
    for item in groups:
        item["share"] = round(item["importance"] / total, 4)
    groups.sort(key=lambda item: item["importance"], reverse=True)
    rows.sort(key=lambda item: item["importance"], reverse=True)
    return groups, rows


def image_signal_profile(model, image: np.ndarray) -> list[dict]:
    raw = extract_features_batch([image])[0]
    scaler = model.named_steps["scale"]
    deviation = np.abs((raw - scaler.mean_) / np.maximum(scaler.scale_, 1e-6))
    rows = []
    for group, (start, end) in FEATURE_GROUPS.items():
        rows.append({"group": group, "deviation": round(float(deviation[start:end].mean()), 4)})
    total = sum(item["deviation"] for item in rows) or 1.0
    for item in rows:
        item["share"] = round(item["deviation"] / total, 4)
    return sorted(rows, key=lambda item: item["deviation"], reverse=True)


def diagnostics(image: np.ndarray) -> dict:
    values = extract_features_batch([image])[0]
    lookup = dict(zip(FEATURE_NAMES, values, strict=True))
    dominant = max(
        [
            ("red", lookup["red_fraction"]),
            ("yellow", lookup["yellow_fraction"]),
            ("blue", lookup["blue_fraction"]),
        ],
        key=lambda item: item[1],
    )[0]
    return {
        "sign_area_ratio": round(float(lookup["area_ratio"]), 4),
        "circularity": round(float(lookup["circularity"]), 4),
        "vertex_count": round(float(lookup["vertex_count"]) * 12.0, 1),
        "red_fraction": round(float(lookup["red_fraction"]), 4),
        "yellow_fraction": round(float(lookup["yellow_fraction"]), 4),
        "blue_fraction": round(float(lookup["blue_fraction"]), 4),
        "dominant_color": dominant,
    }


def save_group_importance(groups: list[dict], path: str | Path) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    colors = ["#2c6e63", "#c44e38", "#d6a33c"]
    bars = ax.barh(
        [item["group"].replace("_", " ").title() for item in groups][::-1],
        [item["share"] for item in groups][::-1],
        color=colors[: len(groups)][::-1],
    )
    ax.bar_label(bars, fmt="%.3f", padding=3)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Share of permutation importance")
    ax.set_title("Which feature family drives sign recognition")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)
    return output


def save_feature_importance(rows: list[dict], path: str | Path) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output, index=False)
    return output

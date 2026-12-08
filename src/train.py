"""Train and export the traffic-sign recognition pipeline."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from .config import (
    ARTIFACTS_DIR,
    CLASS_LABELS,
    CLASS_NAMES,
    DEFAULT_CV_FOLDS,
    RANDOM_STATE,
    REPORTS_DIR,
)
from .data import dataset_summary, load_dataset
from .evaluate import evaluate_model, save_class_metrics, save_confusion_matrix, save_cv_comparison
from .explain import permutation_group_importance, save_feature_importance, save_group_importance
from .features import feature_manifest
from .models import build_models, cross_validate_models, select_best_model
from .utils import image_to_data_url, save_json, seed_everything, timer


def _examples(images, target, predictions, probabilities) -> list[dict]:
    examples = []
    for label in CLASS_LABELS:
        for index in np.where(target == label)[0][:2]:
            examples.append(
                {
                    "image": image_to_data_url(images[index]),
                    "label": int(label),
                    "class_name": CLASS_NAMES[int(label)],
                    "predicted": int(predictions[index]),
                    "predicted_name": CLASS_NAMES[int(predictions[index])],
                    "confidence": round(float(probabilities[index, int(predictions[index])]), 4),
                }
            )
    return examples


def _save_sample_grid(images, target, predictions, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 4, figsize=(9.4, 4.8))
    for column, label in enumerate(CLASS_LABELS):
        index = int(np.where(target == label)[0][0])
        axes[0, column].imshow(images[index])
        axes[0, column].set_title(f"True: {CLASS_NAMES[label]}", fontsize=9)
        axes[0, column].axis("off")
        axes[1, column].imshow(images[index])
        axes[1, column].set_title(f"Pred: {CLASS_NAMES[int(predictions[index])]}", fontsize=9)
        axes[1, column].axis("off")
    fig.suptitle("Traffic-sign holdout examples", fontfamily="serif")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def train_pipeline(
    cv_folds: int = DEFAULT_CV_FOLDS,
    random_state: int = RANDOM_STATE,
    artifacts_dir: str | Path = ARTIFACTS_DIR,
    reports_dir: str | Path = REPORTS_DIR,
) -> dict:
    seed_everything(random_state)
    data = load_dataset()
    summary = dataset_summary(data)
    x_train, y_train = data["x_train"], data["y_train"]
    x_test, y_test = data["x_test"], data["y_test"]

    models = build_models(random_state=random_state)
    with timer("cross-validation"):
        cv_scores = cross_validate_models(models, x_train, y_train, cv_folds=cv_folds)
    best_name = select_best_model(cv_scores)
    best_model = models[best_name]
    with timer("final fit"):
        best_model.fit(x_train, y_train)

    metrics = evaluate_model(best_model, x_test, y_test)
    predictions = best_model.predict(x_test)
    probabilities = best_model.predict_proba(x_test)
    with timer("permutation importance"):
        groups, feature_rows = permutation_group_importance(best_model, x_test, y_test)
    examples = _examples(x_test, y_test, predictions, probabilities)
    trained_at = datetime.now(timezone.utc).isoformat()

    artifacts = Path(artifacts_dir)
    reports = Path(reports_dir)
    artifacts.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    save_json(cv_scores, reports / "cv_scores.json")
    save_json(metrics, reports / "metrics.json")
    save_json(summary, reports / "dataset_summary.json")
    save_json(feature_manifest(), reports / "feature_manifest.json")
    save_confusion_matrix(metrics["confusion_matrix"], reports / "confusion_matrix.png")
    save_class_metrics(metrics["per_class"], reports / "class_metrics.png")
    save_cv_comparison(cv_scores, reports / "cv_comparison.png")
    save_group_importance(groups, reports / "group_importance.png")
    save_feature_importance(feature_rows, reports / "feature_importance.csv")
    _save_sample_grid(x_test, y_test, predictions, reports / "sample_predictions.png")

    metadata = {
        "project": "traffic-sign-vision-pipeline",
        "task": "four-class synthetic traffic-sign recognition",
        "best_model": best_name,
        "trained_at": trained_at,
        "cv_folds": cv_folds,
        "random_state": random_state,
        "dataset": summary,
        "features": feature_manifest(),
        "cv_scores": cv_scores,
        "metrics": metrics,
        "group_importance": groups,
        "feature_importance": feature_rows,
    }
    payload = {
        "model": best_model,
        "best_model": best_name,
        "class_names": CLASS_NAMES,
        "metrics": metrics,
        "cv_scores": cv_scores,
        "group_importance": groups,
        "examples": examples,
        "trained_at": trained_at,
    }
    joblib.dump(payload, artifacts / "model.joblib")
    save_json(metadata, artifacts / "metadata.json")

    print(f"best model: {best_name}")
    print(f"holdout accuracy: {metrics['accuracy']:.4f}")
    print(f"holdout macro F1: {metrics['macro_f1']:.4f}")
    print(f"holdout top-2 accuracy: {metrics['top2_accuracy']:.4f}")
    print(f"reports: {reports}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the traffic sign recognition pipeline")
    parser.add_argument("--cv-folds", type=int, default=DEFAULT_CV_FOLDS)
    parser.add_argument("--random-state", type=int, default=RANDOM_STATE)
    args = parser.parse_args()
    train_pipeline(cv_folds=args.cv_folds, random_state=args.random_state)


if __name__ == "__main__":
    main()

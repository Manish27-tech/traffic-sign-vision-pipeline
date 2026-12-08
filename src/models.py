"""Candidate traffic-sign classifiers with cached-feature cross-validation."""

from __future__ import annotations

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from .config import RANDOM_STATE
from .features import build_pipeline, extract_features_batch


def build_models(random_state: int = RANDOM_STATE) -> dict:
    return {
        "logistic_regression": build_pipeline(
            LogisticRegression(
                C=8.0,
                max_iter=2_000,
                class_weight="balanced",
                random_state=random_state,
            )
        ),
        "random_forest": build_pipeline(
            RandomForestClassifier(
                n_estimators=260,
                max_depth=16,
                class_weight="balanced",
                n_jobs=-1,
                random_state=random_state,
            )
        ),
        "extra_trees": build_pipeline(
            ExtraTreesClassifier(
                n_estimators=260,
                max_depth=16,
                class_weight="balanced",
                n_jobs=-1,
                random_state=random_state,
            )
        ),
        "gradient_boosting": build_pipeline(
            HistGradientBoostingClassifier(
                max_iter=180,
                learning_rate=0.09,
                max_leaf_nodes=15,
                random_state=random_state,
            )
        ),
    }


def cross_validate_models(models: dict, images, target, cv_folds: int = 3) -> dict:
    features = extract_features_batch(images)
    folds = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)
    scoring = {"accuracy": "accuracy", "macro_f1": "f1_macro"}
    results = {}
    for name, model in models.items():
        head = Pipeline(
            [
                ("scale", clone(model.named_steps["scale"])),
                ("clf", clone(model.named_steps["clf"])),
            ]
        )
        scores = cross_validate(head, features, target, cv=folds, scoring=scoring, n_jobs=-1)
        results[name] = {
            "accuracy": round(float(np.mean(scores["test_accuracy"])), 4),
            "macro_f1": round(float(np.mean(scores["test_macro_f1"])), 4),
            "macro_f1_std": round(float(np.std(scores["test_macro_f1"])), 4),
            "fit_seconds": round(float(np.mean(scores["fit_time"])), 3),
        }
    return results


def select_best_model(scores: dict, metric: str = "macro_f1") -> str:
    if not scores:
        raise ValueError("no cross-validation scores available")
    return max(scores, key=lambda name: scores[name][metric])

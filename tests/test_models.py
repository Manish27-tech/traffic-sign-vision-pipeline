from __future__ import annotations

from src.models import build_models, cross_validate_models, select_best_model


def test_four_candidates_are_registered():
    assert set(build_models()) == {
        "logistic_regression",
        "random_forest",
        "extra_trees",
        "gradient_boosting",
    }


def test_cross_validation_and_selection(sample):
    x_train, y_train, _, _ = sample
    scores = cross_validate_models(build_models(), x_train, y_train, cv_folds=2)
    assert set(scores) == set(build_models())
    assert all("macro_f1" in value for value in scores.values())
    assert select_best_model(scores) in scores


def test_empty_scores_are_rejected():
    try:
        select_best_model({})
    except ValueError as exc:
        assert "no cross-validation" in str(exc)
    else:
        raise AssertionError("expected ValueError")

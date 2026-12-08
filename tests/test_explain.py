from __future__ import annotations

from src.explain import (
    diagnostics,
    image_signal_profile,
    permutation_group_importance,
    save_feature_importance,
    save_group_importance,
)


def test_permutation_importance_is_grouped(trained_model, sample):
    _, _, x_test, y_test = sample
    groups, rows = permutation_group_importance(trained_model, x_test, y_test, n_repeats=2)
    assert {item["group"] for item in groups} == {"shape", "color", "gradient"}
    assert 0.0 <= sum(item["share"] for item in groups) <= 1.0
    assert len(rows) == 177


def test_signal_profile_and_diagnostics(trained_model, sample):
    _, _, x_test, _ = sample
    profile = image_signal_profile(trained_model, x_test[0])
    assert len(profile) == 3
    assert abs(sum(item["share"] for item in profile) - 1.0) < 0.01
    values = diagnostics(x_test[0])
    assert {"sign_area_ratio", "circularity", "dominant_color"} <= set(values)
    assert values["dominant_color"] in {"red", "yellow", "blue"}


def test_explain_figures_are_written(trained_model, sample, tmp_path):
    _, _, x_test, y_test = sample
    groups, rows = permutation_group_importance(trained_model, x_test, y_test, n_repeats=2)
    assert save_group_importance(groups, tmp_path / "groups.png").exists()
    assert save_feature_importance(rows, tmp_path / "features.csv").exists()

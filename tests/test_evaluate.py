from __future__ import annotations

from src.evaluate import (
    evaluate_model,
    save_class_metrics,
    save_confusion_matrix,
    save_cv_comparison,
)


def test_multiclass_metrics(trained_model, sample):
    _, _, x_test, y_test = sample
    metrics = evaluate_model(trained_model, x_test, y_test)
    assert 0 <= metrics["accuracy"] <= 1
    assert 0 <= metrics["macro_f1"] <= 1
    assert 0 <= metrics["top2_accuracy"] <= 1
    assert len(metrics["confusion_matrix"]) == 4
    assert {item["name"] for item in metrics["per_class"]} == {
        "stop",
        "warning",
        "speed",
        "info",
    }


def test_report_figures_are_written(trained_model, sample, tmp_path):
    _, _, x_test, y_test = sample
    metrics = evaluate_model(trained_model, x_test, y_test)
    assert save_confusion_matrix(metrics["confusion_matrix"], tmp_path / "cm.png").exists()
    assert save_class_metrics(metrics["per_class"], tmp_path / "class.png").exists()
    assert save_cv_comparison(
        {"a": {"accuracy": 0.8, "macro_f1": 0.75}},
        tmp_path / "cv.png",
    ).exists()

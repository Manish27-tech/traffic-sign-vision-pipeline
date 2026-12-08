from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression

from src.features import (
    FEATURE_GROUPS,
    FEATURE_NAMES,
    SignFeatureExtractor,
    build_pipeline,
    extract_features,
    feature_manifest,
)


def test_shape_color_and_gradient_dimensions():
    feature = extract_features(np.zeros((64, 64, 3), dtype=np.uint8))
    assert feature.shape == (177,)
    assert len(FEATURE_NAMES) == 177
    assert FEATURE_GROUPS["gradient"][1] == 177


def test_feature_extractor_batch_shape(sample):
    x_train, _, _, _ = sample
    matrix = SignFeatureExtractor().fit_transform(x_train[:12])
    assert matrix.shape == (12, 177)
    assert np.isfinite(matrix).all()


def test_pipeline_fit_predict_proba(sample):
    x_train, y_train, x_test, _ = sample
    pipeline = build_pipeline(LogisticRegression(max_iter=500))
    pipeline.fit(x_train, y_train)
    probabilities = pipeline.predict_proba(x_test[:4])
    assert probabilities.shape == (4, 4)
    assert np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5)


def test_feature_manifest_describes_groups():
    manifest = feature_manifest()
    assert manifest["feature_count"] == 177
    assert manifest["feature_groups"]["shape"] == [0, 16]
    assert manifest["hog"]["dimensions"] == 128

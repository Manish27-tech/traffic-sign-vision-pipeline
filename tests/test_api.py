from __future__ import annotations

import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from src.api import create_app


@pytest.fixture()
def client(model_file):
    return TestClient(create_app(model_file))


@pytest.fixture()
def png_bytes(sample):
    _, _, x_test, _ = sample
    buffer = io.BytesIO()
    Image.fromarray(x_test[0]).save(buffer, format="PNG")
    return buffer.getvalue()


def test_health_and_classes(client):
    health = client.get("/api/health").json()
    assert health["status"] == "ok"
    assert client.get("/api/classes").json()["classes"]["0"] == "stop"


def test_model_info_and_examples(client):
    info = client.get("/api/model").json()
    assert info["best_model"] == "logistic_regression"
    assert len(info["examples"]) >= 4
    assert client.get("/api/examples").json()["examples"]


def test_predict_base64(client, png_bytes):
    import base64

    payload = {"image_base64": base64.b64encode(png_bytes).decode("ascii")}
    response = client.post("/api/predict", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert body["sign"] in {"stop", "warning", "speed", "info"}
    assert 0 <= body["confidence"] <= 1


def test_predict_upload(client, png_bytes):
    response = client.post(
        "/api/predict/upload",
        files={"file": ("sign.png", png_bytes, "image/png")},
    )
    assert response.status_code == 200
    assert len(response.json()["top_classes"]) == 2


def test_upload_rejects_non_image_and_empty(client):
    wrong = client.post(
        "/api/predict/upload",
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )
    empty = client.post(
        "/api/predict/upload",
        files={"file": ("sign.png", b"", "image/png")},
    )
    assert wrong.status_code == 415
    assert empty.status_code == 400


def test_invalid_base64_is_rejected(client):
    response = client.post(
        "/api/predict", json={"image_base64": "bm90LWFuLWltYWdlLWF0LWFsbA=="}
    )
    assert response.status_code == 400


def test_index_page_is_served(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "ROADSIGN" in response.text.upper()

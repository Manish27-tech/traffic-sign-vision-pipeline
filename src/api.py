"""FastAPI traffic-sign recognition service."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .config import MODEL_PATH, WEB_DIR
from .predict import load_predictor
from .schemas import ImagePredictionRequest, ModelInfoResponse, PredictionResponse


def create_app(model_path: str | Path = MODEL_PATH) -> FastAPI:
    app = FastAPI(
        title="Traffic Sign Vision API",
        description="Classical computer vision recognition for stop, warning, speed and information signs.",
        version="1.0.0",
    )
    predictor = load_predictor(model_path)
    app.state.predictor = predictor

    @app.get("/api/health")
    def health() -> dict:
        return {"status": "ok", "model": predictor.best_model}

    @app.get("/api/classes")
    def classes() -> dict:
        return {"classes": predictor.class_names}

    @app.get("/api/examples")
    def examples() -> dict:
        return {"examples": predictor.examples}

    @app.get("/api/model", response_model=ModelInfoResponse)
    def model_info() -> dict:
        return predictor.info()

    @app.post("/api/predict", response_model=PredictionResponse)
    def predict(request: ImagePredictionRequest) -> dict:
        try:
            return predictor.predict_base64(request.image_base64)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Could not decode image: {exc}") from exc

    @app.post("/api/predict/upload", response_model=PredictionResponse)
    async def predict_upload(file: Annotated[UploadFile, File(...)]) -> dict:
        if file.content_type and not file.content_type.startswith("image/"):
            raise HTTPException(status_code=415, detail="Upload an image file")
        content = await file.read()
        if not content or len(content) > 8_000_000:
            raise HTTPException(status_code=400, detail="Image must be between 1 byte and 8 MB")
        try:
            return predictor.predict_bytes(content)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Could not read image: {exc}") from exc

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(WEB_DIR / "index.html")

    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")
    return app


try:
    app = create_app()
except FileNotFoundError as exc:  # pragma: no cover - fresh clone before training
    startup_error = str(exc)
    app = FastAPI(title="Traffic Sign Vision API (untrained)")
    app.state.startup_error = startup_error

    @app.get("/api/health")
    def missing_model() -> dict:
        raise HTTPException(status_code=503, detail=startup_error)

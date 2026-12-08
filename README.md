# Traffic Sign Vision Pipeline

End-to-end classical computer-vision pipeline for recognising four families of
road signs: **stop**, **warning**, **speed** and **information**. It covers
deterministic dataset generation, handcrafted colour/shape/gradient features,
four classifier candidates, stratified cross-validation, holdout evaluation,
per-image diagnostics, a FastAPI service, a browser UI, tests, CI and Docker.

The dataset is synthetic and generated offline from a fixed seed, so the repo
runs without external downloads. Metrics are near ceiling by construction: this
is a benchmark and plumbing validation, **not** a claim about real road-scene
accuracy. Replace the generator with a real sign dataset before any safety use.

![Holdout examples](docs/assets/holdout_examples.png)

## Results

Reference run with `python -m src.train --cv-folds 3` (800 train / 240 test
crops, 64 × 64 RGB, balanced 200/60 per class):

| Metric | Holdout value |
| --- | ---: |
| Accuracy | 1.0000 |
| Balanced accuracy | 1.0000 |
| Macro F1 | 1.0000 |
| Top-2 accuracy | 1.0000 |
| Macro ROC AUC (OvR) | 1.0000 |
| Log loss | 0.0021 |

Selected model: `logistic_regression` on standardised features. 3-fold CV:

| Candidate | CV accuracy | CV macro F1 | Fit seconds |
| --- | ---: | ---: | ---: |
| Logistic regression | 1.0000 | 1.0000 | 0.18 |
| Random forest | 1.0000 | 1.0000 | 1.14 |
| Extra trees | 1.0000 | 1.0000 | 0.90 |
| Gradient boosting | 0.9937 | 0.9938 | 3.64 |

Permutation importance by feature family: gradient 79.8%, shape 20.2%, colour
0.0% (colour features are constant within the saturated-paint mask, so the
classifier leans on shape and gradient structure).

> The generator deliberately separates the four families by outline (octagon,
> triangle, ring, square), dominant paint colour and internal glyph. Perfect
> scores confirm the pipeline is wired correctly; they do not generalise to
> photographed signs in rain, occlusion or motion blur.

## Pipeline

```
synthetic generator → sign mask → 177 features → StandardScaler → classifier
                                     │
                                     ├── shape: Hu moments, area, circularity,
                                     │   solidity, extent, vertices, centroid
                                     ├── colour: HSV histograms + paint fractions
                                     └── gradient: 4 × 4 × 8 HOG-style cells
```

1. `scripts/build_dataset.py` writes `data/traffic_signs.npz` deterministically.
2. `src/features.py` isolates high-saturation paint inside a border mask, then
   extracts geometry, colour and gradient descriptors.
3. `src/models.py` compares logistic regression, random forest, extra trees and
   histogram gradient boosting with stratified 3-fold CV.
4. `src/train.py` refits the best model, evaluates the holdout split, computes
   permutation importance and exports reports + `artifacts/model.joblib`.
5. `src/predict.py` returns ranked classes, confidence, signal profile and crop
   diagnostics. `src/api.py` exposes it over HTTP and serves the browser UI.

## Quickstart

```bash
python -m pip install -r requirements.txt
python scripts/build_dataset.py
python -m src.train --cv-folds 3
python -m pytest
python -m ruff check src tests scripts
```

Serve the API and UI:

```bash
python -m uvicorn src.api:app --host 127.0.0.1 --port 8000
# open http://127.0.0.1:8000
```

CLI:

```bash
python -m src info
python -m src predict path/to/sign.png
python -m src serve --port 8000
```

## API

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/health` | readiness and selected model |
| GET | `/api/classes` | class id → sign family |
| GET | `/api/model` | metrics, feature importance, examples |
| GET | `/api/examples` | pre-encoded reference crops |
| POST | `/api/predict` | JSON `{"image_base64": "..."}` |
| POST | `/api/predict/upload` | multipart image upload |

Example response (trimmed):

```json
{
  "label": 0,
  "sign": "stop",
  "confidence": 1.0,
  "probabilities": {"stop": 1.0, "warning": 0.0, "speed": 0.0, "info": 0.0},
  "top_classes": [
    {"label": 0, "sign": "stop", "probability": 1.0},
    {"label": 2, "sign": "speed", "probability": 0.0}
  ],
  "signals": [
    {"group": "gradient", "deviation": 0.41, "share": 0.62},
    {"group": "shape", "deviation": 0.22, "share": 0.33},
    {"group": "color", "deviation": 0.03, "share": 0.05}
  ],
  "diagnostics": {
    "sign_area_ratio": 0.31,
    "circularity": 0.71,
    "vertex_count": 8.0,
    "red_fraction": 0.48,
    "yellow_fraction": 0.0,
    "blue_fraction": 0.0,
    "dominant_color": "red"
  }
}
```

## Project structure

```
.
├── .github/workflows/ci.yml     lint, rebuild dataset, tests, train, readiness
├── artifacts/                   model.joblib + metadata.json (git-ignored)
├── data/traffic_signs.npz       committed deterministic dataset
├── docs/                        architecture and model card
├── reports/                     metrics, figures, importance (git-ignored)
├── scripts/                     dataset builder + readiness check
├── src/
│   ├── config.py                paths, classes, seeds
│   ├── generator.py             deterministic sign renderer
│   ├── data.py                  loading + preprocessing
│   ├── features.py              177 colour/shape/gradient features
│   ├── models.py                candidates, CV, selection
│   ├── evaluate.py              metrics + figures
│   ├── explain.py               permutation groups + diagnostics
│   ├── train.py                 orchestration
│   ├── predict.py               inference service object
│   ├── schemas.py               Pydantic contracts
│   ├── api.py                   FastAPI app + static UI
│   └── __main__.py              info / predict / serve CLI
├── tests/                       36 pytest cases
└── web/                         browser UI
```

## Notes

- Model artifacts and generated reports are intentionally git-ignored; train
  after cloning, then start the service.
- The local OpenCV build lacks `HOGDescriptor`, so HOG is implemented directly
  with Sobel gradients and per-cell orientation histograms.
- Reproducibility: dataset seed 42, model seed 42, deterministic split.
- MIT licensed. Synthetic data only; not for road-safety decisions.

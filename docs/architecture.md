# Architecture

## Data flow

```
scripts/build_dataset.py
        │  deterministic NumPy generator (seed 42)
        ▼
data/traffic_signs.npz        800 train · 240 holdout · 4 balanced classes
        │
        ▼
src/data.py                   shape/label checks, resize, RGB normalisation
        │
        ▼
src/features.py               sign mask → 177 descriptors
        │                        shape 16 · colour 33 · gradient 128
        ▼
StandardScaler → classifier     logistic / forest / extra trees / boosting
        │
        ├── 3-fold stratified CV (macro F1 selection)
        ├── holdout metrics + confusion matrix + per-class bars
        ├── permutation importance grouped by feature family
        └── artifacts/model.joblib + artifacts/metadata.json
                │
                ▼
src/predict.py                 ranked probabilities + signal profile + diagnostics
        │
        ├── FastAPI routes (src/api.py)
        └── browser UI (web/)
```

## Design choices

- **Synthetic-first.** Downloads were unreliable, so the generator builds signs
  from polygons and circles with paint colours, rotation, sensor noise, blur,
  illumination shifts and occasional occlusion. It is seeded and committed, so
  every clone reproduces the same numbers.
- **No pretrained weights.** Features are handcrafted, keeping the pipeline
  inspectable and CPU-only.
- **Masked colour.** Colour histograms are computed only over high-saturation
  paint inside a border mask. This focuses the descriptor on the sign face and
  keeps background texture from dominating.
- **Custom HOG.** The installed OpenCV wheel does not expose `HOGDescriptor`, so
  `src/features.py` computes Sobel gradients, 8 orientation bins and 4 × 4
  cells directly.
- **Cached-feature CV.** `cross_validate_models` extracts features once and
  cross-validates only scaler + classifier, avoiding redundant image work.
- **Explainability.** Permutation importance answers which feature family the
  model relies on; per-image standardised deviation answers which family looks
  unusual for the current crop.
- **Graceful untrained startup.** `src/api.py` still imports without an
  artifact and returns HTTP 503 from `/api/health` until training is run.

## Failure modes

| Symptom | Likely cause | Action |
| --- | --- | --- |
| `Dataset not found` | fresh clone without data | `python scripts/build_dataset.py` |
| `Model artifact not found` | artifact git-ignored | `python -m src.train` |
| 503 `/api/health` | service started before training | train, then restart |
| Low real-photo accuracy | domain shift from synthetic crops | retrain on real labelled signs |
| Confident wrong class | crop not centred / extreme blur | inspect diagnostics, reject low-quality crops |

from __future__ import annotations

import json

import numpy as np
import pytest
from PIL import Image

from src.__main__ import main


def test_info_prints_model_context(model_file, tmp_path, capsys):
    code = main(["info", "--model", str(model_file), "--metadata", str(tmp_path / "absent.json")])
    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    assert payload["best_model"] == "logistic_regression"


def test_info_prefers_metadata_file(model_file, tmp_path, capsys):
    metadata = tmp_path / "metadata.json"
    metadata.write_text(json.dumps({"project": "traffic-sign-vision-pipeline"}), encoding="utf-8")
    code = main(["info", "--model", str(model_file), "--metadata", str(metadata)])
    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    assert payload["project"] == "traffic-sign-vision-pipeline"


def test_predict_command_on_image(model_file, sample, tmp_path, capsys):
    _, _, x_test, _ = sample
    image_path = tmp_path / "sign.png"
    Image.fromarray(x_test[0]).save(image_path)
    code = main(["predict", str(image_path), "--model", str(model_file)])
    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    assert payload["sign"] in {"stop", "warning", "speed", "info"}


def test_predict_missing_image_raises(model_file, tmp_path):
    with pytest.raises(FileNotFoundError, match="image not found"):
        main(["predict", str(tmp_path / "absent.png"), "--model", str(model_file)])


def test_parser_requires_subcommand():
    with pytest.raises(SystemExit):
        main([])


def test_parser_type_validation():
    with pytest.raises(SystemExit):
        main(["serve", "--port", "not-a-number"])


def test_paths_are_local_to_project():
    from src.config import ROOT_DIR

    assert (ROOT_DIR / "pyproject.toml").exists()
    assert np.zeros(2).sum() == 0

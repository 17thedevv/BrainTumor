import io

import numpy as np
import pytest
import streamlit as st
import torch
from PIL import Image
from streamlit.testing.v1 import AppTest

from src.common import CLASSES, DATA, METRICS, ROOT, read_json, read_manifest
from src.inference import Predictor, decode_image, gradcam
from src.models import MODELS, build_model

APP = ROOT / "archive" / "efficientnet_demo" / "app.py"


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


def encoded(format):
    output = io.BytesIO()
    Image.new("L", (55, 43), 128).save(output, format=format)
    return output.getvalue()


def test_valid_and_invalid_upload():
    assert decode_image(encoded("JPEG")).size == (55, 43)
    assert decode_image(encoded("PNG")).mode == "RGB"
    with pytest.raises(ValueError, match="Không đọc"):
        decode_image(b"invalid")
    with pytest.raises(ValueError, match="JPEG hoặc PNG"):
        decode_image(encoded("GIF"))
    with pytest.raises(ValueError, match="10 MB"):
        decode_image(b"")


@pytest.mark.parametrize("name", MODELS)
def test_cam_model_layers(name):
    model = build_model(name).eval()
    count = len(list(model.modules()))
    probabilities, heat = gradcam(model, name, torch.rand(1, 3, 224, 224))
    assert probabilities.shape == (4,) and probabilities.sum() == pytest.approx(1)
    assert heat.shape == (224, 224) and 0 <= heat.min() <= heat.max() <= 1
    assert np.isfinite(heat).all()
    assert len(list(model.modules())) == count
    assert all(not module._forward_hooks for module in model.modules())


def test_streamlit_missing_checkpoint(monkeypatch, tmp_path):
    import src.common

    monkeypatch.setattr(src.common, "METRICS", tmp_path)
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    assert not app.exception
    assert any("Chưa có checkpoint" in warning.value for warning in app.warning)


@pytest.mark.parametrize(("payload", "message"), [
    (b"broken", "Không đọc"),
    (encoded("GIF"), "JPEG hoặc PNG"),
])
def test_streamlit_rejects_invalid_upload(monkeypatch, payload, message):
    monkeypatch.setattr(st, "file_uploader", lambda *args, **kwargs: io.BytesIO(payload))
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    assert not app.exception
    assert any(message in error.value for error in app.error)


@pytest.mark.skipif(not (METRICS / "comparison.json").exists(), reason="Evaluation not yet produced")
def test_trained_model_and_streamlit_sample():
    selected = read_json(METRICS / "selection.json")
    winner = next(row for row in selected["candidates"] if row["id"] == selected["winner"])
    demo = Predictor(ROOT / winner["checkpoint"])
    row = read_manifest(split="test")[0]
    result = demo.predict(decode_image((DATA / row["path"]).read_bytes()))
    assert len(result["probabilities"]) == len(CLASSES)
    assert result["overlay"].size == (224, 224)
    app = AppTest.from_file(str(APP), default_timeout=45).run()
    assert not app.exception
    app.radio[0].set_value("Dùng ảnh mẫu").run()
    app.selectbox[0].set_value("U thần kinh đệm").run()
    assert not app.exception and not app.error
    assert app.metric[0].label == "Nhãn dự đoán"
    assert len(app.dataframe) == 1

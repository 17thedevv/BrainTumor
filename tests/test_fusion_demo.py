from dataclasses import replace

import numpy as np
import pytest
import torch
from PIL import Image
from streamlit.testing.v1 import AppTest

from src.common import CLASSES, DATA, ROOT, read_manifest
from src.fusion_inference import FusionPredictor, locked_selection, prepare_image
from src.inference import decode_image


def test_fusion_rejects_constant_frame():
    with pytest.raises(ValueError, match="Ảnh đồng màu"):
        prepare_image(Image.new("L", (72, 72), 0), 72)


def test_locked_fusion_demo_matches_saved_validation():
    try:
        selection = locked_selection()
        rows = read_manifest(selection.svm_path.with_name(selection.svm_path.stem + "-validation.csv"))
        sample = next(row for row in rows if row["label"] == "meningioma")
        payload = (DATA / sample["path"]).read_bytes()
        if not selection.encoder_path.is_file() or not selection.svm_path.is_file():
            pytest.skip("Checkpoint chưa có trong workspace")
    except FileNotFoundError:
        pytest.skip("Bằng chứng Fusion chưa có trong workspace")

    with pytest.raises(ValueError, match="Checksum"):
        FusionPredictor(replace(selection, svm_sha256="0" * 64))

    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        result = FusionPredictor(selection).predict(decode_image(payload))
        assert result["image"].dtype == np.uint8
        assert result["image"].shape == (72, 72)
        assert CLASSES[result["prediction"]] == sample["prediction"]

        demo = AppTest.from_file(str(ROOT / "app" / "fusion.py"), default_timeout=30).run()
        demo.radio[0].set_value("Ảnh mẫu Validation").run()
        demo.selectbox[0].set_value("U màng não").run()
        assert not demo.exception and not demo.error
        assert any("Nhãn mô hình" in item.value for item in demo.markdown)
    finally:
        torch.set_num_threads(threads)

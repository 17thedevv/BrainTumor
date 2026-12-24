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
        predictor = FusionPredictor(selection)
        result = predictor.predict(decode_image(payload))
        assert result["image"].dtype == np.uint8
        assert result["image"].shape == (72, 72)
        assert CLASSES[result["prediction"]] == sample["prediction"]
        assert result["texture"].shape == (2336,) and result["embedding"].shape == (32,)
        assert result["predictions"]["fusion"] == result["prediction"]
        for branch in selection.comparisons:
            if not branch.path.is_file():
                assert branch.method not in result["predictions"]
                continue
            archived = read_manifest(branch.path.with_name(branch.path.stem + "-validation.csv"))
            expected_label = next(item["prediction"] for item in archived if item["path"] == sample["path"])
            assert CLASSES[result["predictions"][branch.method]] == expected_label
        details = predictor.svm_details(result)
        assert details["feature_count"] == 2368
        assert len(details["comparisons"]) == sum(details["votes"]) == 6
        assert details["votes"].index(max(details["votes"])) == result["prediction"]
        assert predictor.svm[-1].decision_function_shape == "ovr"
        prediction = result["prediction"]
        opponent = next(index for index in range(len(CLASSES)) if index != prediction)
        left, right = sorted((prediction, opponent))
        pair = next(row for row in details["comparisons"] if (row["left"], row["right"]) == (left, right))
        cam = predictor.gradcam(result, opponent)
        expected = pair["margin"] if prediction == left else -pair["margin"]
        assert cam["margin"] == pytest.approx(expected, abs=1e-5)
        assert cam["heat"].shape == (72, 72) and cam["overlay"].shape == (72, 72, 3)
        assert np.isfinite(cam["heat"]).all() and 0 <= cam["heat"].min() <= cam["heat"].max() <= 1
        assert all(parameter.grad is None for parameter in predictor.encoder.parameters())

        demo = AppTest.from_file(str(ROOT / "app" / "fusion.py"), default_timeout=30).run()
        demo.radio[0].set_value("Ảnh mẫu Validation").run()
        demo.selectbox[0].set_value("U màng não").run()
        assert not demo.exception and not demo.error
        assert any("fusion-comparison" in item.value and "HOG + GLCM" in item.value and "CNN embedding" in item.value
                   for item in demo.markdown)
        if (ROOT / "experiments/PATIENT-BENCHMARK-V1/test/summary.json").is_file():
            demo.toggle(key="compare_patient_models").set_value(True).run()
            assert not demo.exception and not demo.error
            assert {"ResNet18", "Fusion ResNet18", "Fusion CNN nhỏ"} <= {item.label for item in demo.metric}
            assert any("Macro F1 theo lát" in item.value.columns and "Macro F1 theo ca" in item.value.columns
                       for item in demo.dataframe)
        demo.toggle(key="show_fusion_steps").set_value(True)
        demo.toggle(key="show_fusion_cam").set_value(True).run()
        assert not demo.exception and not demo.error
        assert any(item.value == "Từng bước xử lý ảnh" for item in demo.subheader)
        assert any(item.value == "Grad-CAM của nhánh CNN" for item in demo.subheader)
        if (ROOT / "experiments/PATIENT-BENCHMARK-V1/test/summary.json").is_file():
            assert any("bệnh nhân Test" in item.value and "Figshare" in item.value for item in demo.caption)
            assert any("Macro F1 Test (ca)" in item.value.columns for item in demo.dataframe)
    finally:
        torch.set_num_threads(threads)

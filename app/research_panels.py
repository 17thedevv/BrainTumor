"""Đối chiếu ba checkpoint theo bệnh nhân từ hiện vật cục bộ."""

import numpy as np
import streamlit as st
import torch

from src.common import LABELS, ROOT, read_json, sha256
from src.data import frame, to_tensor
from src.feature_fusion import build_encoder, texture_features
from src.fusion_inference import load_svm, prepare_image
from src.inference import restore_model
from src.train import load_checkpoint


STUDY = ROOT / "experiments/PATIENT-BENCHMARK-V1"
LOCK = STUDY / "lock.json"
METHODS = {"EXP-02": "ResNet18", "FF-RESNET": "Fusion ResNet18", "FF-COMPACT": "Fusion CNN nhỏ"}
ENCODER = "validation/compact_encoder.pt"


def local_models():
    lock = read_json(LOCK)
    paths = [lock["selected"][method]["model"] for method in METHODS] + [ENCODER]
    return tuple((str(STUDY / name), lock["sha256"][name], (STUDY / name).stat().st_mtime_ns) for name in paths)


@st.cache_resource(show_spinner=False)
def load_models(files):
    resnet, fusion_resnet, fusion_compact, encoder = [(path, expected) for path, expected, _ in files]
    for path, expected in (resnet, encoder):
        if sha256(path) != expected:
            raise ValueError("Checkpoint CNN khác khóa.")
    network, config, _ = restore_model(resnet[0])
    if config["model"] != "resnet18":
        raise ValueError("Checkpoint khác kiến trúc ResNet18.")
    head = network.fc
    network.fc = torch.nn.Identity()
    saved = load_checkpoint(encoder[0])
    compact = build_encoder(saved["size"]).eval()
    compact.load_state_dict(saved["encoder"])
    return network, head, config["size"], compact, saved["size"], load_svm(*fusion_resnet), load_svm(*fusion_compact)


@torch.inference_mode()
def predict(image, models):
    network, head, size, compact, compact_size, svm_resnet, svm_compact = models
    embedding = network(to_tensor(frame(image, size)).unsqueeze(0))
    gray = prepare_image(image, compact_size)
    texture = texture_features(gray[None])
    small = compact(torch.from_numpy(gray[None, None]).float() / 255).numpy()
    return {"EXP-02": int(head(embedding).argmax()),
            "FF-RESNET": int(svm_resnet.predict(np.column_stack((texture, embedding.numpy())))[0]),
            "FF-COMPACT": int(svm_compact.predict(np.column_stack((texture, small)))[0])}


def prediction_comparison(image):
    try:
        labels = predict(image, load_models(local_models()))
    except (OSError, AttributeError, RuntimeError, ValueError, KeyError, TypeError):
        st.info("Chưa có đủ checkpoint khớp khóa của benchmark Figshare–Gazi.")
        return
    st.caption("Ba checkpoint Figshare–Gazi cùng nhận ảnh hiện tại. Kết quả ở đây tính theo một lát.")
    columns = st.columns(3)
    for column, (name, method) in zip(columns, METHODS.items(), strict=True):
        column.metric(method, LABELS[labels[name]])


def external_panel():
    study_hash = sha256(LOCK) if LOCK.is_file() else None
    definitions = (
        ("Nội bộ Figshare–Gazi", STUDY / "test/summary.json", LOCK, "lock_sha256", "test"),
        ("Ngoài nguồn V1", ROOT / "experiments/EXTERNAL-MRI-V1/test/summary.json",
         ROOT / "experiments/EXTERNAL-MRI-V1/input_lock.json", "external_lock_sha256", "test"),
        ("Ngoài nguồn V2, ngưỡng 55%", ROOT / "experiments/EXTERNAL-MRI-V2/test/summary.json",
         ROOT / "experiments/EXTERNAL-MRI-V2/input_lock.json", "lock_sha256", "results"),
        ("Ngoài nguồn V3, pilot", ROOT / "experiments/RESEARCH-GENERALIZATION-V1/external-v3/evaluation/results.json",
         ROOT / "experiments/RESEARCH-GENERALIZATION-V1/external-v3/lock.json", "lock_sha256", "models"),
    )
    display = []
    for title, report_path, lock_path, field, results in definitions:
        try:
            if study_hash is None:
                raise ValueError("Thiếu khóa benchmark.")
            report, lock = read_json(report_path), read_json(lock_path)
            if (report[field] != sha256(lock_path) or
                    (lock_path != LOCK and lock.get("study_lock_sha256", lock.get("development_lock_sha256")) != study_hash)):
                raise ValueError("Kết quả khác khóa cục bộ.")
            values = report[results]
            if results == "results":
                values = values["tighter_axial"]
            for key, model in METHODS.items():
                case, image = values[key]["patient"], values[key]["image"]
                display.append({"Tập": title, "Mô hình": model, "Ca": case["samples"], "Lát": image["samples"],
                                "Macro F1 theo ca": f"{case['macro_f1']:.2%}", "Macro F1 theo lát": f"{image['macro_f1']:.2%}"})
        except (OSError, TypeError, ValueError, KeyError):
            continue
    st.caption("Số liệu đọc từ các lượt đã khóa. Theo ca gộp các lát cùng bệnh nhân. Tập ngoài nguồn khác chuỗi chụp và cách lấy lát.")
    if display:
        st.dataframe(display, hide_index=True, use_container_width=True)
    else:
        st.info("Chưa có tệp kết quả và khóa cục bộ khớp nhau.")

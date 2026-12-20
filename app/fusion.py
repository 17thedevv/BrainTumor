import sys
from html import escape
from pathlib import Path

import streamlit as st
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.fusion_steps import processing_steps
from src.common import CLASSES, DATA, LABELS, ROOT, read_json, read_manifest, sample_rows, sha256
from src.fusion_inference import CAM_THRESHOLD, LOCK, FusionPredictor, locked_selection
from src.inference import decode_image


TEST_RESULT = ROOT / "experiments" / "FEATURE-FUSION-72-TEST" / "test_metrics.json"
TEST_MATRIX = TEST_RESULT.with_name("confusion_matrix.png")

STYLE = """
<style>
.block-container { max-width: 1100px; padding-top: 2rem; padding-bottom: 2.5rem; }
header[data-testid=stHeader] { background: transparent; }
[data-testid=stAppDeployButton] { display: none; }
[data-testid=stFileUploaderDropzone] { min-height: 5.25rem; }
[data-testid=stFileUploaderDropzoneInstructions] div > span,
[data-testid=stFileUploaderDropzone] button { font-size: 0; }
[data-testid=stFileUploaderDropzoneInstructions] div > span:first-child::after {
    content: "Kéo ảnh vào đây"; font-size: .92rem;
}
[data-testid=stFileUploaderDropzoneInstructions] div > span:last-child::after {
    content: "JPEG hoặc PNG, tối đa 10 MB"; font-size: .77rem;
}
[data-testid=stFileUploaderDropzone] button::after { content: "Chọn tệp"; font-size: .92rem; }
.fusion-hero {
    background: linear-gradient(115deg, #102f3a, #114641);
    color: #fff;
    border-radius: 16px;
    padding: 2rem 2.3rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 2rem;
}
.fusion-hero h1 { color: white; font-size: clamp(1.7rem, 3.5vw, 2.55rem); line-height: 1.13; padding: 0; }
.fusion-hero p { color: #d8efeb; margin: .55rem 0 0; font-size: 1rem; }
.fusion-model { border-left: 1px solid #6aaba2; padding-left: 1.3rem; min-width: 12rem; }
.fusion-model strong { color: #fff; font-size: 1.25rem; }
.fusion-model div { color: #add9d2; font-size: .88rem; margin-top: .2rem; }
.fusion-result {
    border-left: 4px solid #06766f;
    padding: .85rem 1.05rem;
    border-radius: 0 9px 9px 0;
    background: linear-gradient(108deg, #e8f4f2 35%, #f6fcfa 50%, #e8f4f2 65%);
    background-size: 240% 100%;
    animation: fusion-reveal .32s ease-out both, fusion-highlight .7s ease-out both;
}
.fusion-result strong { color: #102d36; font-size: 1.6rem; line-height: 1.25; }
.fusion-result span { display: block; color: #446168; font-size: .92rem; margin-top: .2rem; }
.fusion-idle { background: #edf5f5; color: #23454e; border-radius: 9px; padding: .9rem 1.05rem; }
.fusion-processing {
    background: #edf5f5;
    color: #23454e;
    border-radius: 9px;
    padding: .9rem 1.05rem;
}
.fusion-progress {
    height: 3px;
    margin-top: .65rem;
    overflow: hidden;
    border-radius: 3px;
    background: #cce1df;
}
.fusion-progress::after {
    content: "";
    display: block;
    height: 100%;
    width: 42%;
    border-radius: inherit;
    background: #06766f;
    animation: fusion-progress 1.05s ease-in-out infinite;
}
.st-key-fusion_prepared [data-testid=stImage] { animation: fusion-reveal .38s ease-out .07s both; }
@keyframes fusion-progress {
    from { transform: translateX(-100%); }
    to { transform: translateX(240%); }
}
@keyframes fusion-reveal {
    from { opacity: 0; transform: translateY(6px); }
    to { opacity: 1; transform: translateY(0); }
}
@keyframes fusion-highlight {
    from { background-position: 100% 50%; }
    to { background-position: 0 50%; }
}
@media (prefers-reduced-motion: reduce) {
    .fusion-result, .fusion-progress::after, .st-key-fusion_prepared [data-testid=stImage] {
        animation: none;
    }
}
@media (max-width: 640px) {
    .block-container { padding-top: 1.2rem; }
    .fusion-hero { padding: 1.3rem; align-items: flex-start; flex-direction: column; gap: 1rem; }
    .fusion-model { padding-left: 0; border-left: 0; }
}
</style>
"""


@st.cache_resource(show_spinner=False)
def cached_predictor(selection, file_stamps):
    torch.set_num_threads(4)
    return FusionPredictor(selection)


def validation_examples():
    try:
        return sample_rows(read_manifest(split="validation"), 1)
    except FileNotFoundError:
        return []


def read_input():
    samples = validation_examples()
    modes = ("Tải ảnh lên", "Ảnh mẫu Validation") if samples else ("Tải ảnh lên",)
    mode = st.radio("Nguồn ảnh", modes, horizontal=True, label_visibility="collapsed")
    if mode == "Tải ảnh lên":
        upload = st.file_uploader("Chọn ảnh MRI", type=["png", "jpg", "jpeg"], key="fusion_upload")
        st.caption("Ảnh được xử lý trong bộ nhớ.")
        return (upload.getvalue(), None) if upload is not None else (None, None)

    labels = {LABELS[int(row["label_id"])]: row for row in samples}
    choice = st.selectbox("Chọn ảnh mẫu theo nhãn gốc", list(labels), index=None, placeholder="Chọn một lớp")
    if choice is None:
        return None, None
    try:
        return (DATA / labels[choice]["path"]).read_bytes(), choice
    except OSError:
        st.error("Tệp ảnh mẫu chưa có trên máy. Bạn có thể tải ảnh của mình lên.")
        return None, None


def gradcam_panel(result, predictor):
    target = result["prediction"]
    votes = predictor.svm_details(result)["votes"]
    opponents = sorted((index for index in range(len(CLASSES)) if index != target), key=lambda index: -votes[index])
    with st.container(border=True, key="fusion_gradcam"):
        st.subheader("Grad-CAM của nhánh CNN")
        st.caption("Bản đồ cho thấy vùng ảnh ảnh hưởng đến điểm SVM qua CNN. Xác định đường biên khối u cần mô hình phân đoạn.")
        opponent = st.selectbox(
            "Lớp đối chiếu", opponents, format_func=lambda index: f"{LABELS[index]} ({CLASSES[index]})",
            key="fusion_cam_opponent",
        )
        cam = predictor.gradcam(result, opponent)
        st.write(f"So sánh **{LABELS[target]}** với **{LABELS[opponent]}**. Điểm theo hướng lớp dự đoán là {cam['margin']:+.3f}.")
        original, explanation = st.columns(2)
        with original:
            st.image(result["image"], clamp=True, width=260, caption="Ảnh xám đưa vào mô hình")
        with explanation:
            st.image(cam["overlay"], width=260, output_format="PNG", caption="Bản đồ Grad-CAM chồng lên ảnh xám")
        if cam["has_region"]:
            st.caption(f"Viền xanh bao vùng đạt từ {CAM_THRESHOLD:.0%} mức ảnh hưởng cao nhất trên ảnh này.")
        else:
            st.info("Ảnh này chưa có vùng đạt ngưỡng hiển thị cho cặp lớp đã chọn.")


def prediction_panel(selection):
    left, right = st.columns((1, 1), gap="large")
    image = None
    with left:
        st.subheader("Ảnh đầu vào")
        payload, reference = read_input()
        if payload is not None:
            try:
                image = decode_image(payload)
            except ValueError as error:
                st.error(str(error))
            else:
                st.image(image, caption="Ảnh gốc", width=300)

    with right:
        st.subheader("Kết quả phân loại")
        if selection is None:
            st.error("Chưa nạp được mô hình đã khóa. Kiểm tra hai tệp checkpoint cục bộ và tệp cấu hình.")
            return
        if image is None:
            st.markdown(
                '<div class="fusion-idle">Tải ảnh hoặc chọn ảnh mẫu để xem nhãn dự đoán.</div>',
                unsafe_allow_html=True,
            )
            return
        status = st.empty()
        status.markdown(
            '<div class="fusion-processing" role="status">Đang trích đặc trưng và phân loại…'
            '<div class="fusion-progress" aria-hidden="true"></div></div>',
            unsafe_allow_html=True,
        )
        try:
            stamps = tuple((path.stat().st_mtime_ns, path.stat().st_size)
                           for path in (selection.encoder_path, selection.svm_path))
            predictor = cached_predictor(selection, stamps)
        except (OSError, RuntimeError, ValueError, KeyError, AttributeError):
            status.error("Không nạp được encoder hoặc SVM. Kiểm tra checkpoint và checksum đã khóa.")
            return
        try:
            result = predictor.predict(image)
        except ValueError as error:
            status.error(str(error))
            return

        index = result["prediction"]
        status.markdown(
            f'<div class="fusion-result" role="status"><strong>{LABELS[index]}</strong>'
            f'<span>Nhãn mô hình · {CLASSES[index]}</span></div>', unsafe_allow_html=True,
        )
        if reference is not None:
            st.caption(f"Nhãn gốc của ảnh mẫu · {reference}")
        with st.container(key="fusion_prepared"):
            st.image(
                result["image"], width=192, clamp=True,
                caption=f"Ảnh xám đưa vào mô hình · {selection.size} × {selection.size} px",
            )

    show_steps = st.toggle("Xem từng bước xử lý ảnh", key="show_fusion_steps")
    show_cam = st.toggle("Xem Grad-CAM và viền vùng ảnh hưởng", key="show_fusion_cam")
    if show_cam:
        gradcam_panel(result, predictor)
    if show_steps:
        processing_steps(result, predictor)


def evaluation_panel(selection):
    if selection is None or not TEST_RESULT.exists():
        st.info("Cần kết quả Test đã lưu để hiển thị chỉ số.")
        return
    try:
        result = read_json(TEST_RESULT)
        if result["checkpoint"] != selection.name or result["selection_sha256"] != sha256(LOCK):
            raise ValueError("Kết quả đánh giá thuộc một khóa khác.")
        st.caption(f"Kết quả đã lưu của {selection.name} trên {result['test_images']:,} ảnh Test.".replace(",", "."))
        accuracy, macro_f1 = st.columns(2)
        accuracy.metric("Accuracy Test", f"{result['accuracy']:.2%}".replace(".", ","))
        macro_f1.metric("Macro F1 Test", f"{result['macro_f1']:.2%}".replace(".", ","))
        rows = [{
            "Lớp": label,
            "Precision": f"{result['per_class'][label]['precision']:.2%}".replace(".", ","),
            "Recall": f"{result['per_class'][label]['recall']:.2%}".replace(".", ","),
            "F1": f"{result['per_class'][label]['f1-score']:.2%}".replace(".", ","),
        } for label in CLASSES]
        st.dataframe(rows, hide_index=True, use_container_width=True)
        if TEST_MATRIX.exists():
            st.image(str(TEST_MATRIX), width=560, caption="Hàng là nhãn gốc, cột là nhãn mô hình.")
    except (OSError, KeyError, ValueError):
        st.info("Không đọc được kết quả Test khớp với checkpoint này.")


def main():
    st.set_page_config(page_title="Phân loại ảnh MRI bằng Feature Fusion", layout="wide")
    st.markdown(STYLE, unsafe_allow_html=True)
    try:
        selection = locked_selection()
    except (OSError, KeyError, ValueError):
        selection = None
    model_detail = f"{selection.size} × {selection.size} px · {escape(selection.name)}" if selection else ""
    st.markdown(
        '<div class="fusion-hero"><div><h1>Phân loại ảnh MRI não</h1>'
        '<p>HOG + GLCM kết hợp đặc trưng CNN, phân loại bằng SVM.</p></div>'
        '<div class="fusion-model"><strong>Feature Fusion</strong>'
        f'<div>{model_detail}</div></div></div>',
        unsafe_allow_html=True,
    )
    st.caption("Demo học tập và nghiên cứu. Dự đoán trên ảnh không thay thế chẩn đoán của bác sĩ.")
    prediction, evaluation = st.tabs(["Phân loại ảnh", "Kết quả Test"])
    with prediction:
        prediction_panel(selection)
    with evaluation:
        evaluation_panel(selection)


if __name__ == "__main__":
    main()

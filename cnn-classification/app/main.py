import sys
from pathlib import Path

import streamlit as st
import torch

# Streamlit adds the script directory to sys.path when started as a file.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common import DATA, FIGURES, LABELS, METRICS, ROOT, read_json, read_manifest, sample_rows
from src.inference import Predictor, decode_image

NAMES = {"custom_cnn": "Custom CNN", "resnet18": "ResNet18", "efficientnet_b0": "EfficientNet-B0"}
NOTICE = "Ứng dụng phục vụ mục đích nghiên cứu và học tập, không thay thế chẩn đoán của bác sĩ."


@st.cache_resource(show_spinner=False)
def cached_predictor(checkpoint, modification_time):
    torch.set_num_threads(4)
    return Predictor(checkpoint)


def examples():
    try:
        return sample_rows(read_manifest(split="test"), 1)
    except FileNotFoundError:
        return []


def show_results():
    path = METRICS / "comparison.json"
    if not path.exists():
        st.info("Chưa có kết quả đánh giá cho bộ checkpoint này.")
        return
    comparison = read_json(path)
    models = comparison["models"]
    st.caption(f"Kết quả trên cùng {models[0]['test_images']:,} ảnh test sau kiểm tra trùng lặp.")
    st.dataframe(
        [{
            "Mô hình": row["architecture"],
            "Accuracy": f'{row["accuracy"]:.2%}',
            "Macro F1": f'{row["macro_f1"]:.2%}',
            "Precision macro": f'{row["macro_precision"]:.2%}',
            "Recall macro": f'{row["macro_recall"]:.2%}',
            "CPU p50 (ms)": round(row["cpu_forward"]["median_ms"], 2),
        } for row in models],
        hide_index=True,
        use_container_width=True,
    )
    winner = comparison["winner_from_validation"]
    matrix = FIGURES / f"{winner}_confusion.png"
    if matrix.exists():
        st.image(str(matrix), caption="Ma trận nhầm lẫn của mô hình được chọn trên validation.", width=520)
    st.caption("Bộ dữ liệu không cung cấp mã bệnh nhân. Kết quả được tính theo ảnh.")


def checkpoint_info():
    selection_path = METRICS / "selection.json"
    if not selection_path.exists():
        return None
    selection = read_json(selection_path)
    chosen = next(item for item in selection["candidates"] if item["id"] == selection["winner"])
    return ROOT / chosen["checkpoint"], chosen


def prediction_panel():
    left, right = st.columns((1.0, 1.15), gap="large")
    payload = None
    with left:
        st.subheader("Ảnh đầu vào")
        samples = examples()
        modes = ["Tải ảnh lên", "Dùng ảnh mẫu"] if samples else ["Tải ảnh lên"]
        mode = st.radio("Nguồn ảnh", modes, horizontal=True, label_visibility="collapsed")
        if mode == "Tải ảnh lên":
            uploaded = st.file_uploader("Chọn ảnh JPEG hoặc PNG", type=["jpg", "jpeg", "png"],
                                        key="mri_upload")
            if uploaded is not None:
                payload = uploaded.getvalue()
        else:
            names = [LABELS[int(row["label_id"])] for row in samples]
            selected = st.selectbox("Nhãn gốc của ảnh mẫu", names, index=None, placeholder="Chọn một ảnh mẫu")
            if selected:
                try:
                    payload = (DATA / samples[names.index(selected)]["path"]).read_bytes()
                except OSError:
                    st.error("Không tìm thấy tệp ảnh mẫu.")
        if payload is None:
            st.caption("Định dạng JPEG hoặc PNG. Dung lượng tối đa 10 MB.")
        else:
            try:
                image = decode_image(payload)
            except ValueError as error:
                st.error(str(error))
                payload = None
            else:
                st.image(image, caption="Ảnh đầu vào", width=420)
    with right:
        st.subheader("Kết quả dự đoán")
        selection = checkpoint_info()
        if selection is None or not selection[0].exists():
            st.warning("Chưa có checkpoint đã chọn. Hãy hoàn thành huấn luyện và chạy scripts.freeze.")
            return
        checkpoint, chosen = selection
        st.caption(f'{NAMES[chosen["config"]["model"]]} · {chosen["id"]} · epoch {chosen["best_epoch"]} · CPU')
        with st.expander("Thông tin mô hình"):
            st.write(f'Ảnh đầu vào {chosen["config"]["size"]} × {chosen["config"]["size"]} px.')
            st.write(f'Macro F1 validation tại checkpoint được chọn là {chosen["validation"]["macro_f1"]:.2%}.')
        if payload is None:
            st.info("Thêm một ảnh để xem dự đoán và Grad-CAM.")
            return
        with st.spinner("Đang phân tích ảnh…"):
            try:
                predictor = cached_predictor(str(checkpoint), checkpoint.stat().st_mtime_ns)
                output = predictor.predict(image)
            except (OSError, RuntimeError, ValueError, KeyError):
                st.error("Không đọc được checkpoint. Kiểm tra tệp mô hình và cấu hình.")
                return
        st.metric("Nhãn dự đoán", LABELS[output["prediction"]])
        for label, probability in zip(LABELS, output["probabilities"], strict=True):
            st.progress(float(probability), text=f"{label}  ·  {probability:.1%}")
        st.caption("Điểm softmax của mô hình trên bốn lớp.")
        st.markdown("#### Grad-CAM")
        st.image(output["overlay"], caption="Bản đồ nhiệt chồng lên ảnh đã định khung.", width=360)
        with st.expander("Xem riêng bản đồ nhiệt"):
            st.image(output["heatmap"], clamp=True, caption="Cường độ ảnh hưởng tương đối.", width=300)
        st.caption("Vùng sáng ảnh hưởng đến quyết định của mô hình. Không dùng bản đồ này để khoanh vùng u.")


def main():
    st.set_page_config(page_title="Phân loại MRI não", page_icon="🧠", layout="wide")
    st.markdown(
        "<style>.block-container{max-width:1160px;padding-top:2.5rem}"
        "[data-testid=stMetricValue]{font-size:1.68rem}</style>", unsafe_allow_html=True,
    )
    st.title("Phân loại u não từ MRI")
    st.info(NOTICE)
    predict, results = st.tabs(["Dự đoán", "Kết quả thực nghiệm"])
    with predict:
        prediction_panel()
    with results:
        show_results()


if __name__ == "__main__":
    main()

"""Hiển thị từng bước xử lý của ảnh vừa được phân loại."""

import altair as alt
import streamlit as st

from src.common import CLASSES, LABELS
from src.fusion_inference import (
    GLCM_ANGLES, GLCM_DISTANCES, GLCM_FEATURES, GLCM_PROPERTIES, GLCM_SHAPE, glcm_preview, hog_preview,
)


STEPS = ("Ảnh xám", "HOG", "GLCM", "CNN", "SVM")


def show_gray(result):
    gray = result["image"]
    left, right = st.columns((1, 1.25))
    with left:
        st.image(gray, width=240, clamp=True, caption="Ma trận mức xám của ảnh đang demo")
    with right:
        st.markdown(f"**{gray.shape[1]} × {gray.shape[0]} px**")
        st.write("Web giữ tỷ lệ ảnh, đệm viền đen nếu cần, chuyển sang ảnh xám rồi co giãn độ sáng về khoảng 0–255.")
        st.caption("HOG, GLCM và CNN cùng nhận ảnh ở bước này.")


def show_hog(result):
    left, right = st.columns((1, 1.25))
    with left:
        st.image(hog_preview(result["image"]), width=240, clamp=True, caption="Hình minh họa HOG trên ảnh hiện tại")
    with right:
        count = result["texture"].size - GLCM_FEATURES
        st.markdown(f"**{count:,} đặc trưng HOG**".replace(",", "."))
        st.write("HOG đo hướng thay đổi sáng tối trong từng ô 8 × 8 px. Nét sáng trên hình biểu diễn hướng cạnh tương ứng với gradient mạnh trong ô.")
        st.caption("9 hướng gradient mỗi ô. Gom và chuẩn hóa theo các khối 2 × 2 ô.")


def show_glcm(result):
    st.write("GLCM đếm các cặp mức xám ở một khoảng cách và hướng. Ảnh được gom từ 256 mức sáng thành 16 mức trước khi đếm.")
    left, right = st.columns(2)
    with left:
        distance = st.selectbox("Khoảng cách", GLCM_DISTANCES, format_func=lambda d: f"{d} px")
    with right:
        angle = st.selectbox("Góc", GLCM_ANGLES, format_func=lambda a: f"{a}°")

    matrix = glcm_preview(result["image"], distance, angle)
    cells = [{"start": i, "neighbor": j, "frequency": float(value)}
             for i, row in enumerate(matrix) for j, value in enumerate(row)]
    heatmap = alt.Chart(alt.Data(values=cells)).mark_rect().encode(
        x=alt.X("neighbor:O", title="Mức xám pixel bên cạnh", sort="ascending"),
        y=alt.Y("start:O", title="Mức xám pixel đang xét", sort="ascending"),
        color=alt.Color("frequency:Q", title="Tần suất", scale=alt.Scale(scheme="tealblues")),
        tooltip=[
            alt.Tooltip("start:O", title="Mức xám gốc"),
            alt.Tooltip("neighbor:O", title="Mức xám bên cạnh"),
            alt.Tooltip("frequency:Q", title="Tần suất", format=".4f"),
        ],
    ).properties(height=305)

    left, right = st.columns((1.4, 1))
    with left:
        st.altair_chart(heatmap, use_container_width=True, theme=None)
    with right:
        features = result["texture"][-GLCM_FEATURES:].reshape(GLCM_SHAPE)
        values = features[:, GLCM_DISTANCES.index(distance), GLCM_ANGLES.index(angle)]
        st.markdown("**Bốn số từ ma trận đang xem**")
        st.dataframe(
            [{"Đặc trưng": name, "Giá trị": float(value)}
             for name, value in zip(GLCM_PROPERTIES, values, strict=True)],
            column_config={"Giá trị": st.column_config.NumberColumn(format="%.4f")},
            hide_index=True, use_container_width=True,
        )
        st.caption("2 khoảng cách × 4 góc × 4 đặc trưng = 32 số GLCM đưa vào SVM.")


def show_cnn(result, predictor):
    import torch

    features = result["embedding"]
    st.write("CNN đã học bộ lọc từ Train. Với ảnh này, encoder trả một vectơ gồm 32 số, lấy ở tầng trước đầu phân loại của CNN.")
    with st.expander("Bản đồ kích hoạt sau lớp tích chập cuối"):
        image = torch.as_tensor(result["image"], dtype=torch.float32)[None, None] / 255
        with torch.inference_mode():
            maps = predictor.encoder[:5](image)[0, :4]
            previews = (maps / maps.amax(dim=(1, 2), keepdim=True).clamp_min(1e-6)).numpy()
        st.image([panel for panel in previews], caption=[f"Kênh {i}" for i in range(1, 5)], width=125, clamp=True)
        st.caption("Mỗi kênh được co giãn riêng để xem hình dạng kích hoạt. Grad-CAM dùng gradient và được hiển thị ở mục riêng.")
    data = [{"dimension": i, "activation": float(value)} for i, value in enumerate(features, start=1)]
    chart = alt.Chart(alt.Data(values=data)).mark_bar(color="#06766f").encode(
        x=alt.X("dimension:O", title="Chiều embedding", sort="ascending",
                axis=alt.Axis(labelAngle=0, values=[1, 4, 8, 12, 16, 20, 24, 28, 32])),
        y=alt.Y("activation:Q", title="Giá trị đầu ra"),
        tooltip=[
            alt.Tooltip("dimension:O", title="Chiều"),
            alt.Tooltip("activation:Q", title="Giá trị", format=".4f"),
        ],
    ).properties(height=245)
    st.altair_chart(chart, use_container_width=True, theme=None)
    st.caption("Mỗi cột là một chiều đặc trưng mà SVM nhận cùng với HOG và GLCM.")


def show_svm(result, predictor):
    details = predictor.svm_details(result)
    count = f"{details['feature_count']:,}".replace(",", ".")
    st.write(
        f"SVM nhận {count} số sau khi nối HOG, GLCM và CNN. "
        "StandardScaler chuẩn hóa từng cột theo thống kê đã học từ Train."
    )
    contrast = details["contrast"]
    with st.expander("Ví dụ chuẩn hóa một cột GLCM"):
        st.write(
            f"Contrast tại 1 px, 0° của ảnh này là {contrast['raw']:.4f}. "
            f"Lấy ({contrast['raw']:.4f} − {contrast['mean']:.4f}) ÷ {contrast['scale']:.4f} "
            f"cho giá trị {contrast['scaled']:.4f} mà SVM nhận."
        )

    votes = details["votes"]
    prediction = result["prediction"]
    st.success(f"**{LABELS[prediction]}** ({CLASSES[prediction]}) nhận {votes[prediction]} phiếu và được chọn.")
    if votes.count(votes[prediction]) > 1:
        st.caption("Khi cùng số phiếu cao nhất, bộ phân loại chọn lớp đứng trước theo thứ tự nhãn huấn luyện.")
    st.write("Bốn lớp tạo sáu cặp so sánh. Trong một cặp, điểm dương bỏ phiếu cho lớp A, điểm bằng 0 hoặc âm bỏ phiếu cho lớp B.")
    st.dataframe(
        [{"Lớp A": CLASSES[row["left"]], "Lớp B": CLASSES[row["right"]],
          "Điểm phân cách": row["margin"], "Phiếu cho": CLASSES[row["winner"]]}
         for row in details["comparisons"]],
        column_config={"Điểm phân cách": st.column_config.NumberColumn(format="%+.4f")},
        hide_index=True, use_container_width=True,
    )
    st.caption("Tổng phiếu: " + ", ".join(f"{name} {count}" for name, count in zip(CLASSES, votes, strict=True)) +
               ". Điểm trong bảng là điểm phân cách của từng cặp lớp.")


def processing_steps(result, predictor):
    with st.container(border=True, key="fusion_steps"):
        st.subheader("Từng bước xử lý ảnh")
        st.caption("Ảnh xám cấp chung cho HOG, GLCM và CNN. SVM nhận ba nhóm số đã ghép và chuẩn hóa.")
        step = st.segmented_control(
            "Bước xử lý", STEPS, default=STEPS[0], key="fusion_step",
            label_visibility="collapsed", width="stretch",
        ) or STEPS[0]
        renderers = {
            STEPS[0]: show_gray, STEPS[1]: show_hog, STEPS[2]: show_glcm,
            STEPS[3]: lambda output: show_cnn(output, predictor), STEPS[4]: lambda output: show_svm(output, predictor),
        }
        renderers[step](result)

# Lộ trình

| Phase | Trạng thái | Bằng chứng cần có |
|---|---|---|
| 0. Khởi tạo | COMPLETED | `reports/metrics/environment.json`, phép nhân ma trận CUDA, `uv pip check` |
| 1. Dataset | COMPLETED | `dataset_audit.json`, `dataset.png`, manifest cùng hash khi chạy lại |
| 2. Data pipeline | COMPLETED | Batch Windows hai worker, `preprocessing.png`, `tests/test_data.py` |
| 3. Training | COMPLETED | `smoke.json`, ba forward/backward CUDA, overfit và resume |
| 4. Thực nghiệm | IN_PROGRESS | Ba lượt huấn luyện tại `experiments/`, sau đó khóa lựa chọn từ validation |
| 5. Đánh giá | NOT_STARTED | Chỉ số kiểm thử, biểu đồ, phân tích lỗi |
| 6. Grad-CAM | NOT_STARTED | Ví dụ dự đoán đúng và sai |
| 7. Demo | NOT_STARTED | Streamlit CPU và kiểm thử tình huống lỗi |
| 8. Bàn giao | NOT_STARTED | Báo cáo, README và hướng dẫn bảo vệ |

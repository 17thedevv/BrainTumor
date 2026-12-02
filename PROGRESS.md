# Tiến độ

- Windows build 26200, Python 3.13.3, PyTorch 2.7.1 CUDA 12.6. GPU RTX 3050 Laptop 4.096 MiB, driver 610.88, CPU i5-12450H, RAM 16 GB. Phép nhân ma trận trên CUDA trả về đúng kết quả. `uv pip check` đạt.
- 7.023 ảnh Kaggle phiên bản 1. Sau audit, Train 3.833 ảnh, Validation 676 ảnh, Test 1.185 ảnh. Manifest SHA-256 `c8ec92eba7957819ef163f9ad8b73e72ac0a14fd1a666e4284ba26b2061f170c`. Không có mã bệnh nhân.
- Batch thực trên hai worker Windows có shape `(8, 3, 224, 224)`. Hình minh họa nằm tại `reports/figures/preprocessing.png`.
- Forward/backward CUDA đạt cho ba mô hình. Custom CNN resume từ epoch 2 và đạt 16/16 ảnh trong phép thử học thuộc. Loss train giảm từ 1,3185 xuống 0,2424 sau 24 epoch. Các giá trị ở mốc này thuộc smoke test.
- Ba thực nghiệm chính đã hoàn tất. Checkpoint tốt nhất của mỗi mô hình còn ở `experiments/EXP-*/checkpoints/best.pt`. Lựa chọn EfficientNet-B0 được đóng băng theo macro F1 Validation 97,54% ở epoch 8. SHA-256 nằm trong `reports/metrics/selection.json`.
- Đã đánh giá cùng 1.185 ảnh Test, lưu chỉ số, dự đoán, ma trận nhầm lẫn, đường cong học và Grad-CAM. Accuracy Test lần lượt là 75,78%, 94,77% và 92,91%. Sai số và giới hạn được phân tích trong `docs/RESEARCH_REPORT.md`.
- Demo CPU đã chạy tại 127.0.0.1:8501. Trình duyệt hiển thị nhãn, bốn điểm softmax và Grad-CAM cho ảnh mẫu và ảnh Kaggle tải lên qua bộ chọn tệp. Bảng Test và ma trận cũng đã hiển thị. Hai tham số giao diện không khả dụng ở Streamlit 1.48.1 đã được sửa theo API của phiên bản ghim.
- 14 kiểm thử đã qua, gồm ảnh lỗi, định dạng sai, checkpoint thiếu, suy luận CPU, giảm batch khi giả lập CUDA OOM và đối chiếu lại Accuracy, Macro F1 và ma trận từ CSV dự đoán. SHA-256 của 5.694 ảnh trong manifest đều khớp dữ liệu thô.
- Các phép bổ sung chỉ dùng Validation đã xong. Macro F1 Validation là 97,683% khi tắt augmentation trên ResNet18, 90,088% khi đóng băng backbone và 97,493% khi dùng EfficientNet-B0 seed 43. Có log và checkpoint ở `experiments/AUG-OFF/`, `experiments/BACKBONE-FROZEN/` và `experiments/SEED-43/`.
- Hoàn tất Phase 0–8. Artifact lựa chọn và đánh giá ở `reports/metrics/selection.json`, `comparison.json` và `optional_validation.json`. Demo và lệnh tái lập được ghi trong [README.md](README.md). Giới hạn dataset thiếu ID bệnh nhân được công bố trong [báo cáo](docs/RESEARCH_REPORT.md).
- Đang chạy sáu cấu hình siêu tham số đã định trước. Để tiếp tục, chạy `.venv/Scripts/python.exe -X utf8 -m scripts.tune --device cuda --workers 2`. Checkpoint và log ở `experiments/TUNE-*/`.

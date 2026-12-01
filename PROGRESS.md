# Tiến độ

- Windows build 26200, Python 3.13.3, PyTorch 2.7.1 CUDA 12.6. GPU RTX 3050 Laptop 4.096 MiB, driver 610.88, CPU i5-12450H, RAM 16 GB. Phép nhân ma trận trên CUDA trả về đúng kết quả. `uv pip check` đạt.
- 7.023 ảnh Kaggle phiên bản 1. Sau audit, Train 3.833 ảnh, Validation 676 ảnh, Test 1.185 ảnh. Manifest SHA-256 `c8ec92eba7957819ef163f9ad8b73e72ac0a14fd1a666e4284ba26b2061f170c`. Không có mã bệnh nhân.
- Batch thực trên hai worker Windows có shape `(8, 3, 224, 224)`. Hình minh họa nằm tại `reports/figures/preprocessing.png`.
- Forward/backward CUDA đạt cho ba mô hình. Custom CNN resume từ epoch 2 và đạt 16/16 ảnh trong phép thử học thuộc. Loss train giảm từ 1,3185 xuống 0,2424 sau 24 epoch. Các giá trị ở mốc này thuộc smoke test.
- Đang thực hiện Phase 4. Dùng `.venv/Scripts/python.exe -X utf8 -m scripts.experiments --device cuda --workers 2` để tiếp tục từ `experiments/EXP-*/checkpoints/last.pt`. Log nằm ở `experiments/EXP-*/train.log`.

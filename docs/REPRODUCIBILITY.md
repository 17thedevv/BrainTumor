# Tái lập thực nghiệm MRI

## Cài môi trường

Môi trường đã kiểm chứng dùng Python 3.13.3, `uv` và PowerShell trên Windows. Để huấn luyện GPU NVIDIA dùng wheel CUDA 12.6. Để cài máy chỉ có CPU, thay `cu126` bằng `cpu` trong URL của PyTorch.

```powershell
uv venv --python 3.13 .venv
uv pip install --python .venv/Scripts/python.exe torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
.venv/Scripts/python.exe -X utf8 -m scripts.environment
```

## Chuẩn bị checkpoint cho demo chính

Để chạy đúng `FF-IMG72-4121-S44` từ một bản clone mới, cần sao chép thư mục `run/` đã bàn giao vào đường dẫn chứa `validation_report` trong khóa lựa chọn. Thư mục này chứa `validation.json`, encoder `.pt` và pipeline Fusion `.joblib`. Demo kiểm tra mã SHA-256 khi nạp. Một lượt huấn luyện mới tạo artifact và đường dẫn của lượt mới. [Khóa lựa chọn Feature Fusion](../configs/feature_fusion_test_lock.json)

Để dùng ảnh mẫu Validation, đặt dữ liệu MRI v1 tại `data/raw/mri-v1/` và manifest tại `data/manifests/split.csv`. Tab **Test theo ảnh** đọc `experiments/FEATURE-FUSION-72-TEST/test_metrics.json` và `confusion_matrix.png`. Tab **Test theo bệnh nhân** đọc khóa và báo cáo Test cục bộ của lượt Figshare + Gazi. [Chạy lại benchmark tách theo bệnh nhân](PATIENT_BENCHMARK.md)

## Gói demo bảo vệ

Tạo `reports/metrics/research_demo/BrainTumor-demo.zip` từ checkout đang có đầy đủ checkpoint và khóa cục bộ. Khi giải nén, `HUONG_DAN.md` hướng dẫn cài bản CPU và chạy Streamlit. `SHA256SUMS.txt` ghi mã băm từng tệp. Gói có checkpoint, cấu hình và chỉ số tổng hợp. Ảnh mẫu Validation yêu cầu dataset cục bộ riêng. Có thể dùng ảnh JPEG/PNG có sẵn để chạy ba checkpoint trên cùng lát.

```powershell
.venv/Scripts/python.exe -X utf8 -m scripts.package_research_demo
Get-FileHash reports/metrics/research_demo/BrainTumor-demo.zip -Algorithm SHA256
```

## Tái lập kiểm toán nghiên cứu

Chuẩn bị khóa, manifest và checkpoint Figshare–Gazi, kết quả đối chứng HOG/GLCM, chỉ số benchmark đã khóa và 10 volume Gazi Validation. Các script so mã băm trước và sau để bảo toàn 52 hiện vật Test. Dùng bản sao workspace với các thư mục đầu ra của lượt nghiên cứu còn trống. Mỗi lệnh tạo hiện vật mới ngoài Git.

```powershell
uv pip install --python .venv/Scripts/python.exe h5py==3.16.0 nibabel==5.3.2 remotezip==0.12.6
.venv/Scripts/python.exe -X utf8 -u -m scripts.research_generalization
.venv/Scripts/python.exe -X utf8 -u -m scripts.research_controlled
.venv/Scripts/python.exe -X utf8 -u -m scripts.research_fusion
```

Pilot V3 cần truy cập OpenNeuro và Figshare cùng dữ liệu ảnh của các cohort trước để rà trùng. `acquire` lưu chỉ mục ca và volume kiểm tra checksum. `prepare` trích lát 55%, ghi kết quả rà trùng, manifest và khóa. `evaluate` xác minh khóa, sau đó tạo kết quả một lượt cho ba checkpoint. Đối chiếu nguồn, bộ lọc ca và giới hạn trong hồ sơ kiểm toán. [Kiểm toán nghiên cứu](RESEARCH_AUDIT.md)

```powershell
.venv/Scripts/python.exe -X utf8 -u -m scripts.research_external acquire
.venv/Scripts/python.exe -X utf8 -u -m scripts.research_external prepare
.venv/Scripts/python.exe -X utf8 -u -m scripts.research_external evaluate
```

## Tái lập ba mô hình CNN

Chạy theo thứ tự trên một checkout mới. Bước tải ghi nhận nguồn và kiểm tra SHA-256 của ZIP. Có thể dùng `--archive đường-dẫn.zip` nếu đã có đúng ZIP phiên bản 1 từ Kaggle.

```powershell
.venv/Scripts/python.exe -X utf8 -m scripts.download
.venv/Scripts/python.exe -X utf8 -m src.audit
.venv/Scripts/python.exe -X utf8 -m scripts.preprocessing
.venv/Scripts/python.exe -X utf8 -m scripts.smoke
.venv/Scripts/python.exe -X utf8 -m scripts.experiments --device cuda --workers 2
.venv/Scripts/python.exe -X utf8 -m scripts.freeze
.venv/Scripts/python.exe -X utf8 -m scripts.evaluate
.venv/Scripts/python.exe -X utf8 -m scripts.explain
.venv/Scripts/python.exe -X utf8 -m pytest -q
```

Có thể dùng `--device cpu --workers 0` khi huấn luyện trên CPU. Để tiếp tục lượt đang chạy, chạy lại `scripts.experiments` với cùng manifest và cấu hình. Mỗi lượt khôi phục từ `experiments/EXP-*/checkpoints/last.pt` và giữ checkpoint validation tốt nhất ở `best.pt`. Để tái lập từ đầu sau khi có kết quả, dùng checkout mới để giữ nguyên artifact hiện tại. Chạy `scripts.optional_experiments --device cuda --workers 2` để thực hiện các nghiên cứu bổ sung dùng riêng Validation.

Sau lượt chính và bước khóa lựa chọn, chạy `.venv/Scripts/python.exe -X utf8 -m scripts.tune --device cuda --workers 2` để tái lập sáu lượt thử siêu tham số trên Validation. Lệnh tiếp tục từ checkpoint khi bị gián đoạn. Kết quả và đường dẫn checkpoint được ghi tại `reports/metrics/hyperparameter_tuning.json`.

## Huấn luyện Feature Fusion bằng Jupyter

[Tài liệu học từ đầu về MRI Feature Fusion](HOC_TU_DAU_MRI_FEATURE_FUSION.md) giải thích từng bước từ chia dữ liệu, tính tay HOG và GLCM đến checkpoint đã khóa.

Cài thêm thư viện notebook vào môi trường `.venv` đã có PyTorch và các gói của dự án. Chạy từ thư mục gốc.

```powershell
uv pip install --python .venv/Scripts/python.exe -r notebooks/requirements.txt
.venv/Scripts/python.exe -m jupyterlab notebooks/feature_fusion.ipynb
```

Chọn kernel Python của `.venv` rồi dùng **Run All Cells**. Notebook so sánh HOG + GLCM, CNN embedding và đặc trưng ghép trên Validation. Mỗi lượt lưu cấu hình, lịch sử huấn luyện, chỉ số, dự đoán và mô hình vào một thư mục mới trong `experiments/`. [Notebook Feature Fusion](../notebooks/feature_fusion.ipynb) · [Cấu hình huấn luyện](../configs/feature_fusion.json)

Để so sánh nhiều cấu hình, mở [notebook thử siêu tham số](../notebooks/feature_fusion_sweep.ipynb). Dùng [kế hoạch thí nghiệm](../configs/feature_fusion_sweep.json) để chọn số epoch, learning rate, cỡ ảnh và seed. Trong `experiments/FEATURE-FUSION-SWEEP-*/`, mỗi ID có `train.log` và thư mục `run/` chứa cấu hình, lịch sử theo epoch, chỉ số, checkpoint và dự đoán. Bảng `comparison.csv` cập nhật sau từng lượt.

Để chuẩn bị dữ liệu Gazi, cài `uv pip install --python .venv/Scripts/python.exe -r requirements-gazi.txt`, rồi chạy `python -m scripts.download_gazi` và `python -m scripts.prepare_gazi --help` bằng Python của `.venv`. Trong notebook, gán `MANIFEST` thành đường dẫn manifest mở rộng do bước chuẩn bị tạo. Dùng cùng tệp đó cho cả ba nhánh và chọn cấu hình trên Validation. [Quy trình trích lát và rà trùng](DATASET.md)

# Phân loại u não từ ảnh MRI

Đồ án Học máy so sánh Custom CNN, ResNet18 và EfficientNet-B0 trên bộ Brain Tumor MRI Dataset. Demo Streamlit tiếng Việt chạy suy luận CPU, trả về một trong bốn nhãn, bốn điểm softmax và Grad-CAM.

EfficientNet-B0 được chọn theo macro F1 Validation 97,54% và đạt 92,91% Accuracy trên 1.185 ảnh Test. ResNet18 đạt Accuracy Test cao nhất trong ba lượt chính ở mức 94,77%. [Báo cáo nghiên cứu](docs/RESEARCH_REPORT.md)

**Ứng dụng phục vụ mục đích nghiên cứu và học tập, không thay thế chẩn đoán của bác sĩ.**

## Chạy web Feature Fusion

Web suy luận CPU bằng checkpoint đã khóa `FF-IMG72-4121-S44`. Từ thư mục dự án, dùng Python của `.venv` đã cài các thư viện tại [mục huấn luyện Feature Fusion](#huấn-luyện-feature-fusion-bằng-jupyter).

```powershell
.venv/Scripts/python.exe -X utf8 -m streamlit run app/fusion.py
```

Mở [http://127.0.0.1:8501](http://127.0.0.1:8501) để tải ảnh JPEG hoặc PNG tối đa 10 MB, hoặc chọn ảnh mẫu Validation. Web hiển thị nhãn do SVM dự đoán và ảnh xám 72 × 72 mà mô hình đã dùng. Ảnh tải lên được xử lý trong bộ nhớ. Tab **Kết quả Test** đọc chỉ số và ma trận nhầm lẫn đã lưu.

Sau khi có dự đoán, bật **Xem từng bước xử lý ảnh** để xem ảnh xám, hình HOG, ma trận GLCM theo khoảng cách và góc, biểu đồ 32 chiều CNN, cùng sáu quyết định theo cặp của SVM. Điểm phân cách và số phiếu đọc từ bộ phân loại đã fit. [Cách scikit-image vẽ HOG](https://scikit-image.org/docs/0.25.x/api/skimage.feature.html#skimage.feature.hog) · [Cách SVC xử lý nhiều lớp](https://scikit-learn.org/1.7/modules/generated/sklearn.svm.SVC.html)

Bật **Xem Grad-CAM và viền vùng ảnh hưởng** để so sánh nhãn dự đoán với một lớp khác. Web lấy gradient của điểm SVM cho cặp lớp qua 32 đặc trưng CNN, giữ các giá trị HOG + GLCM cố định. Viền hiển thị phần bản đồ có cường độ từ 60% mức cao nhất của ảnh. Đây là minh họa vùng ảnh hưởng của nhánh CNN. Xác định đường biên khối u cần mô hình phân đoạn và dữ liệu mask để đánh giá. [Phương pháp Grad-CAM](https://openaccess.thecvf.com/content_ICCV_2017/html/Selvaraju_Grad-CAM_Visual_Explanations_ICCV_2017_paper.html)

Ứng dụng cần encoder `.pt`, pipeline `.joblib` và báo cáo Validation ở các vị trí trong [khóa lựa chọn](configs/feature_fusion_test_lock.json). Ảnh mẫu cần manifest và dữ liệu gốc cục bộ. Với ảnh tải lên, ứng dụng có thể suy luận trực tiếp từ checkpoint.

## Chạy demo EfficientNet-B0

Với checkpoint và kết quả đã có trong workspace, từ thư mục dự án chạy:

```powershell
.venv/Scripts/python.exe -X utf8 -m streamlit run app/main.py
```

Mở ứng dụng tại [http://127.0.0.1:8501](http://127.0.0.1:8501), chọn ảnh JPEG hoặc PNG tối đa 10 MB hoặc chọn một ảnh mẫu. Demo xử lý ảnh tải lên trong bộ nhớ và chạy inference trên CPU. Tab **Kết quả thực nghiệm** hiển thị số đo test của ba mô hình.

## Cài môi trường

Môi trường đã kiểm chứng dùng Python 3.13.3, `uv` và PowerShell trên Windows. Để huấn luyện GPU NVIDIA dùng wheel CUDA 12.6. Để cài máy chỉ có CPU, thay `cu126` bằng `cpu` trong URL của PyTorch.

```powershell
uv venv --python 3.13 .venv
uv pip install --python .venv/Scripts/python.exe torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
.venv/Scripts/python.exe -X utf8 -m scripts.environment
```

## Tái lập thực nghiệm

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

[Tài liệu học từ đầu về MRI Feature Fusion](docs/HOC_TU_DAU_MRI_FEATURE_FUSION.md) giải thích từng bước từ chia dữ liệu, tính tay HOG và GLCM đến checkpoint đã khóa.

Cài thêm thư viện notebook vào môi trường `.venv` đã có PyTorch và các gói của dự án. Chạy từ thư mục gốc.

```powershell
uv pip install --python .venv/Scripts/python.exe -r notebooks/requirements.txt
.venv/Scripts/python.exe -m jupyterlab notebooks/feature_fusion.ipynb
```

Chọn kernel Python của `.venv` rồi dùng **Run All Cells**. Notebook so sánh HOG + GLCM, CNN embedding và đặc trưng ghép trên Validation. Mỗi lượt lưu cấu hình, lịch sử huấn luyện, chỉ số, dự đoán và mô hình vào một thư mục mới trong `experiments/`. [Notebook Feature Fusion](notebooks/feature_fusion.ipynb) · [Cấu hình huấn luyện](configs/feature_fusion.json)

Để so sánh nhiều cấu hình, mở [notebook thử siêu tham số](notebooks/feature_fusion_sweep.ipynb). Dùng [kế hoạch thí nghiệm](configs/feature_fusion_sweep.json) để chọn số epoch, learning rate, cỡ ảnh và seed. Trong `experiments/FEATURE-FUSION-SWEEP-*/`, mỗi ID có `train.log` và thư mục `run/` chứa cấu hình, lịch sử theo epoch, chỉ số, checkpoint và dự đoán. Bảng `comparison.csv` cập nhật sau từng lượt.

Để chuẩn bị dữ liệu Gazi, cài `uv pip install --python .venv/Scripts/python.exe -r requirements-gazi.txt`, rồi chạy `python -m scripts.download_gazi` và `python -m scripts.prepare_gazi --help` bằng Python của `.venv`. Trong notebook, gán `MANIFEST` thành đường dẫn manifest mở rộng do bước chuẩn bị tạo. Dùng cùng tệp đó cho cả ba nhánh và chọn cấu hình trên Validation. [Quy trình trích lát và rà trùng](docs/DATASET.md)

## Tệp bàn giao

| Nội dung | Vị trí |
|---|---|
| Nguồn và kiểm tra dữ liệu | [DATASET.md](docs/DATASET.md), `reports/metrics/dataset_audit.json` |
| Chính sách phân chia và chọn checkpoint | [EXPERIMENT_PROTOCOL.md](EXPERIMENT_PROTOCOL.md), `data/manifests/split.csv` |
| Báo cáo nghiên cứu và so sánh | [RESEARCH_REPORT.md](docs/RESEARCH_REPORT.md), `reports/metrics/comparison.json` |
| Ma trận nhầm lẫn, đường cong học, ảnh Grad-CAM | `reports/figures/` |
| Checkpoint, lịch sử và log | `experiments/EXP-*/` |
| Hướng dẫn bảo vệ | [DEFENSE_GUIDE.md](DEFENSE_GUIDE.md) |
| Trạng thái và bằng chứng | [ROADMAP.md](ROADMAP.md), [PROGRESS.md](PROGRESS.md) |

Dữ liệu thô, manifest và artifact thực nghiệm được tạo cục bộ. Hạn chế chính là dữ liệu thiếu ID bệnh nhân, các ảnh có thể còn phụ thuộc nhau theo người chụp và kết quả chỉ được đo trên benchmark này.

# Phân loại u não từ ảnh MRI

Ứng dụng chính của đồ án là demo Streamlit **Feature Fusion**. Mô hình kết hợp HOG, GLCM và đặc trưng CNN rồi phân loại bằng SVM. Bốn nhãn là `glioma`, `meningioma`, `notumor` và `pituitary`. Custom CNN, ResNet18 và EfficientNet-B0 dùng làm các mốc đối chiếu.

**Phạm vi sử dụng là nghiên cứu và học tập.**

## Chạy demo chính

Chuẩn bị môi trường Python và artifact của checkpoint `FF-IMG72-4121-S44` theo hướng dẫn. Dataset và checkpoint được lưu cục bộ, bên ngoài Git. [Cài đặt và chuẩn bị checkpoint](docs/REPRODUCIBILITY.md)

```powershell
.venv/Scripts/python.exe -X utf8 -m streamlit run app/fusion.py
```

Mở ứng dụng tại địa chỉ bên dưới. Có thể tải ảnh JPEG/PNG tối đa 10 MB hoặc chọn ảnh mẫu Validation nếu đã có manifest và dữ liệu cục bộ. Ảnh tải lên được xử lý trong bộ nhớ. [Mở demo trên máy này](http://127.0.0.1:8501)

Trong **Xem từng bước xử lý ảnh**, demo hiển thị ảnh xám 72 × 72, HOG, GLCM, embedding CNN 32 chiều và sáu quyết định SVM theo cặp. **Xem Grad-CAM và viền vùng ảnh hưởng** minh họa phần ảnh tác động lên điểm SVM qua nhánh CNN khi giữ HOG và GLCM cố định. **Test theo ảnh** đọc kết quả MRI v1. **Test theo bệnh nhân** đọc kết quả của các mô hình huấn luyện lại trên Figshare và Gazi. [Hướng dẫn đọc demo và các đặc trưng](docs/HOC_TU_DAU_MRI_FEATURE_FUSION.md)

Demo hiển thị cạnh nhau dự đoán của **HOG + GLCM**, **CNN embedding** và **Feature Fusion** trên cùng ảnh. Chọn **Ảnh demo so sánh ba nhánh** để xem một mẫu Validation có nhãn gốc `meningioma` và ba dự đoán khác nhau. Hai nhánh đối chứng nạp pipeline `.joblib` từ cùng báo cáo Validation của lượt đã khóa. [Khóa lựa chọn](configs/feature_fusion_test_lock.json)

## Kết quả MRI v1 theo ảnh

| Phương pháp | Macro F1 Validation | Accuracy Test | Macro F1 Test |
|---|---:|---:|---:|
| Custom CNN (`EXP-01`) | 83,16% | 75,78% | 74,64% |
| ResNet18 (`EXP-02`) | 97,14% | **94,77%** | **94,70%** |
| EfficientNet-B0 (`EXP-03`) | **97,54%** | 92,91% | 92,79% |
| Feature Fusion (`FF-IMG72-4121-S44`) | 90,33% | 83,04% | 82,44% |

Ba CNN dùng cùng manifest. Feature Fusion dùng bản mở rộng Train và giữ đúng 676 ảnh Validation, 1.185 ảnh Test của CNN. EfficientNet-B0 đứng đầu Validation trong nhóm CNN. Feature Fusion là đối tượng nghiên cứu ghép đặc trưng và là demo chính. ResNet18 có Accuracy Test cao hơn Feature Fusion 11,73 điểm phần trăm. [Đối chiếu hiệu năng, tốc độ CPU và hai nhánh Fusion](docs/BENCHMARK_REVIEW.md)

Các chỉ số ở bảng trên được tính theo ảnh. MRI v1 thiếu mã bệnh nhân. Với Feature Fusion, Macro F1 giảm 7,89 điểm phần trăm từ Validation sang Test. Riêng F1 của `meningioma` giảm 17,46 điểm. [Nguồn dữ liệu](docs/DATASET.md) · [Phân tích lỗi](docs/FEATURE_FUSION_ERROR_ANALYSIS.md)

## Benchmark tách theo bệnh nhân

Figshare và Gazi cung cấp 3.822 lát của 333 bệnh nhân. Train, Validation và Test có 199, 67 và 67 bệnh nhân, đủ bốn nhãn và 0 mã ca giao nhau. ResNet18 đứng đầu Validation ở cấp ca. Trên 67 ca Test, ResNet18 đạt 92,40% Macro F1, Fusion dùng ResNet18 đạt 94,17% và Fusion dùng CNN nhỏ đạt 86,59%. [Quy trình, kết quả và cách chạy](docs/PATIENT_BENCHMARK.md)

Trên 80 ca Test ngoài nguồn, Accuracy theo ca giảm xuống 20,00% với ResNet18 và 17,50% với mỗi biến thể Fusion. Cả ba dùng checkpoint đã khóa và cùng 880 lát axial. [Nguồn dữ liệu, ma trận và kết quả ngoài nguồn](docs/EXTERNAL_MRI_TEST.md)

Test ngoài nguồn V2 dùng 44 ca có mã BIDS từ hai nguồn mới, đủ bốn nhãn. Ở ngưỡng tiền cảnh 55% đã chọn trên Validation, cả ba checkpoint đạt Accuracy 25,00% theo ca. So với 25% trên cùng ca, Macro F1 tăng với ResNet18 và giảm với Fusion dùng ResNet18. Chênh lệch ghép cặp của cả ba đều có khoảng bootstrap chứa 0. [Kết quả và cách kiểm chứng V2](docs/EXTERNAL_MRI_TEST_V2.md)

**Mô hình đã chốt là ResNet18 `EXP-02`.** Khi chạy ba checkpoint trên cùng 900 lát của 67 ca Validation theo cấu hình `tighter_axial`, ResNet18 đứng đầu với 86,95% Macro F1 cấp ca. Bản Fusion CNN nhỏ nhanh nhất trong phép đo CPU chung. [Bảng benchmark chốt mô hình](docs/FINAL_MODEL_BENCHMARK.md)

## Tài liệu và mã nguồn

| Nội dung | Vị trí |
|---|---|
| Demo chính và suy luận | [Ứng dụng Streamlit](app/fusion.py) · [Suy luận Feature Fusion](src/fusion_inference.py) |
| Cài đặt, huấn luyện và tái lập | [Hướng dẫn tái lập](docs/REPRODUCIBILITY.md) · [Quy trình thực nghiệm](docs/EXPERIMENT_PROTOCOL.md) |
| Báo cáo và slide bảo vệ | [Báo cáo Word](reports/final/Bao_cao_MRI_Feature_Fusion.docx) · [Slide](reports/final/Slide_bao_ve_MRI_Feature_Fusion.pptx) · [Hướng dẫn bảo vệ](docs/DEFENSE_GUIDE.md) |
| Trạng thái, bằng chứng và quyết định | [ROADMAP](ROADMAP.md) · [PROGRESS](PROGRESS.md) · [DECISIONS](DECISIONS.md) |
| Demo EfficientNet-B0 và bài thực hành SVM Breast Cancer | [Mục lục lưu trữ](archive/INDEX.md) |

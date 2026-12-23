# Phân loại u não từ ảnh MRI

Đồ án phân loại MRI não thành bốn nhãn `glioma`, `meningioma`, `notumor` và `pituitary`. Demo Streamlit trình diễn Feature Fusion, kết hợp HOG, GLCM và embedding CNN với SVM.

**Phạm vi sử dụng là nghiên cứu và học tập.**

## Kết quả chốt

**ResNet18 `EXP-02`** đứng đầu trên cùng 67 ca Validation với **86,95% Macro F1 cấp ca** ở cấu hình `tighter_axial`. Macro F1 của mô hình này trên hai Test ngoài nguồn đã khóa đạt **15,17%** và **22,11%**. [Benchmark chốt mô hình](docs/FINAL_MODEL_BENCHMARK.md)

So sánh từng khối đặc trưng cho thấy HOG đóng góp nhiều nhất khi ghép riêng với CNN nhỏ. Ghép riêng HOG hoặc GLCM vào embedding ResNet18 giữ nguyên dự đoán cấp ca. [Đối chứng HOG và GLCM](docs/TEXTURE_ABLATION_VALIDATION.md)

## Chạy demo chính

Chuẩn bị môi trường và checkpoint Feature Fusion `FF-IMG72-4121-S44`. Dataset, manifest, checkpoint và bằng chứng thực nghiệm lưu cục bộ ngoài Git. [Hướng dẫn cài đặt và chuẩn bị checkpoint](docs/REPRODUCIBILITY.md)

```powershell
.venv/Scripts/python.exe -X utf8 -m streamlit run app/fusion.py
```

Demo nhận ảnh JPEG/PNG tối đa 10 MB và xử lý ảnh tải lên trong bộ nhớ. Có thể dùng ảnh mẫu Validation khi đã có dữ liệu cục bộ. [Mở demo trên máy này](http://127.0.0.1:8501) · [Cách đọc kết quả và đặc trưng](docs/HOC_TU_DAU_MRI_FEATURE_FUSION.md)

## Tài liệu

- [Báo cáo Word](reports/final/Bao_cao_MRI_Feature_Fusion.docx), [slide PowerPoint](reports/final/Slide_bao_ve_MRI_Feature_Fusion.pptx) và [hướng dẫn bảo vệ](docs/DEFENSE_GUIDE.md).
- [Mục lục tài liệu](docs/INDEX.md) dẫn tới benchmark, giao thức, nguồn dữ liệu và hướng dẫn tái lập.
- [Lộ trình](ROADMAP.md), [tiến độ và bằng chứng](PROGRESS.md), [quyết định kỹ thuật](DECISIONS.md) và [lưu trữ](archive/INDEX.md).

# Tệp lưu trữ

## Giai đoạn MRI v1

- [Đặc tả ban đầu](mri_v1/PROJECT_SPEC.md) và [phân công đồ án](mri_v1/PHAN_CONG_DO_AN_MRI_FEATURE_FUSION.docx).
- [Báo cáo đối chiếu ba CNN theo ảnh](mri_v1/RESEARCH_REPORT.md). Kết quả chốt theo bệnh nhân và bộ tài liệu bảo vệ hiện hành nằm trong [mục lục tài liệu](../docs/INDEX.md).

## Demo EfficientNet-B0

Demo của giai đoạn so sánh ba CNN nạp checkpoint `EXP-03` đã chọn bằng Validation. Demo gốc được chuyển từ `app/main.py`. Để chạy, chuẩn bị checkpoint và báo cáo của lượt CNN rồi chạy lệnh sau từ thư mục dự án. [Hướng dẫn tái lập](../docs/REPRODUCIBILITY.md)

```powershell
.venv/Scripts/python.exe -X utf8 -m streamlit run archive/efficientnet_demo/app.py
```

## Bài thực hành Breast Cancer Wisconsin

Mã và hai bản báo cáo của bài thực hành LinearSVC nằm cùng một thư mục. [Hướng dẫn và kết quả](svm_breast_cancer/SVM_BREAST_CANCER.md)

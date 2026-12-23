# Tài liệu đồ án MRI

| Cần tìm | Tài liệu |
|---|---|
| Kết quả chốt và bảo vệ | [Benchmark chốt mô hình](FINAL_MODEL_BENCHMARK.md), [hướng dẫn bảo vệ](DEFENSE_GUIDE.md), [báo cáo Word](../reports/final/Bao_cao_MRI_Feature_Fusion.docx) và [slide PowerPoint](../reports/final/Slide_bao_ve_MRI_Feature_Fusion.pptx) |
| Tách theo bệnh nhân và Test ngoài nguồn | [Benchmark Figshare–Gazi](PATIENT_BENCHMARK.md), [Test ngoài nguồn V1](EXTERNAL_MRI_TEST.md), [V2](EXTERNAL_MRI_TEST_V2.md) và [pilot V3](RESEARCH_AUDIT.md#phase-5--pilot-ngoài-nguồn-v3) |
| Các đối chứng trên Validation | [Lấy lát và tiền xử lý](MRI_PREPROCESSING_VALIDATION.md), [ghép riêng HOG và GLCM](TEXTURE_ABLATION_VALIDATION.md) |
| Kiểm toán nghiên cứu | [Rủi ro rò rỉ và tổng quát hóa](RESEARCH_AUDIT.md) |
| Kết quả MRI v1 theo ảnh | [Đối chiếu Fusion với CNN](BENCHMARK_REVIEW.md), [phân tích lỗi](FEATURE_FUSION_ERROR_ANALYSIS.md) và [báo cáo ba CNN giai đoạn đầu](../archive/mri_v1/RESEARCH_REPORT.md) |
| Chạy lại và hiểu mã | [Cài đặt và tái lập](REPRODUCIBILITY.md), [giao thức thực nghiệm](EXPERIMENT_PROTOCOL.md), [nguồn dữ liệu](DATASET.md) và [học từ đầu về Feature Fusion](HOC_TU_DAU_MRI_FEATURE_FUSION.md) |

## Vị trí các tệp

- `app/` và `src/` chứa demo cùng mã xử lý, huấn luyện và suy luận.
- `scripts/`, `configs/` và `notebooks/` chứa lệnh, cấu hình và notebook để tái lập từng lượt. Các đường dẫn được tham chiếu trong khóa cần khớp khi nạp checkpoint.
- `reports/final/` chứa hai tệp bảo vệ chính thức. [Mục lục lưu trữ](../archive/INDEX.md) dẫn tới tài liệu các giai đoạn trước, demo EfficientNet-B0 và bài thực hành SVM.
- `data/`, `experiments/`, `reports/metrics/` và `reports/figures/` chứa dữ liệu và bằng chứng cục bộ. Các liên kết tới những tệp này dùng được trong workspace đã chuẩn bị artifact. Dùng `tmp/` hoặc `reports/metrics/` cho tệp kết xuất kiểm tra.

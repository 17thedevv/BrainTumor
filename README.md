# Phân loại u não từ ảnh MRI

Đồ án phân loại MRI não thành bốn nhãn `glioma`, `meningioma`, `notumor` và `pituitary`. Demo Streamlit cho phép đối chiếu ba checkpoint trên cùng lát MRI và quan sát HOG, GLCM, bản đồ tích chập, embedding CNN và điểm phân cách SVM.

**Phạm vi sử dụng là nghiên cứu và học tập.**

## Kết quả chốt

**ResNet18 `EXP-02`** đứng đầu trên cùng 67 ca Validation với **86,95% Macro F1 cấp ca** ở cấu hình `tighter_axial`. Macro F1 của mô hình này trên hai Test ngoài nguồn đã khóa đạt **15,17%** và **22,11%**. [Benchmark chốt mô hình](docs/FINAL_MODEL_BENCHMARK.md)

So sánh từng khối đặc trưng cho thấy HOG đóng góp nhiều nhất khi ghép riêng với CNN nhỏ. Ghép riêng HOG hoặc GLCM vào embedding ResNet18 giữ nguyên dự đoán cấp ca. [Đối chứng HOG và GLCM](docs/TEXTURE_ABLATION_VALIDATION.md)

Trên riêng 28 ca `glioma` Validation, embedding ResNet18 mang đủ tín hiệu để một probe phân biệt đúng nguồn của cả 28 ca. Cửa sổ p1–p99 và gộp xác suất chỉ đúng thêm một ca trong các đối chứng tương ứng. MRI v1 thiếu mã bệnh nhân. Benchmark Figshare–Gazi tách theo mã ca, nhưng nguồn thu nhận và nhãn vẫn đồng biến. [Kiểm toán tổng quát hóa](docs/RESEARCH_AUDIT.md)

Pilot ngoài nguồn V3 gồm 32 ca có mã gốc từ bốn nguồn. Macro F1 cấp ca đạt 29,23% với ResNet18, 34,24% với Fusion ResNet18 và 10,00% với Fusion CNN nhỏ. Cả ba bỏ sót toàn bộ `meningioma` và `pituitary`. Việc chọn mô hình tiếp tục dựa trên Validation. [Kết quả V3](docs/RESEARCH_AUDIT.md#phase-5--pilot-ngoài-nguồn-v3)

## Chạy demo chính

Chuẩn bị môi trường và checkpoint Feature Fusion `FF-IMG72-4121-S44`. Dataset, manifest, checkpoint và bằng chứng thực nghiệm lưu cục bộ ngoài Git. [Hướng dẫn cài đặt và chuẩn bị checkpoint](docs/REPRODUCIBILITY.md)

```powershell
.venv/Scripts/python.exe -X utf8 -m streamlit run app/fusion.py
```

Demo nhận ảnh JPEG/PNG tối đa 10 MB và xử lý ảnh tải lên trong bộ nhớ. Có thể dùng ảnh mẫu Validation khi đã có dữ liệu cục bộ. Bảng đánh giá phân biệt chỉ số theo lát và theo bệnh nhân. Gói ZIP cục bộ có checksum, checkpoint và hướng dẫn chạy CPU. [Mở demo trên máy này](http://127.0.0.1:8501) · [Hướng dẫn tạo gói](docs/REPRODUCIBILITY.md#gói-demo-bảo-vệ)

## Tài liệu

- [Báo cáo Word](reports/final/Bao_cao_MRI_Feature_Fusion.docx), [slide PowerPoint](reports/final/Slide_bao_ve_MRI_Feature_Fusion.pptx) và [hướng dẫn bảo vệ](docs/DEFENSE_GUIDE.md).
- [Mục lục tài liệu](docs/INDEX.md) dẫn tới benchmark, giao thức, nguồn dữ liệu và hướng dẫn tái lập.
- [Lộ trình](ROADMAP.md), [tiến độ và bằng chứng](PROGRESS.md), [quyết định kỹ thuật](DECISIONS.md) và [lưu trữ](archive/INDEX.md).

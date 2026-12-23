# Benchmark chốt mô hình MRI

So sánh ResNet18 `EXP-02`, Feature Fusion dùng embedding ResNet18 `FF-RESNET` và Feature Fusion dùng embedding CNN nhỏ `FF-COMPACT`. Ba checkpoint đã khóa dùng cùng danh sách lát và mã bệnh nhân trên 67 ca Validation Figshare–Gazi. Giữ `tighter_axial`, cấu hình dùng ngưỡng tiền cảnh 55% để lấy lát từ volume Gazi. Với Figshare, dùng lát 2D do bộ nguồn cung cấp. Kết quả cấp ca bỏ phiếu theo mọi lát.

Xếp theo Macro F1 cấp ca trên Validation. Khi hòa, xét recall `meningioma` rồi thứ tự mô hình trong cấu hình. Độ trễ CPU mô tả tốc độ cho cùng đường suy luận từ byte PNG trong RAM đi qua giải mã, tiền xử lý ảnh, trích đặc trưng và phân loại. Test nội bộ và hai Test ngoài nguồn dùng kết quả đã khóa để mô tả khả năng tổng quát hóa. [Cấu hình benchmark](../configs/final_model_benchmark_v1.json) · [Lượt chọn ngưỡng trên Validation](MRI_PREPROCESSING_VALIDATION.md)

## Kết quả chọn mô hình

| Hạng | Mô hình | Accuracy Validation cấp ca | Macro F1 Validation cấp ca | Recall `meningioma` |
|---:|---|---:|---:|---:|
| 1 | ResNet18 `EXP-02` | **86,57% (58/67)** | **86,95%** | 87,50% (14/16) |
| 2 | Fusion CNN nhỏ `FF-COMPACT` | 85,07% (57/67) | 85,27% | 87,50% (14/16) |
| 3 | Fusion ResNet18 `FF-RESNET` | 83,58% (56/67) | 83,98% | 81,25% (13/16) |

**Chốt ResNet18 `EXP-02`** làm mô hình chính theo tiêu chí đã định. Cả ba tái tạo đúng 67/67 dự đoán cấp ca đã lưu ở cấu hình `tighter_axial`, trên 900 lát chung. ResNet18 hơn Fusion CNN nhỏ 1,68 điểm Macro F1 và Fusion ResNet18 2,97 điểm. Khoảng bootstrap ghép cặp 95% của hai chênh lệch lần lượt là [−4,16, +8,05] và [0,00, +7,58] điểm phần trăm. Mức chênh trên 67 ca còn bất định dù thứ hạng quan sát được đã đủ để áp dụng quy tắc chọn.

## Độ trễ CPU

Đo trên 64 lát Validation của `tighter_axial`, 16 lát mỗi nhãn, batch 1 và bốn luồng. Mỗi pipeline khớp 64/64 nhãn với suy luận Validation trước khi đo, làm nóng 12 lượt, sau đó đo 192 lượt luân phiên. Thời gian bắt đầu từ PNG đã chọn lát, nên bảng phản ánh độ trễ phân loại mỗi lát.

| Mô hình | p50 (ms/lát) | p95 (ms/lát) |
|---|---:|---:|
| ResNet18 | 46,33 | 77,07 |
| Fusion CNN nhỏ | **12,84** | **16,20** |
| Fusion ResNet18 | 54,37 | 84,62 |

## Đối chiếu Test đã khóa

| Mô hình | Macro F1 Test nội bộ, 67 ca | Macro F1 ngoài nguồn V1, 80 ca | Macro F1 ngoài nguồn V2 ở 55%, 44 ca |
|---|---:|---:|---:|
| ResNet18 | 92,40% | **15,17%** | **22,11%** |
| Fusion CNN nhỏ | 86,59% | 11,14% | 10,38% |
| Fusion ResNet18 | **94,17%** | 11,50% | 19,46% |

Fusion ResNet18 đúng thêm một ca trên Test nội bộ. ResNet18 có Macro F1 cao nhất ở hai Test ngoài nguồn, với Accuracy 20,00% ở V1 và 25,00% ở V2. Điểm ngoài nguồn vẫn thấp ngay cả với mô hình đã chọn. Các cohort có thành phần bệnh nhân, chuỗi chụp và cách lấy lát khác nhau. [Test nội bộ](PATIENT_BENCHMARK.md) · [Test ngoài nguồn V1](EXTERNAL_MRI_TEST.md) · [Test ngoài nguồn V2](EXTERNAL_MRI_TEST_V2.md)

Phép kiểm độc lập gộp lại phiếu theo lát, tính lại Accuracy, Macro F1 và ma trận nhầm lẫn từ CSV, rồi đối chiếu p50/p95 với thời gian thô. Cả 48 SHA-256 của các tệp Test đã khóa khớp trước và sau benchmark. 18/18 kiểm thử đạt. Log xác minh ở `reports/metrics/final_model_benchmark_v1_verify.log`.

## Tái lập

Chạy trong workspace có dữ liệu và các kết quả benchmark trước đã lưu cục bộ. Lượt chạy tạo thư mục mới `experiments/FINAL-MODEL-BENCHMARK-V1/` với manifest Validation dùng chung, CSV dự đoán theo lát và theo ca, `selection.json`, `cpu_validation.json` và `summary.json`. Log nằm tại `reports/metrics/final_model_benchmark_v1_run.log`.

```powershell
.venv/Scripts/python.exe -X utf8 -u -m scripts.final_model_benchmark
```

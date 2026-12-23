# Kiểm chứng ngưỡng lấy lát 55% trên MRI ngoài nguồn V2

## Cohort có mã bệnh nhân

| Nguồn | Chuỗi MRI | Số ca có chuỗi | Số ca lấy |
|---|---|---:|---:|
| BTC_preop, Ghent University Hospital | T1w MPRAGE trước mổ hoặc của nhóm chứng | 11 `glioma`, 14 `meningioma`, 11 `notumor` | 11 mỗi nhãn |
| Pituitary Adenoma Multimodal MRI, Military University Hospital Prague | 3D axial T1w sau tiêm, `CE3DNavigation` | 49 `pituitary` | 11 |

Tập ghép gồm 44 mã BIDS, mỗi mã đi với một volume T1w. Nhãn dùng thông tin do nguồn công bố. `glioma` theo nhóm của BTC_preop, gồm một ca ependymoma. `pituitary` thuộc nhóm adenoma không chức năng theo metadata của nguồn. Mỗi nhãn chọn 11 mã theo thứ tự SHA-256 của seed 42, mã nguồn và mã BIDS. Danh sách ảnh và metadata được xác minh với snapshot công khai, rồi mỗi NIfTI được lưu SHA-256 trong khóa. [BTC_preop v5.0.1](https://openneuro.org/datasets/ds001226/versions/5.0.1) · [Pituitary Adenoma Multimodal MRI v1.0.0](https://openneuro.org/datasets/ds006248/versions/1.0.0)

Hai bộ thu nhận khác các nguồn đã dùng cho benchmark Figshare–Gazi và Test ngoài nguồn V1. Rà ảnh trùng và gần trùng với hai benchmark đó cùng MRI v1 dùng hash pixel, hash ảnh ở kích thước đầu vào mô hình và pHash kết hợp SSIM. Mã BIDS chỉ có ý nghĩa trong từng nguồn, và rà pixel khó phát hiện được cùng người ở hai lần chụp khác nhau. MRI v1 thiếu mã bệnh nhân để đối chiếu danh tính xuyên nguồn. [Benchmark bệnh nhân](PATIENT_BENCHMARK.md) · [Test ngoài nguồn V1](EXTERNAL_MRI_TEST.md)

## Giao thức đã định trước

Dùng `tighter_axial` 55% làm cấu hình chính vì đứng đầu trên 67 ca Validation. `reference_wide` 25% là đối chứng ghép cặp ngay trên cùng 44 ca. Hai cấu hình chỉ khác ngưỡng diện tích tiền cảnh so với lát có tiền cảnh lớn nhất. Với mỗi volume định hướng RAS gần nhất, dùng cửa sổ p1–p99 của cường độ dương hữu hạn và đếm tiền cảnh từ mức 0,08 sau chuẩn hóa, lấy mẫu bước 4 theo x/y. Chọn tối đa 11 lát phân bố đều, giữ toàn khung theo tỉ lệ vật lý. Các mô hình bỏ phiếu từ mọi lát đã chọn, hòa theo thứ tự `CLASSES`. [Lượt chọn trên Validation](MRI_PREPROCESSING_VALIDATION.md) · [Kế hoạch V2](../configs/external_mri_v2.json)

ResNet18 `EXP-02`, Fusion dùng ResNet18 `FF-RESNET` và Fusion dùng CNN nhỏ `FF-COMPACT` dùng cùng manifest và trọng số đã khóa. Chỉ số chính là Accuracy và Macro F1 cấp ca. Chênh lệch 55% trừ 25% dùng 5.000 lượt bootstrap ghép cặp, phân tầng theo nhãn cho Macro F1. Test này dùng để kiểm chứng cấu hình đã chọn trên Validation.

Khóa trước suy luận lúc 16:45:10 UTC ngày 23/12/2026. SHA-256 của khóa là `f67e3518c96988c0f3118f235bcba920572fcb3117f11c22fce40f0c47491213`. Manifest có 484 lát mỗi ngưỡng, tổng 968 dòng và 930 ảnh riêng. Rà với 10.396 ảnh cũ và giữa các ca mới, kết quả ghi nhận 10 cặp gần trùng trong cùng mã ca và không phát hiện cặp trùng giữa các mã ca.

V2 có 11 ca mỗi nhãn. Tất cả ca `pituitary` đến từ Praha và dùng chuỗi sau tiêm, nên khó tách tác động của nhãn, nơi chụp và chuỗi MRI ở lớp này. Đối chứng cùng ca trong V2 đo ảnh hưởng của ngưỡng lấy lát. So sánh trực tiếp V2 với V1 còn gộp thay đổi về bệnh nhân và quy trình chụp.

## Kết quả trên 44 ca

| Mô hình đã khóa | Accuracy 25% | Accuracy 55% | Macro F1 25% | Macro F1 55% | Δ Macro F1, điểm % | Khoảng bootstrap 95%, điểm % |
|---|---:|---:|---:|---:|---:|---:|
| ResNet18 `EXP-02` | 22,73% (10/44) | 25,00% (11/44) | 18,34% | 22,11% | +3,77 | [−7,65, +15,38] |
| Fusion ResNet18 `FF-RESNET` | 27,27% (12/44) | 25,00% (11/44) | 21,25% | 19,46% | −1,79 | [−15,40, +12,10] |
| Fusion CNN nhỏ `FF-COMPACT` | 25,00% (11/44) | 25,00% (11/44) | 10,19% | 10,38% | +0,19 | [0,00, +0,60] |

| Mô hình | `glioma` đúng 25% → 55% | `meningioma` đúng 25% → 55% | `notumor` đúng 25% → 55% | `pituitary` đúng 25% → 55% |
|---|---:|---:|---:|---:|
| ResNet18 | 6 → 4 | 2 → 3 | 2 → 4 | 0 → 0 |
| Fusion ResNet18 | 4 → 3 | 1 → 1 | 7 → 7 | 0 → 0 |
| Fusion CNN nhỏ | 11 → 11 | 0 → 0 | 0 → 0 | 0 → 0 |

Trung bình ba checkpoint, Macro F1 tăng từ 16,59% lên 17,32% và Accuracy giữ ở 25,00%. Tất cả khoảng bootstrap ghép cặp đều chứa 0. Với Fusion CNN nhỏ, 44 ca giữ nguyên trạng thái đúng hoặc sai và 42/44 ca được dự đoán `glioma` ở ngưỡng 55%. Cả ba mô hình đều có 0/11 ca `pituitary` đúng ở cả hai ngưỡng. Tập này chưa xác nhận ngưỡng 55% cải thiện nhất quán ngoài nguồn. `tighter_axial` tiếp tục là cấu hình đã chọn theo Validation.

Đã tính lại kết quả theo lát và theo ca từ CSV, kiểm lại ma trận bằng một phép đếm độc lập. Có 18/18 kiểm thử đạt. Toàn bộ 31 SHA-256 của khóa, manifest và kết quả Test cũ khớp trước và sau V2. SHA-256 của `test/summary.json` V2 là `c8e4b2b123d156a5e5267908b4bb1882eda08ce2d1e891aac33f8f7451b45e45`.

## Chạy và đối chiếu

Chạy tại gốc repo với môi trường và dữ liệu cục bộ của benchmark đã khóa. Các công đoạn tạo đầu vào mới cần thực hiện trên một workspace chưa có khóa V2. Có thể chạy lại `verify` trên lượt đã hoàn tất.

```powershell
.venv/Scripts/python.exe -X utf8 -u -m scripts.external_mri_v2 acquire
.venv/Scripts/python.exe -X utf8 -u -m scripts.external_mri_v2 prepare
.venv/Scripts/python.exe -X utf8 -u -m scripts.external_mri_v2 test
.venv/Scripts/python.exe -X utf8 -u -m scripts.external_mri_v2 verify
```

Ảnh và NIfTI ở `data/`, dự đoán, khóa và ma trận ở `experiments/EXTERNAL-MRI-V2/` và log ở `reports/metrics/external_mri_v2_*.log`. Giai đoạn `verify` đối chiếu từng dòng dự đoán với manifest, tính lại kết quả từ CSV và kiểm SHA-256 của Test cũ.

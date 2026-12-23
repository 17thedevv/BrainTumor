# Phân loại MRI với các tập tách theo bệnh nhân

Bộ MRI Nickparvar v1 thiếu mã bệnh nhân. Đợt này dựng một benchmark mới từ dữ liệu có mã ca, huấn luyện lại và dùng một manifest chung. Các checkpoint đã báo cáo trước đây thuộc đợt MRI v1 theo ảnh. [Bảng đối chiếu MRI v1](BENCHMARK_REVIEW.md)

## Nguồn dữ liệu và quy tắc chia tập

- Figshare Cheng cung cấp 3.064 lát T1 có tiêm tương phản của 233 bệnh nhân với ba nhãn `glioma`, `meningioma` và `pituitary`. Nhãn và mã ca đọc từ `cjdata.label` và `cjdata.PID`. Mã được thay bằng bí danh ổn định trong manifest cục bộ. Ảnh được chuyển từ MATLAB theo chiều lưu ảnh, co giãn cường độ từng lát và lưu PNG. [Figshare phiên bản 8](https://doi.org/10.6084/m9.figshare.1512427.v8)
- Gazi Brains 2020 v2 cung cấp 758 lát T1w axial đã xử lý của 100 ca, gồm 50 ca `glioma` và 50 ca `notumor`. Quy tắc lấy lát dùng vùng tổn thương có chú thích cho glioma và tiền cảnh cho nhóm đối chứng. [Mô tả Gazi Brains](https://pmc.ncbi.nlm.nih.gov/articles/PMC12192951/) · [Chuẩn bị lát Gazi trong dự án](DATASET.md#bổ-sung-lát-t1w-của-gazi-brains)

Gộp tất cả lát của một bệnh nhân, phân tầng ca theo nguồn và nhãn, dùng seed 42 và tỷ lệ mục tiêu 60/20/20. Rà trùng pixel, pHash + SSIM và kiểm đầu vào 96 × 96, 160 × 160 ở mức pixel trước khi chốt manifest. Cả 3.822 lát có mã ca, với 0 mã bệnh nhân giao nhau giữa các tập và 0 cặp gần trùng được bộ lọc phát hiện giữa các tập.

| Tập | Bệnh nhân | Lát | Glioma (ca) | Meningioma (ca) | Notumor (ca) | Pituitary (ca) |
|---|---:|---:|---:|---:|---:|---:|
| Train | 199 | 2.244 | 83 | 49 | 30 | 37 |
| Validation | 67 | 827 | 28 | 16 | 10 | 13 |
| Test | 67 | 751 | 28 | 17 | 10 | 12 |

Meningioma và pituitary đến từ Figshare. Notumor đến từ Gazi. Figshare dùng T1 có tiêm tương phản, còn các lát Gazi trong đợt này dùng T1w gốc. Kết quả đo khả năng phân loại bệnh nhân khác trong hai nguồn đã lấy mẫu, với nguy cơ mô hình học đặc điểm nguồn và quy trình chọn lát. Đánh giá ngoài cơ sở với đủ bốn nhãn vẫn cần một cohort độc lập có thiết kế phù hợp.

Đợt đánh giá tiếp theo giữ ba checkpoint và chạy trên 80 ca từ TCGA-LGG, Paired Head CT-MRI và UCLA CNP. [Kết quả Test ngoài nguồn](EXTERNAL_MRI_TEST.md)

## Thiết kế so sánh

Huấn luyện lại Custom CNN, ResNet18 và EfficientNet-B0 với đầu vào 160 × 160 và tối đa bốn epoch trên cùng manifest. Hai mô hình chuyển giao khởi tạo từ ImageNet. Chọn epoch theo Macro F1 Validation cấp ảnh. MRI v1 có ảnh dẫn xuất từ Figshare và các đợt mở rộng từng đưa Gazi vào Train. Lượt mới bắt đầu từ trọng số khởi tạo của từng cấu hình.

Đối chiếu HOG + GLCM ở 96 × 96, CNN nhỏ và ResNet18 embedding. Giữ cùng bộ phân loại SVM tuyến tính cho các nhánh embedding và Fusion. Với Fusion, chuẩn hóa bằng Train, chia mỗi khối cho căn bậc hai số chiều và thử hệ số CNN 1 hoặc 2. Cũng thử điều chỉnh trọng số `meningioma` trên SVM để theo dõi tác động đến recall. Mỗi nhánh xem xét cùng lưới C. [Kế hoạch cấu hình](../configs/patient_benchmark_v1.json)

Gộp nhãn theo đa số lát của mỗi ca và xử lý hòa theo thứ tự `CLASSES`. Chọn cấu hình SVM và mô hình theo Macro F1 Validation cấp bệnh nhân, sau đó recall `meningioma` khi hòa. Khóa checkpoint và mã băm trước khi mở ảnh Test cho suy luận. Dự đoán và báo cáo cấp ảnh lẫn cấp ca lưu trong thư mục lượt chạy. Đo CPU trên cùng các lát Validation từ byte ảnh tới nhãn.

## Kết quả đã khóa

Kết quả trên 67 ca Validation và 67 ca Test dùng các cấu hình được khóa trước khi suy luận Test. ResNet18 đứng đầu Validation với 91,32% Macro F1 cấp ca. Trong nhóm Fusion, cấu hình dùng embedding ResNet18 đứng đầu Validation với 86,83%.

| Phương pháp | Macro F1 Validation (ca) | Accuracy Test (ca) | Macro F1 Test (ca) | Recall meningioma Test (ca) |
|---|---:|---:|---:|---:|
| Custom CNN | 77,72% | 77,61% | 75,81% | 70,59% |
| ResNet18 | **91,32%** | 92,54% | 92,40% | 82,35% |
| EfficientNet-B0 | 86,69% | 94,03% | 93,84% | 94,12% |
| HOG + GLCM | 80,36% | 86,57% | 86,07% | 94,12% |
| ResNet18 embedding + SVM | 88,34% | 92,54% | 92,67% | 88,24% |
| CNN nhỏ embedding + SVM | 72,14% | 74,63% | 74,47% | 41,18% |
| Fusion dùng ResNet18 | 86,83% | 94,03% | **94,17%** | 88,24% |
| Fusion dùng CNN nhỏ | 86,70% | 86,57% | 86,59% | 88,24% |

Trên Test, Fusion dùng ResNet18 đúng 63/67 ca, hơn ResNet18 một ca `meningioma`. Recall của lớp này tăng từ 14/17 lên 15/17, còn Macro F1 cấp ca cao hơn 1,78 điểm phần trăm. Khoảng bootstrap ghép cặp 95% theo ca, lấy mẫu lại theo lớp 5.000 lần, là 0,00–5,37 điểm. So với nhánh ResNet18 embedding + SVM, Fusion đúng thêm một ca ngoài lớp `meningioma` và cao hơn 1,51 điểm Macro F1. Trên Validation, Fusion dùng ResNet18 đứng sau cả ResNet18 lẫn nhánh embedding của nó. Các chênh lệch nhỏ trên Test cần được diễn giải cùng số ca và kết quả Validation.

Fusion dùng CNN nhỏ đạt 86,70% Macro F1 Validation, cao hơn hai nhánh thành phần HOG + GLCM và CNN nhỏ embedding + SVM. Macro F1 Test cấp ca là 86,59%. Trên 47 bệnh nhân Figshare Test, Fusion dùng CNN nhỏ đúng 45 ca. Trên 20 bệnh nhân Gazi, mô hình này đúng 13 ca. Hiệu năng theo từng nguồn cho thấy điểm gộp che khuất khác biệt giữa hai nhóm dữ liệu.

Ở cấp ảnh, recall `meningioma` Test là 69,57% với ResNet18, 74,53% với Fusion dùng ResNet18 và 73,29% với Fusion dùng CNN nhỏ. Các chỉ số này tính trên 161 lát `meningioma` của 17 ca trong benchmark mới.

## Độ trễ CPU

Đo trên cùng 64 lát Validation, batch 1, bốn luồng, Intel Core i5-12450H. Phép đo tính từ byte ảnh trong RAM tới nhãn, gồm giải mã, tiền xử lý, trích đặc trưng và phân loại. Mỗi pipeline được đo 192 lần sau khi làm nóng. Các pipeline tái tạo nhãn đã lưu trên cả 64 ảnh.

| Pipeline | p50 (ms) | p95 (ms) |
|---|---:|---:|
| ResNet18 | 17,76 | 73,24 |
| Fusion dùng ResNet18 | 22,32 | 82,96 |
| Fusion dùng CNN nhỏ | 8,05 | 13,93 |
| ResNet18 embedding + SVM | 18,03 | 75,83 |
| HOG + GLCM | 6,74 | 11,41 |

Fusion dùng CNN nhỏ đạt p50 khoảng 2,2 lần thấp hơn ResNet18 trong phép đo này. Fusion dùng ResNet18 đạt Macro F1 Test cao hơn trên 67 ca và có p50 cao hơn. Báo cáo tách riêng hai cấu hình để thể hiện đánh đổi giữa độ trễ và chất lượng.

## Chạy lại cục bộ

Tải bốn ZIP Figshare vào `data/raw/figshare-1512427/` theo tên gốc. Lệnh chuẩn bị kiểm SHA-256 trước khi đọc. Với Gazi, dùng `slices.csv` đã tạo bởi `scripts.prepare_gazi`. Có thể truyền `--gazi-index` nếu bằng chứng ở thư mục khác. [Chuẩn bị môi trường và Gazi](REPRODUCIBILITY.md)

```powershell
uv pip install --python .venv/Scripts/python.exe h5py==3.16.0
.venv/Scripts/python.exe -X utf8 -m scripts.prepare_patient_benchmark
.venv/Scripts/python.exe -X utf8 -m scripts.audit_patient_split --manifest data/manifests/patient_benchmark_v1.csv
.venv/Scripts/python.exe -X utf8 -m scripts.patient_benchmark train --workers 2
.venv/Scripts/python.exe -X utf8 -m scripts.patient_benchmark lock
.venv/Scripts/python.exe -X utf8 -m scripts.patient_benchmark test
.venv/Scripts/python.exe -X utf8 -m scripts.patient_benchmark cpu
```

Bằng chứng manifest nằm tại `reports/metrics/patient_benchmark_v1_audit.json`. Lượt chạy dùng `experiments/PATIENT-BENCHMARK-V1/`, gồm `lock.json`, `validation/`, `test/summary.json` và `cpu_validation.json`. So sánh ghép cặp từ CSV Test ở `reports/metrics/patient_benchmark_v1_comparison.json`. Giữ artifact gốc, chọn checkout mới để chạy lại các bước tạo manifest hoặc đo Test.

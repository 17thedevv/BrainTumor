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

## Thiết kế so sánh

Huấn luyện lại Custom CNN, ResNet18 và EfficientNet-B0 với đầu vào 160 × 160 và tối đa bốn epoch trên cùng manifest. Hai mô hình chuyển giao khởi tạo từ ImageNet. Chọn epoch theo Macro F1 Validation cấp ảnh. MRI v1 có ảnh dẫn xuất từ Figshare và các đợt mở rộng từng đưa Gazi vào Train. Lượt mới bắt đầu từ trọng số khởi tạo của từng cấu hình.

Đối chiếu HOG + GLCM ở 96 × 96, CNN nhỏ và ResNet18 embedding. Giữ cùng bộ phân loại SVM tuyến tính cho các nhánh embedding và Fusion. Với Fusion, chuẩn hóa bằng Train, chia mỗi khối cho căn bậc hai số chiều và thử hệ số CNN 1 hoặc 2. Cũng thử điều chỉnh trọng số `meningioma` trên SVM để theo dõi tác động đến recall. Mỗi nhánh xem xét cùng lưới C. [Kế hoạch cấu hình](../configs/patient_benchmark_v1.json)

Gộp nhãn theo đa số lát của mỗi ca và xử lý hòa theo thứ tự `CLASSES`. Chọn cấu hình SVM và mô hình theo Macro F1 Validation cấp bệnh nhân, sau đó recall `meningioma` khi hòa. Khóa checkpoint và mã băm trước khi mở ảnh Test cho suy luận. Dự đoán và báo cáo cấp ảnh lẫn cấp ca lưu trong thư mục lượt chạy. Đo CPU trên cùng các lát Validation từ byte ảnh tới nhãn.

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

Bằng chứng manifest nằm tại `reports/metrics/patient_benchmark_v1_audit.json`. Lượt chạy dùng `experiments/PATIENT-BENCHMARK-V1/`. Giữ artifact gốc, chọn checkout mới để chạy lại các bước tạo manifest hoặc đo Test.

# Test MRI ngoài nguồn với checkpoint đã khóa

Đây là tập Test ghép từ ba nghiên cứu có mã ca. Các nguồn huấn luyện và Validation của checkpoint là Figshare Cheng và Gazi Brains. Mục tiêu của lượt mới là đo hiệu năng khi cả bệnh nhân và nguồn ảnh đều thay đổi. [Benchmark dùng để khóa checkpoint](PATIENT_BENCHMARK.md)

## Nguồn và nhãn

| Nhãn | Nguồn ngoài | Tiêu chí MRI |
|---|---|---|
| `glioma` | TCGA-LGG, bản ảnh 2D công khai do Buda cung cấp | Kênh T1 sau tương phản. Loại ca có kênh sau tương phản bị thay bằng FLAIR |
| `meningioma` | Paired Head CT-MRI, Zenodo 17486320 | CE-T1w trước phẫu thuật, dùng mã ca từ thư mục bệnh nhân |
| `notumor` | Nhóm đối chứng khỏe mạnh của UCLA CNP, OpenNeuro ds000030 | T1w từ người thuộc nhóm CONTROL có ảnh T1w và được ghi No_ghost |
| `pituitary` | Paired Head CT-MRI, Zenodo 17486320 | CE-T1w trước phẫu thuật, dùng mã ca từ thư mục bệnh nhân |

Hai nhãn meningioma và pituitary đến từ cùng bộ ghi nhận ở Bệnh viện trực thuộc thứ nhất Đại học Tôn Trung Sơn, thu nhận 2020–2024. Nguồn glioma thuộc TCGA-LGG. Nhóm đối chứng UCLA là người tham gia nghiên cứu sức khỏe, theo nhãn nhóm của bộ nguồn. [TCGA-LGG](https://www.cancerimagingarchive.net/collection/tcga-lgg/) · [Bản TIFF của Buda](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation) · [Paired Head CT-MRI](https://doi.org/10.5281/zenodo.17486320) · [UCLA CNP](https://doi.org/10.1038/sdata.2016.110)

Khảo sát các bộ ảnh bốn nhãn cho thấy những nguồn phổ biến như Nickparvar và SARTAJ trùng dòng dữ liệu phát triển hoặc thiếu mã ca thực. Tập Test mới ghép từ các nguồn công khai có mã ca gốc. Dữ liệu MRI, chỉ mục gốc và dự đoán từng ca lưu cục bộ.

## Quy tắc đã chốt

Lấy 20 ca mỗi nhãn theo thứ tự SHA-256 của seed 42, nhãn và mã ca. Nếu ca thiếu chuỗi, thiếu lát đạt yêu cầu hoặc khớp ảnh thuộc ca khác qua bộ lọc, dùng ca kế tiếp theo cùng thứ tự. Dữ liệu ghép cân bằng theo ca. Các mã ca được đặt trong phạm vi nguồn. [Kế hoạch](../configs/external_mri_v1.json)

Lấy 11 lát axial phân bố đều theo chiều z trong vùng có diện tích tiền cảnh từ 25% đỉnh trở lên. Các ảnh NIfTI dùng thứ tự trục từ affine quy về RAS và giữ toàn khung theo tỷ lệ voxel trong mặt phẳng. Bản TIFF dùng thứ tự lát axial của bộ nguồn. Dùng cửa sổ cường độ 1–99 theo thể tích. Không cần mask hoặc khoanh vùng tổn thương để chọn lát. Kết quả cấp ca gộp nhãn theo đa số lát, hòa thì theo thứ tự nhãn vốn có của các checkpoint.

Rà trùng với toàn bộ benchmark Figshare + Gazi và manifest MRI v1 bằng pixel, pHash + SSIM và pixel sau đưa về cỡ đầu vào 96 × 96 hoặc 160 × 160. Ghi mã băm tệp đầu vào, ảnh PNG đã trích, manifest và khóa checkpoint. Chỉ chạy suy luận sau khi có khóa manifest ngoài nguồn. Ba pipeline dùng cùng lát và giữ nguyên checkpoint ResNet18, Fusion dùng ResNet18 và Fusion dùng CNN nhỏ từ `PATIENT-BENCHMARK-V1`.

Giá trị so sánh phản ánh cả độ khác nguồn và cách lấy lát axial toàn khung. T1 sau tương phản dùng cho ba nhóm u. Nhóm đối chứng dùng T1w. Hai nhãn u có chung một nguồn, còn glioma và notumor có nguồn riêng. Cấu trúc này có thể ảnh hưởng mức hiệu năng và hạn chế khả năng quy nguyên nhân thay đổi điểm số.

## Kết quả trên 80 ca đã khóa

Tập Test có **80 ca, 20 ca mỗi nhãn, 880 lát axial**. Một ca TCGA-LGG bị loại trước khi khóa vì bản phát hành thay kênh sau tương phản bằng FLAIR. Phép rà trên 9.516 ảnh tham chiếu từ hai benchmark trước không phát hiện cặp trùng hoặc gần trùng với ảnh ngoài nguồn. Ba pipeline dùng chung manifest và giữ các trọng số đã khóa. Mã băm của manifest và checkpoint được kiểm lại trước suy luận.

| Mô hình đã khóa | Accuracy theo ca | Macro F1 theo ca | Accuracy theo lát | Macro F1 theo lát |
|---|---:|---:|---:|---:|
| ResNet18 (`EXP-02`) | **20,00%** (16/80) | **15,17%** | 19,43% | 17,66% |
| Fusion dùng ResNet18 (`FF-RESNET`) | 17,50% (14/80) | 11,50% | 18,41% | 16,76% |
| Fusion dùng CNN nhỏ (`FF-COMPACT`) | 17,50% (14/80) | 11,14% | 18,98% | 15,94% |

| Nhãn gốc | ResNet18 đúng | Fusion ResNet18 đúng | Fusion CNN nhỏ đúng |
|---|---:|---:|---:|
| `glioma` | 11/20 | 12/20 | 12/20 |
| `meningioma` | 3/20 | 1/20 | 0/20 |
| `notumor` | 0/20 | 0/20 | 0/20 |
| `pituitary` | 2/20 | 1/20 | 2/20 |

So với Test nội bộ theo ca, Macro F1 giảm **77,23 điểm phần trăm** với ResNet18, **82,67 điểm** với Fusion dùng ResNet18 và **75,45 điểm** với Fusion dùng CNN nhỏ. Accuracy của cả ba thấp hơn mốc 25% khi đoán đều bốn nhãn trên tập cân bằng. Mô hình gán `glioma` cho lần lượt 46, 54 và 58 ca trên 80 ca. Cả ba đều dự đoán sai toàn bộ 20 ca thuộc nhóm đối chứng UCLA.

Chênh lệch Macro F1 theo ca so với ResNet18 là −3,66 điểm với Fusion dùng ResNet18 và −4,03 điểm với Fusion dùng CNN nhỏ. Khoảng bootstrap ghép cặp 95% (5.000 lượt, phân tầng theo nhãn ca) lần lượt là [−9,07, +1,02] và [−9,29, +0,98] điểm. Hai khoảng đều chứa 0. Các kết quả cho thấy hiệu năng suy giảm mạnh khi chuyển sang tập ngoài nguồn này. Mức đóng góp của khác biệt cơ sở chụp, chuỗi MRI, tiền xử lý và quy tắc lấy lát chưa được xác định riêng.

Lượt rà soát sau đó kiểm riêng ảnh hưởng của cách lấy lát và chuẩn hóa trên Validation Figshare + Gazi. [Đối chứng Validation](MRI_PREPROCESSING_VALIDATION.md)

## Bằng chứng

- Manifest, khóa đầu vào và chỉ mục nguồn được lưu cục bộ. SHA-256 của manifest là `fdb08698dcac58ce2c163307a98a6ed553a2cbfaa6a6496cb63c0e7fc7d94f81`.
- `experiments/EXTERNAL-MRI-V1/test/` chứa `summary.json`, ma trận nhầm lẫn theo lát và theo ca trong JSON, bảng `patient_by_class.csv` và dự đoán của từng pipeline.
- `reports/metrics/external_mri_v1_*.log` ghi tải dữ liệu, lỗi giải nén, tải lại, kiểm CRC, khóa manifest, suy luận và kiểm chứng kết quả. Ca NIfTI lỗi được tải lại từ cùng mục ZIP trước khi trích lát.
- Phép kiểm độc lập từ CSV khớp 880 dự đoán lát, 80 nhãn bỏ phiếu cấp ca, chỉ số và ma trận của từng pipeline. Cùng đường suy luận tái tạo 751/751 dự đoán Test nội bộ cho từng pipeline. Xem `reports/metrics/external_mri_v1_verify.log`.

## Tái lập

```powershell
uv pip install --python .venv/Scripts/python.exe remotezip==0.12.6 nibabel==5.3.2
.venv/Scripts/python.exe -X utf8 -m scripts.download_external_mri
.venv/Scripts/python.exe -X utf8 -m scripts.prepare_external_mri
.venv/Scripts/python.exe -X utf8 -m scripts.evaluate_external_mri
```

Các bước cần manifest và checkpoint cục bộ đã khóa của benchmark theo bệnh nhân. Chỉ lấy mục MRI từ hai ZIP Zenodo lớn bằng yêu cầu theo khoảng byte. Các tệp từ máy chủ dùng cơ chế phân vùng này để tránh tải CT không dùng. Manifest ngoài nguồn thuộc `data/manifests/external_mri_v1.csv`, khóa đầu vào và kết quả thuộc `experiments/EXTERNAL-MRI-V1/`.

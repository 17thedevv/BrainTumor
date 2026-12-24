# Kiểm toán thực nghiệm MRI và khả năng tổng quát hóa

## Phase 1 · Phát hiện và phạm vi

| Mức | Phát hiện | Bằng chứng và hệ quả |
|---|---|---|
| Critical | Không xác nhận được tính độc lập theo bệnh nhân của MRI v1 | Manifest 676 ảnh Validation và 1.185 ảnh Test thiếu mã ca. SHA-256, pHash và SSIM có thể phát hiện ảnh gần trùng, nhưng hai lát khác nhau của một ca vẫn có thể đi vào các tập khác nhau. Điểm theo ảnh MRI v1 cần được diễn giải trong phạm vi benchmark này. [Đối chiếu MRI v1](BENCHMARK_REVIEW.md) |
| High | Nguồn đồng biến mạnh với nhãn | Trong benchmark 333 ca, Gazi chỉ cung cấp `glioma` và `notumor`, Figshare chỉ cung cấp `glioma`, `meningioma` và `pituitary`. Chỉ có `glioma` hiện diện ở cả hai nguồn. V2 cũng có toàn bộ `pituitary` từ một nguồn. Mô hình có thể dùng dấu hiệu thu nhận thay cho đặc trưng bệnh. [Benchmark bệnh nhân](PATIENT_BENCHMARK.md) · [Test V2](EXTERNAL_MRI_TEST_V2.md) |
| High | Thay đổi đồng thời cách lấy lát, chuỗi và tiền xử lý | Figshare phát hành lát 2D đã tuyển chọn, từ nhiều mặt phẳng, được co giãn min–max từng lát. Gazi Train/Validation gốc dùng mask để tuyển lát `glioma` và cửa sổ theo volume. Test ngoài nguồn chọn lát gần axial theo tiền cảnh, với các chuỗi và trường nhìn khác nhau. Bỏ phiếu cho ca có thể nhận nhiều lát không đi qua u. [Đối chứng tiền xử lý](MRI_PREPROCESSING_VALIDATION.md) |
| High | Các lớp giữa nguồn có phạm vi khác nhau | `notumor` của hai Test là nhóm chứng theo nhãn nguồn. Nhãn `glioma` của BTC_preop bao gồm một ca ependymoma theo nhóm gốc. Nhóm `pituitary` Praha chỉ có adenoma không chức năng. Chưa có đọc lại mù bởi chuyên gia. [Test V1](EXTERNAL_MRI_TEST.md) · [Test V2](EXTERNAL_MRI_TEST_V2.md) |
| High | Validation đã dùng nhiều lần | Cùng 67 ca dùng để chọn checkpoint, cách lấy lát, và so sánh bổ sung các khối đặc trưng. Chênh lệch nhỏ dễ phụ thuộc vào một vài ca. Các thử nghiệm mới trên cùng Validation mang tính thăm dò. Cần tập đánh giá mới để kiểm chứng ứng viên. [Chốt mô hình](FINAL_MODEL_BENCHMARK.md) · [Đối chứng HOG/GLCM](TEXTURE_ABLATION_VALIDATION.md) |
| Medium | So sánh kiến trúc chịu ảnh hưởng của ngân sách và đầu vào | Trên MRI v1, Custom CNN, ResNet18 và EfficientNet-B0 dùng cùng Train (3.833 ảnh), cỡ 224 × 224 và Validation/Test. Lịch huấn luyện và số epoch khác theo kiến trúc. Fusion dùng 4.121 ảnh Train và cỡ 72 × 72, với Validation/Test khớp từng hàng. Benchmark theo bệnh nhân giữ cùng manifest, với CNN chính nhận 160 × 160 và nhánh thủ công của Fusion nhận 96 × 96. Kết quả áp dụng cho từng pipeline hoàn chỉnh. [Đối chiếu MRI v1](BENCHMARK_REVIEW.md) · [Benchmark bệnh nhân](PATIENT_BENCHMARK.md) |
| Medium | Kiểm trùng theo hình có giới hạn | Manifest Figshare–Gazi có 333 mã ca và 0 mã giao nhau. Bộ lọc kiểm pixel, pHash + SSIM và ảnh quy về 96/160. Mã ca theo phạm vi nguồn và còn khả năng trùng người giữa bộ dữ liệu, đặc biệt với các bộ ảnh tổng hợp thiếu mã. [Nguồn và chuẩn bị dữ liệu](DATASET.md) |
| Low | Tái lập cần hiện vật cục bộ | Manifest, checkpoint, log và dữ liệu bị Git bỏ qua. Lock ghi đầu vào và mã băm. Một checkout chỉ có mã cần những hiện vật nêu trong hướng dẫn. [Tái lập](REPRODUCIBILITY.md) |

Kế hoạch thực thi theo thứ tự là xác minh hiện vật cũ, đo tín hiệu nguồn trên Train/Validation, thực hiện các đối chứng có một yếu tố thay đổi, so sánh chuẩn hóa Fusion, khảo sát dữ liệu độc lập, rồi cập nhật demo và tài liệu. Các Test đã khóa chỉ được đối chiếu từ dự đoán đã lưu. Đơn vị đánh giá là bệnh nhân, chọn theo Macro F1 trên Validation.

## Phase 2 · Kiểm chứng tín hiệu nguồn

Gộp embedding ResNet18 bằng trung bình theo ca. Fit bộ chuẩn hóa, logistic regression và PCA trên 199 ca Train. Đánh giá trên 67 ca Validation và lặp phép dự đoán nguồn trong đúng nhóm `glioma` (83 ca Train, 28 Validation). Bộ đặc trưng đơn giản gồm độ sáng, tỷ lệ pixel tối, histogram toàn ảnh và vùng viền, cùng biến thiên lân cận. Mô hình chỉ dùng những đặc trưng đơn giản đạt 74,21% Macro F1 ở bài toán bốn lớp. PCA hai chiều giải thích 57,61% phương sai Train sau chuẩn hóa. PCA là hình mô tả, còn kết quả phân biệt nguồn đến từ logistic regression dùng đầy đủ đặc trưng.

| Đầu vào dự đoán nguồn | Balanced accuracy trên 67 ca | Balanced accuracy trong riêng `glioma` |
|---|---:|---:|
| Embedding ResNet18 | 100,00% | 100,00% (28/28 ca) |
| Độ sáng, histogram và viền | 97,50% | 95,00% (27/28 ca) |

Embedding giữ tín hiệu nguồn ngay khi cố định nhãn `glioma`. Phép đo cho biết nguồn có thể đọc được từ embedding, còn mức độ đầu phân loại thực sự dựa vào nó chưa được cô lập. Nguồn cũng gộp kiểu tuyển lát, chuỗi, khung ảnh và các thông số thu nhận. Kích thước trung vị của các giá trị trung bình theo ca Validation lần lượt là 512 × 512 ở Figshare và 280 × 320 ở Gazi. Ở cấu hình 55%, tỷ lệ vùng tối (≤ 0,03 trên thang [0, 1]) là 48,05% và 54,42%. Giá trị phân vị 95 trung vị là 0,454 và 0,560. Các phép đo này dùng PNG đã chuyển đổi. Chúng không so sánh đơn vị cường độ MRI gốc.

Từ CSV dự đoán đã khóa, ResNet18 đúng 43/47 ca Figshare và 19/20 ca Gazi ở Test nội bộ. V1 đúng 11/20 ca TCGA-LGG, 5/40 ca Paired Head CT-MRI và 0/20 ca UCLA. V2 đúng 11/33 ca BTC_preop, 0/11 ca Praha. Thứ hạng nội bộ và mức tụt 77,23/70,29 điểm Macro F1 so với V1/V2 chịu tác động đồng thời của nguồn, tập nhãn và quy trình lấy lát. Phép đọc lại này không chạy suy luận trên Test.

Trên 10 ca `glioma` Gazi Validation, mask xác nhận 67/67 lát chọn theo quy trình gốc chứa u. Khi lấy lát theo tiền cảnh, 39/110 lát ở ngưỡng 25% và 43/110 lát ở ngưỡng 55% có pixel u. Cùng các ca này, cách chụp và cách tuyển lát có thể giải thích một phần khác biệt, trong khi chưa có đối chiếu một yếu tố T1w/CE-T1w trên cùng bệnh nhân của tập phát triển. Phép thử resize và gộp lát ở Phase 3 dùng cùng ảnh và cùng checkpoint để đo hai yếu tố này riêng. Định nghĩa nhãn được đối chiếu với tài liệu nguồn, giới hạn ở metadata công bố. [Đối chứng mask và mặt phẳng](MRI_PREPROCESSING_VALIDATION.md) · [Kết quả Test V2](EXTERNAL_MRI_TEST_V2.md)

`experiments/RESEARCH-GENERALIZATION-V1/audit/` lưu ma trận theo nguồn, thống kê và embedding. `reports/figures/RESEARCH-GENERALIZATION-V1/` có PCA theo nguồn/nhãn và bốn ví dụ lát Validation đúng/sai được chọn theo thứ tự cố định. Các ảnh minh họa cho thấy hình thức và trường nhìn khác nhau, nhưng từng ví dụ riêng không chỉ ra nguyên nhân của dự đoán. `reports/metrics/research_generalization_audit.log` ghi lượt chạy và việc kiểm 52 SHA-256 Test.

```powershell
.venv/Scripts/python.exe -X utf8 -u -m scripts.research_generalization
```

## Phase 3 · Thay đổi từng yếu tố trên Validation

Tất cả lượt giữ cùng 2.244 lát Train và 900 lát của 67 ca Validation. Encoder ResNet18 đã khóa giữ trọng số. Đầu phân loại khởi tạo từ ResNet18 đã khóa rồi luyện 5 epoch, batch 64, cùng AdamW và cùng số lượt lấy mẫu. Lượt lấy mẫu theo bệnh nhân đặt trọng số mỗi lát bằng nghịch đảo số lát của ca. Đối chứng dùng trọng số lát đều. Lượt augmentation chỉ đổi gamma lúc Train. Lượt cắt nền dùng thành phần tiền cảnh lớn nhất có chừa biên. Lượt chuẩn hóa dùng p1–p99 trên pixel dương theo lát. Luật gộp và resize được thử riêng với đầu phân loại đã khóa để tránh trộn với việc huấn luyện lại.

| Biến thể luyện đầu phân loại | Macro F1 cấp ca, cả seed 42/43/44 | Δ so với đầu phân loại đối chứng |
|---|---:|---:|
| Đối chứng | 84,02% | — |
| Cửa sổ p1–p99 theo lát | 85,21% | +1,19 điểm |
| Cắt theo tiền cảnh | 82,61% | −1,41 điểm |
| Augmentation gamma | 82,62% | −1,40 điểm |
| Lấy mẫu cân bằng theo bệnh nhân | 84,02% | 0,00 điểm |

Chọn trên Validation yêu cầu cải thiện ít nhất 2 điểm ở cả ba seed và cận dưới bootstrap dương. Lượt p1–p99 đúng thêm một ca ở mỗi seed, khoảng 95% [0,00, +3,68] điểm. Các biến thể chưa đạt ngưỡng, và tất cả có Macro F1 thấp hơn checkpoint đã khóa với majority (86,95%). Ba seed đo độ nhạy với lấy mẫu khi giữ nguyên encoder và khởi tạo. Các kết quả giống nhau ở cấp ca trong phạm vi này.

Với checkpoint đã khóa, gộp xác suất trung bình hoặc bỏ phiếu bằng nửa số lát có margin cao đều đạt 88,35%, đúng thêm 1/67 ca, với Δ +1,40 điểm và khoảng 95% [0,00, +4,38]. Hai cách gộp này chưa được chốt vì chưa xác nhận lợi ích trên cohort mới. Hạ ảnh trung gian xuống 120 hoặc 80 rồi đưa lên 160 đạt lần lượt 85,50% và 84,63%, với cả hai khoảng ghép cặp chứa 0. Thí nghiệm resize đo mất thông tin do giảm độ phân giải thêm và không đo tác động của huấn luyện ở độ phân giải cao hơn.

`experiments/RESEARCH-GENERALIZATION-V1/controlled/results.json` lưu Accuracy, Macro F1, precision, recall và F1 từng lớp, chênh lệch ghép cặp và mã băm các đầu phân loại. CSV cấp ca và log nằm trong thư mục lượt chạy và `reports/metrics/research_generalization_controlled.log`.

```powershell
.venv/Scripts/python.exe -X utf8 -u -m scripts.research_controlled
```

## Phase 4 · Cân khối và giảm chiều Feature Fusion

Giữ encoder, thiết lập LinearSVC, 2.244 lát Train và 900 lát của 67 ca Validation. Mỗi khối thủ công được chuẩn hóa bằng thống kê của Train, đưa về chuẩn L2 và nhân với căn bậc hai của nửa số chiều embedding có phương sai trên Train. PCA giữ 64 chiều HOG trong một đối chứng. Bảng đo cả tệp SVM và biến đổi đã fit, với encoder dùng chung ở mỗi nhóm. CPU dùng bốn luồng và 40 lát Validation đã nạp vào bộ nhớ, sau bốn lượt làm nóng mỗi cấu hình. Toàn bộ 40 dự đoán CPU của từng cấu hình khớp lượt tính embedding dùng GPU.

| Encoder | Đầu ra đưa vào SVM | Số chiều | Accuracy cấp ca | Macro F1 cấp ca | Kích thước pipeline | CPU p50/p95 (ms/lát) |
|---|---|---:|---:|---:|---:|---:|
| CNN nhỏ | Embedding | 32 | 71,64% | 72,46% | 3,1 kB | 4,92 / 7,78 |
| CNN nhỏ | + HOG L2 | 4.388 | 82,09% | 82,64% | 247,2 kB | 9,10 / 10,06 |
| CNN nhỏ | + HOG PCA64 L2 | 96 | 79,10% | 79,69% | 1.243,9 kB | 9,13 / 10,08 |
| CNN nhỏ | + HOG và GLCM L2 | 4.420 | 83,58% | 84,07% | 249,2 kB | 10,44 / 11,28 |
| ResNet18 | Embedding | 512 | 85,07% | 85,38% | 30,0 kB | 44,43 / 48,97 |
| ResNet18 | + HOG L2 | 4.868 | 85,07% | 85,38% | 274,1 kB | 39,99 / 69,03 |
| ResNet18 | + HOG PCA64 L2 | 576 | 85,07% | 85,38% | 1.270,8 kB | 58,19 / 79,35 |
| ResNet18 | + HOG và GLCM L2 | 4.900 | 85,07% | 85,38% | 276,1 kB | 43,38 / 62,99 |

HOG + GLCM cân khối tăng 11,60 điểm cho CNN nhỏ với khoảng bootstrap ghép cặp 95% [0,60, 23,87]. Đây là kết quả thăm dò trên Validation đã dùng nhiều lần. Với embedding ResNet18, ba biến thể giữ nguyên dự đoán cấp ca và thấp hơn 86,95% của ResNet18 `EXP-02` dùng đầu CNN. Giá trị Spearman giữa khoảng cách các ca sau khi gộp embedding là 0,670 giữa CNN nhỏ và HOG, 0,549 giữa ResNet18 và HOG, 0,525 giữa HOG và GLCM. Những khối này có độ tương đồng khác nhau. Đối chứng ghép đặc trưng cung cấp bằng chứng trực tiếp hơn về lợi ích dự đoán. PCA giảm số chiều đưa vào SVM, nhưng ma trận chiếu làm tệp pipeline lớn hơn và vẫn cần trích HOG đầy đủ. Dao động p50 và p95 giữa các lượt ResNet18 chưa đủ để kết luận cấu hình ghép nhanh hơn. Giữ lựa chọn theo benchmark Validation.

`experiments/RESEARCH-GENERALIZATION-V1/fusion/results.json` có chỉ số từng lớp, khoảng ghép cặp và số liệu CPU. Log lượt xác nhận nằm ở `reports/metrics/research_generalization_fusion.log`. Lỗi thiếu import `ROOT` của lượt đầu được lưu riêng tại `reports/metrics/research_generalization_fusion_first_error.log`.

```powershell
.venv/Scripts/python.exe -X utf8 -u -m scripts.research_fusion
```

## Phase 5 · Pilot ngoài nguồn V3

Chưa xác minh được một bộ mới đủ bốn nhãn có mã ca, vì vậy pilot ghép bốn nguồn công khai. Mỗi nhãn có 8 ca. Rà nguồn dùng trang dữ liệu, chỉ mục ca, tệp mô tả chuỗi và metadata phát hành. Định nghĩa từng nhãn bám theo hồ sơ gốc và hẹp hơn bài toán bốn lớp.

| Nhãn | Nguồn, phiên bản | Giấy phép | Ca ứng viên | Chuỗi và phạm vi nhãn |
|---|---|---|---:|---|
| `glioma` | [OpenNeuro ds007045 v3.0.0](https://openneuro.org/datasets/ds007045/versions/3.0.0) | CC0 | 363 | T1w sau gadolinium `run-02` trước mổ. Glioblastoma nguyên phát. [Mô tả bộ dữ liệu](https://github.com/OpenNeuroDatasets/ds007045/tree/3.0.0) |
| `meningioma` | [OpenNeuro ds007345 v1.0.2](https://openneuro.org/datasets/ds007345/versions/1.0.2) | CC0 | 37 | T1w sau tiêm `run-02` có xác nhận trong sidecar, trước mổ. U màng não rãnh khứu. [Báo cáo nguồn](https://pmc.ncbi.nlm.nih.gov/articles/PMC13194104/) |
| `notumor` | [MR-ART ds004173 v1.0.2](https://openneuro.org/datasets/ds004173/versions/1.0.2) | CC0 | 148 | Một volume MPRAGE `acq-standard_T1w` mỗi người, nhóm tình nguyện khỏe mạnh. [Báo cáo nguồn](https://www.nature.com/articles/s41597-022-01694-8) |
| `pituitary` | [Pandit và cộng sự, Figshare 27894084](https://doi.org/10.6084/m9.figshare.27894084) | CC BY 4.0 | 136 | NIfTI T1w sau tiêm trước mổ đã qua tiền xử lý của nguồn. U thần kinh nội tiết tuyến yên. [Báo cáo nguồn](https://www.nature.com/articles/s41597-024-04218-8) |

**Kiểm tra trước suy luận.** Xếp ca theo SHA-256 từ seed 42, nguồn và mã ca. Bản mirror ds007045 theo v3.0.0, khiến kiểm tra checksum với chỉ mục v2.0.1 thất bại. Dùng đúng chỉ mục v3.0.0 trước khi chốt. Nhóm chứng ban đầu ds000117 thiếu tệp tương ứng trên mirror nên thay bằng MR-ART trước suy luận. Bỏ một ca u màng não thiếu xác nhận tiêm và một ca có volume trả 404. Chọn các ca kế theo cùng thứ tự xếp. Pandit tải từng volume theo phạm vi byte trong ZIP chính thức và đối chiếu dung lượng, CRC và SHA-256. Không có lựa chọn ca dựa trên điểm mô hình.

32 mã ca và 352 lát qua điều kiện hợp lệ đều nằm trong manifest mới. Mỗi ca có 11 lát axial theo tiền cảnh 55%, không cần mask u. Rà trùng với 11.326 ảnh tham chiếu từ MRI v1, Figshare–Gazi và V1/V2 cho 0 ca bị chặn và 0 cặp đạt ngưỡng trùng liên quan pilot. Kiểm tra theo mã nguồn và ảnh không xác lập được danh tính xuyên cơ sở. Khóa SHA-256 `306a1007ce9db6376fcdab9a888bda91c15ac65b48269b7ac6d4bca0e3e8e376` ghi cả manifest, 32 volume, cấu hình, script, khóa checkpoint và 52 mã băm Test cũ.

| Mô hình | Ca đúng | Accuracy cấp ca | Macro F1 cấp ca | Recall `glioma` / `meningioma` / `notumor` / `pituitary` |
|---|---:|---:|---:|---:|
| ResNet18 `EXP-02` | 11/32 | 34,38% | 29,23% | 75,00% / 0,00% / 62,50% / 0,00% |
| Fusion ResNet18 `FF-RESNET` | 14/32 | 43,75% | 34,24% | 75,00% / 0,00% / 100,00% / 0,00% |
| Fusion CNN nhỏ `FF-COMPACT` | 8/32 | 25,00% | 10,00% | 100,00% / 0,00% / 0,00% / 0,00% |

Fusion ResNet18 đúng thêm ba ca `notumor` so với ResNet18. Cả ba mô hình bỏ sót toàn bộ `meningioma` và `pituitary`. Fusion CNN nhỏ dự đoán tất cả ca là `glioma`. V3 tiếp tục cho thấy khả năng chuyển nguồn yếu. Mỗi nhãn chỉ đến từ một bộ, số ca nhỏ, và nhóm chứng dùng T1w chuẩn trong khi các nhóm u dùng T1w sau tiêm. Vì vậy, khác biệt chuỗi, nguồn và định nghĩa nhãn chưa thể tách riêng. Lựa chọn mô hình vẫn dựa trên Validation Figshare–Gazi.

`experiments/RESEARCH-GENERALIZATION-V1/external-v3/` lưu chỉ mục, khóa, kết quả rà trùng, CSV dự đoán cấp lát và ca, cùng ma trận nhầm và precision/recall/F1 từng lớp. Các lượt tải, lỗi trước chốt, chuẩn bị và đánh giá nằm trong `reports/metrics/research_external_*.log`. [Tái lập](REPRODUCIBILITY.md#tái-lập-kiểm-toán-nghiên-cứu)

## Phase 6 · Demo nghiên cứu

Demo giữ quy trình Feature Fusion MRI v1 để trình bày ảnh đầu vào, HOG, GLCM, embedding, điểm phân cách SVM và Grad-CAM. Người xem có thể thêm ba dự đoán từ checkpoint Figshare–Gazi trên đúng ảnh đầu vào hiện tại. Các bản đồ tích chập là kích hoạt của bốn kênh ở tầng cuối của nhánh CNN. Grad-CAM giải thích ảnh hưởng qua nhánh CNN khi giữ HOG và GLCM cố định. Bảng Test đọc các hiện vật tổng hợp đã khóa và tách chỉ số theo lát với theo ca. Ảnh tải lên được xử lý trong bộ nhớ.

Gói CPU `reports/metrics/research_demo/BrainTumor-demo.zip` đi kèm checkpoint, tài liệu chạy và SHA-256 cho 36 tệp. Chạy từ bản giải nén hiển thị đủ 12 dòng kết quả của bốn cohort. Dự đoán CPU của ba checkpoint trên bốn lát Validation khớp 12/12 nhãn lưu từ benchmark. Toàn bộ 18 kiểm thử hồi quy đạt. [Hướng dẫn gói demo](REPRODUCIBILITY.md#gói-demo-bảo-vệ)

## Phase 7 · Bộ bảo vệ

Báo cáo Word bổ sung phép đo tín hiệu nguồn, đối chứng tiền xử lý và gộp lát, đối chứng cân khối và pilot V3. Slide trình bày cùng số liệu trong bốn bảng chỉnh sửa được. Hai tài liệu vẫn ghi giới hạn MRI v1 thiếu mã ca và giữ ResNet18 `EXP-02` theo Macro F1 Validation. Đã đối chiếu nội dung với JSON, mở và kết xuất bằng Word và PowerPoint, và kiểm tra toàn bộ 52 mã băm các khóa và kết quả Test trước đó. [Báo cáo Word](../reports/final/Bao_cao_MRI_Feature_Fusion.docx) · [Slide PowerPoint](../reports/final/Slide_bao_ve_MRI_Feature_Fusion.pptx) · [Câu hỏi phản biện](DEFENSE_GUIDE.md)

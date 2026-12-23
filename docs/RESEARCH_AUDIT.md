# Kiểm toán thực nghiệm MRI và khả năng tổng quát hóa

## Phase 1 · Phát hiện và phạm vi

| Mức | Phát hiện | Bằng chứng và hệ quả |
|---|---|---|
| Critical | Không xác nhận được tính độc lập theo bệnh nhân của MRI v1 | Manifest 676 ảnh Validation và 1.185 ảnh Test thiếu mã ca. SHA-256, pHash và SSIM có thể phát hiện ảnh gần trùng, nhưng hai lát khác nhau của một ca vẫn có thể đi vào các tập khác nhau. Điểm theo ảnh MRI v1 cần được diễn giải trong phạm vi benchmark này. [Đối chiếu MRI v1](BENCHMARK_REVIEW.md) |
| High | Nguồn đồng biến mạnh với nhãn | Trong benchmark 333 ca, Gazi chỉ cung cấp `glioma` và `notumor`, Figshare chỉ cung cấp `glioma`, `meningioma` và `pituitary`. Chỉ có `glioma` hiện diện ở cả hai nguồn. V2 cũng có toàn bộ `pituitary` từ một nguồn. Mô hình có thể dùng dấu hiệu thu nhận thay cho đặc trưng bệnh. [Benchmark bệnh nhân](PATIENT_BENCHMARK.md) · [Test V2](EXTERNAL_MRI_TEST_V2.md) |
| High | Thay đổi đồng thời cách lấy lát, chuỗi và tiền xử lý | Figshare phát hành lát 2D đã tuyển chọn, từ nhiều mặt phẳng, được co giãn min–max từng lát. Gazi Train/Validation gốc dùng mask để tuyển lát `glioma` và cửa sổ theo volume. Test ngoài nguồn chọn lát gần axial theo tiền cảnh, với các chuỗi và trường nhìn khác nhau. Bỏ phiếu cho ca có thể nhận nhiều lát không đi qua u. [Đối chứng tiền xử lý](MRI_PREPROCESSING_VALIDATION.md) |
| High | Các lớp giữa nguồn có phạm vi khác nhau | `notumor` của hai Test là nhóm chứng theo nhãn nguồn. Nhãn `glioma` của BTC_preop bao gồm một ca ependymoma theo nhóm gốc. Nhóm `pituitary` Praha chỉ có adenoma không chức năng. Chưa có đọc lại mù bởi chuyên gia. [Test V1](EXTERNAL_MRI_TEST.md) · [Test V2](EXTERNAL_MRI_TEST_V2.md) |
| High | Validation đã dùng nhiều lần | Cùng 67 ca dùng để chọn checkpoint, cách lấy lát, và so sánh bổ sung các khối đặc trưng. Chênh lệch nhỏ dễ phụ thuộc vào một vài ca. Các thử nghiệm mới trên cùng Validation mang tính thăm dò. Cần tập đánh giá mới để kiểm chứng ứng viên. [Chốt mô hình](FINAL_MODEL_BENCHMARK.md) · [Đối chứng HOG/GLCM](TEXTURE_ABLATION_VALIDATION.md) |
| Medium | So sánh kiến trúc chịu ảnh hưởng của ngân sách và đầu vào | MRI v1 giữ cùng Validation/Test nhưng Fusion dùng 4.121 ảnh Train, CNN dùng 3.833. Benchmark theo bệnh nhân dùng cùng manifest, nhưng CNN chính nhận 160 × 160, Fusion dùng nhánh thủ công ở 96 × 96, số epoch và kiểu phân loại khác nhau. Kết quả so sánh pipeline hoàn chỉnh. [Benchmark bệnh nhân](PATIENT_BENCHMARK.md) |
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

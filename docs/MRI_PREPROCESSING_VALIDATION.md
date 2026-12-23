# Rà soát cách chọn lát và tiền xử lý MRI

Mục tiêu là kiểm tra vì sao ba checkpoint suy giảm trên Test ngoài nguồn và thử một cấu hình xử lý đầu vào trên Validation. Toàn bộ ảnh đưa vào suy luận của lượt này thuộc 67 ca Validation của Figshare + Gazi. Hai tập Test đã khóa chỉ được kiểm mã băm. [Kết quả Test ngoài nguồn](EXTERNAL_MRI_TEST.md)

## Các khác biệt đã xác minh

- **Mức phủ tổn thương.** Trong Figshare Validation, 680/680 lát có ít nhất một pixel u theo mask công bố. Trong 10 ca glioma Gazi Validation, 67/67 lát gốc có vùng u theo mask. Trích theo vùng tiền cảnh từ 25% diện tích đỉnh, như quy tắc ngoài nguồn, thu được 39/110 lát có vùng u (35,45%). Tăng ngưỡng lên 55% thu được 43/110 lát (39,09%). Mask chỉ dùng để đếm sau khi lấy lát. Cả hai quy tắc theo tiền cảnh đều dùng toàn khung ảnh và có ít nhất một lát mang vùng u ở mỗi ca glioma Gazi. [Mô tả Figshare Cheng](https://journals.plos.org/plosone/article?id=10.1371%2Fjournal.pone.0140381)
- **Mặt phẳng và độ phân giải.** Figshare cung cấp lát axial, coronal và sagittal. Test mới chỉ chọn axial toàn khung. Trong 20 volume Gazi Validation, khoảng cách theo trục lát là 6,25–7,70 mm, trục lát lệch 0–21,41° sau đổi hướng gần RAS. Vì đổi thứ tự và chiều voxel sang RAS không tự nội suy bằng lưới trực giao, một lát theo trục voxel gần axial có thể vẫn nghiêng. Chưa có đối chứng riêng về mặt phẳng hoặc nội suy trên dữ liệu này. [Thành phần mặt phẳng của Figshare](https://pmc.ncbi.nlm.nih.gov/articles/PMC8850171/) · [Đổi hướng gần chuẩn trong NiBabel](https://nipy.org/nibabel/reference/nibabel.funcs.html#nibabel.funcs.as_closest_canonical)
- **Cường độ và nguồn ảnh.** PNG Figshare huấn luyện được co giãn min–max từng lát. Gazi và Test mới dùng cửa sổ 1–99 theo thể tích trước khi đưa vào pipeline. Fusion tiếp tục co giãn từng lát sau khi resize. Sự khác nhau về cửa sổ vẫn có thể làm đổi vùng bị cắt cường độ. Hai nhãn u lấy từ bộ CE-T1w Paired Head CT-MRI, glioma từ TCGA-LGG, đối chứng T1w từ UCLA CNP. Lượt hiện tại chưa định lượng riêng ảnh hưởng của scanner, chuỗi chụp hoặc tỷ lệ bao phủ giải phẫu. [Nguồn và giao thức Test ngoài nguồn](EXTERNAL_MRI_TEST.md#nguồn-và-nhãn)

## Đối chứng và tiêu chí chọn

Dùng lại ba mô hình `EXP-02`, `FF-RESNET` và `FF-COMPACT` của benchmark bệnh nhân, giữ cả encoder và SVM. Dùng toàn bộ 680 lát 2D Figshare Validation đã công bố, vì bộ MATLAB thiếu volume có tọa độ và thứ tự z để trích lại. Đọc lại 20 volume Gazi Validation để lấy lát bằng cùng tiêu chí tiền cảnh của Test ngoài nguồn. Mỗi ca lấy tối đa 11 lát phân bố đều. Với đối chứng kiểm tra hình học và cường độ, giữ nguyên vị trí lát Gazi từ manifest rồi dựng lại bằng cửa sổ theo thể tích và tỷ lệ voxel theo Test ngoài nguồn.

Khảo sát cửa sổ bền vững theo lát, dùng percentile 1–99 của pixel dương, cắt khung bằng thành phần tiền cảnh lớn nhất có chừa biên, siết ngưỡng diện tích lát lên 55% và biểu quyết bằng nửa số lát có khoảng cách điểm hai lớp đứng đầu cao hơn. Các thử nghiệm ghép cặp giữ cùng 67 bệnh nhân. Tiêu chí đã chốt là Macro F1 cấp ca trung bình của ba pipeline, hòa thì xét recall `meningioma` trung bình rồi giữ cấu hình xuất hiện trước. [Cấu hình đã chốt](../configs/mri_preprocessing_validation_v1.json)

## Kết quả trên Validation

Tái tạo đủ 827/827 dự đoán Validation gốc cho từng mô hình. Khi dựng lại đúng các lát Gazi gốc theo cửa sổ và tỷ lệ voxel của Test ngoài nguồn, dự đoán theo ca vẫn khớp 67/67 cho từng mô hình. Khi thay riêng chính sách chọn lát Gazi sang phủ rộng theo tiền cảnh, điểm trung bình giảm 3,23 điểm phần trăm. Trong 20 ca Gazi, ResNet18 đúng từ 18 xuống 14 ca, Fusion ResNet18 từ 17 xuống 14, Fusion CNN nhỏ giữ 16 ca đúng. Đây là đối chứng trên cùng bệnh nhân và cho thấy cách lấy lát có thể làm giảm hiệu năng của hai mô hình dựa trên ResNet18. Test ngoài nguồn còn thay đổi nguồn ảnh và chuỗi chụp, nên đối chứng này chưa giải thích được toàn bộ mức tụt điểm.

| Cấu hình trên 67 ca | ResNet18 | Fusion ResNet18 | Fusion CNN nhỏ | Trung bình |
|---|---:|---:|---:|---:|
| Lát gốc đã dùng ở Validation | 91,32% | 86,83% | 86,70% | 88,28% |
| Lát Gazi gốc, dựng lại như Test ngoài nguồn | 91,32% | 86,83% | 86,70% | 88,28% |
| Tiền cảnh ≥ 25% đỉnh | 85,59% | 82,62% | 86,94% | 85,05% |
| **Tiền cảnh ≥ 55% đỉnh** | **86,95%** | **83,98%** | **85,27%** | **85,40%** |
| Ngưỡng 25% và chuẩn hóa theo lát | 85,29% | 82,62% | 82,86% | 83,59% |
| Ngưỡng 25% và cắt theo tiền cảnh | 88,48% | 82,62% | 67,16% | 79,42% |
| Ngưỡng 25% và bỏ phiếu bằng nửa số lát | 86,95% | 83,98% | 79,80% | 83,57% |
| Ngưỡng 55% và chuẩn hóa theo lát | 85,29% | 83,98% | 81,41% | 83,56% |
| Ngưỡng 55% và bỏ phiếu bằng nửa số lát | 88,35% | 83,98% | 79,80% | 84,04% |
| Ngưỡng 55%, chuẩn hóa theo lát và cắt tiền cảnh | 85,38% | 83,98% | 75,31% | 81,56% |

Các cột số là Macro F1 cấp ca. Trong các phương án lấy lát không dùng mask, ngưỡng **55%** cho điểm trung bình cao nhất, hơn ngưỡng 25% **0,35 điểm phần trăm**. Hai mô hình dựa trên ResNet18 mỗi mô hình dự đoán đúng thêm một ca. Fusion CNN nhỏ mất một ca đúng. Cả ba khoảng bootstrap ghép cặp theo ca chứa 0. Recall `meningioma` giữ nguyên vì ở hai cấu hình này các lát Figshare vẫn giữ nguyên. Mức tăng độ phủ u chỉ được kiểm trên `glioma` Gazi.

Cắt tiền cảnh thay đổi khung ảnh và làm Macro F1 của Fusion CNN nhỏ giảm từ 86,94% xuống 67,16%. Dùng cửa sổ bền vững theo lát tăng recall `meningioma` của Fusion CNN nhỏ từ 14/16 lên 15/16 ca, đồng thời giảm Macro F1 từ 86,94% xuống 82,86%. Các phép thử cho thấy nên giữ khung toàn ảnh và cửa sổ theo volume trong cấu hình ứng viên chung. Ngưỡng 55% cần được kiểm trên một tập độc lập mới có volume và đủ bốn nhãn trước khi kết luận hiệu năng ngoài nguồn.

## Tái lập

Lượt chạy cần ảnh Figshare, volume và mask Gazi đã lưu cục bộ, benchmark bệnh nhân và các khóa Test hiện có. Dùng môi trường có `h5py` và `nibabel`. Chạy từ thư mục dự án mới nếu cần tạo kết quả khác. [Chuẩn bị benchmark bệnh nhân](PATIENT_BENCHMARK.md#chạy-lại-cục-bộ)

```powershell
.venv/Scripts/python.exe -X utf8 -m scripts.validate_mri_preprocessing
```

Kết quả và 30 CSV đối chiếu theo ca nằm trong `experiments/MRI-PREPROCESSING-VAL-V1/`. Các log `mri_preprocessing_validation_run.log` và `mri_preprocessing_validation_verify.log` nằm trong `reports/metrics/`. Phép kiểm độc lập tính lại các chỉ số từ CSV và đối chiếu 31 SHA-256 của khóa, manifest, quy tắc và kết quả Test trước và sau lượt chạy.

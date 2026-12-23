# Đối chiếu Feature Fusion, ResNet18 và các nhánh thành phần

Feature Fusion là phương pháp được khảo sát và trình diễn để quan sát tác động của việc ghép hai khối đặc trưng. Trong ba mô hình CNN, EfficientNet-B0 đứng đầu Validation và ResNet18 đạt Accuracy Test cao nhất. Checkpoint của từng mô hình được chọn theo Macro F1 Validation và khóa trước Test. Ba CNN dùng Train 3.833 ảnh. Fusion và hai nhánh đối chứng dùng Train 4.121 ảnh, gồm 288 ảnh thêm từ các cụm Train hiện có. Các hàng Validation và Test, bao gồm đường dẫn, nhãn, mã băm và thứ tự, khớp từng hàng giữa hai manifest. [Quy trình và chính sách chọn](EXPERIMENT_PROTOCOL.md)

## Chất lượng dự đoán

| Phương pháp | Macro F1 Validation | F1 `meningioma` Validation | Accuracy Test | Macro F1 Test |
|---|---:|---:|---:|---:|
| HOG + GLCM | 89,00% | 82,45% | — | — |
| CNN embedding + SVM | 76,32% | 65,49% | — | — |
| Feature Fusion | **90,33%** | **84,38%** | 83,04% | 82,44% |
| ResNet18 | 97,14% | — | **94,77%** | **94,70%** |

Trên cùng 676 ảnh Validation, Fusion cao hơn HOG + GLCM 1,33 điểm phần trăm Macro F1 và cao hơn CNN embedding 14,01 điểm. So theo từng ảnh với HOG + GLCM, Fusion sửa đúng 11 ảnh và phát sinh 4 lỗi mới. Chênh lệch này mô tả một cấu hình đã chọn trên Validation. Các kết quả qua ba seed và thử tỷ trọng cho thấy hiệu quả ghép phụ thuộc cấu hình. Hai nhánh thành phần chỉ có số đo Validation trong thiết kế này. [Phân tích đối chứng và lỗi lặp](FEATURE_FUSION_ERROR_ANALYSIS.md)

Trên 1.185 dự đoán Test đã lưu, Fusion và ResNet18 cùng đúng 962 ảnh, cùng sai 40 ảnh. ResNet18 đúng riêng 161 ảnh, Fusion đúng riêng 22 ảnh. Chênh lệch là 139 ảnh, tương đương **11,73 điểm phần trăm Accuracy**. Kết quả này mô tả hai pipeline đã huấn luyện với kích thước đầu vào, dữ liệu Train và cách khởi tạo riêng. [Báo cáo ba CNN](../archive/mri_v1/RESEARCH_REPORT.md)

## Độ trễ và khả năng trình diễn

Đo trên Intel Core i5-12450H, Windows, giới hạn bốn luồng PyTorch và thư viện số. Dùng cùng 64 ảnh Validation, 16 ảnh mỗi lớp, seed 124, batch 1. Mỗi pipeline chạy qua 64 ảnh để kiểm tra đầu vào, làm nóng thêm 12 lần, rồi đo ba lượt với thứ tự pipeline luân phiên. Độ trễ tính từ byte JPEG/PNG đã nạp trong RAM đến nhãn dự đoán, gồm giải mã, tiền xử lý, trích đặc trưng và bộ phân loại. Phạm vi đo loại I/O đĩa, nạp checkpoint, Grad-CAM và giao diện. Nhãn của ba pipeline Fusion khớp cả 64/64 dự đoán Validation đã lưu cho từng nhánh.

| Pipeline | CPU p50 | CPU p95 | Tệp mô hình suy luận |
|---|---:|---:|---:|
| Custom CNN | 17,98 ms | 24,12 ms | 0,64 MiB |
| ResNet18 | 117,71 ms | 137,15 ms | 42,71 MiB |
| EfficientNet-B0 | 85,28 ms | 113,64 ms | 15,57 MiB |
| HOG + GLCM | 9,66 ms | 12,93 ms | 29,13 MiB |
| CNN embedding + SVM | 5,10 ms | 7,18 ms | 0,65 MiB |
| Feature Fusion | **10,54 ms** | **14,00 ms** | **28,98 MiB** |

Tệp mô hình tính tổng dung lượng encoder và SVM khi pipeline cần cả hai. Trong lượt ở bảng trên, p50 của ResNet18 gấp 11,2 lần Fusion. Lượt lặp từ bản xuất Git trên cùng máy và cùng mẫu cho p50 11,37 ms với Fusion và 95,33 ms với ResNet18. Hai nhánh thành phần có p50 thấp hơn Fusion ở cả hai lượt. Demo còn cho xem HOG, GLCM, embedding và sáu quyết định SVM theo cặp. Grad-CAM của Fusion minh họa ảnh hưởng qua nhánh CNN khi giữ HOG + GLCM cố định. Chất lượng của bản đồ ảnh hưởng cần phép đánh giá riêng. [Cách đọc từng bước của Fusion](HOC_TU_DAU_MRI_FEATURE_FUSION.md)

## Mức giảm trên Test và độc lập theo bệnh nhân

Macro F1 của Fusion giảm **7,89 điểm phần trăm**. F1 `meningioma` giảm **17,46 điểm**, chiếm khoảng 55% mức giảm Macro F1. Trong 291 ảnh `meningioma` Test, 41 ảnh bị gán `notumor` và 36 ảnh bị gán `pituitary`. Trên Validation, hai số này là 0 và 7 trên 184 ảnh cùng lớp. Nếu chỉ thay tỷ trọng lớp của Validation bằng tỷ trọng Test và giữ nguyên các tỷ lệ nhầm lẫn trong từng lớp, Macro F1 giả định là 89,81%, giảm 0,52 điểm. Các số đo cho thấy thay đổi về kiểu lỗi giữa hai tập. Muốn xác định vai trò của cơ sở chụp, chuỗi chụp, nhãn hoặc việc chọn checkpoint, cần thêm metadata và phép kiểm tra được thiết kế riêng. [Ma trận và cách tính](FEATURE_FUSION_ERROR_ANALYSIS.md)

Trong thử nghiệm bổ sung qua ba seed, tăng tỷ trọng CNN lên ×4 nâng Macro F1 Validation trung bình từ 89,33% lên 90,38% ở 72 × 72. Ở cùng tỷ trọng ×4, độ phân giải 96 × 96 nâng Macro F1 lên 91,26%, đồng thời recall trung bình của `meningioma` giảm từ 84,24% xuống 82,07%. Các chỉ số này được đo trên Validation. [Tiến độ và bằng chứng thử tỷ trọng, độ phân giải](../PROGRESS.md)

| Manifest đã khóa | Train thiếu mã ca | Validation thiếu mã ca | Test thiếu mã ca |
|---|---:|---:|---:|
| Ba CNN | 3.833/3.833 | 676/676 | 1.185/1.185 |
| Feature Fusion | 4.121/4.121 | 676/676 | 1.185/1.185 |

`group_id` ghi cụm ảnh trùng hoặc gần trùng. Các lát khác nhau cùng bệnh nhân vẫn có thể nằm ở nhiều tập. Số đo hiện tại áp dụng ở cấp ảnh. Một đánh giá độc lập ở cấp bệnh nhân cần bảng ánh xạ ảnh sang mã đã xác minh, đủ bốn nhãn và một tập Test giữ riêng ngay từ đầu. Các ca Gazi đã khảo sát có mã ca và thuộc hai nhãn `glioma`, `notumor`. Một phần thực nghiệm Fusion đã dùng Gazi trong Train. Kết quả từ bộ đó có phạm vi riêng. [Nguồn dữ liệu](DATASET.md) · [Điều kiện kiểm tra manifest mới](EXPERIMENT_PROTOCOL.md#kiểm-tra-độc-lập-theo-bệnh-nhân)

## Kiểm chứng cục bộ

```powershell
.venv/Scripts/python.exe -X utf8 -m scripts.review_mri_benchmark
.venv/Scripts/python.exe -X utf8 -m scripts.audit_patient_split
```

Lệnh đối chiếu đọc Test từ CSV đã lưu, tính lại chỉ số và đo độ trễ riêng trên Validation. Kết quả gồm SHA-256 đầu vào, số đo từng lượt và thống kê kiểm tra bệnh nhân trong `reports/metrics/mri_benchmark_review.json`. Lượt lặp có kết quả tại `reports/metrics/mri_benchmark_review_snapshot.json`. Lệnh kiểm mã bệnh nhân trả mã thoát 1 đối với manifest MRI gốc vì toàn bộ hàng thiếu `patient_id`. Log của hai manifest nằm trong `reports/metrics/mri_review_patient_original.log` và `reports/metrics/mri_review_patient_fusion.log`.

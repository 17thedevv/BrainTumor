# Phân tích lỗi Feature Fusion 72 × 72

Checkpoint `FF-IMG72-4121-S44` đạt Macro F1 **90,33% trên 676 ảnh Validation** và **82,44% trên 1.185 ảnh Test**. Phân tích này đối chiếu dự đoán đã lưu với nhãn và thứ tự trong manifest, rồi tính lại hai ma trận. Hai tập có ảnh khác nhau, nên so sánh tỷ lệ theo nhãn thật giữa các tập. Các phân tích theo seed và hai nhánh thành phần dùng cặp dự đoán trên Validation.

Đối chiếu bổ sung dùng CSV đã lưu của ResNet18 và Fusion trên cùng 1.185 ảnh Test. ResNet18 đúng riêng 161 ảnh và Fusion đúng riêng 22 ảnh. [Bảng đối chiếu với ResNet18 và các nhánh thành phần](BENCHMARK_REVIEW.md)

Trong thư mục cục bộ `experiments/FEATURE-FUSION-72-TEST/`, `prediction_audit.csv` có đủ 1.861 hàng, gồm tên ảnh, nhãn thư mục, dự đoán, cờ đúng sai và loại lỗi liên quan đến `meningioma`. Các cột dự đoán đối chứng chỉ có ở hàng Validation. `prediction_audit_summary.json` lưu SHA-256 đầu vào, các chỉ số được tính lại, bảng đối chiếu Validation và đường dẫn mẫu cho từng loại lỗi.

## Diễn giải mức giảm trên Test

| Lớp | F1 Validation | F1 Test | Mức giảm F1 (điểm %) | Đóng góp vào mức giảm Macro F1 (điểm %) |
|---|---:|---:|---:|---:|
| `glioma` | 87,56% | 84,42% | 3,14 | 0,79 |
| `meningioma` | 84,38% | 66,92% | 17,46 | 4,37 |
| `notumor` | 94,67% | 88,45% | 6,22 | 1,55 |
| `pituitary` | 94,71% | 89,97% | 4,74 | 1,19 |

Macro F1 là trung bình F1 của bốn lớp. Vì vậy mức giảm F1 của `meningioma` đóng góp **4,37 trong 7,89 điểm phần trăm**, khoảng 55%. Các cột được làm tròn riêng.

### Ma trận nhầm lẫn

Mỗi ô ghi số ảnh **Validation / Test**. Hàng là nhãn thật theo manifest, cột là nhãn dự đoán.

| Nhãn thật | `glioma` | `meningioma` | `notumor` | `pituitary` |
|---|---:|---:|---:|---:|
| `glioma` | 176 / 252 | 19 / 40 | 0 / 2 | 3 / 5 |
| `meningioma` | 23 / 37 | 154 / 177 | 0 / 41 | 7 / 36 |
| `notumor` | 2 / 3 | 2 / 14 | 71 / 268 | 3 / 10 |
| `pituitary` | 3 / 6 | 6 / 7 | 1 / 0 | 206 / 287 |

| Kết quả với ảnh thật `meningioma` | Validation (/184) | Test (/291) |
|---|---:|---:|
| Đúng | 154 (83,70%) | 177 (60,82%) |
| Nhầm sang `glioma` | 23 (12,50%) | 37 (12,71%) |
| Nhầm sang `notumor` | 0 (0,00%) | 41 (14,09%) |
| Nhầm sang `pituitary` | 7 (3,80%) | 36 (12,37%) |

Hai hướng `meningioma` → `notumor` và `meningioma` → `pituitary` giải thích gần hết mức giảm recall của `meningioma`. Ví dụ, dự đoán đã lưu của `Testing/meningioma/Te-me_0028.jpg` là `glioma`, của `Testing/meningioma/Te-meTr_0004.jpg` là `notumor` và của `Testing/meningioma/Te-meTr_0001.jpg` là `pituitary`.

Precision `meningioma` cũng giảm từ 85,08% (154/181) xuống 74,37% (177/238). Có 61 ảnh Test bị gán nhầm thành `meningioma`, trong đó 40 ảnh mang nhãn `glioma`. Ngược lại, 41 trong 43 dự đoán dương sai của `notumor` trên Test là ảnh `meningioma`. Điều này kéo F1 `notumor` xuống dù recall của lớp này gần như giữ nguyên (91,03% và 90,85%).

Để kiểm tra vai trò của cơ cấu lớp, giữ nguyên tỷ lệ dự đoán của từng hàng trong ma trận Validation và nhân mỗi hàng với số ảnh thật của lớp đó ở Test. Tính lại Macro F1 trên ma trận có trọng số cho kết quả **89,81%**, giảm 0,52 điểm so với Validation gốc. Phép tính này cho thấy riêng việc đổi tỷ lệ bốn lớp chỉ tạo ra biến động nhỏ trong kịch bản đó. Số liệu đã lưu mô tả sự khác biệt về lỗi giữa hai tập. Việc chọn checkpoint có điểm cao nhất trong 21 lượt có thể làm điểm Validation lạc quan, với mức ảnh hưởng chưa được đo. Metadata hiện có thiếu nguồn và mã bệnh nhân theo từng ảnh, nên chưa thể quy lỗi cho nguồn ảnh, giao thức chụp hay nhãn sai. [Mô tả dữ liệu](DATASET.md)

## Hướng cải tiến dựa trên Validation

Trên cùng 184 ảnh `meningioma` Validation ở bản Train 4.121, Fusion dự đoán sai **28 ảnh ở cả ba seed**, trong đó **21 ảnh đều thành `glioma`**. Các ảnh `Tr-me_0322.jpg`, `Tr-me_0669.jpg` và `Tr-me_0696.jpg` là ví dụ. Ở seed 44, Fusion sửa đúng 7 lỗi của HOG + GLCM và tạo thêm 1 lỗi, còn 29 ảnh cả hai đều sai. CNN embedding đứng riêng đúng 16 trong 29 ảnh đó, dù F1 `meningioma` của nhánh CNN chỉ đạt 65,49% so với 84,38% của Fusion. Đây là căn cứ để thử cách kết hợp hai khối đặc trưng.

1. **Rà 28 lỗi lặp trên Validation.** Dùng thêm ảnh dự đoán đúng cùng lớp để đối chiếu. Ghi riêng các trường hợp nghi vấn về viền, vùng ảnh bị cắt hoặc nhãn thư mục để kiểm tra. Giữ nguyên nhãn và manifest trong lượt so sánh, đồng thời giữ các ảnh Validation ngoài Train.
2. **Thử chuẩn hóa và điều chỉnh tỷ trọng từng khối đặc trưng.** Bắt đầu từ Train 4.121 và ảnh 72 × 72. Giữ HOG + GLCM và Fusion hiện tại làm đối chứng. Chuẩn hóa bằng thống kê Train, rồi thử cách cân bằng khối HOG + GLCM với khối CNN embedding trước SVM. Nếu cần dò tỷ trọng hoặc C, dò bằng chia theo nhóm trong Train. So cặp dự đoán từng ảnh trên Validation để xem bao nhiêu lỗi được sửa và bao nhiêu lỗi mới phát sinh.
3. **Thử một thay đổi về độ phân giải nếu lỗi lặp còn nhiều.** So 72 × 72 với 96 × 96 trên cùng Train và Validation, giữ ngân sách huấn luyện và chính sách trọng số để kiểm tra ảnh hưởng của kích thước đầu vào.

Chạy các ứng viên với seed 42, 43 và 44. Xếp hạng theo Macro F1 Validation trung bình, xem mức dao động theo seed và báo cáo riêng F1, precision, recall `meningioma` cùng hai ô nhầm `glioma` ↔ `meningioma`. Kết quả Test đã lưu được dùng để giải thích hiệu năng của checkpoint đã khóa.

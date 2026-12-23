# Quy trình thực nghiệm

1. Xác định nhóm trùng từ SHA-256 theo pixel hoặc kết hợp pHash với SSIM vùng tiền cảnh. Ưu tiên giữ một ảnh từ Testing cho mỗi nhóm cùng nhãn. Loại toàn bộ nhóm xung đột nhãn. Chia validation phân tầng theo lớp từ các đại diện còn lại của Training.
2. Dùng seed 42 và manifest chung. Ảnh được giữ tỷ lệ khi đưa vào khung 224 × 224. Dùng chuẩn hóa ImageNet cho cả ba mô hình. Chỉ train áp dụng rotation, translation và biến thiên sáng, tương phản nhẹ.
3. EXP-01 huấn luyện từ đầu. EXP-02 và EXP-03 dùng ImageNet, huấn luyện head và fine-tune khối cuối với learning rate thấp hơn.
4. Dùng AdamW, CrossEntropyLoss, ReduceLROnPlateau và early stopping theo macro F1 validation. Chọn epoch theo macro F1 validation cao nhất. Nếu bằng nhau, giữ epoch sớm hơn.
5. Khóa danh sách checkpoint, mã SHA-256 của từng checkpoint và manifest trước khi đọc dữ liệu Test cho đánh giá. Nếu macro F1 validation bằng nhau giữa các mô hình, ưu tiên ID thực nghiệm nhỏ hơn.
6. Báo cáo Accuracy, precision, recall và F1 theo lớp, macro F1, ROC-AUC, confusion matrix và độ trễ CPU batch 1 cho cùng tập test. Độ trễ đo forward, có warm-up, loại tiền xử lý và Grad-CAM khỏi phép đo.

Cấu hình chốt trước huấn luyện là 10 epoch cho EXP-01 và 8 epoch cho mỗi mô hình chuyển giao, patience 5, microbatch 16 và batch hiệu dụng 32. AMP dùng FP16 trên GPU. Nếu CUDA OOM, lượt chạy tiếp tục từ checkpoint ở đầu epoch với microbatch nhỏ hơn. Seed cố định thứ tự ảnh và phép augmentation. Sai khác phiên bản CUDA, driver và thuật toán có thể làm thay đổi kết quả số học.

## Kiểm tra độc lập theo bệnh nhân

Hai manifest đã khóa của MRI v1 dùng `group_id` để giữ các cụm ảnh gần trùng trong cùng một tập. Chỉ số từ hai manifest này được tính ở cấp ảnh. Để đánh giá trên bệnh nhân mới, xây dựng manifest từ dữ liệu có bảng ánh xạ ảnh sang mã ca ẩn danh, nhất quán kể cả khi cùng một ca xuất hiện ở nhiều nguồn. Giữ tất cả ảnh, chuỗi chụp và lần chụp của cùng bệnh nhân trong cùng một tập. Đảm bảo cả bốn nhãn có mặt ở mỗi tập và ghi rõ nguồn, chuỗi chụp và quy tắc gán nhãn trước khi chia. Nếu có nguồn phù hợp để giữ riêng, ghi rõ nguồn đó từ lúc khóa thiết kế.

Dùng cột `patient_id` của manifest để kiểm tra độ bao phủ và giao nhau trước huấn luyện. Lệnh trả mã thoát 1 khi thiếu mã ở bất kỳ ảnh nào hoặc có bệnh nhân xuất hiện ở từ hai tập trở lên. Xác minh bảng ánh xạ từ nguồn của bộ dữ liệu trước khi dùng lệnh. [Kiểm tra trên hai manifest hiện tại](BENCHMARK_REVIEW.md#mức-giảm-trên-test-và-độc-lập-theo-bệnh-nhân)

```powershell
.venv/Scripts/python.exe -X utf8 -m scripts.audit_patient_split --manifest data/manifests/split_patient.csv
```

Dùng cùng manifest cho ba mô hình. Chọn cấu hình và checkpoint bằng Validation, khóa checkpoint rồi mới đọc Test cho đánh giá. Định nghĩa trước cách gộp dự đoán nếu báo cáo ở cấp bệnh nhân. Báo số bệnh nhân và số ảnh theo lớp ở từng tập.

## Thực nghiệm bổ sung của các CNN

Phân tích bổ sung chỉ dùng Validation. EXP-02 là đối chứng cố định cho hai biến thể tắt augmentation và đóng băng toàn bộ backbone. Lặp lại mô hình được chọn ở seed 43 trên cùng manifest để so với seed 42. Các biến thể giữ ngân sách epoch, quy tắc chọn checkpoint và các thiết lập khác của đối chứng. Kết quả bổ sung không thay đổi mô hình đã khóa cho Test và demo.

Đợt thử siêu tham số dùng sáu cấu hình trong `configs/tuning.json`, hai biến thể cho mỗi kiến trúc. So sánh mỗi biến thể với lượt chính của kiến trúc đó bằng macro F1 tối đa trên cùng Validation. Các lượt giữ seed 42, augmentation, batch hiệu dụng 32 và giới hạn epoch của đối chứng. Ở các mô hình chuyển giao, biến thể learning rate nhân cùng một hệ số cho head và khối tinh chỉnh. Nếu macro F1 bằng nhau, giữ đối chứng trước rồi dùng thứ tự trong kế hoạch. Kết quả ở `reports/metrics/hyperparameter_tuning.json`.

## Feature Fusion với dữ liệu MRI v1

Ba nhánh HOG + GLCM, CNN embedding 32 chiều và đặc trưng ghép dùng cùng 3.833 ảnh Train và 676 ảnh Validation theo manifest MRI v1 đã khóa. Tiền xử lý giữ tỷ lệ ảnh trong khung 48 × 48, chuyển ảnh xám và co giãn cường độ theo từng ảnh. Chương trình đối chiếu cụm trùng và đầu vào đã tiền xử lý khi so sánh Train với Validation.

CNN hai tầng học từ đầu với Adam, learning rate 0,002 và seed 42. So sánh checkpoint ở 2 epoch, 12 epoch và 12 epoch dùng trọng số nghịch tần suất lớp. Mọi nhánh dùng SVC với kernel tuyến tính và trọng số lớp, thử C lần lượt 0,1, 1 và 10. Scaler, CNN và SVM được fit trên Train. Chọn C và biến thể CNN theo Macro F1 Validation, giữ phương án chạy trước khi bằng điểm. Notebook lưu recall từng lớp, ma trận nhầm lẫn và dự đoán Validation để đối chiếu. Test dành cho lượt đánh giá sau khi chốt cấu hình cuối.

Lượt MRI v1 dùng manifest của workspace để so sánh các biến thể trong cùng điều kiện. Lượt thăm dò trước của nhóm dùng Masoud v2 và SARTAJ v3 với đánh giá chéo theo cụm, nên số điểm của hai lượt dành cho hai thiết kế đánh giá riêng.

Đợt mở rộng dùng `FF-REF` làm đối chứng với 12 epoch, learning rate 0,002, ảnh 48 × 48, trọng số lớp và seed 42. Mỗi lượt chỉ thay một yếu tố so với đối chứng. Thử 8 và 24 epoch, learning rate 0,001 và 0,004, ảnh 72 × 72 hoặc seed 43. Cỡ ảnh áp dụng cho cả ba nhánh. Mỗi nhánh chọn C trong cùng lưới bằng Validation. Các lượt cùng cỡ ảnh dùng lại mảng ảnh và đặc trưng HOG + GLCM từ cùng manifest trong bộ nhớ. Notebook lưu `train.log` riêng cho từng cấu hình, ghi cả lỗi, và cập nhật bảng so sánh sau từng lượt.

Kiểm tra độ nhạy theo seed của `FF-IMG72` giữ nguyên cỡ ảnh 72 × 72, 12 epoch, learning rate 0,002, batch 64, trọng số lớp, lưới C và manifest. Dùng lại lượt seed 42 đã lưu và chạy mới seed 43, 44. Đối chiếu Macro F1 Validation giữa đặc trưng ghép và HOG + GLCM trong từng lượt. Ba seed dùng chung tập ảnh Validation. [Notebook kiểm tra seed](../notebooks/feature_fusion_72_seeds.ipynb)

Đợt mở rộng Gazi chạy lại cấu hình 72 × 72 với seed 42, 43 và 44 trên manifest có 4.879 ảnh Train. Từng cấu hình được đối chiếu với kết quả cũ của cùng seed chạy trên 3.833 ảnh Train. Bản mở rộng thêm cả 288 ảnh trong các cụm Train cũ và 758 lát Gazi. Validation, Test và các tham số huấn luyện được đối chiếu với bản cũ trước khi chạy. Chỉ đọc ảnh Train và Validation. [Notebook so sánh Train mở rộng](../notebooks/feature_fusion_gazi_72_seeds.ipynb)

Đợt kiểm tra tác động từng bước huấn luyện lại cấu hình 72 × 72 với seed 42, 43 và 44 trên Train trung gian 4.121 ảnh. Đối chiếu từng seed của ba manifest lồng nhau trên cùng 676 ảnh Validation. Bước đầu thêm 288 ảnh trong các cụm Train đã có, bước sau thêm 758 lát Gazi. Báo cáo Macro F1 và recall theo lớp cho từng bước. Quy tắc trọng số lớp giữ nguyên và tự tính lại theo phân bố của từng tập Train. [Notebook so sánh ba tập Train](../notebooks/feature_fusion_4121_72_seeds.ipynb)

Đợt trọng số cố định giữ Train 4.879 ảnh, ảnh 72 × 72, 12 epoch và seed 42, 43, 44. Dùng số mẫu theo lớp của Train 4.121 để tính `4121 / (4 × số mẫu lớp)` cho cross-entropy của CNN và cho SVC ở cả ba nhánh. CNN dùng cùng phép tính float32 với lượt cũ để giữ đúng trọng số. Giữ Validation, lưới C và các thiết lập còn lại của lượt 4.879 ảnh tự tính trọng số. So sánh theo từng seed và theo lớp. Các notebook kiểm tra mã SHA-256 lịch sử cần dùng đúng phiên bản mã đã ghi trong kết quả, ví dụ `d071edf` cho lượt đối chiếu ba tập Train. [Notebook trọng số cố định](../notebooks/feature_fusion_gazi_fixed_weights_72_seeds.ipynb)

Đợt tách trọng số so bốn cấu hình tự tính, chỉ CNN cố định, chỉ SVM cố định và cả hai cố định. Sáu lượt kết hợp mới dùng đúng encoder theo seed đã huấn luyện trên Train 4.879. Encoder được kiểm SHA-256 và phải tái tạo dự đoán đối chứng trước khi fit SVM mới cho nhánh CNN embedding và Feature Fusion. Nhánh HOG + GLCM dùng lại checkpoint có cùng chính sách SVM và đối chiếu dự đoán từ đầu vào hiện tại. Tính chênh lệch khi đổi một chính sách tại từng mức của chính sách còn lại, trên cùng Validation. [Notebook tách vị trí đặt trọng số](../notebooks/feature_fusion_weight_ablation.ipynb)

Đợt nửa Gazi lấy mẫu một lần theo mã ca với seed 42, chọn 25 ca ở mỗi lớp `glioma` và `notumor`. Giữ trọn các lát đã rà trùng của 50 ca, tổng 381 lát thêm vào Train nền 4.121 ảnh. Huấn luyện trên cùng manifest 4.502 ảnh qua seed 42, 43, 44. CNN dùng trọng số của Train 4.121. SVM tự tính cân bằng lớp theo Train của từng bản. Lượt đối chiếu 4.879 là nhánh chỉ cố định CNN. Lượt 4.121 dùng đúng các trọng số CNN được tự tính từ 4.121 ảnh. [Notebook nửa số ca Gazi](../notebooks/feature_fusion_gazi_half_72_seeds.ipynb)

### Test cuối của Feature Fusion 72 × 72

Chọn checkpoint Feature Fusion 72 × 72 có Macro F1 cao nhất trên 676 ảnh Validation. Nếu bằng điểm, dùng thứ tự từ điển của ID thực nghiệm rồi đường dẫn báo cáo. Ghi danh sách so sánh và khóa SHA-256 của encoder, SVM, hai manifest và mã chạy trước khi đọc ảnh Test. Notebook nạp checkpoint và đối chiếu toàn bộ dự đoán Validation. Sau đó tạo thư mục kết quả dành riêng cho lượt Test để chặn chạy lại, kiểm SHA-256 của 1.185 ảnh Test và dự đoán một lần. Ghi log, dự đoán từng ảnh, chỉ số và ma trận nhầm lẫn. [Khóa lựa chọn](../configs/feature_fusion_test_lock.json) · [Notebook](../notebooks/feature_fusion_test.ipynb)

### Tỷ trọng đặc trưng trước SVM

Giữ Train 4.121 ảnh, 676 ảnh Validation, kích thước 72 × 72 và encoder tương ứng seed 42, 43, 44. Với từng seed, chuẩn hóa đặc trưng ghép bằng thống kê Train, giữ hệ số khối HOG + GLCM bằng 1 và thử hệ số khối CNN embedding 0,5, 1, 2, 4 và 8. Nhân hệ số sau `StandardScaler` để giữ tác động của hệ số. Fit SVC kernel tuyến tính, C = 0,1 và giữ chính sách cân bằng lớp của bản Fusion cũ. Đối chiếu dự đoán từng ảnh với Fusion cũ và HOG + GLCM trên Validation. Lượt hệ số 1 phải tái tạo dự đoán Fusion cũ. Báo cáo Macro F1 và F1, precision, recall của `meningioma` theo seed và trung bình. Giữ SHA-256 của khóa và kết quả Test đã lưu. [Notebook](../notebooks/feature_fusion_block_weights.ipynb)

### Độ phân giải 96 × 96 với CNN ×4

Huấn luyện lại encoder ở 96 × 96, giữ Train 4.121 ảnh, chính sách cân bằng lớp, 12 epoch, batch 64 và seed 42, 43, 44. Tính HOG + GLCM ở cùng độ phân giải. Giữ luật chia ô của HOG và giữ lưới pooling CNN 3 × 3 theo kích thước đầu vào. Chuẩn hóa bằng thống kê Train, nhân CNN ×4 và giữ HOG + GLCM ×1 trước SVC tuyến tính C = 0,1. Đối chiếu từng ảnh Validation với bản 72 × 72 CNN ×4 cùng seed. Báo cáo Macro F1, F1 và recall `meningioma`, số lượt nhầm sang `glioma` còn lặp, sửa được, chuyển sang lỗi khác và phát sinh. Giữ SHA-256 của khóa và kết quả Test đã lưu. [Notebook](../notebooks/feature_fusion_96_cnn4.ipynb)

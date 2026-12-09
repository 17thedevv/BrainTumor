# Quy trình thực nghiệm

1. Xác định nhóm trùng từ SHA-256 theo pixel hoặc kết hợp pHash với SSIM vùng tiền cảnh. Ưu tiên giữ một ảnh từ Testing cho mỗi nhóm cùng nhãn. Loại toàn bộ nhóm xung đột nhãn. Chia validation phân tầng theo lớp từ các đại diện còn lại của Training.
2. Dùng seed 42 và manifest chung. Ảnh được giữ tỷ lệ khi đưa vào khung 224 × 224. Dùng chuẩn hóa ImageNet cho cả ba mô hình. Chỉ train áp dụng rotation, translation và biến thiên sáng, tương phản nhẹ.
3. EXP-01 huấn luyện từ đầu. EXP-02 và EXP-03 dùng ImageNet, huấn luyện head và fine-tune khối cuối với learning rate thấp hơn.
4. Dùng AdamW, CrossEntropyLoss, ReduceLROnPlateau và early stopping theo macro F1 validation. Chọn epoch theo macro F1 validation cao nhất. Nếu bằng nhau, giữ epoch sớm hơn.
5. Khóa danh sách checkpoint, mã SHA-256 của từng checkpoint và manifest trước khi đọc dữ liệu Test cho đánh giá. Nếu macro F1 validation bằng nhau giữa các mô hình, ưu tiên ID thực nghiệm nhỏ hơn.
6. Báo cáo Accuracy, precision, recall và F1 theo lớp, macro F1, ROC-AUC, confusion matrix và độ trễ CPU batch 1 cho cùng tập test. Độ trễ đo forward, có warm-up, loại tiền xử lý và Grad-CAM khỏi phép đo.

Cấu hình chốt trước huấn luyện là 10 epoch cho EXP-01 và 8 epoch cho mỗi mô hình chuyển giao, patience 5, microbatch 16 và batch hiệu dụng 32. AMP dùng FP16 trên GPU. Nếu CUDA OOM, lượt chạy tiếp tục từ checkpoint ở đầu epoch với microbatch nhỏ hơn. Seed cố định thứ tự ảnh và phép augmentation. Sai khác phiên bản CUDA, driver và thuật toán có thể làm thay đổi kết quả số học.

Phân tích bổ sung chỉ dùng Validation. EXP-02 là đối chứng cố định cho hai biến thể tắt augmentation và đóng băng toàn bộ backbone. Lặp lại mô hình được chọn ở seed 43 trên cùng manifest để so với seed 42. Các biến thể giữ ngân sách epoch, quy tắc chọn checkpoint và các thiết lập khác của đối chứng. Kết quả bổ sung không thay đổi mô hình đã khóa cho Test và demo.

Đợt thử siêu tham số dùng sáu cấu hình trong `configs/tuning.json`, hai biến thể cho mỗi kiến trúc. So sánh mỗi biến thể với lượt chính của kiến trúc đó bằng macro F1 tối đa trên cùng Validation. Các lượt giữ seed 42, augmentation, batch hiệu dụng 32 và giới hạn epoch của đối chứng. Ở các mô hình chuyển giao, biến thể learning rate nhân cùng một hệ số cho head và khối tinh chỉnh. Nếu macro F1 bằng nhau, giữ đối chứng trước rồi dùng thứ tự trong kế hoạch. Kết quả ở `reports/metrics/hyperparameter_tuning.json`.

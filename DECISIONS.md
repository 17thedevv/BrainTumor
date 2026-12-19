# Quyết định kỹ thuật

- Ghim bộ dữ liệu Nickparvar phiên bản 1 với DOI riêng. Giữ thư mục Testing làm nguồn test. Loại các trường hợp trùng hoặc xung đột theo quy tắc cố định trước huấn luyện.
- Dùng một phép biến đổi ảnh và một manifest cho cả ba mô hình. Khởi tạo mô hình chuyển giao từ trọng số ImageNet và tinh chỉnh khối cuối.
- Dùng môi trường .venv cục bộ và wheel PyTorch CUDA 12.6 cho trình điều khiển NVIDIA trên máy hiện tại.
- pHash đơn lẻ đưa ra nhiều cặp khác nhau khi xem ảnh. Audit chính thức dùng thêm SSIM tiền cảnh 0,92 sau pHash. Quyết định này được thực hiện trước full training. Dữ liệu kiểm tra sơ bộ có lưu ở experiments/SMOKE và báo cáo liên hệ ảnh.
- Chọn ngân sách 10/8/8 epoch và giữ batch hiệu dụng 32 trên GPU 4 GB. Đo độ trễ CPU bằng bốn luồng để mô phỏng chế độ demo.
- Giữ EfficientNet-B0 cho demo theo macro F1 Validation đã khóa. Thứ hạng Test khác thứ hạng Validation. Báo cáo ghi cả hai.
- Kiểm tra hai thay đổi riêng trên ResNet18 và độ nhạy seed của mô hình được chọn bằng Validation. Dùng cùng manifest, ngân sách epoch và quy tắc chọn checkpoint.
- Thử thêm learning rate cho cả ba kiến trúc, microbatch cho Custom CNN và weight decay cho hai mô hình chuyển giao. Dùng baseline đã ghi của từng kiến trúc và cố định các thiết lập còn lại.
- Kết quả siêu tham số được xếp theo macro F1 Validation trong đợt thử. Chênh lệch nhỏ ở ResNet18 và EfficientNet-B0 được báo cáo cùng giới hạn một seed.
- Bài SVM Breast Cancer là thực nghiệm độc lập, không dùng manifest MRI của ứng dụng. Giữ Test đóng khi chọn C; chọn theo ROC-AUC Validation, hòa thì Accuracy rồi C nhỏ hơn. Sau khi khóa C, fit lại trên Train+Validation và lưu checkpoint trước khi đo Test. Mã hóa lớp ác tính thành positive để tính ROC-AUC.
- Khi khôi phục dữ liệu MRI v1, dùng ZIP khớp SHA-256 đã ghim và đối chiếu ảnh theo manifest đã khóa. Giữ nguyên định danh ba tập và dùng lại các checkpoint đã xác thực cho kiểm thử hồi quy.
- Feature Fusion chạy bằng JupyterLab trên máy cục bộ. Dùng manifest MRI v1 đã khóa cho cả ba nhánh. Tạo đối chứng hai epoch ngay trên manifest này để đo tác động của tăng epoch và trọng số lớp trên cùng Validation. Dùng SVC kernel tuyến tính cho cả ba nhánh sau khi đo thời gian huấn luyện trên một nửa tập Train. Dùng `AvgPool2d(8)` để tạo lưới 3 × 3 từ lưới 24 × 24 và chạy CUDA ở chế độ xác định.
- Đợt thử siêu tham số Feature Fusion giữ cấu hình 12 epoch có trọng số lớp làm đối chứng và thay một yếu tố mỗi lượt. Giữ `FF-IMG72` làm ứng viên có Macro F1 Validation cao nhất. Mức hơn 0,08 điểm phần trăm so với nhánh HOG + GLCM ở cùng cỡ ảnh được ghi như chênh lệch quan sát ở seed 42. Test dành cho lượt đánh giá sau khi chốt cấu hình cuối.
- Ở cỡ ảnh 72 × 72, Feature Fusion dẫn ở hai trong ba seed, với chênh lệch đổi dấu ở seed 43. Kết luận của mốc này là lợi thế Macro F1 thiếu nhất quán theo seed trên tập Validation hiện tại. Giữ HOG + GLCM ở 72 × 72 làm mốc so sánh cho quyết định cuối.
- Khi so chi phí suy luận, đo từ bytes ảnh có sẵn trong RAM đến nhãn dự đoán sau khi nạp model, với cùng 64 ảnh Validation và cùng cấu hình CPU. Dùng trung vị và p95 cùng với Macro F1 và số ảnh được sửa đúng hoặc phát sinh lỗi để đánh giá đánh đổi giữa chất lượng và độ trễ.
- Bản thử mở rộng Train giữ thêm ảnh khác pixel trong cụm đã thuộc Train, đối chiếu đầu vào ở hai cỡ ảnh đã dùng, và giữ nguyên thành phần Validation, Test theo manifest gốc. Cách này cho phép đo riêng ảnh hưởng của việc bổ sung mẫu Train trên cùng tập Validation. Số ảnh bổ sung được tính theo ảnh, với các ảnh trong cùng cụm có thể gần giống nhau.

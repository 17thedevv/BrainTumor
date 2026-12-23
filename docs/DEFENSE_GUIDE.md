# Hướng dẫn bảo vệ đồ án

## Chọn nội dung trình diễn

**Ba checkpoint hoạt động thế nào ngoài nguồn huấn luyện?** Trên 80 ca ngoài nguồn, ResNet18 đạt 20,00% Accuracy và 15,17% Macro F1 theo ca. Hai biến thể Fusion cùng đạt 17,50% Accuracy. Cả ba đều sai 20 ca đối chứng UCLA và thường gán nhãn `glioma`. Kết quả giới hạn kết luận tổng quát hóa của đồ án. Khi trình bày, nêu rõ đây là đánh giá trên cùng một tập axial ghép từ ba nghiên cứu, giữ nguyên checkpoint đã khóa. [Kết quả Test ngoài nguồn](EXTERNAL_MRI_TEST.md)

**Vì sao trình diễn Feature Fusion khi ResNet18 đạt Accuracy cao hơn?** Đề tài khảo sát cách kết hợp HOG, GLCM và đặc trưng học bằng CNN. Trên Validation, Fusion đạt Macro F1 90,33%, cao hơn HOG + GLCM 1,33 điểm phần trăm và cao hơn CNN embedding 14,01 điểm. Trên cùng Test theo ảnh, ResNet18 đứng đầu với 94,77% Accuracy và Fusion đạt 83,04%. Lợi thế đo được của Fusion là thời gian từ byte ảnh đến nhãn trên CPU của nhóm, p50 10,54 ms so với 117,71 ms của ResNet18. Demo cho xem đặc trưng trung gian và sáu quyết định SVM theo cặp. [Bảng đối chiếu và điều kiện đo](BENCHMARK_REVIEW.md)

**Đã đánh giá trên bệnh nhân mới như thế nào?** MRI v1 thiếu mã ca nên kết quả cũ tính theo ảnh. Trong đợt mới, nhóm huấn luyện lại trên Figshare và Gazi, tách đủ 333 bệnh nhân theo mã ca và giữ 67 ca cho Test. Fusion dùng ResNet18 nhận ra 15/17 ca `meningioma`, so với 14/17 của ResNet18. ResNet18 được chọn theo Validation và Fusion dùng CNN nhỏ có p50 8,05 ms trên máy đo. Hai nguồn có cơ cấu nhãn và chuỗi chụp khác nhau. Đánh giá ngoài cơ sở vẫn cần dữ liệu độc lập đủ bốn lớp. [Benchmark tách theo bệnh nhân](PATIENT_BENCHMARK.md)

## Từ tệp ảnh đến dự đoán

**Bài toán là gì?** Mỗi đầu vào là một ảnh MRI 2D. Mô hình trả bốn logit theo thứ tự glioma, meningioma, no tumor và pituitary. Demo lấy argmax làm nhãn và dùng softmax để hiển thị phân bố điểm của bốn lớp. Điểm softmax chưa được hiệu chuẩn.

**Vì sao dùng convolution?** Một kernel quét khắp ảnh để tìm mẫu cục bộ như cạnh và kết cấu. Chia sẻ cùng bộ trọng số ở mọi vị trí giữ số tham số thấp hơn kết nối toàn phần trực tiếp trên ảnh. Custom CNN dùng bốn lớp tích chập với 24, 48, 96 và 128 kênh, BatchNorm và ReLU. Stride và MaxPool giảm kích thước không gian. Global average pooling biến mỗi bản đồ đặc trưng cuối thành một giá trị, rồi dropout và Linear tạo bốn logit.

**ResNet giải quyết vấn đề gì?** Shortcut cho block học phần dư (F(x)) trước khi cộng lại đầu vào (x), tạo đường cho gradient qua nhiều block. Project lấy ResNet18 đã huấn luyện trên ImageNet, thay `fc` và tinh chỉnh `layer4`.

**EfficientNet-B0 có đặc điểm gì?** B0 là kiến trúc cơ sở của họ EfficientNet. MBConv dùng depthwise convolution và squeeze-and-excitation để xử lý không gian và điều chỉnh trọng số theo kênh. Nghiên cứu EfficientNet mở rộng độ sâu, độ rộng và độ phân giải theo một hệ số phối hợp. Project thay Linear trong classifier và tinh chỉnh hai stage cuối của `features`.

**Transfer learning là gì?** Giá trị tham số trước huấn luyện trên ImageNet là điểm khởi đầu. Những khối đóng băng giữ tham số và thống kê BatchNorm. Phần cuối học với learning rate thấp hơn head mới. Các thiết lập này nằm trong `src/models.py` và `configs/`.

## Huấn luyện và đánh giá

**Forward và backprop hoạt động thế nào?** Forward đưa batch `N × 3 × 224 × 224` qua CNN để tạo ma trận `N × 4`. Cross-entropy so sánh từng hàng logit với chỉ số lớp. Backprop dùng quy tắc chuỗi tính gradient theo tham số có thể huấn luyện. AMP dùng autocast FP16 ở các phép phù hợp và GradScaler hỗ trợ ổn định gradient. Hai microbatch kích thước 16 được cộng gradient rồi cập nhật với một batch hiệu dụng 32.

**Tại sao dùng CrossEntropyLoss?** Mỗi ảnh có đúng một nhãn trong bốn lớp. Cross-entropy kết hợp log-softmax ổn định số học và negative log-likelihood của nhãn đúng. Mã truyền logit thẳng vào loss. Phần softmax được dùng khi đánh giá và trình diễn.

**AdamW cập nhật ra sao?** AdamW theo dõi trung bình trượt của gradient và bình phương gradient để điều chỉnh độ lớn cập nhật cho từng tham số, đồng thời áp dụng weight decay độc lập. Scheduler dùng macro F1 validation để giảm learning rate khi chững lại. Early stopping dừng sau năm epoch liên tiếp không cải thiện. `last.pt` giữ optimizer, scheduler và trạng thái ngẫu nhiên để tiếp tục.

**Overfitting là gì?** Mô hình có thể nhớ tập Train và mất khả năng khái quát. Theo dõi cặp đường cong Train/Validation, nhất là khi loss Train tiếp tục giảm và loss Validation tăng hoặc chênh lệch accuracy mở rộng. Phép học thuộc 16 ảnh là kiểm tra pipeline trên chính các ảnh đó, kết quả của phép thử tách biệt với đánh giá Test.

**Tại sao chia ba tập?** Train cập nhật trọng số. Validation chọn epoch và mô hình. Test đo kết quả sau khi đã khóa lựa chọn. Giữ một đại diện theo nhóm trùng và ưu tiên ảnh từ Testing của bộ gốc. Chia Validation từ phần Training còn lại. Không có mã bệnh nhân để xác nhận các tập độc lập ở cấp người.

**Accuracy và F1 khác nhau thế nào?** Accuracy là tỷ lệ dự đoán đúng trên tất cả ảnh. F1 của lớp là trung bình điều hòa của precision và recall. Macro F1 lấy trung bình F1 của bốn lớp với trọng số bằng nhau. Đọc thêm từng hàng confusion matrix để thấy loại lỗi mà một số tổng có thể che khuất.

## Grad-CAM và giới hạn

**Grad-CAM tạo ảnh nhiệt ra sao?** Lấy gradient của logit dự đoán theo tensor đặc trưng cuối. Trung bình gradient theo không gian để lấy trọng số từng kênh. Cộng có trọng số các feature map, áp ReLU, nội suy về 224 × 224 và chuẩn hóa. `src/inference.py` làm các bước này với hook tạm, cũng dùng khi chạy Streamlit.

**Cách giải thích một ví dụ?** Nêu nhãn gốc, nhãn dự đoán và điểm softmax. Chỉ ra vùng mà mô hình dựa vào và quan sát các trường hợp đúng lẫn sai. Grad-CAM hiển thị ảnh hưởng đến quyết định mô hình. Bản đồ có độ phân giải thấp từ tầng cuối và không cung cấp đường biên u hay kết luận y khoa.

**Hạn chế chính là gì?** Benchmark thiếu ID bệnh nhân và thông tin chuỗi chụp, có trùng hình và khác biệt nguồn. Bộ lọc giảm trùng đã phát hiện. Mô hình chưa được kiểm định trên nguồn độc lập và có thể học đặc trưng nền, viền hoặc quy trình thu ảnh. Demo dùng cho học tập và nghiên cứu.

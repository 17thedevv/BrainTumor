# Hướng dẫn bảo vệ đồ án

## Chọn nội dung trình diễn

**Mô hình chính được chọn thế nào?** ResNet18 `EXP-02` đạt 86,95% Macro F1 trên cùng 67 ca Validation ở cấu hình lấy lát `tighter_axial`. Đây là điểm cao nhất trong ba checkpoint đối chiếu. Fusion ResNet18 đúng thêm một ca trên Test nội bộ đã khóa. [Benchmark chốt mô hình](FINAL_MODEL_BENCHMARK.md)

**Vì sao trình diễn Feature Fusion?** Demo cho xem HOG, GLCM, embedding CNN và sáu quyết định SVM theo cặp. Đối chứng trên 67 ca Validation cho thấy ghép riêng HOG với CNN nhỏ tăng 10,18 điểm Macro F1, với khoảng bootstrap 95% chứa 0. Ghép riêng từng khối với embedding ResNet18 giữ nguyên nhãn cấp ca. [Hướng dẫn demo](HOC_TU_DAU_MRI_FEATURE_FUSION.md) · [Đối chứng HOG và GLCM](TEXTURE_ABLATION_VALIDATION.md)

**Vì sao dùng HOG và GLCM?** HOG tóm tắt hướng gradient cục bộ, còn GLCM mô tả cách các mức xám xuất hiện cùng nhau ở những hướng và khoảng cách đã định. Đối chứng ghép từng khối đo giá trị bổ sung so với embedding gốc. CNN nhỏ hưởng lợi rõ nhất từ HOG trong phép ghép riêng. Cân khối HOG + GLCM đưa CNN nhỏ từ 72,46% lên 84,07% Macro F1 trên Validation. Ba biến thể cân khối và PCA giữ nguyên dự đoán cấp ca với embedding ResNet18. [Kiểm toán nghiên cứu](RESEARCH_AUDIT.md)

**Vì sao dùng SVM?** SVM tuyến tính cho phép so sánh đầu vào HOG, GLCM và embedding sau chuẩn hóa trong cùng họ mô hình, đồng thời quan sát được điểm phân cách. Phép thử giữ thiết lập đầu phân loại khi đổi khối đặc trưng. Báo cáo tách kết quả của SVM trên embedding ResNet18 khỏi ResNet18 `EXP-02` dùng đầu phân loại CNN. [Kiểm toán nghiên cứu](RESEARCH_AUDIT.md)

**Đã đánh giá trên bệnh nhân mới như thế nào?** MRI v1 thiếu mã ca nên kết quả cũ tính theo ảnh. Benchmark Figshare–Gazi tách đủ 333 bệnh nhân theo mã ca và giữ 67 ca cho Test nội bộ. Hai Test ngoài nguồn có 80 và 44 ca. ResNet18 đạt 15,17% và 22,11% Macro F1 cấp ca trên hai tập đó. [Benchmark tách theo bệnh nhân](PATIENT_BENCHMARK.md) · [Test ngoài nguồn V1](EXTERNAL_MRI_TEST.md) · [Test ngoài nguồn V2](EXTERNAL_MRI_TEST_V2.md)

**Vì sao Fusion ResNet18 đứng đầu pilot V3?** Cả hai mô hình ResNet18 đúng 6 ca `glioma`. Fusion đúng cả 8 ca `notumor`, còn `EXP-02` đúng 5 ca. Cả hai bỏ sót toàn bộ `meningioma` và `pituitary`. Pilot chỉ có 32 ca, mỗi nhãn đến từ một bộ dữ liệu. Kết quả lựa chọn mô hình vẫn dựa trên 67 ca Validation Figshare–Gazi. [Kiểm chứng V3](RESEARCH_AUDIT.md#phase-5--pilot-ngoài-nguồn-v3)

## Từ tệp ảnh đến dự đoán

**Bài toán là gì?** Mỗi đầu vào là một ảnh MRI 2D, với một trong bốn nhãn `glioma`, `meningioma`, `notumor` và `pituitary`. CNN trả bốn logit để phân loại. Demo Feature Fusion ghép đặc trưng ảnh với embedding CNN rồi dùng SVM để dự đoán nhãn.

**Vì sao dùng convolution?** Một kernel quét khắp ảnh để tìm mẫu cục bộ như cạnh và kết cấu. Chia sẻ cùng bộ trọng số ở mọi vị trí giữ số tham số thấp hơn kết nối toàn phần trực tiếp trên ảnh. Custom CNN dùng bốn lớp tích chập với 24, 48, 96 và 128 kênh, BatchNorm và ReLU. Stride và MaxPool giảm kích thước không gian. Global average pooling biến mỗi bản đồ đặc trưng cuối thành một giá trị, rồi dropout và Linear tạo bốn logit.

**ResNet giải quyết vấn đề gì?** Shortcut cho block học phần dư (F(x)) trước khi cộng lại đầu vào (x), tạo đường cho gradient qua nhiều block. Project lấy ResNet18 đã huấn luyện trên ImageNet, thay `fc` và tinh chỉnh `layer4`.

**EfficientNet-B0 có đặc điểm gì?** B0 là kiến trúc cơ sở của họ EfficientNet. MBConv dùng depthwise convolution và squeeze-and-excitation để xử lý không gian và điều chỉnh trọng số theo kênh. Nghiên cứu EfficientNet mở rộng độ sâu, độ rộng và độ phân giải theo một hệ số phối hợp. Project thay Linear trong classifier và tinh chỉnh hai stage cuối của `features`.

**Transfer learning là gì?** Giá trị tham số trước huấn luyện trên ImageNet là điểm khởi đầu. Những khối đóng băng giữ tham số và thống kê BatchNorm. Phần cuối học với learning rate thấp hơn head mới. Các thiết lập này nằm trong `src/models.py` và `configs/`.

## Huấn luyện và đánh giá

**Forward và backprop hoạt động thế nào?** Forward đưa batch `N × 3 × 224 × 224` qua CNN để tạo ma trận `N × 4`. Cross-entropy so sánh từng hàng logit với chỉ số lớp. Backprop dùng quy tắc chuỗi tính gradient theo tham số có thể huấn luyện. AMP dùng autocast FP16 ở các phép phù hợp và GradScaler hỗ trợ ổn định gradient. Hai microbatch kích thước 16 được cộng gradient rồi cập nhật với một batch hiệu dụng 32.

**Tại sao dùng CrossEntropyLoss?** Mỗi ảnh có đúng một nhãn trong bốn lớp. Cross-entropy kết hợp log-softmax ổn định số học và negative log-likelihood của nhãn đúng. Mã truyền logit thẳng vào loss. Phần softmax được dùng khi đánh giá và trình diễn.

**AdamW cập nhật ra sao?** AdamW theo dõi trung bình trượt của gradient và bình phương gradient để điều chỉnh độ lớn cập nhật cho từng tham số, đồng thời áp dụng weight decay độc lập. Scheduler dùng macro F1 validation để giảm learning rate khi chững lại. Early stopping dừng sau năm epoch liên tiếp không cải thiện. `last.pt` giữ optimizer, scheduler và trạng thái ngẫu nhiên để tiếp tục.

**Overfitting là gì?** Mô hình có thể nhớ tập Train và mất khả năng khái quát. Theo dõi cặp đường cong Train/Validation, nhất là khi loss Train tiếp tục giảm và loss Validation tăng hoặc chênh lệch accuracy mở rộng. Phép học thuộc 16 ảnh là kiểm tra pipeline trên chính các ảnh đó, kết quả của phép thử tách biệt với đánh giá Test.

**Tại sao chia ba tập?** Train cập nhật trọng số. Validation chọn epoch và mô hình. Test đo kết quả sau khi đã khóa lựa chọn. MRI v1 rà trùng theo ảnh và thiếu mã bệnh nhân. Benchmark Figshare–Gazi tách theo mã bệnh nhân.

**Accuracy và F1 khác nhau thế nào?** Accuracy là tỷ lệ dự đoán đúng trên tất cả ảnh. F1 của lớp là trung bình điều hòa của precision và recall. Macro F1 lấy trung bình F1 của bốn lớp với trọng số bằng nhau. Đọc thêm từng hàng confusion matrix để thấy loại lỗi mà một số tổng có thể che khuất.

## Grad-CAM và giới hạn

**Grad-CAM tạo ảnh nhiệt ra sao?** Lấy gradient của logit dự đoán theo tensor đặc trưng cuối. Trung bình gradient theo không gian để lấy trọng số từng kênh. Cộng có trọng số các feature map, áp ReLU, nội suy về 224 × 224 và chuẩn hóa. `src/inference.py` làm các bước này với hook tạm, cũng dùng khi chạy Streamlit.

**Cách giải thích một ví dụ?** Nêu nhãn gốc và nhãn dự đoán. Với demo Feature Fusion, xem điểm phân cách của SVM và vùng ảnh ảnh hưởng qua nhánh CNN. Grad-CAM minh họa ảnh hưởng đến quyết định mô hình. Bản đồ có độ phân giải thấp từ tầng cuối và không cung cấp đường biên u hay kết luận y khoa.

**Hạn chế chính là gì?** Hiệu năng trên các tập độc lập còn thấp. Thành phần bệnh nhân, chuỗi chụp và quy tắc lấy lát thay đổi theo nguồn. Các đối chứng hiện có chưa đo riêng được đóng góp của từng yếu tố. Demo dùng cho học tập và nghiên cứu.

**Vì sao điểm ngoài nguồn giảm?** Probe dùng embedding phân biệt đúng nguồn của 28/28 ca `glioma` Validation. Các thống kê về histogram, độ sáng và viền đạt 95% balanced accuracy trên cùng nhóm. Trong 10 ca Gazi Validation, quy trình tuyển lát gốc đạt 67/67 lát có vùng u, còn ngưỡng tiền cảnh 55% đạt 43/110. Tín hiệu nguồn và độ phủ tổn thương có bằng chứng định lượng. Đóng góp riêng của tiêm tương phản và của chất lượng nhãn vẫn chưa được cô lập. [Kiểm toán nghiên cứu](RESEARCH_AUDIT.md)

**Đóng góp học thuật của đồ án là gì?** Nhóm chuyển từ benchmark thiếu mã ca sang benchmark có tách bệnh nhân, khóa checkpoint trước Test và dùng cùng ca Validation để đối chiếu. Nhóm đo được tín hiệu nguồn khi cố định nhãn, kiểm chứng vai trò của cách lấy lát, và định lượng khi nào HOG bổ sung giá trị cho embedding. Báo cáo công bố cả kết quả thấp ngoài nguồn và các đối chứng không cải thiện. [Kiểm toán nghiên cứu](RESEARCH_AUDIT.md)

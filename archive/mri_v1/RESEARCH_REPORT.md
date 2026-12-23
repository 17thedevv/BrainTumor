# Ứng dụng học sâu trong phân loại u não từ ảnh MRI

Báo cáo giai đoạn MRI v1 theo ảnh. [Benchmark chốt mô hình theo bệnh nhân](../../docs/FINAL_MODEL_BENCHMARK.md)

## Bài toán và dữ liệu

Đồ án so sánh ba CNN cho phân loại một ảnh 2D thành glioma, meningioma, no tumor hoặc pituitary. Đầu ra của demo là nhãn dự đoán, điểm softmax của bốn lớp và Grad-CAM. Phạm vi là nghiên cứu học máy và trình diễn trên benchmark.

Bộ Brain Tumor MRI Dataset của Masoud Nickparvar có 7.023 ảnh gốc. Sau khi kiểm tra ảnh hỏng, định dạng, nhãn thư mục và trùng lặp, còn 5.694 ảnh duy nhất theo tiêu chí audit. Test gồm 1.185 đại diện từ Testing gốc. Trong phần còn lại của Training gốc, 676 ảnh được lấy phân tầng làm Validation, 3.833 ảnh được dùng huấn luyện. Việc loại 1.329 ảnh làm số ảnh no tumor trong Train giảm còn 444, ít nhất trong bốn lớp. Phương pháp và phân bố đầy đủ nằm trong [DATASET.md](../../docs/DATASET.md). [Kaggle, phiên bản 1](https://www.kaggle.com/dsv/2645886)

## Tiền xử lý và huấn luyện

Ảnh được áp hướng EXIF, chuyển RGB và đưa vào khung vuông 224 × 224 có đệm giữ tỷ lệ. Train có xoay tối đa 8°, tịnh tiến tối đa 3,5% và biến thiên độ sáng, tương phản tối đa 8%. Validation và Test dùng phép biến đổi xác định. Cả ba mô hình dùng chuẩn hóa ImageNet giống nhau. [Minh họa tiền xử lý](../../reports/figures/preprocessing.png)

| ID | Kiến trúc và cách huấn luyện | LR head | LR khối tinh chỉnh | Epoch |
|---|---|---:|---:|---:|
| EXP-01 | 4 lớp convolution, BatchNorm, ReLU, MaxPool, global average pooling, dropout và Linear. Huấn luyện toàn bộ từ đầu. | 0,001 | — | 10 |
| EXP-02 | ResNet18 ImageNet với kết nối phần dư. Thay `fc` và tinh chỉnh `layer4`. | 0,001 | 0,0002 | 8 |
| EXP-03 | EfficientNet-B0 ImageNet với MBConv và squeeze-and-excitation. Thay Linear và tinh chỉnh hai stage cuối. | 0,001 | 0,00015 | 8 |

Kết nối phần dư tạo đường truyền qua block bằng phép cộng (F(x)+x). EfficientNet B0 là kiến trúc cơ sở của họ mạng được nghiên cứu bằng phương pháp mở rộng đồng thời độ sâu, độ rộng và độ phân giải. [He và cộng sự, 2016](https://openaccess.thecvf.com/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html) · [Tan và Le, 2019](https://proceedings.mlr.press/v97/tan19a.html)

Huấn luyện trên RTX 3050 Laptop 4 GB với microbatch 16, batch hiệu dụng 32, AMP FP16 và AdamW. Dùng CrossEntropyLoss trên logits và ReduceLROnPlateau theo macro F1 validation. Patience của early stopping là 5. Mọi lượt chính dùng seed 42 và đọc cùng manifest. Trước huấn luyện, forward/backward đã qua cho cả ba mô hình và Custom CNN học thuộc 16 ảnh sau khi thử khôi phục từ checkpoint epoch 2. Test và demo dùng FP32.

## Kết quả chính

Checkpoint chọn theo macro F1 của 676 ảnh Validation. Mã băm checkpoint, cấu hình và manifest được khóa trước khi đánh giá 1.185 ảnh Test. Bảng dùng các phép đo thực tế. [Khóa lựa chọn](../../reports/metrics/selection.json) · [Số liệu đầy đủ](../../reports/metrics/comparison.json)

| Mô hình | Epoch chọn | Macro F1 Val | Accuracy Test | Precision macro | Recall macro | Macro F1 Test | AUC OvR macro |
|---|---:|---:|---:|---:|---:|---:|---:|
| Custom CNN | 7 | 83,16% | 75,78% | 77,11% | 75,65% | 74,64% | 0,9186 |
| ResNet18 | 5 | 97,14% | 94,77% | 94,72% | 94,72% | 94,70% | 0,9940 |
| EfficientNet-B0 | 8 | 97,54% | 92,91% | 92,96% | 92,84% | 92,79% | 0,9917 |

| Mô hình | Tham số tổng / học | Checkpoint | Thời gian theo epoch | Đỉnh VRAM PyTorch | CPU p50 / p95 |
|---|---:|---:|---:|---:|---:|
| Custom CNN | 165.340 / 165.340 | 0,64 MiB | 140,1 s | 89,7 MiB | 3,12 / 5,00 ms |
| ResNet18 | 11.178.564 / 8.395.780 | 42,71 MiB | 124,0 s | 219,6 MiB | 33,18 / 41,71 ms |
| EfficientNet-B0 | 4.012.672 / 1.134.516 | 15,57 MiB | 120,3 s | 135,0 MiB | 23,95 / 48,67 ms |

VRAM là đỉnh cấp phát do allocator PyTorch ghi nhận. CPU chạy FP32, bốn luồng, batch 1, warm-up 12 lần và đo 80 lượt forward. Thời gian CPU loại tiền xử lý, Grad-CAM và chi phí Streamlit. Thời gian huấn luyện cộng thời gian train và validation theo epoch. [Biểu đồ so sánh](../../reports/figures/comparison.png)

EfficientNet-B0 đứng đầu Validation và được dùng cho demo. ResNet18 cao hơn 1,86 điểm phần trăm Accuracy và 1,92 điểm Macro F1 trên Test ở lần đo này. Kết quả Test được báo cáo theo kế hoạch đã khóa. EfficientNet-B0 có checkpoint nhỏ hơn ResNet18 và median forward CPU thấp hơn. Custom CNN nhỏ và nhẹ nhất, với mức chênh lớn về độ chính xác. Kết quả chính gộp tác động của kiến trúc, trọng số khởi tạo và phần mô hình được tinh chỉnh.

## Thí nghiệm bổ sung trên Validation

Các biến thể chạy tám epoch trên cùng manifest. Mỗi phép chỉ thay đổi một yếu tố so với đối chứng. Bảng báo cáo macro F1 Validation tại epoch tốt nhất. Các biến thể này chỉ phân tích độ nhạy sau khi khóa ba checkpoint dùng Test. [Số liệu bổ sung](../../reports/metrics/optional_validation.json)

| Thay đổi | Đối chứng | Macro F1 Val đối chứng | Macro F1 Val biến thể | Chênh lệch điểm phần trăm |
|---|---|---:|---:|---:|
| Tắt augmentation | ResNet18 seed 42 | 97,137% | 97,683% | +0,546 |
| Đóng băng toàn bộ backbone | ResNet18 seed 42 | 97,137% | 90,088% | −7,050 |
| Dùng seed 43 | EfficientNet-B0 seed 42 | 97,537% | 97,493% | −0,045 |

Tinh chỉnh `layer4` cải thiện macro F1 Validation so với chỉ học head ở cấu hình ResNet18 này. Tắt augmentation cải thiện nhẹ trên một seed và một tập Validation. Kết quả đó chưa đủ để kết luận tác dụng của augmentation trên dữ liệu ngoài nguồn. Hai seed của EfficientNet-B0 cho macro F1 Validation gần nhau trên cùng cách chia ảnh.

## Thử thêm các bộ siêu tham số

Sáu lượt dùng 676 ảnh Validation, seed 42 và ngân sách 10 epoch cho Custom CNN, 8 epoch cho mỗi mô hình chuyển giao. Các lượt giữ augmentation và batch hiệu dụng 32 của đối chứng. Mỗi dòng lấy kết quả từ epoch đạt macro F1 Validation cao nhất. [Kế hoạch](../../configs/tuning.json) · [Số đo và mã băm checkpoint](../../reports/metrics/hyperparameter_tuning.json)

| ID | Thay đổi so với đối chứng | Epoch chọn | Accuracy Val | Macro F1 Val | Chênh lệch điểm phần trăm |
|---|---|---:|---:|---:|---:|
| TUNE-01-LR | Custom CNN, LR 0,001 → 0,0004 | 10 | 91,57% | **92,06%** | +8,90 |
| TUNE-01-BATCH | Custom CNN, microbatch 16 → 32 | 10 | 90,38% | 89,82% | +6,66 |
| TUNE-02-LR | ResNet18, LR head 0,0005 và backbone 0,0001 | 7 | 97,34% | 97,19% | +0,06 |
| TUNE-02-WD | ResNet18, weight decay 0,0001 → 0,01 | 5 | 97,19% | **97,28%** | +0,14 |
| TUNE-03-LR | EfficientNet-B0, LR head 0,002 và backbone 0,0003 | 8 | 97,78% | **97,78%** | +0,24 |
| TUNE-03-WD | EfficientNet-B0, weight decay 0,0001 → 0,01 | 8 | 97,63% | 97,54% | 0,00 |

Custom CNN có mức tăng lớn nhất so với đối chứng khi giảm learning rate. Microbatch lớn hơn cũng tăng macro F1 Validation, với cùng batch hiệu dụng và số lượt cập nhật. EfficientNet-B0 với learning rate gấp đôi đạt macro F1 cao nhất trong sáu lượt mới. Các chênh lệch của hai mô hình chuyển giao đều nhỏ trên một seed và một Validation, nên chưa đủ căn cứ kết luận hiệu quả trên dữ liệu mới. Các lượt thay đổi từng thiết lập riêng lẻ.

## Kết quả theo lớp và phân tích lỗi

Bảng ghi F1 Test từng lớp. Precision, recall, F1 và số ảnh theo lớp của ba mô hình có trong JSON tương ứng.

| Lớp | Số ảnh Test | Custom CNN | ResNet18 | EfficientNet-B0 |
|---|---:|---:|---:|---:|
| Glioma | 299 | 74,07% | 97,00% | 96,11% |
| Meningioma | 291 | 56,07% | 90,37% | 85,41% |
| No tumor | 295 | 80,12% | 94,72% | 90,97% |
| Pituitary | 300 | 88,30% | 96,73% | 98,68% |

- **Custom CNN.** Nhầm 95 meningioma thành no tumor và 89 glioma thành meningioma. Loss Train đi xuống, trong khi loss Validation tăng đột biến ở nhiều epoch, gồm 0,554 ở epoch 8 lên 2,402 ở epoch 9. Điều này cho thấy dự đoán ngoài tập Train thiếu ổn định. Các số đo chưa đủ để quy nguyên nhân cho một thành phần kiến trúc. [Đường cong](../../reports/figures/EXP-01_learning.png) · [Ma trận](../../reports/figures/EXP-01_confusion.png) · [Chỉ số](../../reports/metrics/EXP-01_test.json)
- **ResNet18.** 14 meningioma bị đoán thành no tumor và 12 thành pituitary. Sau epoch 5, loss Train đi từ 0,055 xuống 0,029 và loss Validation tăng từ 0,100 lên 0,109. Chọn checkpoint ở epoch 5 tránh dùng các epoch cuối có macro F1 validation thấp hơn. [Đường cong](../../reports/figures/EXP-02_learning.png) · [Ma trận](../../reports/figures/EXP-02_confusion.png) · [Chỉ số](../../reports/metrics/EXP-02_test.json)
- **EfficientNet-B0.** 43 meningioma bị đoán thành no tumor, chiếm 51,2% trong 84 lỗi. Recall meningioma là 81,44%, thấp nhất trong bốn lớp. Ở epoch 8, Accuracy Train là 98,83% và Validation là 97,63%. Chênh lệch rộng hơn giữa Validation và Test, cùng sự tập trung lỗi ở meningioma, cho thấy kết quả phụ thuộc vào tập đánh giá. Các ảnh lỗi có sự khác nhau về mặt cắt, độ tương phản và mức đậm vùng viền. Để xác định tác động từng yếu tố cần metadata nguồn và phép đánh giá riêng. [Đường cong](../../reports/figures/EXP-03_learning.png) · [Ma trận](../../reports/figures/EXP-03_confusion.png) · [Chỉ số](../../reports/metrics/EXP-03_test.json) · [Ảnh lỗi](../../reports/figures/test_errors.png)

## Grad-CAM

Grad-CAM lấy gradient của logit lớp dự đoán theo activation của lớp đặc trưng cuối. Trung bình gradient theo chiều không gian tạo trọng số kênh. Tổng activation có trọng số sau ReLU được nội suy, chuẩn hóa và chồng lên khung 224 × 224. Hình thực tế có bốn dự đoán đúng và bốn dự đoán sai từ Test, gồm một ví dụ mỗi lớp trong mỗi nhóm. [Selvaraju và cộng sự, 2017](https://openaccess.thecvf.com/content_ICCV_2017/html/Selvaraju_Grad-CAM_Visual_Explanations_ICCV_2017_paper.html) · [Ví dụ Grad-CAM](../../reports/figures/gradcam_examples.png)

Ở ảnh meningioma dự đoán đúng `Te-me_0220.jpg`, bản đồ tập trung gần vùng tròn có độ sáng cao. Với `Te-me_0111.jpg`, mô hình dự đoán no tumor với softmax 99,99% và tập trung nhiều ở nửa dưới ảnh, xa vùng sáng hình tròn ở phía trên. Trong ví dụ pituitary dự đoán đúng `Te-piTr_0003.jpg`, bản đồ lan ra tới viền ảnh. Các ví dụ cho thấy mô hình có thể dựa vào vùng rộng và vẫn dự đoán sai khi điểm softmax cao. Grad-CAM mô tả ảnh hưởng tương đối đến logit. Bản đồ này không dùng để phân vùng, xác định vị trí khối u hay kết luận y khoa. [Dữ liệu ví dụ](../../reports/metrics/gradcam.json)

## Giới hạn và hướng phát triển

Thiếu ID bệnh nhân và định danh nguồn từng ảnh, do đó số đo là theo ảnh và vẫn có thể chịu ảnh hưởng của các lát cắt cùng bệnh nhân ngoài khả năng phát hiện bằng hash và SSIM. Nhãn được lấy từ thư mục nguồn và chưa được thẩm định độc lập. Có khác biệt về độ tương phản, mặt cắt và nền ảnh. Điểm softmax chưa được hiệu chuẩn. Ba mô hình chính dùng cùng một seed, với một seed lặp lại cho EfficientNet-B0 trên Validation. Kết quả thiếu đánh giá ngoài nguồn, ngoài cơ sở và theo nhóm bệnh nhân.

Các bước nghiên cứu tiếp theo gồm xác minh nguồn và nhãn từng ảnh, dùng cohort có mã bệnh nhân để chia theo nhóm, đánh giá trên nguồn độc lập và đo hiệu chuẩn. Việc triển khai hiện tại giới hạn ở demo nghiên cứu và học tập. [Hướng dẫn chạy lại](../../README.md)

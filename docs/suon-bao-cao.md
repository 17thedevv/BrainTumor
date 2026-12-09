# Sườn báo cáo đồ án MRI feature fusion

Tên đề tài đề xuất là “So sánh đặc trưng HOG–GLCM, biểu diễn CNN và đặc trưng ghép trong phân loại ảnh MRI u não”. Sườn dưới đây hướng dẫn nội dung cần viết, số liệu đã có và minh chứng cần đưa vào báo cáo. Kết quả hiện tại là thí nghiệm thăm dò trên Kaggle bốn lớp.

## Phân công thực hiện

Lương Văn Trà là nhóm trưởng, phụ trách chọn siêu tham số và huấn luyện. Lương Văn Vũ phụ trách kiểm thử, đánh giá và viết báo cáo. Lê Trung Kiên phụ trách thu thập và làm sạch dữ liệu. Bảng nhiệm vụ và sản phẩm bàn giao chi tiết ở phan-cong-nhom.md.

## Tóm tắt

Viết khoảng 150–250 từ về mục tiêu, nguồn dữ liệu, ba nhánh so sánh, cách đánh giá và phát hiện chính. Nêu 10.464 ảnh tải về, 7.311 ảnh giữ lại, ba fold theo cụm ảnh và macro-F1 0,780 / 0,668 / 0,786 ở mức 100% cụm train. Kết thúc bằng giới hạn thiếu mã bệnh nhân và ngân sách CNN hai epoch.

## Chương 1. Giới thiệu

### 1.1 Bài toán

Mô tả đầu vào là một ảnh MRI xám và đầu ra là một trong bốn nhãn glioma, meningioma, no tumor, pituitary. Phân biệt phân loại ảnh với phân đoạn vùng u. Giải thích mục đích của app là minh họa mô hình nghiên cứu.

### 1.2 Mục tiêu và câu hỏi nghiên cứu

So sánh cùng một bộ phân loại SVM khi thay đổi biểu diễn đầu vào. Đặt câu hỏi liệu CNN embedding có bổ sung thông tin cho HOG và GLCM, và xu hướng thay đổi khi dùng 25%, 50%, 100% cụm train. Xác định macro-F1 là thước đo chính.

### 1.3 Phạm vi và đóng góp

Liệt kê việc kiểm kê dữ liệu, xử lý trùng lặp, so sánh công bằng ba nhánh và xây dựng demo. Ghi rõ đánh giá theo cụm ảnh đã phát hiện trùng, thông tin bệnh nhân chưa xác minh. Nêu máy CPU và ngân sách huấn luyện thấp để giới hạn phạm vi kết luận.

## Chương 2. Cơ sở phương pháp

### 2.1 HOG

Giải thích gradient biểu thị biến thiên cường độ và histogram hướng gradient mô tả cấu trúc cục bộ. Trình bày các bước tính gradient, chia cell, gom block và chuẩn hóa. Cấu hình ảnh 48×48, 9 hướng, cell 8×8, block 2×2. Có thể vẽ sơ đồ ảnh → gradient → histogram → vector 900 chiều.

### 2.2 GLCM

Giải thích ma trận đồng xuất hiện mức xám theo khoảng cách và hướng. Dùng 16 mức, khoảng cách 1 và 3 pixel, hướng 0°, 45°, 90°, 135°. Trích contrast, homogeneity, energy, correlation tạo 32 chiều. Ghép với HOG thành 932 chiều. Mô tả ý nghĩa từng thống kê bằng ngôn ngữ dễ hiểu.

### 2.3 CNN embedding

Trình bày CNN học có giám sát từ đầu. Kiến trúc gồm Conv 1→8, ReLU, MaxPool; Conv 8→16, ReLU; adaptive average pooling 3×3; flatten 144; Linear 144→32, ReLU. Đầu tuyến tính 32→4 dùng khi học CNN. Sau huấn luyện, dùng vector 32 chiều trước đầu phân loại làm đầu vào SVM.

### 2.4 SVM và ghép đặc trưng

Giải thích siêu phẳng phân loại, tham số C điều khiển đánh đổi giữa biên và lỗi train. Cả ba nhánh dùng StandardScaler và SVM kernel tuyến tính, class_weight=balanced. Phép ghép trực tiếp tạo vector 964 chiều. Chuẩn hóa từng chiều được fit chỉ trên train của lượt tương ứng.

## Chương 3. Lựa chọn và xây dựng dữ liệu

### 3.1 Tiêu chí chọn nguồn

Nêu tiêu chí nhãn phù hợp bốn lớp, ảnh đọc được bằng thư viện chuẩn, khả năng tải công khai, giấy phép được công bố, nguồn gốc có thể truy vết. Kiểm tra thông tin bệnh nhân trước khi quyết định phương án chia tập. Ghi ngày thu thập 09/12/2026 và phiên bản thực tải.

### 3.2 Hai bộ Kaggle được thu thập

Lập bảng nguồn Masoud Nickparvar v2 có 7.200 ảnh và SARTAJ v3 có 3.264 ảnh. Metadata API tải cùng lượt ghi CC BY 4.0 cho Masoud và MIT cho SARTAJ. Giữ ghi công nguồn gốc và giấy phép trong hồ sơ dự án. Masoud đã tổng hợp Figshare, SARTAJ, Br35H nên việc gộp hai ZIP phải kiểm tra trùng lặp. Con số mô tả cũ 7.023 khác số tệp của phiên bản đã tải, báo cáo dùng số đếm thực tế.

### 3.3 Chuẩn hóa nhãn và ảnh

Ánh xạ glioma_tumor → glioma, meningioma_tumor → meningioma, pituitary_tumor → pituitary và no_tumor → notumor. Chuyển ảnh về xám, resize bilinear 48×48, chuẩn hóa min–max riêng ảnh và lượng tử hóa 8 bit. Loại ảnh không có biến thiên mức xám. Tên thư mục gốc được giữ trong hồ sơ nguồn để truy vết.

### 3.4 Phát hiện trùng lặp và nhãn mâu thuẫn

Tính SHA-256 trên tensor sau tiền xử lý để nhận diện bản trùng chính xác ở đầu vào mô hình. Dùng pHash DCT 63 bit và khoảng cách Hamming ≤4 để tạo cạnh gần trùng, lấy thành phần liên thông làm cluster_id. Cách ly toàn bộ cụm có nhiều nhãn, sau đó giữ một đại diện cho mỗi tensor trùng chính xác. Thuật toán chưa được chuyên gia kiểm tra thủ công, có thể gom dư hoặc bỏ sót ảnh liên quan. Tập quy tắc làm sạch được cố định trước khi chạy mô hình.

### 3.5 Kiểm kê dữ liệu cuối

Đưa bảng luồng 10.464 ảnh thô → 7.428 tensor khác nhau trước cách ly → 7.311 ảnh giữ lại trong 5.192 cụm. Có 27 cụm nhãn mâu thuẫn chứa 157 ảnh thô bị cách ly. Các số cách ly và trùng lặp có giao nhau, cần tránh trừ hai lần. Sau làm sạch có glioma 2.229, meningioma 1.659, no tumor 1.661, pituitary 1.762. Chèn biểu đồ số ảnh từng lớp và ghi rõ đây là số ảnh.

## Chương 4. Thiết kế và thực hiện thí nghiệm

### 4.1 Đơn vị chia tập

Một cluster_id là cụm ảnh giống nhau theo thuật toán. Hai ZIP không cung cấp PID đã xác minh. Giữ tất cả ảnh cùng cụm trong một tập, nhưng các lát cắt khác nhau của một người vẫn có thể nằm ở hai tập. Vì vậy, kết quả này không chứng minh khả năng tổng quát sang bệnh nhân mới.

### 4.2 Outer cross-validation

Dùng ba fold phân tầng theo nhãn cụm, seed chính 37. Mỗi lượt giữ một fold làm test. Các phương pháp dùng cùng test và cùng các tập train. Chia lại từ dữ liệu đã làm sạch, thay cho thư mục Training/Testing gốc. Lưu nhóm và số ảnh từng lớp của mỗi lượt trong results/experiment.json.

### 4.3 Các tỷ lệ dữ liệu lồng nhau

Xáo danh sách cụm train trong từng lớp một lần ở mỗi outer fold. Lấy các tiền tố 25%, 50%, 100%, làm tròn lên từng lớp. 25% là tập con của 50%, 50% là tập con của 100%. Các tỷ lệ tính theo cụm, số ảnh tương ứng có thể khác tỷ lệ danh nghĩa.

### 4.4 Inner CV chọn tham số

Dùng tối đa ba inner fold trên đúng tập con outer train. CNN chỉ học trên inner train. Fit scaler trên inner train rồi đánh giá SVM ở inner validation. Thử C={0.1,1,10}, chọn theo macro-F1 validation trung bình, hòa điểm chọn C nhỏ hơn. Sau chọn C, học lại CNN và scaler trên toàn bộ tập con outer train trước khi đánh giá outer test. Với lớp quá nhỏ, giảm số fold hoặc bỏ lượt có ghi lý do. Lượt Kaggle hiện tại hoàn tất 27 kết quả, không có lượt bị bỏ.

### 4.5 Cấu hình học CNN

Adam learning rate 0,002, cross-entropy, hai epoch, batch tối đa 32, tensor chia 255. Không dùng pretrained. CNN được học lại trong từng inner fold và từng tỷ lệ. Hai nhánh cần CNN chia sẻ cùng biểu diễn trong đúng lượt đó. Đặc trưng thủ công tính độc lập từng ảnh nên có thể dùng chung qua các fold.

### 4.6 Thuật toán tổng quát

1. Tải, lưu metadata và checksum hai ZIP.
2. Đọc ảnh, chuẩn hóa nhãn, phát hiện trùng và cách ly cụm nhãn mâu thuẫn.
3. Tạo manifest gồm path, cluster_id, label.
4. Tạo outer folds theo cụm và các tập con lồng nhau.
5. Trong từng inner fold, học CNN và fit ba pipeline SVM cho các C ứng viên.
6. Chọn C riêng từng nhánh, refit trên outer train rồi dự đoán cùng outer test.
7. Lưu macro-F1, recall, confusion matrix và kiểm kê tập train/test.
8. Tổng hợp ba fold và phân tích giới hạn.

### 4.7 Thước đo

Trình bày precision, recall và F1 từng lớp. Macro-F1 là trung bình F1 của bốn lớp. Confusion matrix có hàng là nhãn thật, cột là nhãn dự đoán, theo thứ tự classes trong JSON. Báo cáo trung bình và độ lệch chuẩn mẫu giữa ba fold. Các fold có train chồng lấn nên SD không phải khoảng tin cậy độc lập.

## Chương 5. Kết quả và thảo luận

### 5.1 Bảng kết quả chính

| Tỷ lệ cụm train | HOG + GLCM | CNN | Ghép |
|---|---:|---:|---:|
| 25% | 0,716 ± 0,019 | 0,600 ± 0,049 | 0,716 ± 0,019 |
| 50% | 0,752 ± 0,005 | 0,599 ± 0,062 | 0,751 ± 0,002 |
| 100% | 0,780 ± 0,013 | 0,668 ± 0,014 | 0,786 ± 0,006 |

### 5.2 Phân tích theo lớp và fold

Từ results/folds.csv, đưa recall bốn lớp và confusion matrix cho từng fold ở 100%. Khi gộp các fold, cộng số đếm confusion matrix trước rồi tính recall. Nêu cụ thể cặp lớp dễ nhầm dựa trên số liệu. Chưa có kiểm định ý nghĩa cho mức tăng ghép so với thủ công khoảng 0,006 ở 100%.

### 5.3 Thảo luận

Bàn về ngân sách hai epoch và ảnh 48×48 có thể hạn chế CNN. Phép ghép tăng rất ít ở 100%, còn hai mức ít dữ liệu chưa cho lợi ích ổn định. Tách giả thuyết giải thích khỏi phát hiện đo được. Kết quả Kaggle và Cheng khác số lớp, dữ liệu và đơn vị nhóm nên không so sánh trực tiếp.

## Chương 6. Xây dựng ứng dụng demo

### 6.1 Yêu cầu chức năng

Người dùng mở app cục bộ, tải ảnh PNG/JPG, xem ảnh và nhãn dự đoán từ ba nhánh. App hiển thị thông tin checkpoint, lỗi ảnh và trạng thái xử lý. SVM trả nhãn, giao diện không hiển thị xác suất chưa được hiệu chỉnh.

### 6.2 Kiến trúc

Frontend HTML/CSS/JavaScript gọi /api/predict. Backend Python dùng đúng trích xuất đặc trưng, scaler và classifier đã lưu. Checkpoint được tái dựng từ train của outer fold 0, tỷ lệ 100%, với C đã chọn trong thí nghiệm. Kiểm tra confusion matrix trên phần test fold 0 khớp kết quả gốc trước khi lưu checkpoint.

### 6.3 Kịch bản trình diễn

Khởi chạy app, kiểm tra thông tin model, chọn ảnh chưa dùng trong train của checkpoint, chạy dự đoán và so sánh ba nhãn. Khi demo ảnh tùy ý không có nhãn xác minh, chỉ mô tả dự đoán. Đưa thêm tình huống tải tệp lỗi, ảnh đồng màu và ảnh quá lớn. Lưu ảnh chụp giao diện làm minh chứng trình diễn.

## Chương 7. Kết luận và hướng phát triển

Tóm tắt bộ dữ liệu đã kiểm kê, quy trình giảm trùng lặp và kết quả ba nhánh. Nêu giới hạn thiếu PID, nhãn tổng hợp chưa được chuyên gia kiểm tra, ngưỡng pHash chưa đánh giá độ nhạy và CNN ngân sách thấp. Đề xuất ưu tiên dữ liệu có PID thật, tăng ngân sách huấn luyện và kiểm tra nguồn độc lập. Mọi kết luận ở phạm vi nghiên cứu.

## Phụ lục và danh mục minh chứng

Đính kèm hướng dẫn chạy, cấu hình, seed, phiên bản thư viện và checksum trong results/data-audit.json. Sơ đồ cần có gồm pipeline dữ liệu, nested CV và kiến trúc CNN. Bảng cần có gồm nguồn dữ liệu, số ảnh sau từng bước, tham số, kết quả tổng hợp và recall. Mã nguồn tương ứng gồm prepare_data.py, experiment.py, demo_model.py và app.py.

## Nguồn cần ghi trong tài liệu tham khảo

- Masoud Nickparvar, Brain Tumor MRI Dataset, Kaggle v2. https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset
- Sartaj Bhuvaji và cộng sự, Brain Tumor Classification (MRI), Kaggle v3. https://www.kaggle.com/datasets/sartajbhuvaji/brain-tumor-classification-mri
- Jun Cheng, brain tumor dataset, Figshare v8. https://doi.org/10.6084/m9.figshare.1512427.v8
- Tài liệu phương pháp HOG, GLCM và SVM cần bổ sung bản gốc hoặc giáo trình giảng viên yêu cầu khi hoàn thiện báo cáo.

# Phân công nhóm đồ án MRI feature fusion

## Thành viên và phạm vi phụ trách

| Thành viên | Vai trò | Công việc chính | Sản phẩm bàn giao |
|---|---|---|---|
| Lương Văn Trà | Nhóm trưởng, phụ trách mô hình | Chốt thiết kế thí nghiệm sau khi nhận dữ liệu; chọn kiến trúc CNN và siêu tham số; thiết lập inner CV; huấn luyện ba nhánh; lưu checkpoint, cấu hình, seed và log; tổng hợp tiến độ nhóm | Mã huấn luyện, bảng không gian siêu tham số, cấu hình từng lượt, checkpoint, dự đoán ngoài mẫu và hướng dẫn chạy mô hình |
| Lương Văn Vũ | Phụ trách kiểm thử, đánh giá và báo cáo | Kiểm thử pipeline và app; kiểm tra trùng cụm giữa train/validation/test; tính và đối chiếu macro-F1, recall từng lớp, confusion matrix; phân tích lỗi; viết, tổng hợp báo cáo và chuẩn bị nội dung thuyết trình | Biên bản kiểm thử, bảng kết quả từng fold và tổng hợp, phân tích lỗi, báo cáo, slide và kịch bản demo |
| Lê Trung Kiên | Phụ trách dữ liệu | Tìm và kiểm tra nguồn Kaggle; lưu phiên bản, giấy phép và checksum; thống kê nhãn; chuẩn hóa ảnh và tên lớp; phát hiện ảnh trùng/gần trùng; cách ly cụm nhãn mâu thuẫn; tạo manifest và tài liệu dữ liệu | Script thu thập/làm sạch, metadata nguồn, kiểm kê trước/sau, manifest path–cluster_id–label và mô tả giới hạn dữ liệu |

## Phần việc cụ thể

### Lương Văn Trà

1. Xác định ba nhánh HOG + GLCM → SVM, CNN embedding → SVM và đặc trưng ghép → SVM.
2. Thiết lập cùng outer folds và cùng tập con 25/50/100% cho mọi nhánh.
3. Xây dựng CNN học từ đầu và lựa chọn không gian siêu tham số phù hợp máy của nhóm.
4. Chọn C bằng inner CV chỉ trên train, fit scaler trong từng lượt train, sau đó refit và xuất dự đoán test.
5. Ghi nhận cả cấu hình đã chạy và cấu hình dự kiến mở rộng. Kết quả hiện có dùng hai epoch, ảnh 48×48.
6. Bàn giao checkpoint và hợp đồng đầu vào/đầu ra cho phần demo. Nhóm trưởng duyệt tính nhất quán giữa dữ liệu, mô hình và kết quả trong báo cáo.

### Lương Văn Vũ

1. Kiểm tra đường chạy từ manifest đến kết quả và từ ảnh tải lên đến nhãn demo.
2. Kiểm tra cụm không chồng lấn, tỷ lệ train lồng nhau và test thống nhất giữa ba nhánh.
3. Kiểm thử ảnh lỗi, ảnh đồng màu, ảnh quá dung lượng, thiếu model và trường hợp chạy bình thường.
4. Tính chỉ số từ dự đoán ngoài mẫu, đối chiếu confusion matrix và số ảnh từng lớp. Tính SD giữa các fold, phân biệt với khoảng tin cậy.
5. Phân tích những cặp nhãn dễ nhầm và các giới hạn thiếu PID, nguồn dữ liệu tổng hợp, ngân sách huấn luyện thấp.
6. Viết các chương báo cáo theo sườn, nhận nội dung kỹ thuật từ Trà và Kiên; chuẩn bị slide, kịch bản và minh chứng kiểm thử.

### Lê Trung Kiên

1. Lưu URL, phiên bản, metadata, giấy phép và checksum ZIP của từng nguồn.
2. Kiểm đếm tệp thực tế, kiểm tra ảnh đọc được và ánh xạ thống nhất bốn nhãn.
3. Chuyển ảnh xám, resize và chuẩn hóa theo đúng cấu hình đã thống nhất với Trà.
4. Chạy SHA-256 trên đầu vào mô hình và pHash để gom ảnh trùng/gần trùng; cách ly các cụm có nhãn mâu thuẫn.
5. Xuất manifest và thống kê theo lớp, theo nguồn, trước/sau làm sạch. Xác định rõ cluster_id là cụm ảnh.
6. Kiểm tra sự tồn tại của PID thật. Với dữ liệu hiện tại, ghi thiếu PID và giới hạn đánh giá theo cụm ảnh.

## Luồng bàn giao

**Kiên → Trà và Vũ.** Bàn giao manifest đã cố định, script tái lập, kiểm kê lớp, phiên bản và checksum nguồn. Khi thay đổi dữ liệu, ghi lý do và xuất phiên bản manifest mới.

**Trà → Vũ.** Bàn giao cấu hình, nhóm train/test, dự đoán từng fold, checkpoint và log. Cấu hình huấn luyện được chốt trước khi đọc kết quả outer test để tránh điều chỉnh theo test.

**Vũ → cả nhóm.** Bàn giao bảng kết quả đã đối chiếu, danh sách lỗi, báo cáo và nội dung slide. Các phát hiện lỗi dữ liệu chuyển Kiên, lỗi mô hình chuyển Trà. Nếu cần chạy lại, ghi nhận thay đổi và dùng cùng quy trình đánh giá đã thống nhất.

## Tiêu chí hoàn thành

| Phần | Điều kiện nghiệm thu |
|---|---|
| Dữ liệu | Tái lập được manifest, kiểm kê khớp số ảnh, nhãn nhất quán trong cụm, nguồn và giấy phép có hồ sơ |
| Mô hình | Ba nhánh cùng split, chọn tham số trong train, kết quả có seed/cấu hình, checkpoint chạy suy luận được |
| Kiểm thử và đánh giá | Có kiểm tra pipeline/app, chỉ số khớp dự đoán và confusion matrix, giới hạn đánh giá được ghi rõ |
| Báo cáo và demo | Báo cáo theo sườn có minh chứng; demo tải ảnh và hiển thị ba dự đoán, thông báo lỗi hợp lệ |

Các đầu mục trên mô tả trách nhiệm thực hiện và kiểm tra của thành viên. Mã và kết quả có sẵn cần được mỗi người đọc, chạy lại phần phụ trách và hiểu trước khi trình bày.

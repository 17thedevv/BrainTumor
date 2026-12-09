# Thí nghiệm trên dữ liệu Kaggle bốn lớp

## Dữ liệu thu thập
Đã tải Masoud Nickparvar v2 và SARTAJ v3 qua API Kaggle. Tổng 10.464 tệp ảnh, gồm 7.200 và 3.264 ảnh. Số tệp thực tế khác các mô tả cũ. Metadata tải cùng ngày ghi CC BY 4.0 cho Masoud và MIT cho SARTAJ. Cần giữ ghi công các nguồn gốc khi sử dụng. Masoud tổng hợp Figshare, SARTAJ và Br35H. Do đó hai gói có phần trùng nguồn.

Nguồn Masoud: https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset
Nguồn SARTAJ: https://www.kaggle.com/datasets/sartajbhuvaji/brain-tumor-classification-mri

## Làm sạch và giới hạn nhóm
Ảnh RGB được chuyển xám, resize 48×48, min–max từng ảnh và lượng tử hóa 8 bit. SHA-256 tensor đầu vào nhận diện bản trùng chính xác. pHash DCT 63 bit với khoảng cách Hamming ≤4 tạo cạnh, thành phần liên thông gom ảnh gần trùng. Đây là phép phát hiện tự động, chưa có kiểm tra ảnh bằng chuyên gia, có thể bỏ sót hoặc gom dư. Cụm có nhãn khác nhau được cách ly toàn bộ. Sau đó giữ một đại diện cho mỗi tensor trùng chính xác.
Tổng 7428 tensor khác nhau trước cách ly; 27 cụm nhãn mâu thuẫn chứa 157 ảnh bị cách ly. Còn 7311 ảnh trong 5192 cụm. Có 1913 cụm nối hai nguồn. Các số này phụ thuộc quy tắc tiền xử lý và ngưỡng pHash.
Không có PID được xác minh trong hai ZIP. Mã cluster_id biểu thị cụm ảnh trùng, không phải mã bệnh nhân. Đánh giá này chỉ chứng minh cụm ảnh đã nhận diện không chồng lấn; các lát cắt khác nhau của cùng một người vẫn có thể nằm ở các tập khác nhau. Không được gọi kết quả này là patient-disjoint. Tên thư mục Training/Testing gốc được lưu trong dữ liệu nguồn nhưng thí nghiệm chia lại theo cụm.

## Phương pháp
Ba nhánh HOG+GLCM → SVM, CNN embedding → SVM và ghép → SVM giữ nguyên kiến trúc thí nghiệm Cheng. CNN hai tầng, embedding 32, Adam 0,002, 2 epoch, ảnh 48×48, CPU. Ba outer fold phân tầng theo nhãn cụm. 25/50/100% là tỷ lệ cụm train mỗi lớp, dùng các tiền tố lồng nhau. Test cố định giữa mọi tỷ lệ và nhánh. Inner CV tối đa ba fold, train lại CNN, fit scaler và chọn C trong {0,1; 1; 10} chỉ trên inner train/validation. Outer test không dùng để điều chỉnh. Không tái sử dụng CNN giữa các tỷ lệ. Seed 37.

## Kết quả
Bảng macro-F1 trung bình ± độ lệch chuẩn mẫu qua ba outer fold. Số đo theo ảnh; chưa có kiểm định ý nghĩa thống kê.
| Tỷ lệ cụm train | HOG+GLCM | CNN | Ghép |
|---|---:|---:|---:|
| 25% | 0.716 ± 0.019 | 0.600 ± 0.049 | 0.716 ± 0.019 |
| 50% | 0.752 ± 0.005 | 0.599 ± 0.062 | 0.751 ± 0.002 |
| 100% | 0.780 ± 0.013 | 0.668 ± 0.014 | 0.786 ± 0.006 |

Các lớp theo thứ tự glioma, meningioma, notumor, pituitary. CSV lưu recall, confusion matrix và số ảnh/cụm từng lớp, từng fold. Hàng confusion là nhãn thật, cột là dự đoán.

## Tái lập
Chạy Python 3.12, cài requirements.txt và torch từ chỉ mục CPU. Tải hai ZIP bằng các lệnh dưới đây, sau đó chạy bộ nhập và thí nghiệm. Bộ nhập xuất manifest có cluster_id; việc thiếu PID không được thay bằng mã giả bệnh nhân.
```bash
curl -fL https://www.kaggle.com/api/v1/datasets/download/masoudnickparvar/brain-tumor-mri-dataset -o kaggle-masoud.zip
curl -fL https://www.kaggle.com/api/v1/datasets/download/sartajbhuvaji/brain-tumor-classification-mri -o kaggle-sartaj.zip
python kaggle_prepare.py
python kaggle_experiment.py kaggle-clean/manifest.csv kaggle-results.json --epochs 2
```
Bộ nhập tự tạo kaggle_experiment.py từ experiment.py với trường nhóm đổi thành cluster_id và đánh dấu loại đánh giá. Chọn thư mục mới để tránh ghi đè. Trên Windows dùng curl.exe và python trong môi trường ảo. Chưa kiểm thử Windows/NVIDIA.

## Phạm vi kết luận
Đây là kết quả thăm dò bốn lớp theo cụm ảnh. Thiếu mã bệnh nhân, nhãn nguồn tổng hợp chưa được chuyên gia kiểm tra và CNN chỉ học hai epoch giới hạn diễn giải. Độ chính xác giữa Kaggle và Cheng không so sánh trực tiếp vì khác dữ liệu, số lớp và đơn vị nhóm. Kết quả phục vụ nghiên cứu, không dùng để chẩn đoán.
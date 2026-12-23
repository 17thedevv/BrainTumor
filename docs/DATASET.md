# Nguồn và kiểm tra dữ liệu

Dùng **Brain Tumor MRI Dataset**, Masoud Nickparvar, Kaggle phiên bản 1. Thẻ của phiên bản 1 ghi CC0 1.0. Metadata API mặc định hiện mô tả phiên bản 2 với CC BY 4.0. Quy trình tải ghim phiên bản 1 và ghi SHA-256 của ZIP. Tác giả tổng hợp từ figshare, SARTAJ và Br35H. Tác giả cho biết lớp no tumor lấy từ Br35H và ảnh glioma lấy từ figshare sau khi phát hiện vấn đề về nhãn trong SARTAJ. [Kaggle phiên bản 1](https://www.kaggle.com/dsv/2645886)

| Tập | Glioma | Meningioma | No tumor | Pituitary | Tổng |
|---|---:|---:|---:|---:|---:|
| Training gốc | 1.321 | 1.339 | 1.595 | 1.457 | 5.712 |
| Testing gốc | 300 | 306 | 405 | 300 | 1.311 |
| Train | 1.123 | 1.043 | 444 | 1.223 | 3.833 |
| Validation | 198 | 184 | 78 | 216 | 676 |
| Test | 299 | 291 | 295 | 300 | 1.185 |

Giải mã đủ 7.023 ảnh gồm 7.018 JPEG và 5 PNG. Chiều rộng 150–1.920 px, chiều cao 168–1.446 px, trung vị mỗi chiều 512 px. Không phát hiện tệp không đọc được, ảnh đồng nhất hoặc tên thư mục nhãn lạ. Tập Train lệch về lớp no tumor sau khi giảm trùng, vì lớp này có nhiều ảnh tương tự trong bộ gốc.

Bước đầu dùng SHA-256 theo tệp và theo pixel đã chỉnh hướng EXIF. Với cặp không trùng pixel, pHash 63 bit và Hamming ≤ 4 tạo ứng viên. SSIM trên phần tiền cảnh của ảnh xám thu nhỏ 64 × 64 với ngưỡng 0,92 lọc các trường hợp pHash bắt nhầm hình đầu hoặc nền tương tự. Ngưỡng được chốt từ kiểm tra trực quan trước lúc huấn luyện. Có 3.116 cặp qua bộ lọc, gồm 695 cặp trùng pixel và 2.421 cặp gần trùng. Có 1.122 cặp nối hai thư mục gốc. Không có cặp khác nhãn qua bộ lọc. Có 39 cặp khác nhãn chỉ qua pHash và cần xem như nghi vấn độ tương tự, chưa đủ căn cứ kết luận sai nhãn. Biểu đồ liên hệ và CSV ghi lại các ứng viên bị loại.

Ưu tiên một đại diện từ Testing cho mỗi nhóm liên thông. Loại 1.329 bản sao hoặc ảnh gần trùng khỏi manifest, gồm 126 ảnh Testing. Mỗi nhóm trùng xuất hiện ở một hàng duy nhất, do đó không có cặp được phát hiện nằm ở hai tập sau audit. Tập test dẫn xuất từ Testing và giữ nguyên nguồn ảnh theo lớp. Validation lấy khoảng 15% theo từng lớp từ Training còn lại bằng seed 42.

Archive chỉ gồm ảnh và các thư mục nhãn. Tên ảnh thiếu bảng mã bệnh nhân, chỉ định nguồn từng ảnh và thông tin về chuỗi chụp. Phép kiểm tra có thể bỏ sót ảnh xoay, cắt khác, hoặc các lát khác nhau cùng bệnh nhân. Nguồn tổng hợp và quan hệ giữa nguồn với lớp tạo nguy cơ mô hình học đặc điểm định dạng, viền hoặc kiểu chụp. Kiểm tra hai manifest đã khóa xác nhận toàn bộ các hàng thiếu mã ca. [Mức bao phủ theo từng tập](BENCHMARK_REVIEW.md#mức-giảm-trên-test-và-độc-lập-theo-bệnh-nhân)

Trong 1.203 ảnh bị loại từ thư mục Training, 753 ảnh thuộc cụm có ảnh Testing, 381 ảnh thuộc cụm có đại diện trong Train và 69 ảnh thuộc cụm có đại diện trong Validation. Một manifest thử nghiệm giữ thêm 288 ảnh khác pixel trong các cụm Train hiện tại, gồm 287 ảnh `notumor` và một ảnh `pituitary`. Đã đối chiếu đầu vào 48 × 48 và 72 × 72 của các ảnh bổ sung với Train và Validation. Bản này có 4.121 ảnh Train và dùng đúng các hàng Validation và Test của manifest ba CNN. Bản 4.121 ảnh được dùng cho checkpoint Fusion đã chọn `FF-IMG72-4121-S44`. [Khóa lựa chọn](../configs/feature_fusion_test_lock.json)

## Khảo sát nguồn bổ sung

- **Gazi Brains 2020 v2** có 50 ca glioma độ cao và 50 ca đối chứng. Cả hai nhóm có T1w. Đã tải thử một volume của mỗi nhóm, kiểm tra ZIP và đọc header NIfTI. Hai ca có kích thước 512 × 512 × 21 và 280 × 320 × 20. Ghi nhận mã ca, chuỗi chụp và quy tắc trích lát trước khi đưa dữ liệu 3D vào pipeline 2D. [Nguồn Gazi Brains v2](https://www.kaggle.com/datasets/gazibrains2020/gazi-brains-2020/versions/2) · [Bài mô tả dữ liệu](https://pubmed.ncbi.nlm.nih.gov/40567687/)
- **Mendeley 82mtzd8x72 v1** có 1.137 ảnh JPEG trong ZIP thực tế. Phép rà soát pHash và SSIM trước khi nhập phát hiện 685 ảnh có cặp gần trùng trong dữ liệu gốc. Trong số đó, 193 ảnh có cặp nối với Validation hoặc Test đã khóa. Gói thiếu bảng ánh xạ ảnh theo mã ca. Kết quả không phát hiện cặp của 452 ảnh còn lại chỉ áp dụng cho bộ lọc đã dùng. [Trang gói Mendeley](https://data.mendeley.com/datasets/82mtzd8x72/1)
- **BRISC** dẫn xuất từ chính bộ Nickparvar, phù hợp để tham khảo chú thích phân đoạn của ảnh có sẵn. [Bài mô tả BRISC](https://www.nature.com/articles/s41597-026-06753-y)

## Bổ sung lát T1w của Gazi Brains

Tải chọn lọc T1w không tiêm tương phản của 100 ca và mask `dseg` của 50 ca glioma từ Gazi Brains 2020 v2. Mỗi ca giữ mã riêng. Chuẩn hóa hướng RAS, kiểm tra lưới không gian của T1w và mask rồi trích lát axial 2D. Ở nhóm glioma, chọn lát dựa trên vùng mask mang nhãn 7, 9 hoặc 10. Mask chỉ dùng để chọn lát, ảnh đầu vào giữ toàn khung. Ở nhóm đối chứng, chọn các lát có đủ tiền cảnh. Giới hạn tám lát rải đều theo trục axial mỗi ca và dùng cửa sổ cường độ theo phân vị 1–99 của voxel dương trong mỗi volume. [Nguồn Gazi Brains v2](https://www.kaggle.com/datasets/gazibrains2020/gazi-brains-2020/versions/2) · [Bảng nhãn mask](https://doi.org/10.1186/s12911-024-02699-6)

Rà ảnh Gazi với toàn bộ ảnh MRI v1 bằng pixel chính xác, đầu vào mô hình chính xác ở 48 × 48 và 72 × 72, pHash và SSIM. Nếu một lát khớp ảnh MRI v1, giữ cả ca Gazi ngoài manifest mở rộng. Rà riêng các cặp trùng trong tập Gazi. Mọi lát được nhận của một ca dùng cùng `group_id` và chỉ thuộc Train. Manifest mở rộng nối vào bản Train 4.121 ảnh và chép đúng từng hàng Validation, Test từ manifest đã khóa. Các lát PNG ở `data/processed/gazi-brains-v2/axial-t1/`. Trường `path` của manifest trỏ tương đối từ `data/raw/mri-v1`, tương thích với các bộ nạp hiện tại.

Manifest đã kiểm chứng là `data/manifests/split_train_with_gazi_t1_20261219_234922.csv`. Gazi bổ sung 358 lát `glioma` và 400 lát `notumor` từ 100 ca. Tổng Train là 4.879 ảnh, gồm 1.481 `glioma`, 1.043 `meningioma`, 1.131 `notumor` và 1.224 `pituitary`. Bảng `cases.csv` và `slices.csv` ghi số lát và mã ca tại `reports/metrics/gazi_v2_t1_20261219_234922/`.

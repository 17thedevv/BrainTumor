# BrainTumor — MRI feature fusion

## Web Feature Fusion và tài liệu đồ án

Phiên bản mới nằm trong [cnn-classification/](cnn-classification/).

- [Hướng dẫn chạy web Feature Fusion](cnn-classification/README.md#chạy-web-feature-fusion)
- [Tài liệu học từ đầu đến checkpoint cuối](cnn-classification/docs/HOC_TU_DAU_MRI_FEATURE_FUSION.md)
- [Báo cáo Word](cnn-classification/reports/final/Bao_cao_MRI_Feature_Fusion.docx) và [slide bảo vệ](cnn-classification/reports/final/Slide_bao_ve_MRI_Feature_Fusion.pptx)

## Demo và thử nghiệm thăm dò ban đầu

Đồ án so sánh HOG + GLCM → SVM, CNN embedding → SVM và phép nối hai nhóm đặc trưng → SVM. CNN học từ đầu. Có app demo cục bộ tải ảnh và xem ba nhãn dự đoán.

- [Phân công nhóm](docs/phan-cong-nhom.md)
- [Sườn nội dung báo cáo chi tiết](docs/suon-bao-cao.md)
- [Kết quả thăm dò Kaggle](docs/ket-qua-tham-do.md)

## Nhóm thực hiện

| Thành viên | Phần phụ trách |
|---|---|
| Lương Văn Trà — nhóm trưởng | Chọn siêu tham số, huấn luyện mô hình, điều phối |
| Lương Văn Vũ | Kiểm thử, đánh giá, viết báo cáo |
| Lê Trung Kiên | Thu thập và làm sạch dữ liệu |

## Mở tự động trên Windows

Nếu đã giải nén repo hoặc bản demo kèm checkpoint, nhấp đúp `run_demo.bat`. File batch kiểm tra Python 3.12, tạo `.venv`, cài thư viện, chuẩn bị checkpoint khi thiếu và tự mở trình duyệt sau khi backend sẵn sàng. Lần sau dùng lại môi trường và checkpoint.

Nếu chỉ tải một file, dùng `Start_BrainTumor.bat`. Đặt file ở nơi muốn lưu dự án rồi nhấp đúp. Nó tải repo thành thư mục `BrainTumor-main` ngay cạnh file batch. Chạy trực tiếp từ thư mục đã giải nén, tránh chạy bên trong ZIP. Nếu thiếu Python 3.12 x64, cửa sổ chỉ rõ cách cài.

Repo GitHub đã kèm checkpoint số gọn artifacts/demo.npz. Lượt đầu chỉ cần cài thư viện, sau đó batch mở demo. Nếu checkpoint bị thiếu, launcher sẽ tải dữ liệu và tái dựng từ train fold 0. Giữ cửa sổ batch mở khi demo, bấm Ctrl+C để dừng. URL/port thực tế hiện trong cửa sổ. Lỗi cài đặt và chuẩn bị được ghi vào `run-demo.log`.

Batch được soát mã trên Linux; chưa chạy trực tiếp bằng Windows CMD. Nếu phép đối chiếu checkpoint khác giữa hai nền tảng, chương trình dừng và ghi nguyên nhân.

## Cài trên Windows PowerShell

Dùng Python 3.12 x64. Các phiên bản trong requirements tái lập môi trường Linux CPU đã chạy; chưa xác minh Windows/NVIDIA.

```powershell
py -3.12 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
```

Linux dùng `python3.12 -m venv .venv` rồi `.venv/bin/python` thay cho `& $py`. Chạy từ thư mục gốc repo.

## Dữ liệu

```powershell
curl.exe -fL https://www.kaggle.com/api/v1/datasets/download/masoudnickparvar/brain-tumor-mri-dataset -o kaggle-masoud.zip
curl.exe -fL https://www.kaggle.com/api/v1/datasets/download/sartajbhuvaji/brain-tumor-classification-mri -o kaggle-sartaj.zip
& $py prepare_data.py
```

Bộ nhập tạo `kaggle-clean/manifest.csv`. Dữ liệu đã thu thập gồm Masoud v2 và SARTAJ v3. So checksum hai ZIP với `results/data-audit.json` trước khi tái lập. API có thể trả phiên bản mới hơn trong tương lai. Bộ nhập cần thư mục kaggle-clean chưa tồn tại. Ảnh dữ liệu không được đưa vào Git.

Có 10.464 ảnh thô. Còn 7.311 ảnh trong 5.192 cụm sau lọc tensor trùng chính xác và cách ly cụm nhãn mâu thuẫn. pHash chỉ là phép dò tự động. Thiếu mã bệnh nhân, đánh giá theo cụm ảnh và vẫn có nguy cơ các lát cắt của cùng người xuất hiện ở hai tập. Tỷ lệ 25/50/100% tính theo cụm train.

## Chạy thí nghiệm

```powershell
& $py experiment.py kaggle-clean/manifest.csv new-run.json --epochs 2 --folds 3 --seed 37
```

Lệnh từ chối ghi đè kết quả. Bản JSON bàn giao giữ split outer fold 0 ở 100% để tái dựng demo và đầy đủ 27 chỉ số; khi chạy lại, chương trình ghi toàn bộ inner/outer split. Kết quả lần đã chạy lưu trong `results/experiment.json` và `results/folds.csv`. Scaler và chọn C được fit trong inner CV; CNN học lại từng tập con. Ở 100% cụm train, macro-F1 ba fold là 0,780 ± 0,013; 0,668 ± 0,014; 0,786 ± 0,006 tương ứng ba nhánh.

## Tạo checkpoint và mở demo

```powershell
& $py demo_model.py kaggle-clean/manifest.csv
& $py app.py
```

Mở http://127.0.0.1:8080. Chọn ảnh PNG/JPG dưới 8 MB rồi bấm Phân loại ảnh. App xử lý cục bộ và không lưu ảnh tải lên. Model chỉ trả nhãn phân loại.

`demo_model.py` dùng đúng outer train fold 0 tại 100%, C đã chọn trong inner CV. Checkpoint được học từ 4.860 ảnh train. Script kiểm tra input hash và confusion matrix của 2.451 ảnh giữ lại khớp lượt đã đánh giá trước khi lưu `artifacts/demo.npz`. Đây là bước đối chiếu tái lập, không dùng test để chọn C. Nếu khác phiên bản thư viện gây chênh lệch, script dừng. Giữ nguyên môi trường tái lập hoặc chạy lại thí nghiệm mới và truyền `--results new-run.json`.

Checkpoint lưu mảng số bằng NPZ, gồm trọng số CNN, scaler và các hệ số SVM tuyến tính. Suy luận đa lớp dùng bỏ phiếu từng cặp lớp. Đã đối chiếu cả ba nhánh trên 2.451 ảnh held-out của fold 0 với model SVC gốc và confusion matrix đã ghi. Tệp checkpoint này được theo dõi trực tiếp trong Git để tải ZIP hoặc clone là có model.

## Kiểm tra demo

Sau khi đã tạo checkpoint:

```powershell
& $py -m unittest discover -s tests -v
```

Ba kiểm tra HTTP đạt trên Linux CPU. Bản checkpoint đã tái dựng đúng confusion matrix của thí nghiệm gốc. Kiểm tra dự đoán HTTP dùng ảnh nhiễu để kiểm luồng xử lý, không đo chất lượng phân loại. Ảnh thật được đánh giá trong lượt đối chiếu checkpoint.

## Cấu trúc mã

| Tệp | Chức năng |
|---|---|
| prepare_data.py | Kiểm kê ZIP, chuẩn hóa nhãn/ảnh, gom trùng và xuất manifest |
| experiment.py | Nested CV, ba biểu diễn, chọn C và báo cáo kết quả |
| demo_model.py | Tái dựng checkpoint fold 0 và suy luận ba nhánh |
| checkpoint.py | Lưu/nạp trọng số số và suy luận SVM tuyến tính đa lớp |
| app.py | HTTP server cục bộ, xử lý ảnh và API |
| index.html | Giao diện demo tiếng Việt |
| tests/test_demo.py | Kiểm tra qua HTTP thật và suy luận checkpoint |

## Phạm vi nghiên cứu

Ảnh 48×48 và CNN hai epoch là cấu hình thăm dò CPU. Kết quả chưa chứng minh hiệu quả trên bệnh nhân mới hay bệnh viện độc lập. App phục vụ trình diễn học thuật, không dùng làm căn cứ chẩn đoán. Các lớp u và no tumor là nhãn do nguồn dữ liệu cung cấp.

## Nguồn dữ liệu

Masoud Nickparvar, Brain Tumor MRI Dataset v2, Kaggle. Metadata tải ngày 09/12/2026 ghi CC BY 4.0. https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset

Sartaj Bhuvaji và cộng sự, Brain Tumor Classification (MRI) v3, Kaggle. Metadata ghi MIT. https://www.kaggle.com/datasets/sartajbhuvaji/brain-tumor-classification-mri

Nguồn tổng hợp Masoud ghi nhận Figshare, SARTAJ và Br35H. Giữ ghi công nguồn gốc khi dùng dữ liệu. Hồ sơ thu thập lưu số ảnh thực tế và checksum; giấy phép dữ liệu áp dụng riêng với mã nguồn.

## Mã nguồn phân loại CNN

Mã nguồn dự án Custom CNN, ResNet18 và EfficientNet-B0 hiện có trong thư mục [cnn-classification](cnn-classification/README.md). Thư mục này gồm ứng dụng, cấu hình, script tiền xử lý/huấn luyện/đánh giá và hướng dẫn tái lập. Dataset và checkpoint huấn luyện không được đưa vào thư mục này.


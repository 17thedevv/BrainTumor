# Thực hành LinearSVC: Breast Cancer Wisconsin

Script `archive.svm_breast_cancer.svm_breast_cancer` chuẩn hóa bằng `StandardScaler`, thử `LinearSVC` với `C ∈ {0.01, 0.1, 1, 10}`, tính margin hình học `1/||w||`, đánh giá ROC-AUC và ma trận nhầm lẫn, đồng thời xếp hạng 10 đặc trưng theo `|w|`.

## Quy trình

Bộ dữ liệu tích hợp `sklearn.datasets.load_breast_cancer` có 569 mẫu và 30 đặc trưng. Chia phân tầng theo seed 42 thành Train 364, Validation 91 và Test 114, tương ứng gần 64/16/20. Tập Test được giữ riêng khi chọn C. Chọn theo ROC-AUC Validation; hòa thì dùng Accuracy Validation, sau đó C nhỏ hơn. Huấn luyện mô hình cuối trên Train+Validation và lưu checkpoint trước bước dự đoán Test.

Nhãn dương trong kết quả là ác tính. Top 10 được xếp theo trị tuyệt đối của trọng số sau chuẩn hóa; dấu của `w` cho biết hướng liên hệ trong siêu phẳng tuyến tính, không phải mức độ quan trọng nhân quả.

## Chạy

```powershell
.venv/Scripts/python.exe -X utf8 -m archive.svm_breast_cancer.svm_breast_cancer
```

Kết quả chạy và checkpoint ở `reports/metrics/svm_breast_cancer.json` và `experiments/SVM-BREAST-CANCER/selected_model.joblib`; hai file nằm trong vùng bị Git bỏ qua. Hình đánh giá được ghi vào `reports/figures/svm_breast_cancer_test.png` và `reports/figures/svm_breast_cancer_top10.png`.

Để tạo lại bản Word sau khi có kết quả và biểu đồ, cài thêm `python-docx`. Lệnh tạo báo cáo ghi đè bản DOCX trong thư mục lưu trữ.

```powershell
uv pip install --python .venv/Scripts/python.exe python-docx
.venv/Scripts/python.exe -X utf8 -m archive.svm_breast_cancer.build_svm_submission
```

## Kết quả lần chạy đã kiểm chứng

Chọn `C=0.1` (Validation ROC-AUC 0,99484). Margin `1/||w||` giảm theo C: 1,7335; 0,8360; 0,3271; 0,1237. Điều này phù hợp với việc phạt trọng số nhẹ hơn khi C nhỏ, dù margin không nhất thiết đơn điệu trên mọi dữ liệu. Trên Test, Accuracy là 96,49%, ROC-AUC là 0,99438; nhầm 1 ca lành thành ác tính và 3 ca ác tính thành lành tính. Top 10 đặc trưng theo |w| và trọng số đầy đủ nằm trong JSON kết quả.

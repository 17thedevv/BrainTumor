# Đóng góp riêng của HOG và GLCM

Đối chứng dùng cùng 900 lát của 67 ca Validation trong benchmark chốt mô hình. Áp dụng `tighter_axial` 55% cho volume Gazi và dùng các lát 2D do Figshare cung cấp. Các mô hình bỏ phiếu theo mọi lát của một ca, hòa theo thứ tự nhãn đã khóa. Cả hai encoder lấy từ checkpoint của benchmark bệnh nhân. [Benchmark chốt mô hình](FINAL_MODEL_BENCHMARK.md) · [Kế hoạch đối chứng](../configs/texture_ablation_validation_v1.json)

Với mỗi encoder, lần lượt dùng embedding gốc, ghép riêng HOG, ghép riêng GLCM và ghép cả hai. HOG và GLCM giữ bộ tham số trích đặc trưng của Feature Fusion ở 96 × 96. StandardScaler và LinearSVC chỉ học trên 2.244 lát Train đã dùng trước đó. Trong từng nhóm, giữ cấu hình SVM của nhánh embedding gốc, gồm C và trọng số lớp. Giữ thang đo embedding sau chuẩn hóa. Từng khối bổ sung được nhân với căn bậc hai của 0,5 lần tỷ số số chiều embedding trên số chiều khối. Hệ số của một khối giữ nguyên khi được ghép riêng hoặc cùng khối còn lại.

Chỉ số chính là Macro F1 cấp ca. So sánh ghép cặp dùng 5.000 lượt bootstrap phân tầng theo nhãn bệnh nhân. Các khoảng 95% chưa hiệu chỉnh đa so sánh. Thiết kế này đo đóng góp bổ sung dưới một cách chuẩn hóa, đặt trọng số và phân loại cụ thể. Kết quả của các pipeline Fusion đã khóa dùng cấu hình SVM và cách cân khối của các lượt trước.

## Kết quả trên 67 ca Validation

Hai nhánh embedding gốc tái tạo đủ 900/900 dự đoán từ SVM đã khóa ở cấu hình 55%. Embedding CNN nhỏ có 32 chiều, embedding ResNet18 có 512 chiều, HOG có 4.356 chiều và GLCM có 32 chiều. Nhóm CNN nhỏ giữ C = 1 và hệ số tăng trọng số `meningioma` 1,5. Nhóm ResNet18 giữ C = 0,1 và hệ số 1,0.

| Encoder và đặc trưng | Accuracy cấp ca | Macro F1 cấp ca | Thay đổi so với embedding, điểm % | Khoảng bootstrap 95%, điểm % | Recall `meningioma` |
|---|---:|---:|---:|---:|---:|
| CNN nhỏ, embedding | 71,64% (48/67) | 72,46% | — | — | 6/16 |
| CNN nhỏ, thêm HOG | 82,09% (55/67) | 82,64% | +10,18 | [−0,63, +22,11] | 12/16 |
| CNN nhỏ, thêm GLCM | 73,13% (49/67) | 74,40% | +1,93 | [−9,93, +14,15] | 8/16 |
| CNN nhỏ, thêm HOG + GLCM | **83,58% (56/67)** | **84,07%** | **+11,60** | **[+0,60, +23,87]** | 12/16 |
| ResNet18, embedding | 85,07% (57/67) | 85,38% | — | — | 13/16 |
| ResNet18, thêm HOG | 85,07% (57/67) | 85,38% | 0,00 | [0,00, 0,00] | 13/16 |
| ResNet18, thêm GLCM | 85,07% (57/67) | 85,38% | 0,00 | [0,00, 0,00] | 13/16 |
| ResNet18, thêm HOG + GLCM | 83,58% (56/67) | 84,02% | −1,36 | [−4,45, 0,00] | 12/16 |

Ở CNN nhỏ, **HOG đóng góp phần lớn mức tăng quan sát được**. Thêm HOG vào nhánh đã có GLCM tăng 9,67 điểm Macro F1, khoảng 95% từ +0,89 đến +18,96. Thêm GLCM vào nhánh đã có HOG tăng 1,43 điểm, với khoảng từ −2,93 đến +6,42. Khi ghép riêng HOG, số ca `meningioma` đúng tăng từ 6 lên 12. Khoảng bootstrap của HOG ghép riêng so với embedding gốc vẫn chứa 0.

Ở ResNet18, HOG và GLCM ghép riêng đổi lần lượt 32 và 8 dự đoán theo lát, trong khi nhãn sau bỏ phiếu giữ đúng như embedding gốc trên cả 67 ca. Ghép cả hai làm mất một ca `meningioma` đúng. Các biến thể ResNet18 trong bảng dùng embedding và SVM tuyến tính.

Phép kiểm độc lập tái tạo ma trận nhầm lẫn, phiếu và khoảng bootstrap từ CSV trên cả tám biến thể. Đã đối chiếu 52 SHA-256 của khóa và kết quả Test với bản đã lưu trước đó. 18/18 kiểm thử dự án đạt.

## Tái lập

Chạy trong workspace có dữ liệu, khóa checkpoint và benchmark Validation trước đó. Lượt chạy ghi dự đoán theo lát, theo ca và chỉ số trong `experiments/TEXTURE-ABLATION-VAL-V1/`. Log ở `reports/metrics/texture_ablation_validation_v1_*.log`.

```powershell
.venv/Scripts/python.exe -X utf8 -u -m scripts.texture_ablation_validation
```

# Lộ trình

- Nhánh `research/generalization-improvement` có hồ sơ kiểm toán phân mức và kế hoạch thực nghiệm. [Kiểm toán nghiên cứu](docs/RESEARCH_AUDIT.md)
- Hoàn thành khảo sát tín hiệu nguồn trên Validation, gồm probe giữ cố định nhãn `glioma`, PCA và ma trận nhầm theo nguồn. [Kết quả](docs/RESEARCH_AUDIT.md)
- Hoàn thành đối chứng 5 biến thể đầu phân loại qua 3 seed và thử gộp lát, resize với checkpoint cũ. [Kết quả](docs/RESEARCH_AUDIT.md)
- Hoàn thành Phase 4 với ba biến thể cân khối và PCA cho từng encoder, kèm độ trễ CPU và kích thước pipeline. [Kết quả](docs/RESEARCH_AUDIT.md)
- Hoàn thành Phase 5 với pilot 32 ca, khóa 352 lát trước suy luận và công bố chỉ số ba checkpoint. [Kết quả](docs/RESEARCH_AUDIT.md)
- Hoàn thành Phase 6 với demo so sánh ba checkpoint, công cụ xem đặc trưng và gói CPU đã chạy thử sau giải nén. [Tái lập](docs/REPRODUCIBILITY.md#gói-demo-bảo-vệ)
- Hoàn thành Phase 7 với Word 8 trang, PowerPoint 19 slide và hướng dẫn bảo vệ đối chiếu từ kết quả thực nghiệm. [Bộ bảo vệ](docs/RESEARCH_AUDIT.md#phase-7--bộ-bảo-vệ)

| Phase | Trạng thái | Bằng chứng cần có |
|---|---|---|
| 0. Khởi tạo | COMPLETED | `reports/metrics/environment.json`, phép nhân ma trận CUDA, `uv pip check` |
| 1. Dataset | COMPLETED | `dataset_audit.json`, `dataset.png`, manifest cùng hash khi chạy lại |
| 2. Data pipeline | COMPLETED | Batch Windows hai worker, `preprocessing.png`, `tests/test_data.py` |
| 3. Training | COMPLETED | `smoke.json`, ba forward/backward CUDA, overfit và resume |
| 4. Thực nghiệm | COMPLETED | Ba lượt chính, khóa Validation và ba lượt bổ sung, có checkpoint và log |
| 5. Đánh giá | COMPLETED | 1.185 ảnh Test chung, chỉ số và dự đoán CSV, ma trận nhầm lẫn và phân tích lỗi |
| 6. Grad-CAM | COMPLETED | 8 ảnh giải thích CPU, gồm 4 đúng và 4 sai |
| 7. Demo | COMPLETED | Thử tải JPEG và chọn ảnh mẫu trên trình duyệt. Kiểm thử ảnh lỗi, định dạng sai và checkpoint thiếu đạt |
| 8. Bàn giao | COMPLETED | README, DEFENSE_GUIDE, báo cáo nghiên cứu và 14 kiểm thử đạt |
| Mở rộng. Thử siêu tham số | COMPLETED | Sáu lượt huấn luyện, báo cáo Validation và checkpoint đã xác thực |
| Bài thực hành SVM Breast Cancer | COMPLETED | Chọn C=0,1 bằng Validation; checkpoint trước Test; ROC-AUC Test 0,9944; báo cáo nộp bài DOCX/PDF đã xem lại đủ 3 trang |
| Vận hành. Khôi phục dữ liệu MRI v1 | COMPLETED | Khôi phục 7.023 ảnh từ ZIP đúng SHA-256, đối chiếu 5.694 ảnh theo manifest đã khóa và chạy lại đủ 14 kiểm thử |
| Mở rộng. Feature Fusion trong Jupyter | COMPLETED | Bảy cấu hình nhánh trên Validation, notebook đã chạy bằng CUDA, checkpoint và dự đoán từng ảnh |
| Mở rộng. So sánh siêu tham số Feature Fusion | COMPLETED | Một đối chứng và sáu biến thể trong Jupyter, bảy log, 21 bộ dự đoán Validation và bảng so sánh |
| Mở rộng. Kiểm tra seed ở ảnh 72 × 72 | COMPLETED | Chạy seed 43 và 44 trong Jupyter, lưu hai log riêng và đối chiếu chênh lệch với seed 42 trên Validation |
| Mở rộng. Đối chiếu lỗi và độ trễ Feature Fusion | COMPLETED | So sánh dự đoán từng ảnh ở ba seed và đo bốn pipeline trên CPU với cùng mẫu Validation |
| Dữ liệu. Đối chiếu số ảnh Train | COMPLETED | Giải trình 1.203 ảnh Training bị loại và xác minh manifest thử với 4.121 ảnh Train, cùng Validation và Test |
| Dữ liệu. Khảo sát nguồn MRI bổ sung | COMPLETED | Rà trùng ảnh Mendeley với bộ gốc và xác minh hai volume T1w Gazi Brains khác nhóm |
| Dữ liệu. Bổ sung T1w Gazi vào Train | COMPLETED | 758 lát của 100 ca, rà trùng với 7.023 ảnh gốc và đối chiếu từng hàng Validation, Test |
| Mở rộng. Huấn luyện lại với 4.879 ảnh Train | COMPLETED | Ba seed ở 72 × 72 trong Jupyter, log riêng và bảng đối chiếu với lượt 3.833 ảnh trên cùng Validation |
| Mở rộng. Đối chiếu ba tập Train | COMPLETED | Train trung gian 4.121 ảnh chạy đủ ba seed và so hai bước bổ sung trên cùng Validation |
| Mở rộng. Cố định trọng số lớp nguồn 4.121 | COMPLETED | Ba seed trên Train 4.879 ảnh, xác minh trọng số CNN và SVM, đối chiếu cùng Validation |
| Mở rộng. Tách trọng số CNN và SVM | COMPLETED | Sáu lượt SVM dùng encoder đã xác thực, sáu log và đối chiếu bốn cấu hình trên cùng Validation |
| Mở rộng. Một nửa số ca Gazi | COMPLETED | 50 ca, ba seed trên Train 4.502 ảnh và đối chiếu cùng Validation với Train 4.121 và 4.879 |
| Feature Fusion 72 × 72. Chốt theo Validation | COMPLETED | 21 checkpoint đối chiếu trên cùng 676 ảnh. Khóa encoder, SVM, manifest và mã chạy trong `configs/feature_fusion_test_lock.json` |
| Feature Fusion 72 × 72. Test cuối | COMPLETED | Một lượt Jupyter trên 1.185 ảnh. Đủ log, dự đoán từng ảnh, ma trận CSV/PNG và đối chiếu chỉ số độc lập từ CSV |
| Feature Fusion 72 × 72. Phân tích lỗi | COMPLETED | Đối chiếu 1.861 dự đoán, phân rã Macro F1 theo lớp, kiểm tra lỗi lặp và đề xuất thử nghiệm từ Validation |
| Feature Fusion 72 × 72. Tỷ trọng hai khối đặc trưng | COMPLETED | 15 lượt Jupyter trên Train 4.121, đối chiếu Fusion cũ và HOG + GLCM theo ba seed, log và dự đoán riêng từng lượt |
| Feature Fusion CNN ×4. Độ phân giải 96 × 96 | COMPLETED | Ba lượt Jupyter, đối chiếu 2.028 cặp dự đoán Validation với 72 × 72, phân tích lỗi `meningioma` → `glioma` |
| Feature Fusion. Chốt báo cáo và slide | COMPLETED | Báo cáo Word và 10 slide bảo vệ trong `reports/final/`. Đối chiếu số liệu với kết quả đã khóa và kiểm bố cục trong Word, PowerPoint |
| Feature Fusion. Tài liệu học từ đầu | COMPLETED | Tài liệu Markdown mô tả luồng từ ảnh đến nhãn, có ví dụ tính tay và hai ảnh Validation đối chiếu với checkpoint đã khóa |
| Feature Fusion. Web suy luận | COMPLETED | Demo tải JPEG/PNG, ảnh mẫu Validation và chỉ số Test đã lưu. Suy luận CPU khớp 676/676 dự đoán Validation |
| Feature Fusion. Phản hồi khi dự đoán | COMPLETED | Trạng thái xử lý, hiệu ứng hiện kết quả và hỗ trợ giảm chuyển động đã kiểm trong trình duyệt |
| Feature Fusion. Minh họa từng bước xử lý | COMPLETED | Web hiển thị ảnh xám, HOG, 8 ma trận GLCM, embedding CNN và sáu quyết định SVM theo cặp |
| Feature Fusion. Grad-CAM trên web | COMPLETED | Bản đồ ảnh hưởng qua CNN và viền theo ngưỡng hiển thị, khớp điểm SVM trên 2.028 cặp Validation |
| Đối chiếu Fusion và CNN đã khóa | COMPLETED | 676 ảnh Validation, 1.185 dự đoán Test đã lưu, hai lượt CPU chung trên 64 ảnh và kiểm tra độ bao phủ mã bệnh nhân |
| Sắp xếp kho mã nguồn | COMPLETED | README dẫn tới `app/fusion.py`, demo EfficientNet-B0 và bài SVM nằm trong `archive/`, 17 kiểm thử đạt |
| Xác minh bệnh nhân trên benchmark Nickparvar v1 | BLOCKED | Hai manifest MRI v1 thiếu mã bệnh nhân ở mọi ảnh |
| Benchmark Figshare và Gazi tách theo bệnh nhân | COMPLETED | 3.822 ảnh của 333 ca, 199 Train, 67 Validation, 67 Test. Đủ bốn nhãn và 0 ca giao giữa các tập |
| Đánh giá và cập nhật bản bàn giao theo benchmark bệnh nhân | COMPLETED | Tám pipeline khóa theo Validation, 67 ca Test, đo CPU trên 64 lát Validation, tab Test theo bệnh nhân, báo cáo 5 trang và 12 slide |
| Test MRI ngoài nguồn | COMPLETED | 80 ca có mã từ ba nguồn, đủ bốn nhãn, 880 lát axial. Đã khóa manifest, đánh giá ba pipeline, lưu dự đoán và kiểm lại chỉ số |
| Rà soát cách lấy lát và tiền xử lý MRI | COMPLETED | Đối chứng theo ca trên Validation, tám cấu hình, kiểm độ phủ vùng u bằng mask Gazi và đối chiếu 31 SHA-256 của khóa và kết quả Test |
| Khóa cohort MRI ngoài nguồn V2 | COMPLETED | 44 mã BIDS từ hai snapshot OpenNeuro, 11 ca mỗi nhãn, 484 lát mỗi ngưỡng. Khóa manifest chung sau khi rà với 10.396 ảnh từ các tập đã dùng |
| Kiểm chứng ngưỡng 55% ngoài nguồn | COMPLETED | Ba checkpoint đã khóa chạy trên cùng 44 ca ở 25% và 55%. Lưu dự đoán ghép cặp, đối chiếu 31 SHA-256 của Test cũ và đạt 18 kiểm thử |
| Benchmark chốt mô hình | COMPLETED | Suy luận lại 900 lát của 67 ca Validation theo ngưỡng đã khóa, đo CPU trên cùng 64 lát, chọn ResNet18 theo Macro F1 và kiểm 48 SHA-256 của các Test cũ |
| Đồng bộ tài liệu bảo vệ với kết quả đối chiếu | COMPLETED | Báo cáo Word 4 trang và PowerPoint 11 slide. Bảng số liệu khớp kết quả đã lưu và phần giới hạn nêu rõ thiếu mã bệnh nhân |
| Đồng bộ bản bảo vệ với benchmark chốt mô hình | COMPLETED | Báo cáo Word 6 trang và PowerPoint 14 slide. Chốt ResNet18 theo Validation, bổ sung bảng ba checkpoint và Test ngoài nguồn. Kiểm trên Word, PowerPoint và đối chiếu 52 SHA-256 |
| Đối chứng ghép riêng HOG và GLCM | COMPLETED | Tám biến thể trên cùng 900 lát của 67 ca Validation. Khớp hai SVM embedding gốc, tính lại số liệu ghép cặp từ CSV và kiểm 52 SHA-256 Test |
| Đồng bộ đối chứng HOG và GLCM vào bản bảo vệ | COMPLETED | Bảng 11 trong báo cáo Word 7 trang và slide 14 trong PowerPoint 15 slide. Đối chiếu số liệu Validation, giữ lựa chọn ResNet18 và kiểm 52 SHA-256 Test |
| Dọn thư mục và mục lục dự án | COMPLETED | README dẫn tới kết quả chốt, demo và bộ bảo vệ. Tách tài liệu MRI v1 giai đoạn đầu vào `archive/`, gom bản render cục bộ và kiểm lại liên kết, mã băm cùng 18 kiểm thử |

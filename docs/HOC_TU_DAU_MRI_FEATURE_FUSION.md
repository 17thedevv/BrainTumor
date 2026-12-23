# Học từ đầu qua đề tài phân loại ảnh MRI bằng Feature Fusion

Hãy lấy một ảnh có nhãn `meningioma`. Máy tính mở tệp JPEG và nhận được một bảng giá trị sáng tối. Để phân loại, chương trình biến bảng đó thành ba nhóm số. **HOG** đếm các hướng thay đổi sáng tối theo từng vùng. **GLCM** đếm các cặp mức xám ở những vị trí cách nhau theo một hướng. **CNN** học thêm 32 số từ các ảnh Train đã có nhãn. Chương trình nối ba nhóm số thành một vectơ, chuẩn hóa rồi đưa qua **SVM** để chọn một trong bốn nhãn.

Đó là đường đi lúc dự đoán. Để có mô hình chạy được, nhóm còn phải làm sạch dữ liệu trước khi chia tập, dạy CNN, dạy SVM, chọn cấu hình bằng Validation và khóa mô hình trước Test. Các phần dưới đây giải thích từng khâu, dùng phép tính nhỏ trước khi quay về các con số thật của dự án. Phần 10 theo hai ảnh Validation từ tệp gốc đến nhãn cuối để nối mọi thứ lại với nhau.

```mermaid
flowchart LR
    A["Tệp JPEG hoặc PNG"] --> B["Ảnh xám 72 × 72"]
    B --> C["HOG: 2.304 số"]
    B --> D["GLCM: 32 số"]
    B --> E["CNN encoder: 32 số"]
    C --> F["Nối thành 2.368 số"]
    D --> F
    E --> F
    F --> G["StandardScaler đã fit trên Train"]
    G --> H["SVM tuyến tính đã fit trên Train"]
    H --> I["Một nhãn trong bốn lớp"]
```

## 0. Đầu bài, môi trường và vì sao có hai dòng mô hình

Đầu vào là **một ảnh MRI não 2D**. Đầu ra là một nhãn trong bốn nhãn mà bộ dữ liệu cung cấp. Tên `glioma`, `meningioma`, `notumor`, `pituitary` là định danh trong mã. Đọc theo thứ tự mã lớp 0, 1, 2, 3. Khi nói “ảnh đúng”, ta đang đối chiếu dự đoán với nhãn của ảnh trong manifest. Bài toán ở đây là phân loại ảnh. Vị trí, kích thước và đường viền khối u nằm ngoài đầu ra của mô hình Fusion.

Ở phiên bản đầu, dự án xây pipeline ảnh RGB 224 × 224 để so sánh **Custom CNN**, **ResNet18** và **EfficientNet-B0**. Custom CNN học từ đầu. Hai kiến trúc còn lại dùng trọng số có sẵn từ ImageNet và tinh chỉnh những phần được chọn. Nhóm kiểm tra batch thật, forward/backward, thử cho Custom CNN học thuộc 16 ảnh để kiểm đường truyền loss và thử tiếp tục từ checkpoint. Phép học thuộc là kiểm tra xem đường ống huấn luyện có chạy đúng trên mẫu nhỏ.

EfficientNet-B0 được chọn để làm demo Streamlit vì đứng đầu Validation trong ba lượt chính. Tab demo hiển thị nhãn, điểm softmax và Grad-CAM từ mạng đó. Sang giai đoạn Feature Fusion, nhóm dùng chung một loại bộ phân loại SVM để hỏi **cách biểu diễn HOG + GLCM, CNN và đặc trưng ghép cho kết quả khác nhau thế nào?** Demo EfficientNet-B0 và checkpoint Fusion dùng hai bộ tệp mô hình riêng. [Báo cáo giai đoạn đầu](../archive/mri_v1/RESEARCH_REPORT.md) · [Đặc tả ban đầu](../archive/mri_v1/PROJECT_SPEC.md)

Máy chạy thực nghiệm Fusion dùng Windows, Python 3.13.3, PyTorch 2.7.1 CUDA 12.6, RTX 3050 Laptop 4 GB, scikit-image 0.25.2 và scikit-learn 1.7.0. **Jupyter** cung cấp các ô mã, văn bản giải thích và đầu ra có thể đọc lại. Kernel là tiến trình Python chạy các ô. Chọn kernel của `.venv` để notebook dùng đúng thư viện đã cài. GPU thực hiện forward/backward của CNN. Trích HOG, GLCM và fit SVC dùng CPU. Chạy bằng notebook có ích vì ta có thể mở lại mã và đầu ra của từng lượt, với log chi tiết nằm cạnh checkpoint. Phiên bản thư viện, manifest, seed và cấu hình mới là những thông tin giúp tái lập. [Môi trường và lệnh cài](REPRODUCIBILITY.md#cài-môi-trường) · [Yêu cầu notebook](../notebooks/requirements.txt)

### Từng mốc thực tế đã đi qua

| Mốc | Câu hỏi kỹ thuật được giải quyết | Dấu vết trong dự án |
|---|---|---|
| Khởi tạo | Python và CUDA chạy được trên máy này chưa? | `scripts/environment.py`, `reports/metrics/environment.json` |
| Dữ liệu | ZIP đúng phiên bản? Ảnh có mở được? Các tập có trùng nhóm ảnh? | `scripts/download.py`, `src/audit.py`, `data/manifests/split.csv` |
| Dòng mô hình ban đầu | Mạng học được và có thể tiếp tục sau gián đoạn? | `scripts/smoke.py`, `scripts/experiments.py`, [báo cáo MRI v1](../archive/mri_v1/RESEARCH_REPORT.md) |
| Feature Fusion | Tín hiệu từ hai cách biểu diễn có bổ sung nhau khi cùng dùng SVM? | `notebooks/feature_fusion.ipynb`, `src/feature_fusion.py` |
| Đối chiếu | Cỡ ảnh, seed, nguồn ảnh và trọng số tác động thế nào? | Các notebook thử cấu hình và thư mục chạy có CSV Validation |
| Khóa và Test | Kết quả của checkpoint đã chọn trên dữ liệu giữ lại là bao nhiêu? | `configs/feature_fusion_test_lock.json`, log và CSV của `FEATURE-FUSION-72-TEST` |
| Sau Test | Vì sao điểm giảm, và những thay đổi nào cho tín hiệu trên Validation? | `docs/FEATURE_FUSION_ERROR_ANALYSIS.md`, các lượt CNN ×4 |

## 1. Làm dữ liệu trước khi train

### 1.1 Một ảnh trong bộ dữ liệu là gì?

Bộ **Brain Tumor MRI Dataset v1** trên Kaggle có 7.023 tệp. Ảnh nằm trong các thư mục lớp dưới `Training/` và `Testing/`. Nhãn đến từ thư mục. Chẳng hạn, `Training/meningioma/Tr-me_0322.jpg` mang nhãn `meningioma`. Chữ `Training` là tên thư mục của bộ gốc. Sau bước chia tập, ảnh này thuộc **Validation của dự án**. Khi chạy thực nghiệm, cột `split` trong manifest quyết định vai trò của ảnh.

Manifest là bảng CSV liệt kê các ảnh mà chương trình được phép dùng. Mỗi hàng ghi `path`, `label`, `label_id`, `sha256`, `group_id` và `split`. Ví dụ, `group_id` giúp nhận ra những tệp thuộc cùng cụm ảnh trùng hoặc gần trùng đã phát hiện. `sha256` giúp kiểm tra nội dung tệp có thay đổi so với bản đã kiểm kê. `group_id` đại diện cho **cụm ảnh**. Bộ MRI gốc thiếu mã bệnh nhân đi kèm. [Hồ sơ bộ dữ liệu](DATASET.md) · [Brain Tumor MRI Dataset v1 trên Kaggle](https://www.kaggle.com/dsv/2645886)

### 1.2 Vì sao phải rà trùng trước khi chia?

Giả sử cùng một lát MRI xuất hiện ở hai thư mục, một ảnh được lưu JPEG chất lượng cao và ảnh còn lại bị nén thêm. Nếu một bản vào Train và bản còn lại vào Test, hai đầu vào vẫn gần như giống hệt nhau. Điểm Test có thể phản ánh khả năng ghi nhớ ảnh đã gặp. Quy trình của dự án xử lý theo thứ tự sau.

1. Mở và kiểm kê tệp, nhãn thư mục, kích thước và định dạng. Kiểm tra checksum của gói tải và giữ dấu vết phiên bản gốc.
2. So SHA-256 của tệp và của pixel đã xử lý hướng EXIF để tìm bản trùng chính xác ở hai mức. Hai tệp có thể khác dữ liệu nén hoặc metadata nhưng giải mã ra cùng pixel.
3. Tạo ứng viên gần trùng bằng pHash. Mã này tóm tắt dáng sáng tối của ảnh. Trong lượt audit mốc, hai mã gần nhau theo khoảng cách Hamming ≤ 4 được đưa qua bộ lọc tiếp theo.
4. Kiểm tra SSIM trên phần tiền cảnh ảnh xám thu nhỏ. Quy trình dùng ngưỡng 0,92 cho cặp ứng viên. Bước này thử xem hai hình có cấu trúc giống nhau đến mức giữ vào cùng cụm hay không.
5. Gom các cặp qua lọc thành cụm liên thông. Nếu A giống B và B giống C, cả ba đi chung cụm. Quy tắc loại cụm xung đột nhãn và ưu tiên giữ một đại diện ở Testing khi cụm có ảnh Testing giúp kiểm soát việc rò ảnh giữa các tập.
6. Lấy Validation phân tầng theo lớp từ các đại diện Training còn lại, dùng seed 42 cho bước chia. Phần còn lại là Train.

Audit gốc tạo **3.833 Train + 676 Validation + 1.185 Test = 5.694** đại diện từ 7.023 ảnh. Chênh lệch 1.329 là số tệp bị loại khỏi danh sách đại diện của cả ba tập. Con số 3.833 là phần được phép cập nhật trọng số. Nó còn lại sau khi giữ 1.185 ảnh Test, dành 676 ảnh Validation và bỏ bản trùng theo audit. Tệp thô, đại diện cụm và ảnh Train là ba đối tượng đếm ở ba bước khác nhau. [Mã audit](../src/audit.py) · [Bảng kiểm kê và ngưỡng rà](DATASET.md)

### 1.3 Ba tập có quyền gì?

| Tập | Được dùng để làm gì trong Feature Fusion? | Câu hỏi nó trả lời |
|---|---|---|
| Train | Cập nhật CNN. Tính trung bình và độ lệch chuẩn của từng cột đặc trưng. Fit SVM. | Mô hình học quy luật từ đâu? |
| Validation | Đo cấu hình, chọn `C`, so các biểu diễn, đọc lỗi và quyết định checkpoint. | Trong các cách đã thử, cách nào phù hợp trên tập chọn mô hình? |
| Test | Chạy checkpoint đã khóa, ghi kết quả chính thức, mô tả lỗi từ dự đoán đã lưu. | Checkpoint đó ra kết quả ra sao trên tập giữ lại? |

Ví dụ, tính `mean` của một cột đặc trưng trên cả Train lẫn Validation sẽ đưa một phần thông tin Validation vào pipeline. Cách đúng ở đây là **fit bộ chuẩn hóa trên Train**, rồi dùng đúng `mean` và `scale` đó cho các tập còn lại. Tương tự, chọn mô hình sau khi nhìn điểm Test sẽ biến Test thành một phần của quá trình lựa chọn.

### 1.4 Vì sao model cuối dùng 4.121 ảnh?

Nhóm rà lại những ảnh bị loại ở bước giữ một đại diện. Hai số quan trọng là **381 ảnh bị loại nằm trong cụm đã thuộc Train** và **753 ảnh Training bị loại thuộc cụm có ảnh ở Testing**. Nhóm chỉ xét việc giữ thêm biến thể khác pixel trong nhóm Train. Sau kiểm tra, **288 ảnh** được thêm, gồm 287 `notumor` và một `pituitary`. Số ca độc lập mới từ bước này chưa được xác minh. Giữ từng hàng Validation và Test như cũ và đối chiếu cụm cũng như đầu vào sau tiền xử lý.

| Tập của model cuối | glioma | meningioma | notumor | pituitary | Tổng |
|---|---:|---:|---:|---:|---:|
| Train | 1.123 | 1.043 | 731 | 1.224 | 4.121 |
| Validation | 198 | 184 | 78 | 216 | 676 |
| Test | 299 | 291 | 295 | 300 | 1.185 |

Nhóm cũng thử **Gazi Brains v2** để bổ sung trường hợp có mã ca. Quy trình thử đọc MRI 3D T1w, chuẩn hóa hướng, chọn lát axial, dùng mask glioma để chọn lát phù hợp rồi lưu lát nguyên khung. Chọn tối đa tám lát mỗi ca, rà cặp gần trùng với MRI v1 và trong Gazi trước khi nhập. 100 ca `glioma` và `notumor` cho 758 lát hợp lệ, nâng Train từ 4.121 lên 4.879. Tập con 50 ca giữ 381 lát, cho 4.502 Train. Các ca Gazi nằm trong Train theo mã ca. Một bệnh nhân có thể tạo nhiều lát, vì vậy số ảnh và số ca được ghi riêng. [Cách chuẩn bị Gazi](DATASET.md#bổ-sung-lát-t1w-của-gazi-brains) · [Nhật ký các mốc](../PROGRESS.md)

## 2. Mở tệp và biến ảnh thành ma trận dùng chung

Một ảnh xám 72 × 72 gồm 5.184 ô. Mỗi ô là mức sáng nguyên 0–255, với 0 là đen và 255 là trắng. Một ảnh RGB có ba kênh màu. Tệp nguồn có thể là JPEG hoặc PNG với kích thước khác nhau. Mô hình cần cùng quy cách đầu vào cho mọi ảnh.

Quy trình Fusion trong `load_split()` và `frame()` thực hiện như sau.

1. Đọc hàng manifest và đối chiếu `label_id` với tên lớp. Mở tệp bằng Pillow, chỉnh hướng EXIF và chuyển sang RGB.
2. Dùng nội suy bilinear để đưa ảnh vào khung 72 × 72. Giữ tỷ lệ ảnh, đệm phần còn thiếu bằng màu đen. Ví dụ tỷ lệ 512 × 256 thành nội dung 72 × 36 và phần đệm để đủ 72 × 72. Giữ tỷ lệ giúp tránh kéo dãn chiều ngang hoặc chiều dọc một cách tuỳ ý.
3. Chuyển sang thang xám. Ép kiểu số thực rồi tính giá trị thấp nhất `m` và cao nhất `M` của ảnh đã đưa vào khung.
4. Co giãn theo từng ảnh với `round((I − m) × 255 / (M − m))`, sau đó chuyển sang `uint8`. Nếu `M = m`, cả ảnh đồng màu và mẫu số bằng 0. Mã dừng để báo ảnh lỗi.
5. HOG và GLCM nhận ma trận `uint8` này. Nhánh CNN đổi sang `float32`, chia cho 255 và thêm chiều kênh. Với batch 64, tensor thường có dạng `64 × 1 × 72 × 72`. Batch cuối có thể nhỏ hơn.

Giả sử một ảnh nhỏ có `m=20`, `M=100` và pixel mức 60. Sau phép co giãn, pixel đó thành `round(40 × 255 / 80) = 128`. Bước này dùng thống kê **của chính ảnh đang xử lý**. Bước `StandardScaler` ở cuối dùng thống kê **của nhiều ảnh Train trên từng cột đặc trưng**.

Ở 72 × 72, ảnh gọn giúp chạy nhiều thực nghiệm trên máy này. Mức thu nhỏ cũng có thể làm mất chi tiết nhỏ. Đệm đen có thể tạo viền mà HOG hoặc CNN nhìn thấy. Vì vậy chọn cỡ ảnh bằng đo đạc và phân tích lỗi, thay vì giả định cứ tăng số pixel sẽ tăng mọi chỉ số. [Mã khung ảnh](../src/data.py) · [Tiền xử lý Fusion](../src/feature_fusion.py)

## 3. HOG là gì và tính được một số HOG bằng tay ra sao?

**HOG** viết tắt của *Histogram of Oriented Gradients*. Hãy nhìn mép một tờ giấy trắng trên nền tối. Nếu từ một điểm nhìn sang bên phải thấy sáng hơn hẳn, thì độ sáng thay đổi mạnh theo hướng ngang. Đó là **gradient**. Cạnh nhìn thấy ở đây chạy theo chiều dọc, còn gradient đi ngang qua cạnh. HOG gom những thay đổi như vậy theo từng vùng của ảnh.

### 3.1 Tính độ đổi sáng tại một pixel

Xét mảng sau. Số 50 ở chính giữa là pixel đang xét.

```text
20   50   80
20   50   80
20   50   80
```

- Gradient ngang `gx` lấy bên phải trừ bên trái. Tại ô giữa, `gx = 80 − 20 = 60`.
- Gradient dọc `gy` lấy bên dưới trừ bên trên. Tại ô giữa, `gy = 50 − 50 = 0`.
- Độ mạnh là `sqrt(gx² + gy²) = 60`.
- Góc của vectơ `(gx, gy)` là 0° so với trục ngang. Nếu đổi bên sáng và bên tối, hướng thành 180°. HOG ở đây quy góc theo chu kỳ 180° nên cả hai cùng biểu diễn một hướng cạnh.

Một ví dụ khác cho `gx = 30`, `gy = 40`. Độ mạnh bằng 50, hướng xấp xỉ 53,1°. HOG dùng độ mạnh để đưa đóng góp vào nhóm hướng tương ứng. Pixel ở vùng ít biến đổi có độ mạnh nhỏ. Nhìn riêng một pixel sáng 50 chưa đủ để biết có cạnh. Phải nhìn sáng tối xung quanh nó.

### 3.2 Từ gradient lẻ tẻ đến histogram

**Histogram** là bảng chia thành các ngăn. Mỗi ngăn đại diện cho một khoảng góc. Dự án dùng 9 ngăn cho 180°, tương đương các khoảng 20° từ nhóm đầu 0–20° đến nhóm cuối 160–180°. Chia ảnh thành **ô nhỏ 8 × 8 pixel**. Trong một ô, gom đóng góp của các pixel vào 9 ngăn theo hướng và độ mạnh của gradient. Thư viện thực hiện bước gom. Ta có thể hình dung ô chứa nhiều mép dọc sẽ có đóng góp lớn trong các khoảng gradient gần hướng ngang.

Nếu cộng thành một histogram cho cả ảnh, hai ảnh có cùng tổng số hướng cạnh nhưng các cạnh nằm ở vùng khác nhau sẽ khó phân biệt. Việc chia ô giúp giữ thông tin về vị trí tương đối. Sau đó HOG đi qua các **khối 2 × 2 ô** chồng lên nhau. Một khối chứa bốn histogram, mỗi histogram 9 số, tạo **36 số**.

### 3.3 Chuẩn hóa khối rồi đếm chiều

Hai vùng có hình dạng cạnh giống nhau có thể có gradient mạnh yếu khác nhau. `L2-Hys` giảm ảnh hưởng của chênh lệch này bằng cách chia vectơ khối cho độ dài L2, giới hạn từng phần tử ở 0,2, rồi chuẩn hóa L2 lần nữa. Với vectơ minh họa `[3, 4]`, độ dài là 5. Chia lần đầu được `[0.6, 0.8]`, giới hạn thành `[0.2, 0.2]`, chuẩn hóa lại xấp xỉ `[0.707, 0.707]`. Các vectơ dùng dấu chấm thập phân để đọc được từng phần tử. Khối thật có 36 số và thư viện dùng hằng số nhỏ để tránh chia cho 0.

| Đếm ở 72 × 72 | Kết quả |
|---|---:|
| Mỗi chiều chia 8 pixel một ô | 72 / 8 = 9 ô |
| Khối rộng 2 ô, trượt từng ô | 9 − 2 + 1 = 8 vị trí mỗi chiều |
| Số khối | 8 × 8 = 64 |
| Số giá trị mỗi khối | 2 × 2 × 9 = 36 |
| Số chiều của HOG | 64 × 36 = **2.304** |

Ở 96 × 96, có 12 ô mỗi chiều và 11 vị trí khối mỗi chiều. HOG trở thành `11 × 11 × 36 = 4.356` số. Đây là lý do tăng cỡ ảnh cũng tăng độ dài khối HOG. Nhóm gọi `hog(image, pixels_per_cell=(8, 8), cells_per_block=(2, 2))`. Hai tham số dùng mặc định của thư viện là `orientations=9` và `block_norm='L2-Hys'`. Đầu ra của lời gọi là một vectơ số cho SVM. [API HOG của scikit-image 0.25](https://scikit-image.org/docs/0.25.x/api/skimage.feature.html#skimage.feature.hog) · [Lời gọi trong dự án](../src/feature_fusion.py)

**Tự kiểm.** Ảnh có một đường dọc phân chia nền đen và sáng. Ngăn HOG nào có thể nổi bật cạnh đường đó? Các ngăn gần hướng ngang, vì gradient đo hướng thay đổi sáng tối khi đi qua đường.

## 4. GLCM là gì và một ma trận đếm cặp được tạo thế nào?

**GLCM** là *Gray-Level Co-occurrence Matrix*, ma trận đếm cặp mức xám cùng xuất hiện theo khoảng cách và hướng đã định. Hai mảng có thể có cùng số pixel tối và sáng nhưng sắp xếp khác nhau. Một ảnh gồm hai mảng lớn sáng và tối có nhiều cặp hàng xóm giống nhau. Một ảnh sáng tối xen kẽ có nhiều cặp khác nhau. GLCM biểu diễn thông tin về **cách các mức xám đứng cạnh nhau**.

### 4.1 Tính tay một ma trận 2 × 2

Dùng mảng giả lập chỉ có hai mức xám 0 và 1. Chọn đi **một ô sang phải**.

```text
0  0  1    Hàng trên cho (0,0), (0,1).
0  1  1    Hàng dưới cho (0,1), (1,1).
```

Ta có bốn cặp. GLCM thô đặt mức xám ở điểm bắt đầu làm hàng và mức xám ở điểm đến làm cột.

| Điểm đầu / điểm đến | 0 | 1 |
|---|---:|---:|
| 0 | 1 | 2 |
| 1 | 0 | 1 |

Dự án bật `symmetric=True` để khi gặp `(i,j)` thì cũng cộng vào `(j,i)`. Với mảng trên, ma trận đối xứng có cả bốn ô bằng 2. Dùng `normed=True` chia cho tổng 8 cho bốn ô cùng bằng 0,25. Như vậy `P(0,1)=0,25` trong ma trận đối xứng đã chuẩn hóa. Ta đang đếm **cặp theo một phép dịch cụ thể**, nên đổi hướng hoặc khoảng cách có thể ra ma trận khác.

### 4.2 Bốn số rút từ một ma trận

| Đại lượng | Cách đọc | Kết quả ở ví dụ nhỏ |
|---|---|---:|
| Contrast | Cộng `P(i,j) × (i−j)²`. Cặp chênh mức xám lớn được tính nhiều hơn. | 0,50 |
| Homogeneity | Cộng `P(i,j) / (1+(i−j)²)`. Cặp gần đường chéo đóng góp nhiều hơn. | 0,75 |
| Energy | Căn bậc hai của tổng `P(i,j)²`. Giá trị tăng khi xác suất tập trung vào ít ô. | 0,50 |
| Correlation | Đo quan hệ tuyến tính giữa mức xám ở đầu và cuối cặp, có chuẩn hóa theo độ phân tán của hai phía. | 0,00 trong ví dụ này |

Để tính contrast, nhìn hai ô trên đường chéo có `(i−j)²=0` và hai ô còn lại có `(i−j)²=1`. Vì vậy contrast bằng `0,25 + 0,25 = 0,50`. Homogeneity cộng `0,25 + 0,25 + 0,125 + 0,125 = 0,75`. Correlation bằng 0 trong ví dụ vì bốn tổ hợp mức xám có cùng xác suất.

### 4.3 Cấu hình thật của dự án

1. Quy 256 mức xám về **16 mức** bằng chia nguyên `image // 16`. Mức 0–15 thành 0, 16–31 thành 1 và 240–255 thành 15. Phép này giảm số ô cần đếm từ 256 × 256 xuống 16 × 16, đồng thời gom các mức xám rất gần nhau. Việc gom cũng làm mất một phần chi tiết cường độ.
2. Chọn khoảng cách danh nghĩa **1 và 3 pixel**, góc **0°, 45°, 90°, 135°**. Thư viện đổi mỗi cặp khoảng cách và góc thành độ dịch trên lưới. Ở góc 0° và khoảng cách 1, lấy một pixel kế bên theo chiều ngang.
3. Tạo **2 × 4 = 8** ma trận 16 × 16. Dùng cả hai tùy chọn đối xứng và chuẩn hóa như ví dụ.
4. Tính **4** đại lượng cho mỗi ma trận. Đầu ra là **32 số**. Mã xếp theo nhóm đại lượng. Tám số đầu là contrast theo tám cặp khoảng cách và góc.

GLCM có thể đo độ thô mịn thấy qua cách mức xám đi cùng nhau. HOG đưa vào thông tin hướng cạnh theo vùng. Hai nhóm số trả lời những câu hỏi khác nhau về cùng ma trận ảnh. [API graycomatrix](https://scikit-image.org/docs/0.25.x/api/skimage.feature.html#skimage.feature.graycomatrix) · [API graycoprops](https://scikit-image.org/docs/0.25.x/api/skimage.feature.html#skimage.feature.graycoprops)

## 5. CNN embedding từ đâu ra?

HOG và GLCM do người viết chọn công thức. Với **CNN** (*Convolutional Neural Network*), nhóm chọn cấu trúc mạng rồi cho các bộ lọc học từ ảnh Train có nhãn. **Embedding** là vectơ số do mạng tạo ra để biểu diễn ảnh. Ở dự án này, mỗi ảnh có embedding 32 chiều. Khi dùng 32 số làm đầu vào cho một mô hình khác, chúng đóng vai trò đặc trưng giống HOG hay GLCM.

### 5.1 Tích chập, ReLU và pooling

**Tích chập** lấy một bộ trọng số nhỏ, chẳng hạn cửa sổ 3 × 3, quét qua ảnh. Ở mỗi vị trí, chương trình nhân từng pixel với trọng số tương ứng, cộng các tích và cộng bias. Dùng lại cùng bộ trọng số khi quét giúp một bộ lọc tìm cùng một mẫu ở nhiều vị trí. Tầng đầu của Fusion học 8 bộ lọc, nên đầu ra là 8 bản đồ đặc trưng.

Một ví dụ để thấy phép tính, dùng ba phần tử giữa của một bộ lọc minh họa `[-1, 0, 1]` và ba mức xám `[20,50,80]`. Tổng là `(-1)×20 + 0×50 + 1×80 = 60`. Trong mạng thật, các trọng số này do quá trình huấn luyện tìm ra.

**ReLU** giữ số dương và đặt số âm về 0. **MaxPool 2 × 2** lấy giá trị lớn nhất của bốn ô. Chẳng hạn, khối `[[1,3],[0,2]]` thành 3. **AvgPool** lấy trung bình trên khối lớn hơn, làm mỗi kênh còn một lưới 3 × 3. Với cùng khối ví dụ, trung bình là 1,5.

### 5.2 Hình dạng tensor ở từng tầng

| Bước | Mỗi ảnh 72 × 72 đi qua thành | Lý do của kích thước |
|---|---|---|
| Đầu vào CNN | `1 × 72 × 72` | 1 kênh xám, các giá trị ở [0,1] |
| Conv 3 × 3, 8 kênh + ReLU | `8 × 72 × 72` | Padding 1 giữ chiều cao và rộng |
| MaxPool 2 × 2 | `8 × 36 × 36` | Giảm một nửa hai chiều không gian |
| Conv 3 × 3, 16 kênh + ReLU | `16 × 36 × 36` | 16 bản đồ mới, giữ kích thước không gian |
| AvgPool với cửa sổ 12 × 12 | `16 × 3 × 3` | 36 / 12 = 3 |
| Flatten | `144` | 16 × 3 × 3 |
| Linear 144 xuống 32 + ReLU | `32` | Đây là embedding đưa vào SVM |
| Linear 32 xuống 4 khi dạy CNN | `4` logit | Một điểm thô cho mỗi lớp, dùng khi tính loss |

Ở 96 × 96, MaxPool cho chiều 48 và AvgPool dùng cửa sổ 16, vẫn được 3 × 3. Ở lượt đầu 48 × 48, AvgPool dùng cửa sổ 8. Kiến trúc này ra đời sau khi lượt CUDA đầu dừng ở backward của AdaptiveAvgPool với chế độ yêu cầu thuật toán xác định. Nhóm dùng AvgPool cố định vừa với lưới và kiểm lại forward/backward trước khi chạy chính. [Kiến trúc và hàm train](../src/feature_fusion.py) · [Nhật ký lỗi và cách sửa](../PROGRESS.md)

### 5.3 Dạy CNN từng batch

1. Khởi tạo trọng số của encoder và đầu phân loại 4 lớp. Seed đặt trạng thái sinh số ngẫu nhiên và thứ tự trộn ảnh. Đổi seed có thể làm đường học thay đổi.
2. Xáo trộn chỉ số của 4.121 ảnh Train. Cắt thành các batch tối đa 64 ảnh. Một epoch ở cấu hình này có 65 batch, gồm 64 batch đầy và một batch 25 ảnh.
3. Forward mỗi batch qua encoder và đầu phân loại để lấy bốn logit trên từng ảnh. Tính cross-entropy với nhãn thật. Nếu mô hình dồn ít xác suất hơn vào nhãn thật, loss tăng.
4. Backward tính độ nhạy của loss với các trọng số. Adam dùng gradient để cập nhật trọng số với learning rate `0,002`.
5. Sau một lượt qua Train, đo đầu phân loại CNN trên Validation ở chế độ đánh giá. Log ghi loss Train và Macro F1 của **đầu CNN**, là chỉ số để theo dõi quá trình học. Checkpoint Fusion dùng encoder sau số epoch đã định. Ví dụ, lượt cuối chạy đủ 12 epoch.
6. Bỏ lớp Linear 32 xuống 4 ra khỏi đường trích đặc trưng. Dùng encoder đã học để chạy qua Train và Validation, lấy một vectơ 32 chiều cho mỗi ảnh. Vectơ này có thể dùng riêng với SVM hoặc ghép thêm HOG + GLCM.

**Vì sao cân bằng lớp?** Trên Train 4.121, `notumor` có 731 ảnh, ít nhất trong bốn lớp. Nhóm dùng hệ số `số ảnh Train / (số lớp × số ảnh lớp đó)` cho cross-entropy ở cấu hình đã khóa. Ví dụ `notumor` có `4121/(4×731) ≈ 1,4094`, còn `pituitary` có khoảng 0,8417. Lỗi trên ảnh có hệ số lớn hơn tác động mạnh hơn tới loss. SVC dùng quy tắc cân bằng riêng qua `class_weight='balanced'`. Thay dataset có thể làm đổi cả số ảnh và các hệ số. Đây là lý do nhóm thử cố định trọng số ở các lượt Gazi để phân biệt một phần hai tác động.

**Chỗ hay nhầm khi xem log.** Ví dụ seed 44, đầu CNN ở epoch 12 có Macro F1 Validation khoảng 69,00%. Sau đó, SVM trên embedding riêng đạt khoảng 76,32%. SVM trên cả vectơ ghép đạt 90,33%. Ba số lần lượt đến từ đầu Linear 4 lớp, SVM chỉ nhận 32 số và SVM nhận đủ 2.368 số. Các số đo thuộc ba bộ dự đoán khác nhau. [Lịch sử seed 44](../experiments/FEATURE-FUSION-4121-72-SEEDS-20261220_000712_138565/FF-IMG72-4121-S44/run/history.json) · [Validation seed 44](../experiments/FEATURE-FUSION-4121-72-SEEDS-20261220_000712_138565/FF-IMG72-4121-S44/run/validation.json)

## 6. Feature Fusion ghép thế nào và SVM quyết định thế nào?

### 6.1 Ba nhánh khác nhau ở thứ đưa vào bộ phân loại

Gọi `h` là 2.304 số HOG, `g` là 32 số GLCM và `e` là 32 số embedding. Dấu nối dưới đây nghĩa là đặt các số tiếp sau nhau. Ví dụ `[1,2]` nối với `[7,8]` cho `[1,2,7,8]`.

| Nhánh | Vectơ của một ảnh 72 × 72 | Ma trận đặc trưng Train |
|---|---|---|
| HOG + GLCM | `[h, g]` gồm 2.336 số | 4.121 hàng × 2.336 cột |
| CNN embedding | `[e]` gồm 32 số | 4.121 hàng × 32 cột |
| Feature Fusion | `[h, g, e]` gồm 2.368 số | 4.121 hàng × 2.368 cột |

Đây là ghép **ở mức đặc trưng**. HOG, GLCM và CNN cùng tính trên một ảnh. Mỗi nhánh huấn luyện **một SVM riêng** với kiểu kernel và quy trình chọn `C` như nhau. Nhờ đó ta đo được tác động của việc đổi cách biểu diễn ảnh khi dùng cùng họ bộ phân loại. CNN embedding đứng riêng có điểm thấp hơn, đồng thời cung cấp tín hiệu có ích cho Fusion ở một số ảnh.

### 6.2 Chuẩn hóa từng cột trên Train

Một chiều HOG chuẩn hóa khối và một chiều GLCM contrast có thể có độ phân tán rất khác. `StandardScaler` tính `μ` và `σ` trên Train cho từng cột. Chuyển giá trị `x` ở đúng cột đó thành `z = (x − μ) / σ`. Giả sử một cột có giá trị Train `[2,4,6]`, mean là 4 và độ lệch chuẩn dùng theo quy ước của scaler xấp xỉ 1,633. Giá trị 5 của một ảnh Validation thành khoảng 0,612. Khi đo ảnh mới, lấy lại chính mean và scale từ pipeline đã lưu.

Chuẩn hóa này đưa các cột về thang dễ so sánh hơn. Hai khối vẫn có số chiều rất khác nhau. Một khối CNN chỉ có 32 chiều trong khi HOG + GLCM có 2.336 chiều, nên để kiểm tra vai trò của CNN, nhóm còn thử nhân tỷ trọng theo **khối** ở một mốc sau. [StandardScaler của scikit-learn 1.7](https://scikit-learn.org/1.7/modules/generated/sklearn.preprocessing.StandardScaler.html)

### 6.3 Trực giác của SVM tuyến tính

Tưởng tượng chỉ giữ hai đặc trưng. Mỗi ảnh trở thành một chấm trên mặt phẳng. SVM tuyến tính tìm đường phân cách hai lớp sao cho có khoảng đệm lớn giữa hai phía, đồng thời chấp nhận xử lý những điểm chen hoặc nằm sai phía. Các điểm gần ranh giới hoặc ảnh hưởng đến ranh giới là những **support vectors**. Ở nhiều chiều hơn, đường phân cách trở thành một siêu phẳng.

Với hai lớp, có thể nghĩ tới `f(z) = w₁z₁ + w₂z₂ + b`. Dấu của `f(z)` cho biết ảnh ở bên nào. Giả sử `f(z) = z₁ − 0,5z₂ − 0,1`. Nếu `z₁ = 1` và `z₂ = 0,4`, ta được `f(z) = 0,7`. Nếu `z₁ = 0,1` và `z₂ = 1`, kết quả là `−0,5`. Trọng số dùng trong ví dụ được chọn để minh họa. Trọng số của mô hình thật học từ ma trận Train.

Dự án dùng `SVC(kernel='linear')`. Với bốn lớp, thư viện huấn luyện theo từng cặp lớp (*one-vs-one*), là `4×3/2 = 6` bài toán nhị phân bên trong. Khi gọi `predict`, SVC kết hợp các quyết định để trả một nhãn. Ở cầu nối này, SVM làm bộ phân loại cuối. Linear 32 xuống 4 của CNN chỉ phục vụ bước dạy encoder.

**C là gì?** `C` điều chỉnh mức phạt khi một điểm vi phạm biên phân cách. `C` lớn làm lỗi huấn luyện bị phạt mạnh hơn. `C` nhỏ đặt trọng tâm hơn vào biên rộng. Để đo tác động thực tế, fit lần lượt `0,1`, `1`, `10` trên Train và chấm Macro F1 trên Validation. Nếu bằng điểm, mã giữ giá trị thử trước. Trong lượt khóa seed 44, cả ba giá trị cho cùng Macro F1 **90,33%** ở nhánh Fusion, nên model lưu **C = 0,1**. `class_weight='balanced'` làm SVC phạt riêng theo lớp bằng cách nhân `C` với hệ số lớp. [SVC của scikit-learn 1.7](https://scikit-learn.org/1.7/modules/generated/sklearn.svm.SVC.html) · [Cách dự án fit và chọn C](../src/feature_fusion.py)

Pipeline xuất ra một tệp `.joblib` chứa StandardScaler đã fit và SVC đã fit. Encoder là một tệp `.pt` chứa trọng số mạng cùng thông tin cỡ ảnh, nhãn và manifest. Khi dự đoán, mã nạp cả hai tệp. Tệp `.pt` cho 32 đặc trưng CNN, còn `.joblib` chuẩn hóa vectơ ghép và trả nhãn.

## 7. Đọc Accuracy, precision, recall, F1 và confusion matrix

Hãy nhìn riêng lớp `meningioma`. Với lớp này, chia kết quả thành ảnh meningioma được đoán đúng (**TP**), ảnh meningioma bị gán lớp khác (**FN**) và ảnh lớp khác bị gán meningioma (**FP**).

| Chỉ số | Công thức | Câu hỏi khi đọc |
|---|---|---|
| Accuracy | Tổng ảnh dự đoán đúng / tổng ảnh | Toàn bộ ảnh có tỷ lệ đúng bao nhiêu? |
| Recall của một lớp | TP / (TP + FN) | Trong các ảnh thật thuộc lớp này, mô hình nhận ra bao nhiêu? |
| Precision của một lớp | TP / (TP + FP) | Trong các ảnh được mô hình gán lớp này, bao nhiêu ảnh thực sự thuộc lớp đó? |
| F1 của một lớp | 2 × precision × recall / (precision + recall) | Nếu tính đồng thời chất lượng của dự đoán và tỷ lệ tìm được ảnh, lớp đạt bao nhiêu? |
| Macro F1 | Trung bình F1 của bốn lớp | Mỗi lớp có trọng số ngang nhau thì bức tranh tổng hợp thế nào? |

**Confusion matrix** của dự án dùng hàng là nhãn thật và cột là nhãn dự đoán. Cộng ngang một hàng để biết tập có bao nhiêu ảnh thật thuộc lớp đó. Cộng dọc một cột để biết mô hình đã gán nhãn đó bao nhiêu lần. Ô đường chéo là dự đoán đúng. Hai ô `meningioma → glioma` và `glioma → meningioma` đếm hai dạng lỗi khác nhau.

Ví dụ, hàng Test của `meningioma` là `[37,177,41,36]` theo thứ tự lớp chuẩn. TP = 177, FN = 37 + 41 + 36 = 114. Trong cột `meningioma`, ba lớp kia cộng lại có 61 ảnh, đó là FP. Recall = 177/291 = **60,82%**, precision = 177/238 = **74,37%**, F1 = 354/(354 + 61 + 114) = **66,92%**. Nếu một cấu hình chỉ gán meningioma khi rất tự tin, precision có thể tăng do ít gán nhầm từ lớp khác. Recall đồng thời có thể giảm do bỏ sót thêm ảnh meningioma. Phần so 72 và 96 là một trường hợp đo được của kiểu đánh đổi đó. [Ma trận Test dạng CSV](../experiments/FEATURE-FUSION-72-TEST/confusion_matrix.csv)

## 8. Quá trình thử cấu hình thực sự đã diễn ra ra sao?

Khi đọc bảng, kiểm tra **số ảnh Train, cỡ ảnh và cách lấy trung bình**. Tất cả kết quả trong phần này đo trên cùng 676 ảnh Validation. Mỗi nhóm thực nghiệm cần một đối chứng phù hợp với yếu tố được thay đổi.

### 8.1 Từ lượt thử nhỏ đến 72 × 72

Nhóm bắt đầu với 3.833 Train và ảnh 48 × 48 để kiểm tra đường đi đầy đủ của ba nhánh. Ở seed 42, HOG + GLCM cho 83,94% Macro F1. Fusion dùng CNN hai epoch cho 84,94%. Dùng 12 epoch cho 85,84%. Dùng 12 epoch và cân bằng lớp CNN cho 87,01%. Điều đó cho thấy có lý do tiếp tục khảo sát tín hiệu CNN, với kết luận giới hạn ở cấu hình và Validation này.

Tiếp đó notebook thử đổi từng yếu tố của cấu hình đối chứng, gồm số epoch, learning rate, cỡ ảnh và seed. Ở lượt đổi cỡ ảnh, cùng 12 epoch và learning rate 0,002, ảnh 72 × 72 cho Macro F1 Fusion **89,35%**, còn mốc 48 × 48 là **87,01%**. Cả HOG + GLCM và Fusion tăng điểm khi chuyển từ 48 lên 72 trên lượt đó. So thêm ba seed ở 72 × 72 trên 3.833 ảnh, Fusion đạt trung bình **89,52%**, HOG + GLCM **89,27%**. Fusion dẫn ở hai trong ba seed. Đo nhiều seed ở bước này để thấy chênh lệch có lặp lại khi đổi khởi tạo và thứ tự batch hay không. [Notebook đầu](../notebooks/feature_fusion.ipynb) · [Thử siêu tham số](../notebooks/feature_fusion_sweep.ipynb) · [So seed ở 72 × 72](../notebooks/feature_fusion_72_seeds.ipynb)

### 8.2 Thêm ảnh và kiểm tra trọng số lớp

| Train ở ảnh 72 × 72 | Macro F1 Fusion trung bình | Câu hỏi của lượt |
|---|---:|---|
| 3.833 ảnh | 89,52% | Mốc MRI v1, một đại diện theo nhóm |
| 4.121 ảnh | 89,33% | Thêm biến thể khác pixel trong các nhóm Train |
| 4.879 ảnh, trọng số tự tính | 88,00% | Thêm 758 lát T1w Gazi |
| 4.879 ảnh, chỉ cố định trọng số CNN từ 4.121 | 88,22% | Tách tác động của chính sách cân bằng ở CNN |
| 4.502 ảnh, cùng chính sách CNN cố định | 87,91% | Thêm nửa số ca Gazi theo lớp |

Khi thêm Gazi, Train có thêm lát T1w từ nguồn khác ở hai lớp. Mỗi mã ca có thể đóng góp nhiều lát, đồng thời trọng số tự tính thay đổi. Trên 4.879 ảnh, nhóm so việc tự tính cả hai vị trí, cố định CNN, cố định SVM và cố định cả hai. Với cùng encoder và `C=0,1` trong các lượt này, đổi riêng chính sách SVM cho nhãn Fusion giống nhau. Đổi chính sách CNN có tác động quan sát được nhưng điểm trung bình vẫn dưới bản 4.121. Phép thử nửa Gazi chỉ mô tả danh sách 50 ca đã chọn bằng một seed lấy mẫu. Các kết quả cho biết dữ liệu bổ sung **đã thử** có tác dụng ra sao, trong khi nguyên nhân riêng của nguồn ảnh và kiểu chụp vẫn chưa được xác định. [So ba tập Train](../notebooks/feature_fusion_4121_72_seeds.ipynb) · [Tách trọng số CNN/SVM](../notebooks/feature_fusion_weight_ablation.ipynb) · [Thử nửa số ca Gazi](../notebooks/feature_fusion_gazi_half_72_seeds.ipynb)

### 8.3 Vì sao một lượt 4.121 được khóa dù 3.833 có trung bình nhỉnh hơn?

Trung bình nhiều seed trả lời câu hỏi về **cấu hình**. Một checkpoint cụ thể có **một bộ trọng số** và **một kết quả**. Trong 21 checkpoint Fusion 72 × 72 đối chiếu trước Test, quy tắc khóa chọn **checkpoint riêng có Macro F1 Validation cao nhất**. Theo quy tắc đó, seed 44 của 4.121 đạt **90,33%**, cao hơn các checkpoint đang so sánh. Trung bình ba seed của chính cấu hình 4.121 là **89,33%**, thấp hơn trung bình **89,52%** của cấu hình 3.833. Hai con số có cấp so sánh khác nhau. Ta báo cả hai để người đọc biết độ dao động.

| Nhánh ở Train 4.121, 72 × 72 | Seed 42 | Seed 43 | Seed 44 | Trung bình |
|---|---:|---:|---:|---:|
| HOG + GLCM → SVM | 89,00% | 89,00% | 89,00% | 89,00% |
| CNN embedding → SVM | 77,54% | 75,89% | 76,32% | 76,58% |
| Fusion → SVM | 88,44% | 89,23% | 90,33% | 89,33% |

Fusion hơn HOG + GLCM khoảng **0,33 điểm phần trăm trung bình**, thắng 2/3 seed ở Train 4.121. HOG + GLCM đứng riêng có cùng dự đoán qua ba seed trong nhóm đối chiếu này. Seed ảnh hưởng đến phần CNN, còn HOG và GLCM tính bằng công thức cố định trên ảnh. Ba seed dùng chung ảnh Validation, nên kết quả đo độ nhạy với huấn luyện trên **một bộ chia**, với giới hạn đã nêu về bệnh nhân và nguồn. [Bảng theo seed và nhánh](../experiments/FEATURE-FUSION-4121-72-SEEDS-20261220_000712_138565/three_train_sets_validation.csv) · [Danh sách ứng viên trong khóa](../configs/feature_fusion_test_lock.json)

## 9. Khóa model, chạy Test và đọc kết quả chính thức

Mô hình đã chốt là **`FF-IMG72-4121-S44`**, tức Feature Fusion với ảnh 72 × 72, 4.121 Train và seed 44. CNN có 12 epoch và dùng cân bằng lớp. SVM dùng kernel tuyến tính, `C=0,1` và cân bằng theo Train. Vectơ ghép của checkpoint này dùng tỷ trọng mặc định cho hai khối, tương đương CNN ×1 sau chuẩn hóa.

Quy trình Test đã lưu bằng chứng theo thứ tự sau.

1. Ghi quy tắc chọn, ứng viên, ID model và các mã SHA-256 của encoder, SVM, manifest, báo cáo Validation và mã chạy vào `feature_fusion_test_lock.json`. Commit khóa ở mốc `e29ecdb` trước khi mở ảnh Test cho Fusion.
2. Mở notebook Test, nạp đúng checkpoint rồi đối chiếu **676/676** dự đoán với CSV Validation cũ. Bước này kiểm việc nạp lại mô hình và tái tạo đường suy luận.
3. Tạo thư mục kết quả dành cho lượt Test duy nhất. Mã kiểm tra thư mục này khi khởi động để chặn lượt chạy lặp. Kiểm từng ảnh Test theo SHA-256 trong manifest.
4. Đọc ảnh Test theo thứ tự manifest, trích ba nhóm đặc trưng, dùng pipeline đã fit để dự đoán. Ghi đường dẫn, nhãn thật, nhãn dự đoán vào CSV. Cộng các ô của ma trận và tính chỉ số.
5. Đối chiếu lại chỉ số, số hàng, thứ tự và ma trận từ **CSV đã lưu**. Phép kiểm này đọc kết quả, nên giữ nguyên lượt dự đoán đã thực hiện.

| Nhãn thật / dự đoán | glioma | meningioma | notumor | pituitary | Tổng hàng |
|---|---:|---:|---:|---:|---:|
| glioma | **252** | 40 | 2 | 5 | 299 |
| meningioma | 37 | **177** | 41 | 36 | 291 |
| notumor | 3 | 14 | **268** | 10 | 295 |
| pituitary | 6 | 7 | 0 | **287** | 300 |

Đường chéo cộng thành **984**. Accuracy = 984/1.185 = **83,04%**. F1 theo lớp lần lượt là 84,42%, 66,92%, 88,45%, 89,97%. Trung bình cho **82,44% Macro F1 Test**. Điểm Macro F1 Validation của cùng checkpoint là **90,33%**, chênh **7,89 điểm phần trăm**. [Khóa checkpoint](../configs/feature_fusion_test_lock.json) · [Log Test](../experiments/FEATURE-FUSION-72-TEST/test.log) · [Notebook có đầu ra](../reports/metrics/feature_fusion_test_executed.ipynb) · [Chỉ số gốc](../experiments/FEATURE-FUSION-72-TEST/test_metrics.json)

### Điều gì làm Macro F1 giảm?

- F1 meningioma giảm từ **84,38%** xuống **66,92%**. Do Macro F1 lấy trung bình bốn lớp, riêng chênh lệch của meningioma đóng góp **4,37 trong 7,89 điểm phần trăm**, khoảng 55%.
- Recall meningioma từ **154/184** trên Validation xuống **177/291** trên Test. Tỷ lệ nhầm sang glioma theo nhãn thật gần như giữ nguyên, 12,50% và 12,71%. Hai tỷ lệ tăng rõ là nhầm thành notumor, 0,00% lên 14,09%, và pituitary, 3,80% lên 12,37%.
- Nhóm cũng thử tính lại Macro F1 theo cơ cấu lớp Test, giữ nguyên các tỷ lệ nhầm từng hàng của Validation. Kết quả ước tính **89,81%**. Đổi tỷ lệ lớp trong phép đối chiếu này giải thích ít, còn thay đổi trong kiểu lỗi của các lớp mới là quan sát chính.

Việc chọn từ nhiều lượt có thể làm điểm Validation lạc quan. Dữ liệu thiếu thông tin nguồn và mã bệnh nhân theo từng ảnh, nên số liệu ở đây chưa xác định được nguyên nhân gốc của mức giảm theo nguồn, máy chụp, kiểu lát hay chất lượng nhãn. [Phân tích lỗi đầy đủ](FEATURE_FUSION_ERROR_ANALYSIS.md) · [CSV đã đối chiếu từng ảnh](../experiments/FEATURE-FUSION-72-TEST/prediction_audit.csv)

## 10. Theo hai ảnh thật từ tệp đến nhãn cuối

Mình đã nạp lại đúng checkpoint khóa và tái tạo toàn bộ 676 dự đoán Validation. Bảng sau lấy hai hàng từ lượt nạp lại đó. Mọi số được làm tròn để dễ đọc. Ví dụ tính tay ở phần HOG và GLCM dùng ảnh giả lập. Các giá trị bên dưới đi từ hai tệp thật của dự án.

| Điểm kiểm tra | Ảnh Validation được đoán đúng | Ảnh Validation bị đoán sai |
|---|---|---|
| Tên tệp trong thư mục meningioma | `Tr-meTr_0007.jpg` | `Tr-me_0322.jpg` |
| Nhãn manifest | meningioma | meningioma |
| Kích thước gốc → ảnh đã xử lý | 512 × 512 → 72 × 72 | 512 × 512 → 72 × 72 |
| Dải xám sau co giãn | 0–255 | 0–255 |
| Độ dài từng phần HOG, GLCM, CNN | 2.304, 32, 32 | 2.304, 32, 32 |
| GLCM contrast d = 1, góc 0° | 2,513302 | 2,729656 |
| Sau StandardScaler, chính cột contrast đó | −0,411612 | −0,166082 |
| 8 số đầu CNN, làm tròn 3 chữ số | 0, 0, 0, 0, 0, 0,334, 0,343, 0,211 | 0, 0, 0, 0, 0,345, 0,081, 0,070, 0,461 |
| Nhãn SVM trên cả 2.368 cột | **meningioma** | **glioma** |

Hai số chuẩn hóa trên dùng cùng `mean = 2,876003` và `scale = 0,881171` từ **Train**. Với ảnh đầu, ta tính được `(2,513302 − 2,876003) / 0,881171 ≈ −0,411612`. Cột contrast này có chỉ số **2.304** nếu mảng đánh số từ 0, vì 2.304 cột HOG đứng trước. 32 số CNN đứng sau khối HOG + GLCM. Vectơ cuối được đưa hết vào SVM.

Ta đọc được hai nhãn khác nhau dù cả hai ảnh cùng kích thước, cùng nhãn thật và một số giá trị đơn lẻ gần nhau. Dự đoán là kết quả của toàn bộ vectơ đã chuẩn hóa và các ranh giới SVM. Để phân tích vì sao mô hình chọn lớp cho một ảnh, một cột contrast hoặc vài số CNN trong bảng chỉ cho ta thấy mô hình đã nhận **dạng dữ liệu gì**. Chúng chưa đủ để quy kết nguyên nhân cho riêng một đặc trưng. [CSV Validation của checkpoint](../experiments/FEATURE-FUSION-4121-72-SEEDS-20261220_000712_138565/FF-IMG72-4121-S44/run/fusion-FF-IMG72-4121-S44-validation.csv) · [Giá trị trung gian đã ghi khi nạp lại](../reports/metrics/feature_fusion_learning_trace.json)

## 11. Vì sao thử CNN ×4 và 96 × 96 sau đó?

Trên Validation, ở Train 4.121 và 72 × 72, có **28 ảnh meningioma bị đoán sai ở cả ba seed**. Trong đó **21 ảnh đều thành glioma**. Ở seed 44, trong 29 ảnh meningioma mà cả Fusion và HOG + GLCM cùng sai, nhánh CNN embedding riêng đoán đúng 16 ảnh. Điều này gợi ý hai biểu diễn có thể cung cấp tín hiệu khác nhau trên cùng một ảnh.

### 11.1 Đổi tỷ trọng mà vẫn giữ cùng encoder

Ở lượt này, nhóm nạp lại đúng encoder 72 × 72 của từng seed. HOG + GLCM nhân 1. Khối CNN thử các hệ số 0,5, 1, 2, 4 và 8. Nhân hệ số **sau** StandardScaler. Ví dụ một chiều CNN đã chuẩn hóa là 0,5 thì ở ×4 nó thành 2,0. Nếu nhân trước rồi fit lại StandardScaler trên dữ liệu đã nhân, mean và scale của cột cũng nhân lên theo, triệt tiêu phần lớn tác động mong muốn. Nhóm fit SVM mới cho mỗi tỷ trọng với cùng `C=0,1`. Hệ số 1 tái tạo đúng dự đoán Fusion cũ để kiểm rằng đường chạy mới tương đương ở điểm đối chứng.

Đừng gộp ba loại điều chỉnh sau:

| Điều chỉnh | Nhân vào đâu? | Tác động trực tiếp |
|---|---|---|
| Trọng số lớp CNN | Loss của từng lớp | Thay mức đóng góp của ảnh lớp đó trong lúc học encoder |
| Trọng số lớp SVM | Mức phạt lỗi của lớp trong SVC | Thay chi phí khi fit ranh giới cho ảnh của lớp đó |
| Tỷ trọng CNN ×4 | Tất cả 32 cột CNN đã chuẩn hóa | Thay vai trò của khối CNN khi fit SVM, với encoder cố định ở lượt 72 |

Hệ số 4 đứng đầu trung bình trên lưới đã thử ở 72 × 72, tăng Macro F1 từ **89,33%** lên **90,38%**, recall meningioma từ **82,07%** lên **84,24%**. Khi cộng ba seed, lỗi meningioma sang pituitary giảm từ 25 xuống 14, lỗi sang glioma giữ 73 lượt. Đây là bằng chứng ×4 giúp một số dạng lỗi trên Validation. [Notebook thử tỷ trọng](../notebooks/feature_fusion_block_weights.ipynb) · [Kết quả năm tỷ trọng](../experiments/FEATURE-FUSION-BLOCK-WEIGHTS-20261220_012055_197387/summary.csv)

### 11.2 Giữ ×4, đổi từ 72 sang 96 và train lại

Ảnh lớn hơn cho HOG nhiều ô hơn, đồng thời CNN nhận nhiều pixel hơn. Vì vậy lần này huấn luyện lại encoder ở 96 × 96, trích lại cả HOG và GLCM ở cỡ đó, giữ số epoch, ba seed, Train 4.121, Validation 676, tỷ trọng CNN ×4 và `C=0,1`. Vectơ 96 × 96 có **4.356 HOG + 32 GLCM + 32 CNN = 4.420 số**. Phép thử đánh giá cả pipeline ở cỡ mới, bao gồm sự thay đổi số chiều HOG.

| Validation, trung bình ba seed | 72 × 72, CNN ×4 | 96 × 96, CNN ×4 |
|---|---:|---:|
| Macro F1 | 90,38% | 91,26% |
| F1 meningioma | 84,09% | 85,39% |
| Precision meningioma | 83,96% | 89,00% |
| Recall meningioma | 84,24% | 82,07% |
| Lượt meningioma nhầm glioma, cộng ba seed | 73 | 77 |
| Lượt glioma nhầm meningioma, cộng ba seed | 65 | 36 |

Bản 96 × 96 gán nhầm ít ảnh glioma thành meningioma hơn, giúp precision meningioma tăng. Cùng lúc, recall meningioma giảm ở cả ba seed. So từng ảnh cho thấy 57 trong 73 lượt nhầm meningioma thành glioma của bản 72 được sửa đúng ở bản 96. Có 15 lượt vẫn nhầm glioma, một lượt đổi sang lỗi khác và 62 lượt nhầm mới theo hướng này. Vì vậy tổng cuối là 15 + 62 = 77. **Đọc theo hướng lỗi** giúp hiểu vì sao F1 có thể tăng cùng lúc với recall giảm. [Notebook 96 × 96](../notebooks/feature_fusion_96_cnn4.ipynb) · [CSV so cặp](../experiments/FEATURE-FUSION-96-CNN4-20261220_013125_922449/comparison.csv)

### 11.3 Chốt lại đâu là model cuối?

**Model dùng để trả lời về Test là `FF-IMG72-4121-S44`**. Hai ứng viên CNN ×4 xuất hiện sau bước khóa và dùng điểm Validation để phân tích cách ghép và độ phân giải. Nhóm giữ kết quả Test của checkpoint đã chốt. Bảng so cấu hình ×4 cho biết khả năng cải thiện ở Validation và đánh đổi meningioma. Bằng chứng Test hiện có của Fusion là **82,44% Macro F1 và 83,04% Accuracy** trên 1.185 ảnh. Một đánh giá so khả năng khái quát của các cấu hình mới cần dữ liệu đánh giá độc lập, với mã ca để chia theo bệnh nhân. [Quyết định chốt](../DECISIONS.md) · [Trạng thái các mốc](../ROADMAP.md)

## 12. Lần từ tài liệu sang mã và log

Bạn có thể mở các tệp theo thứ tự dưới đây để đi đúng đường mã. Các notebook trong `notebooks/` là nguồn có thể đọc và chạy. Các bản notebook có đầu ra nằm trong `reports/metrics/`. Các thư mục dữ liệu, checkpoint và log thực nghiệm nằm cục bộ và được loại khỏi Git theo quy tắc của dự án.

| Mình đang muốn hiểu đoạn nào? | Mở tệp và tìm gì? |
|---|---|
| Ảnh thô từ đâu, khóa phiên bản thế nào? | [`scripts/download.py`](../scripts/download.py), đối chiếu archive và metadata |
| Chia ảnh và loại bản trùng ra sao? | [`src/audit.py`](../src/audit.py), tìm `make_splits` và `audit` |
| Cỡ ảnh và tỉ lệ ảnh thay đổi ở đâu? | [`src/data.py`](../src/data.py), tìm `frame` |
| Từng bước trích HOG, GLCM và học embedding? | [`src/feature_fusion.py`](../src/feature_fusion.py), tìm `load_split`, `texture_features`, `build_encoder`, `train_encoder` |
| Cách SVM chọn C và ghi dự đoán? | Cùng tệp, tìm `fit_svm` và `run_validation` |
| Hệ số CNN được đặt ở đoạn nào? | [`scripts/feature_fusion_block_weights.py`](../scripts/feature_fusion_block_weights.py), tìm `weighted_fusion_pipeline` |
| Đo lỗi từng ảnh ở 72 và 96 thế nào? | [`scripts/feature_fusion_resolution.py`](../scripts/feature_fusion_resolution.py), tìm `paired_meningioma` |
| Khi nào khóa và mở Test? | [Khóa](../configs/feature_fusion_test_lock.json) và [`scripts/feature_fusion_test.py`](../scripts/feature_fusion_test.py), tìm `run_test` |

**Cách đọc một thư mục chạy.** Ví dụ mở [lượt 4.121 seed 44](../experiments/FEATURE-FUSION-4121-72-SEEDS-20261220_000712_138565/FF-IMG72-4121-S44/). Bắt đầu từ `train.log` để thấy từng epoch và các lượt chọn C. Trong `run/`, `config.json` cho biết các tham số, `history.json` có số đo theo epoch của đầu CNN, `validation.json` có điểm SVM và hash các checkpoint, các CSV có dự đoán từng ảnh. Muốn xem SVM đã gán nhãn gì cho một ảnh, tìm đường dẫn ảnh trong CSV. Muốn thấy error rate của một lớp, cộng hàng tương ứng trong ma trận.

**Cách hiểu thư mục sau Test.** [Thư mục Test đã lưu](../experiments/FEATURE-FUSION-72-TEST/) chứa `test.log`, `test_predictions.csv`, `test_metrics.json`, ma trận CSV/PNG và log kiểm lại. Có thể giải thích lại kết quả bằng các tệp này. Khi cần xem chạy Jupyter thật đã in gì, mở [notebook Test có đầu ra](../reports/metrics/feature_fusion_test_executed.ipynb). Các thay đổi cấu hình được thực hiện trong notebook Validation riêng. [Cài và khôi phục môi trường](REPRODUCIBILITY.md)

**Cách đọc Grad-CAM trên web.** Demo lấy gradient của điểm SVM cho một cặp lớp qua embedding CNN 32 chiều và giữ HOG + GLCM cố định. Viền đánh dấu các vùng có cường độ từ 60% giá trị cao nhất của bản đồ ảnh hưởng trên ảnh đó. Để xác định đường biên khối u, cần mô hình phân đoạn và đánh giá bằng mask. [Phương pháp Grad-CAM](https://openaccess.thecvf.com/content_ICCV_2017/html/Selvaraju_Grad-CAM_Visual_Explanations_ICCV_2017_paper.html)

### Đọc một notebook như đọc các bước thực hành

1. Mở PowerShell ở thư mục gốc dự án. Kiểm tra chương trình Python của `.venv` bằng `.venv/Scripts/python.exe --version`. Module `scripts.environment` ghi thông tin môi trường và kiểm phép tính CUDA. [Phiên bản và lệnh cài](REPRODUCIBILITY.md#cài-môi-trường)
2. Ở checkout mới, quy trình dữ liệu đi qua `python -m scripts.download` để lấy ZIP đúng phiên bản, `python -m src.audit` để xây manifest và `python -m scripts.preprocessing` để kiểm dữ liệu đã đọc. Trong repo hiện tại đã có manifest và kết quả được lưu. Đọc hiện vật đã có để theo dõi lượt thực tế.
3. Mở notebook đầu với `.venv/Scripts/python.exe -m jupyterlab notebooks/feature_fusion.ipynb`. Ô thiết lập tìm thư mục gốc, đọc cấu hình và kiểm thiết bị. Ô chạy gọi `run_validation`. Nó chuẩn bị ảnh, trích đặc trưng, train CNN, fit từng SVM rồi ghi dự đoán Validation. Các ô sau đọc kết quả và so nhánh. Có thể mở bản notebook đã chạy trong `reports/metrics` để xem kết quả của từng ô.
4. Khi đọc các notebook sau, lần theo yếu tố được thay: số epoch hoặc cỡ ảnh, seed, manifest Train, trọng số lớp, tỷ trọng CNN sau scaler, cuối cùng là 96 × 96. Kiểm từng notebook xem nó tham chiếu đối chứng nào. Các bảng CSV đi kèm cho biết kết quả từng seed và dòng tổng hợp cho biết cách lấy trung bình.
5. Ở mốc model cuối, mở tệp khóa và đối chiếu ID với `test_metrics.json`. Đọc `test.log` theo thứ tự kiểm checkpoint, tái tạo Validation, kiểm 1.185 ảnh và ghi kết quả. Khi chỉ cần học và kiểm số, đối chiếu kết quả đã lưu với ma trận theo hướng dẫn ở phần 7 và 9.

Các đường dẫn dưới `experiments/` và `reports/metrics/` trỏ tới bằng chứng trên workspace này. Muốn cảm nhận toàn bộ luồng mà ít phải lật tệp, đọc phần 3–6 trước, rồi mở CSV ở phần 10 và tìm hai tên ảnh đã nêu.

## 13. Tự kiểm xem đã hiểu đường đi chưa

1. **HOG lấy thông tin ở đâu?** HOG tính gradient, gom hướng và chuẩn hóa theo công thức trên từng ảnh. Dự án học từ nhãn ở CNN và SVM.
2. **Tại sao cả HOG lẫn GLCM đều dùng được trên ảnh xám?** HOG dựa vào hướng thay đổi cường độ. GLCM dựa vào tần suất từng cặp cường độ theo độ dịch. Cả hai chỉ cần bảng mức sáng.
3. **Vì sao CNN huấn luyện bốn logit mà Fusion lại lấy 32 số?** Bốn logit giúp tính loss và dạy mạng nhận biết nhãn. Khi trích đặc trưng, lấy 32 số ở tầng trước đầu phân loại để SVM sử dụng.
4. **Một ảnh dự đoán đi qua những gì?** Mở tệp, làm ảnh xám đúng cỡ, tính HOG và GLCM, nạp encoder để lấy embedding, nối vectơ, dùng scaler và SVM đã fit để lấy nhãn.
5. **Vì sao 7.023 tệp gốc mà Train cuối có 4.121 ảnh?** Bộ gốc có cả Training và Testing. Audit giữ đại diện sau khi rà trùng, dành 676 Validation và 1.185 Test. Mốc Train 3.833 tăng thêm 288 biến thể hợp lệ từ các nhóm Train đã có.
6. **Vì sao 96 × 96 có F1 meningioma cao hơn mà bắt được ít ảnh meningioma hơn?** Precision tăng đủ để F1 tăng. Recall đo số ảnh thật được bắt và đã giảm. Xem thêm hai hướng nhầm trong ma trận.
7. **Nếu được hỏi mô hình cuối được bao nhiêu, nên nói số nào?** Với checkpoint khóa `FF-IMG72-4121-S44`, trả lời **82,44% Macro F1 và 83,04% Accuracy trên Test 1.185 ảnh**. Nêu thêm **90,33% Macro F1 Validation** nếu câu hỏi là cách chọn checkpoint.

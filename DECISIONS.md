# Quyết định kỹ thuật

- Ghim bộ dữ liệu Nickparvar phiên bản 1 với DOI riêng. Giữ thư mục Testing làm nguồn test. Loại các trường hợp trùng hoặc xung đột theo quy tắc cố định trước huấn luyện.
- Dùng một phép biến đổi ảnh và một manifest cho cả ba mô hình. Khởi tạo mô hình chuyển giao từ trọng số ImageNet và tinh chỉnh khối cuối.
- Dùng môi trường .venv cục bộ và wheel PyTorch CUDA 12.6 cho trình điều khiển NVIDIA trên máy hiện tại.

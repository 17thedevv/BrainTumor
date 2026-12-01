# Quyết định kỹ thuật

- Ghim bộ dữ liệu Nickparvar phiên bản 1 với DOI riêng. Giữ thư mục Testing làm nguồn test. Loại các trường hợp trùng hoặc xung đột theo quy tắc cố định trước huấn luyện.
- Dùng một phép biến đổi ảnh và một manifest cho cả ba mô hình. Khởi tạo mô hình chuyển giao từ trọng số ImageNet và tinh chỉnh khối cuối.
- Dùng môi trường .venv cục bộ và wheel PyTorch CUDA 12.6 cho trình điều khiển NVIDIA trên máy hiện tại.
- pHash đơn lẻ đưa ra nhiều cặp khác nhau khi xem ảnh. Audit chính thức dùng thêm SSIM tiền cảnh 0,92 sau pHash. Quyết định này được thực hiện trước full training. Dữ liệu kiểm tra sơ bộ có lưu ở experiments/SMOKE và báo cáo liên hệ ảnh.
- Chọn ngân sách 10/8/8 epoch và giữ batch hiệu dụng 32 trên GPU 4 GB. Đo độ trễ CPU bằng bốn luồng để mô phỏng chế độ demo.

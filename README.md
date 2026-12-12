---
title: Tra Cứu Mặt Cắt AI
emoji: 📐
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# Tra Cứu Mã Hàng Theo Ảnh Mặt Cắt (AI Local)

Ứng dụng web nhận diện mã hàng từ ảnh chụp bản vẽ mặt cắt (giấy in, catalog, màn hình, Zalo) bằng AI chạy hoàn toàn local.

## Kiến trúc đã triển khai
- **Backend (Python / FastAPI):**
  - `backend/emf_parser.py`: Đọc trực tiếp ảnh vector `.emf` trong Excel (không cần LibreOffice/Inkscape), tự động tách riêng nét mặt cắt khỏi đường gióng kích thước.
  - `backend/cv_pipeline.py`: Tự động phát hiện nhiều mặt cắt trong 1 ảnh, khử bóng đổ/đường kích thước, giữ nguyên tỷ lệ khung hình (không bóp méo), đánh chỉ mục 8 hướng (4 góc xoay × 2 chiều lật gương), so khớp hình học tinh (Bidirectional Chamfer + Soft IoU) và tạo **ảnh chồng lớp Đỏ/Xanh** chỉ rõ vị trí khớp/khác biệt.
  - `backend/ocr_engine.py`: Chạy `RapidOCR (PP-OCRv4 ONNX)` cục bộ đọc số kích thước ngang & dọc để phân biệt các mặt cắt đồng dạng (ví dụ `5201` vs `5301`).
  - `backend/matcher.py`: Kết hợp điểm Hình dạng + Chamfer + IoU + Tỷ lệ khung + OCR kích thước + Chiều dày. Hỗ trợ gắn thêm model ONNX deep embedding (`data/models/profile_embedder.onnx`, tự động dùng GPU CUDA nếu có).
  - `backend/excel_importer.py`: Import hàng loạt từ file `.xlsx` (hỗ trợ ảnh EMF, PNG, JPG).
- **Frontend (Web Responsive / Mobile-First):**
  - Chụp trực tiếp bằng Camera điện thoại (có khung lưới căn thẳng), tải ảnh từ thư viện, hoặc dán ảnh trực tiếp (`Ctrl+V`).
  - Tự động phát hiện & cho chạm chọn từng mặt cắt nếu ảnh có nhiều hình.
  - Nhập liệu từng mã hàng (chụp/tải ảnh + nhập thông số) và nạp hàng loạt từ Excel.

## Cách chạy local
```bash
cd /Users/anhnguyen/Documents/tim-ma-hang
.venv/bin/uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```
Mở trình duyệt tại: `http://localhost:8000`

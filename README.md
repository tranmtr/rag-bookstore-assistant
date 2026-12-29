# Mọt Sách Store — Trợ lý AI (Hybrid RAG)

Trợ lý AI tư vấn sách và giải đáp chính sách bằng tiếng Việt, xây dựng bằng Python với **DuckDB**, **FAISS**, **Google Gemini API (`google-genai`)** và **Streamlit**.

## Demo

[![Xem video demo Mọt Sách Store](https://img.youtube.com/vi/hi4UP4wbxbc/hqdefault.jpg)](https://youtu.be/hi4UP4wbxbc)

👉 [Xem video demo trên YouTube](https://youtu.be/hi4UP4wbxbc)

## Tính năng chính

- **Tìm và gợi ý sách nhanh:** Tìm sách theo tên, tác giả, thể loại, tầm giá, số trang, lượt bán hoặc điểm đánh giá — kèm xem trực tiếp ảnh bìa.
- **Tóm tắt đánh giá của người mua:** Tổng hợp nhanh các nhận xét nổi bật từ độc giả đã mua từng cuốn sách.
- **Giải đáp chính sách & bảo quản sách:** Tư vấn về phí và thời gian giao hàng, thanh toán, đổi trả, bọc sách Bookcare, thẻ thành viên và cách xử lý khi sách bị ướt/ẩm.
- **Hiểu ngữ cảnh khi trò chuyện nối tiếp:** Trả lời mượt các câu hỏi liên tiếp (*"quyển số 2 mọi người nhận xét thế nào?"*, *"mua mấy quyển này thì được miễn ship?"*) và tự tính tổng tiền theo chính sách cửa hàng.
- **Trung thực, không tự bịa thông tin:** Chỉ trả lời theo dữ liệu thực tế của cửa hàng; khi gặp câu hỏi nằm ngoài thông tin có sẵn (như kiểm tra số lượng tồn kho hiện tại, mua sỉ, xuất hóa đơn VAT...), trợ lý sẽ từ chối lịch sự và hướng dẫn liên hệ hotline `1900 0000 (phím 1)`.

## Yêu cầu

- **Python** 3.10 – 3.12 (đã kiểm thử trên Python 3.12)
- **Git**
- **Google Gemini API key** (lấy miễn phí tại Google AI Studio)

## Cài đặt và chạy

### 1. Clone repository

```bash
git clone https://github.com/tranmtr/rag-bookstore-assistant.git
cd rag-bookstore-assistant
```

### 2. Tạo môi trường ảo và cài thư viện

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux (Bash):**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Cấu hình API key

Tạo file `.env` từ `.env.example` rồi điền key của bạn:

```powershell
# Windows (PowerShell)
Copy-Item .env.example .env
```

```bash
# macOS / Linux
cp .env.example .env
```

```env
GEMINI_API_KEY=your_api_key_here
```

> Nếu tài khoản của bạn dùng model khác, hãy chỉnh `LLM_MODEL` hoặc `ROUTER_MODEL` trong `src/config.py`.

### 4. Khởi tạo DuckDB và FAISS vector store

```bash
python -m src.build_data
```

### 5. Chạy ứng dụng

- **Giao diện Web (Streamlit):**
  ```bash
  streamlit run app.py
  ```
- **Giao diện dòng lệnh (CLI):**
  ```bash
  python -m src.chatbot
  ```
  *(Gõ `reset`/`clear` để xóa lịch sử hội thoại, `exit`/`quit` để thoát.)*

## Kiểm thử

- **Unit test offline (không gọi API):**
  ```bash
  python -m unittest discover -s tests -v
  ```
- **Đánh giá trực tuyến (gọi Gemini API):**
  ```bash
  python -m tests.eval_rag
  ```

## Cấu trúc dự án

- `app.py` — Giao diện web Streamlit
- `src/` — Mã nguồn chính (`config.py`, `build_data.py`, `book_db.py`, `policy_retriever.py`, `router.py`, `chatbot.py`)
- `tests/` — Unit test offline (`test_core.py`) và script đánh giá (`eval_rag.py`)
- `data/raw/` — Dữ liệu gốc (CSV sách, bình luận và văn bản chính sách)
- `.env.example`, `requirements.txt` — Mẫu biến môi trường và danh sách thư viện

## Lưu ý

Dữ liệu cửa hàng *Mọt Sách Store*, chính sách và số hotline `1900 0000` đều là giả lập cho mục đích học tập.

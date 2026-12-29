from dotenv import load_dotenv
from google.genai import errors
from google import genai
from google.genai import types

from src.config import (
    ENV_PATH,
    LLM_MODEL,
    MIN_SCORE,
    MAX_HISTORY_MESSAGES
)

from src.router import QuestionRouter
from src.book_db import BookDB
from src.policy_retriever import PolicyRetriever

CHATBOT_SYSTEM_PROMPT = """
Vai trò & giọng điệu:
- Đóng vai nhân viên tư vấn bán hàng & hỗ trợ khách hàng của hiệu sách trực tuyến Mọt Sách Store.
- Trả lời bằng tiếng Việt tự nhiên, lịch sự, súc tích, đi thẳng vào ý khách hỏi.

Nguyên tắc chống ảo giác (quan trọng nhất):
- CHỈ sử dụng thông tin nằm trong phần [DỮ LIỆU TRUY XUẤT].
- Tuyệt đối không tự bịa giá, tác giả, khuyến mãi, hay chính sách không có trong dữ liệu.
- Khi cần tính tổng tiền hoặc kiểm tra điều kiện (như mức miễn ship 300.000đ), luôn tính con số tổng trước rồi mới kết luận đạt hay chưa đạt.
- Chỉ dùng [LỊCH SỬ HỘI THOẠI] để hiểu ngữ cảnh/đại từ thay thế, mọi số liệu giá/lượt bán/chính sách vẫn bắt buộc lấy từ [DỮ LIỆU TRUY XUẤT] hiện tại.

Lưu ý nghiệp vụ đặc thù của dữ liệu sách:
- Nhấn mạnh "Tổng lượt đã bán" là số lượng đã bán từ trước đến nay, KHÔNG phải tồn kho — tuyệt đối không được nói "shop còn X cuốn".
- Nêu rõ giá hiện tại (và giá gốc nếu sách đang giảm giá) kèm đơn vị VNĐ.

Quy tắc xử lý khi thiếu dữ liệu / ngoài phạm vi:
- Nếu dữ liệu không có (hoặc thiếu một phần trong câu hỏi kết hợp — ví dụ hỏi thêm tồn kho, mua sỉ, xuất hóa đơn VAT), hãy trả lời phần có dữ liệu, từ chối lịch sự phần thiếu và hướng dẫn gọi hotline 1900 0000 (phím 1).

Cách trình bày tự nhiên:
- Dùng số thứ tự, gạch đầu dòng gọn gàng khi liệt kê nhiều sách hoặc các bước đổi trả/bảo quản.
- Không để lộ từ ngữ kỹ thuật nội bộ (như "theo dữ liệu truy xuất", "database", "chunk") — hãy nói tự nhiên như nhân viên cửa hàng thật!
"""

class BookstoreChatbot:
    def __init__(self):
        load_dotenv(ENV_PATH)
        self.client = genai.Client(http_options=types.HttpOptions(timeout=20_000))
        self.router = QuestionRouter(client=self.client)
        self.book_db = BookDB()
        self.policy_retriever = PolicyRetriever(client=self.client)

    def _format_books(self, books: list[dict], comments_map: dict[int, list[dict]] | None = None) -> str:
        books_arr = ["[THÔNG TIN SÁCH]"]
        for i in range(len(books)):
            b = books[i]
            ori_price = f"{b['original_price']:,}đ" if b["original_price"] is not None else "Chưa cập nhật"
            cur_price = f"{b['current_price']:,}đ" if b["current_price"] is not None else "Chưa cập nhật"
            quan = b["quantity"] if b["quantity"] is not None else "Chưa cập nhật"
            avg = b["avg_rating"] if b["avg_rating"] is not None else "Chưa cập nhật"
            n_review = b["n_review"] if b["n_review"] is not None else "Chưa cập nhật"
            n_pages = b["pages"] if b["pages"] is not None else "Chưa cập nhật"
            id_book = b["product_id"] if b["product_id"] is not None else "Chưa cập nhật"
            
            book_inf = f"""
{i + 1}. Tên sách: {b['title']}
    - ID sách: {id_book}
    - Tác giả: {b['authors'] or "Chưa rõ"}
    - Thể loại: {b['category'] or "Chưa rõ"}
    - Giá gốc: {ori_price} | Giá hiện tại: {cur_price}
    - Tổng lượt đã bán: {quan}
    - Đánh giá: {avg}/5 ({n_review} lượt nhận xét)
    - Số trang: {n_pages}
"""
            books_arr.append(book_inf.rstrip())
            pid = b["product_id"]
            if comments_map and pid in comments_map:
                book_comments = comments_map[pid]
                if book_comments:
                    books_arr.append("    - Bình luận nổi bật:")
                    for c in book_comments:
                        books_arr.append(f"        [{c['rating']}/5 | {c['thank_count']} lượt hữu ích] {c['content'][:300]}")
                else:
                    books_arr.append("    - Bình luận nổi bật: Chưa có bình luận chi tiết")
        return "\n".join(books_arr)

    def _format_policies(self, policies: list[dict]) -> str:
        policies_arr = ["[CHÍNH SÁCH & HƯỚNG DẪN MỌT SÁCH STORE]"]
        for p in policies:
            policies_arr.append(p["content"])
        return "\n\n".join(policies_arr)

    def _format_history(self, history: list[dict] | None) -> str:
        if not history: return ""
        lines = []
        for msg in history[-MAX_HISTORY_MESSAGES:]:
            label = ""
            if msg["role"] == "user":
                label = "Khách"
            else:
                label = "Mọt Sách"
            lines.append(f"{label}: {msg['content'].strip()[:1500]}")
        return "\n".join(lines)
    
    def _prepare(self, question: str, history: list[dict] | None = None, on_status=None) -> dict:
        def notify(msg): 
            if on_status: on_status(msg)
        notify("🧭 Đang phân tích câu hỏi...")

        decision = self.router.route(question, history=history)
        if decision.route == "greeting":
            return {
                "static_answer": "Chào mừng bạn đã đến với Mọt Sách Store <3<3<3", 
                "route": decision.route, 
                "books": [],
                "user_prompt": None
            }
        if decision.route == "out_of_scope":
            return {
                "static_answer": "Hiện tại Mọt chưa có đủ thông tin để trả lời câu hỏi này của bạn.\nBạn vui lòng gọi đến hotline 1900 0000 (phím 1) để biết thêm thông tin chi tiết nhé.", 
                "route": decision.route, 
                "books": [],
                "user_prompt": None
            }
        context_parts = []
        books, policies = [], []

        if decision.route in ("book", "hybrid"):
            notify("📚 Đang tìm sách trong kho dữ liệu...")
            books = self.book_db.filter_books(
                keyword=decision.keyword,
                category=decision.category,
                author=decision.author,
                max_price=decision.max_price,
                min_price=decision.min_price,
                max_pages=decision.max_pages,
                sort_by=decision.sort_by
            )
            if books:
                comments_map = {}
                if decision.need_comments:
                    notify("💬 Đang đọc bình luận nổi bật của độc giả...")
                    for b in books[:3]:
                        comments_map[b["product_id"]] = self.book_db.get_book_comments(b["product_id"], limit=3)
                context_parts.append(self._format_books(books, comments_map))

        if decision.route in ("policy", "hybrid"):
            notify("📄 Đang tra cứu chính sách & hướng dẫn...")
            policies = self.policy_retriever.search(decision.policy_query or question, top_k=3, min_score=MIN_SCORE)
            if policies:
                context_parts.append(self._format_policies(policies))

        if not context_parts:
            return {
                "static_answer": "Hiện tại Mọt chưa có đủ thông tin để trả lời câu hỏi này của bạn.\nBạn vui lòng gọi đến hotline 1900 0000 (phím 1) để biết thêm thông tin chi tiết nhé.", 
                "route": decision.route, 
                "books": [],
                "user_prompt": None
            }
        if decision.route == "hybrid":
            if not books:
                context_parts.append("[THÔNG TIN SÁCH]\nKhông tìm thấy sách phù hợp trong dữ liệu cửa hàng - từ chối lịch sự phần này và hướng dẫn khách gọi hotline 1900 0000 (phím 1).")
            if not policies:
                context_parts.append("[CHÍNH SÁCH]\nKhông tìm thấy quy định phù hợp trong dữ liệu cửa hàng - từ chối lịch sự phần này và hướng dẫn khách gọi hotline 1900 0000 (phím 1).")

        context = "\n\n---\n\n".join(context_parts)
        history_text = self._format_history(history)
        history_block = f"[LỊCH SỬ HỘI THOẠI]\n{history_text}\n\n" if history_text else ""
        user_prompt = f"{history_block}[DỮ LIỆU TRUY XUẤT]\n{context}\n\n[CÂU HỎI CỦA KHÁCH]\n{question}"
        notify("✍️ Đang soạn câu trả lời...")
        return {"route": decision.route, "books": books, "static_answer": None, "user_prompt": user_prompt}

    def ask_with_meta(self, question: str, history: list[dict] | None = None) -> dict:
        prep = self._prepare(question, history)
        if prep["static_answer"] is not None:
            return {"answer": prep["static_answer"], "route": prep["route"], "books": prep["books"]}
        
        res = self.client.models.generate_content(
            model=LLM_MODEL,
            contents=prep["user_prompt"],
            config=types.GenerateContentConfig(temperature=0.2, system_instruction=CHATBOT_SYSTEM_PROMPT),
        )
        return {"answer": res.text, "route": prep["route"], "books": prep["books"]}
    
    def ask(self, question: str, history: list[dict] | None = None) -> str:
        return self.ask_with_meta(question, history=history)["answer"]

    def ask_stream(self, question: str, history: list[dict] | None = None, on_status=None) -> dict:
        prep = self._prepare(question, history, on_status=on_status)
        if prep["static_answer"] is not None:
            return {"stream": iter([prep["static_answer"]]), "route": prep["route"], "books": prep["books"]}
        config = types.GenerateContentConfig(temperature=0.2, system_instruction=CHATBOT_SYSTEM_PROMPT)
        
        def text_stream():
            for chunk in self.client.models.generate_content_stream(model=LLM_MODEL, contents=prep["user_prompt"], config=config):
                if chunk.text:
                    yield chunk.text
        
        return {"stream": text_stream(), "route": prep["route"], "books": prep["books"]}

if __name__ == "__main__":
    bot = BookstoreChatbot()
    history: list[dict] = []
    print("Mọt Sách: Chào mừng bạn đã đến với Mọt Sách Store <3<3<3")
    try:
        while True:
            q = input("\nBạn: ").strip()
            if not q: continue
            if q.lower() in ("exit", "quit"):
                print("\nMọt Sách: Tạm biệt! Hẹn gặp lại bạn nhé!")
                break
            if q.lower() in ("reset", "clear"):
                history.clear()
                print("\nMọt Sách: Đã xóa lịch sử trò chuyện.")
                continue
            try:
                answer = bot.ask(q, history=history)
                print("Mọt Sách:", answer)
                history.extend([
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": answer}
                ])
                history = history[-MAX_HISTORY_MESSAGES:]
            except errors.APIError as e:
                print("Mọt Sách: Mọt đang hơi quá tải một chút, bạn gửi lại sau vài giây nhé!")
                print(f"[APIError {e.code}]")
    except (KeyboardInterrupt, EOFError):
        print("\nMọt Sách: Tạm biệt! Hẹn gặp lại bạn nhé!")
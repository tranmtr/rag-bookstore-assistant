from typing import Literal

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from src.config import (
    ENV_PATH,
    ROUTER_MODEL,
    MAX_HISTORY_MESSAGES
)

ROUTER_SYSTEM_PROMPT = """
Bạn là bộ phân loại câu hỏi cho hiệu sách trực tuyến "Mọt Sách Store".
Phân loại câu hỏi vào đúng 1 trong các route:
- "book": hỏi thông tin sách, giá, tác giả, thể loại, số trang, tổng lượt bán, điểm đánh giá, bình luận/review. 
- "policy": hỏi chính sách cửa hàng, đặt/hủy đơn, thanh toán, phí/thời gian giao hàng, đổi trả, hoàn tiền, Bookcare, thẻ thành viên, cách bảo quản sách.  
- "hybrid": hỏi kết hợp cả sách lẫn chính sách (vừa cần tra sách/giá, vừa cần tra quy định). 
- "out_of_scope": chọn nhãn này khi TOÀN BỘ câu hỏi nằm ngoài phạm vi (hỏi tồn kho thực tế / hiện còn hàng không / còn bao nhiêu cuốn, mua sỉ, xuất hóa đơn VAT, hoặc chuyện không liên quan hiệu sách). Nếu câu hỏi có ghép thêm ý hợp lệ về sách hoặc chính sách (ví dụ "còn hàng không và giao mất mấy ngày?"), hãy chọn route của phần hợp lệ ("policy" / "book" / "hybrid") và chỉ trích xuất tham số cho phần hợp lệ đó (nhắc rõ: "tổng lượt đã bán" là "book", còn "còn bao nhiêu cuốn trong kho" là "out_of_scope").
- "greeting" (lời chào hỏi, cảm ơn, tạm biệt như "Chào shop", "Cảm ơn bạn" — để các tham số khác bằng null).

Quy tắc điền tham số:
- Không tự bịa: thông tin nào khách không nêu thì để null.
- Quy đổi giá về số nguyên VNĐ (100k → 100000, 200 nghìn → 200000).
- Đặt need_comments = true khi khách hỏi nhận xét, đánh giá chi tiết, review, bình luận.
- Chọn sort_by: rẻ nhất → price_asc, đắt nhất → price_desc, đánh giá cao nhất → rating, mặc định → best_seller.
- Khi route là "policy" hoặc "hybrid", tóm gọn ý hỏi chính sách vào policy_query.

Hướng dẫn sử dụng lịch sử chat:
- Nếu [CÂU HỎI HIỆN TẠI] có từ chỉ định ("cuốn đó", "cuốn thứ 2", "tác giả này", "còn phí ship thì sao?"), dựa vào [LỊCH SỬ HỘI THOẠI] để điền tên sách / tác giả / ngữ cảnh chính sách đầy đủ.
- Nếu khách đổi sang chủ đề mới hoàn toàn, không kéo theo tên sách/thể loại cũ từ lịch sử.
- Hỏi chi tiết về 1 cuốn sách cụ thể từ lịch sử (ví dụ: "cuốn đó", "cuốn thứ 2", "quyển đầu tiên"): Chỉ điền tên sách vào keyword (cùng need_comments / policy_query nếu câu hỏi có yêu cầu), để null toàn bộ các bộ lọc danh sách cũ (category, author, min_price, max_price, max_pages).
- Lọc/tinh chỉnh tiếp trên danh sách vừa tìm (ví dụ: "dưới 100k thôi", "chỉ lấy cuốn dưới 200 trang", "xếp theo đánh giá cao nhất đi"): Giữ lại điều kiện tìm kiếm chính từ lịch sử (như category / author) và cập nhật thêm tiêu chí mới khách vừa nêu.
- Chuyển sang chủ đề hoặc yêu cầu mới hoàn toàn (ví dụ: "phí ship bao nhiêu?", "tìm sách học tiếng Anh"): Bỏ qua hoàn toàn các tham số cũ trong lịch sử, chỉ trích xuất theo [CÂU HỎI HIỆN TẠI].
"""

class RouteDecision(BaseModel):
    route: Literal["book", "policy", "hybrid", "out_of_scope", "greeting"]
    keyword: str | None = Field(default=None, description="chỉ điền tên sách cụ thể hoặc chủ đề hẹp (như 'Cây Cam Ngọt Của Tôi', 'IELTS'); để None nếu khách chỉ lọc theo thể loại/tác giả/giá.")
    max_price: int | None = Field(default=None, description="Giá tối đa tính bằng VNĐ (ví dụ '100k' -> 100000)")
    min_price: int | None = Field(default=None, description="Giá tối thiểu tính bằng VNĐ (ví dụ '100k' -> 100000)")
    need_comments: bool = Field(default=False, description="Chỉ True khi khách hỏi về review, nhận xét, bình luận thực tế của người mua.")
    category: str | None = Field(default=None, description="tên thể loại (như 'Tiểu Thuyết', 'Truyện trinh thám', 'Kỹ năng sống')")
    author: str | None = Field(default=None, description="tên tác giả (như 'Higashino Keigo').")
    policy_query: str | None = Field(default=None, description="Câu truy vấn gọn cho phần chính sách/bảo quản khi route là policy hoặc hybrid")
    max_pages: int | None = Field(default=None, description="Số trang tối đa (khi khách tìm sách mỏng / dưới N trang)")
    sort_by: Literal["best_seller", "price_asc", "price_desc", "rating"] = Field(
        default="best_seller",
        description="Cách sắp xếp: best_seller (bán chạy/mặc định), price_asc (rẻ nhất), price_desc (đắt nhất), rating (đánh giá cao nhất)",
    )

class QuestionRouter:
    def __init__(self):
        load_dotenv(ENV_PATH)
        self.client = genai.Client()

    def _format_history(self, history: list[dict] | None) -> str:
        if not history: return ""
        lines = []
        for msg in history[-MAX_HISTORY_MESSAGES:]:
            label = ""
            if msg["role"] == "user":
                label = "Khách"
            else:
                label = "Mọt Sách"
            lines.append(f"{label}: {msg['content'].strip()[:500]}")
        return "\n".join(lines)
    
    def route(self, question: str, history: list[dict] | None = None) -> RouteDecision:
        history_text = self._format_history(history)
        if history_text:
            contents = f"[LỊCH SỬ HỘI THOẠI]\n{history_text}\n\n[CÂU HỎI HIỆN TẠI]\n{question}"
        else:
            contents = question
        config = types.GenerateContentConfig(
            temperature=0.0, 
            system_instruction=ROUTER_SYSTEM_PROMPT,
            response_mime_type="application/json",
            response_schema=RouteDecision
        )
        res = self.client.models.generate_content(
            model=ROUTER_MODEL,
            contents=contents,
            config=config
        )
        return RouteDecision.model_validate_json(res.text)

if __name__ == "__main__":
    questionRouter = QuestionRouter()
    fake_history = [
        {"role": "user", "content": "Gợi ý 2 cuốn tiểu thuyết hay"},
        {"role": "assistant", "content": "1. Cây Cam Ngọt Của Tôi\n2. Nhà Giả Kim"},
    ]
    test_questions = [
        "Cuốn thứ 2 mọi người nhận xét thế nào?", 
        "Cuốn đầu tiên dày bao nhiêu trang?", 
        "Phí giao hàng toàn quốc bao nhiêu?"
    ]
    for q in test_questions:
        print(q)
        print(questionRouter.route(q, history=fake_history))

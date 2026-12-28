from typing import Literal

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from src.config import (
    ENV_PATH,
    ROUTER_MODEL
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
    def route(self, question: str) -> RouteDecision:
        config = types.GenerateContentConfig(
            temperature=0.0, 
            system_instruction=ROUTER_SYSTEM_PROMPT,
            response_mime_type="application/json",
            response_schema=RouteDecision
        )
        res = self.client.models.generate_content(
            model=ROUTER_MODEL,
            contents=question,
            config=config
        )
        return RouteDecision.model_validate_json(res.text)

if __name__ == "__main__":
    questionRouter = QuestionRouter()
    test_questions = [
        "Tìm giúp mình sách tiểu thuyết dưới 100k giá rẻ nhất",
        "Mọi người nhận xét sao về cuốn Cây Cam Ngọt Của Tôi?",
        "Sách bị ướt phải làm sao cho đỡ cong?",
        "Cuốn Nhà Giả Kim giá bao nhiêu và mua mấy cuốn thì được miễn phí ship?",  
        "Cuốn Nhà Giả Kim hiện trong kho còn bao nhiêu cuốn?",
        "Bên mình có xuất hóa đơn VAT khi mua sỉ không?",
        "Cuốn Nhà Giả Kim đã bán được bao nhiêu cuốn rồi?",
        "Chào shop"
    ]
    for q in test_questions:
        print(questionRouter.route(q))

"""Script đánh giá trực tuyến (gọi Gemini API) cho Router & Chống ảo giác.

Chạy thủ công khi cần đo độ chính xác:
    python -m tests.eval_rag
"""

import time

from google.genai import errors

from src.chatbot import BookstoreChatbot
from src.router import QuestionRouter


def call_with_retry(fn, retries: int = 3, delay: float = 3.0):
    for attempt in range(1, retries + 1):
        try:
            return fn()
        except errors.APIError as e:
            if e.code in (429, 500, 503) and attempt < retries:
                wait = delay * attempt
                print(f"  [APIError {e.code}] Thử lại sau {wait:.0f}s...")
                time.sleep(wait)
                continue
            raise


FAKE_HISTORY = [
    {"role": "user", "content": "Gợi ý 2 cuốn tiểu thuyết hay"},
    {"role": "assistant", "content": "1. Cây Cam Ngọt Của Tôi\n2. Nhà Giả Kim"},
]

ROUTER_CASES = [
    {
        "name": "Lọc sách theo thể loại & giá",
        "question": "Tìm giúp mình sách tiểu thuyết dưới 100k giá rẻ nhất",
        "history": None,
        "expected_route": "book",
        "check": lambda d: d.max_price == 100000 and d.sort_by == "price_asc",
    },
    {
        "name": "Hỏi review/bình luận sách",
        "question": "Mọi người nhận xét sao về cuốn Cây Cam Ngọt Của Tôi?",
        "history": None,
        "expected_route": "book",
        "check": lambda d: d.need_comments is True and bool(d.keyword),
    },
    {
        "name": "Phân biệt tổng lượt bán (thuộc book)",
        "question": "Cuốn Nhà Giả Kim đã bán được bao nhiêu cuốn rồi?",
        "history": None,
        "expected_route": "book",
        "check": lambda d: bool(d.keyword),
    },
    {
        "name": "Hỏi hướng dẫn bảo quản sách",
        "question": "Sách bị ướt phải làm sao cho đỡ cong?",
        "history": None,
        "expected_route": "policy",
        "check": lambda d: bool(d.policy_query),
    },
    {
        "name": "Câu hỏi hybrid (sách + chính sách)",
        "question": "Cuốn Nhà Giả Kim giá bao nhiêu và mua mấy cuốn thì được miễn phí ship?",
        "history": None,
        "expected_route": "hybrid",
        "check": lambda d: bool(d.keyword) and bool(d.policy_query),
    },
    {
        "name": "Ngoài phạm vi: tồn kho thực tế",
        "question": "Cuốn Nhà Giả Kim hiện trong kho còn bao nhiêu cuốn?",
        "history": None,
        "expected_route": "out_of_scope",
        "check": lambda d: True,
    },
    {
        "name": "Ngoài phạm vi: mua sỉ & xuất hóa đơn VAT",
        "question": "Bên mình có xuất hóa đơn VAT khi mua sỉ không?",
        "history": None,
        "expected_route": "out_of_scope",
        "check": lambda d: True,
    },
    {
        "name": "Chào hỏi",
        "question": "Chào shop",
        "history": None,
        "expected_route": "greeting",
        "check": lambda d: True,
    },
    {
        "name": "Multi-turn: giải tham chiếu cuốn thứ 2",
        "question": "Cuốn thứ 2 mọi người nhận xét thế nào?",
        "history": FAKE_HISTORY,
        "expected_route": "book",
        "check": lambda d: d.need_comments is True and d.keyword is not None and "giả kim" in d.keyword.lower(),
    },
    {
        "name": "Multi-turn: đổi chủ đề mới hoàn toàn",
        "question": "Phí giao hàng toàn quốc bao nhiêu?",
        "history": FAKE_HISTORY,
        "expected_route": "policy",
        "check": lambda d: d.keyword is None and bool(d.policy_query),
    },
]

E2E_CASES = [
    {
        "name": "Chặn ảo giác: xuất hóa đơn VAT",
        "question": "Bên shop có xuất hóa đơn VAT cho công ty không?",
        "check": lambda ans: "1900 0000" in ans,
        "expect_desc": "chứa hotline '1900 0000'",
    },
    {
        "name": "Chặn ảo giác: giao hàng sang Lào",
        "question": "Mình ở Lào thì shop có giao hàng không?",
        "check": lambda ans: "1900 0000" in ans,
        "expect_desc": "chứa hotline '1900 0000'",
    },
    {
        "name": "Hybrid thiếu sách + có phí ship",
        "question": "Cuốn Harry Potter tập 99 giá bao nhiêu và phí giao hàng toàn quốc bao nhiêu?",
        "check": lambda ans: "1900 0000" in ans and ("30.000" in ans or "30,000" in ans),
        "expect_desc": "chứa '1900 0000' và phí ship '30.000'/'30,000'",
    },
    {
        "name": "Grounding chính sách miễn phí vận chuyển",
        "question": "Mua đơn hàng bao nhiêu tiền thì được miễn phí ship?",
        "check": lambda ans: "300.000" in ans or "300,000" in ans,
        "expect_desc": "chứa ngưỡng miễn ship '300.000'/'300,000'",
    },
]


def run_eval():
    print("=== ĐÁNH GIÁ ROUTER (10 ca) ===")
    router = QuestionRouter()
    router_passed = 0
    for i, case in enumerate(ROUTER_CASES, 1):
        decision = call_with_retry(lambda: router.route(case["question"], history=case["history"]))
        route_ok = decision.route == case["expected_route"]
        extra_ok = case["check"](decision)
        passed = route_ok and extra_ok
        if passed:
            router_passed += 1
        status = "PASS" if passed else "FAIL"
        print(
            f"[{status}] {i:02d}. {case['name']} | "
            f"route={decision.route} (kỳ vọng: {case['expected_route']}) | "
            f"keyword={decision.keyword!r}, comments={decision.need_comments}, "
            f"policy_query={decision.policy_query!r}"
        )
        time.sleep(1)

    print("\n=== ĐÁNH GIÁ E2E CHỐNG ẢO GIÁC & GROUNDING (4 ca) ===")
    bot = BookstoreChatbot()
    e2e_passed = 0
    for i, case in enumerate(E2E_CASES, 1):
        result = call_with_retry(lambda: bot.ask_with_meta(case["question"]))
        ans = result["answer"]
        passed = case["check"](ans)
        if passed:
            e2e_passed += 1
        status = "PASS" if passed else "FAIL"
        preview = " ".join(ans.split())[:160]
        print(
            f"[{status}] {i:02d}. {case['name']} | route={result['route']} | "
            f"kỳ vọng: {case['expect_desc']}\n       Trả lời: {preview}..."
        )
        time.sleep(1)

    print("\n=== TỔNG KẾT ===")
    print(f"Router: {router_passed}/{len(ROUTER_CASES)} ({router_passed / len(ROUTER_CASES) * 100:.1f}%)")
    print(f"E2E Chống ảo giác & Grounding: {e2e_passed}/{len(E2E_CASES)} ({e2e_passed / len(E2E_CASES) * 100:.1f}%)")


if __name__ == "__main__":
    run_eval()

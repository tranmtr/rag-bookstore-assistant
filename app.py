import streamlit as st
from google.genai import errors
from src.chatbot import BookstoreChatbot

st.set_page_config(page_title="Mọt Sách Store - Trợ lý AI", page_icon="📚")

@st.cache_resource
def load_bot() -> BookstoreChatbot:
    return BookstoreChatbot()
bot = load_bot()

if "is_generating" not in st.session_state: st.session_state.is_generating = False
if "messages" not in st.session_state: st.session_state.messages = []
st.title("Mọt Sách Store")
st.caption("Trợ lý tư vấn sách, chính sách")
with st.sidebar:
    st.header("Về Mọt Sách Store")
    st.markdown(
    """
- Tư vấn sách / Giá / Review
- Giải đáp chính sách / Bảo quản
- Hotline: 1900 0000 (phím 1)
    """
    )
    st.divider()
    show_route = st.toggle("Hiện luồng tra cứu", value=True)
    if st.button("Xóa lịch sử trò chuyện", disabled=st.session_state.is_generating):
        st.session_state.messages = []
        st.session_state.pop("pending_prompt", None)
        st.rerun()

AVATARS = {"user": "☕", "assistant": "📖"}
SUGGESTIONS = [
    "Top 3 sách bán chạy",
    "Tiểu thuyết dưới 100k",
    "Chính sách đổi trả",
    "Xử lý sách bị ướt"
]

ROUTE_BADGES = {
    "book": (f"📚 Tra cứu sách", "primary"),
    "policy": (f"📄 Tra cứu chính sách", "green"),
    "hybrid": (f"🔀 Tra cứu tổng hợp", "orange"),
    "out_of_scope": (f"📞 Ngoài phạm vi", "gray"),
}

def render_route(route: str | None):
    if show_route and route in ROUTE_BADGES:
        label, color = ROUTE_BADGES[route]
        st.badge(label, color=color)

def render_books(books: list[dict] | None, expanded: bool = False):
    if not books: return
    shown = books[:3]
    with st.expander(f"🖼️ Xem ảnh bìa ({len(shown)} cuốn)", expanded=expanded):
        cols = st.columns(3)
        for i, b in enumerate(shown):
            with cols[i], st.container(border=True):
                if b.get("cover_link"): st.image(b["cover_link"], width="stretch")
                title = b.get("title") or "Chưa rõ"
                short_title = title[:45] + "..." if len(title) > 45 else title
                price = f"{b['current_price']:,}đ" if b.get("current_price") is not None else "Chưa cập nhật"
                st.markdown(f"**{short_title}**")
                st.caption(f"{price} · ⭐ {b.get('avg_rating', '-')}/5")

if err := st.session_state.pop("last_error", None): st.warning(err)
chat_input = st.chat_input("Hỏi Mọt Sách về sách hoặc chính sách...", disabled=st.session_state.is_generating)
prompt = st.session_state.pop("pending_prompt", None) or chat_input

if not st.session_state.messages and not prompt:
    with st.container(border=True):
        st.markdown("**Chào mừng bạn đã đến với Mọt Sách Store ❤️❤️❤️**")
        st.caption("Chọn một gợi ý bên dưới hoặc gõ câu hỏi bất kỳ cho Mọt nhé.")
    cols = st.columns(2)
    for i, q in enumerate(SUGGESTIONS):
        if cols[i % 2].button(q, width="stretch"):
            st.session_state.pending_prompt = q
            st.rerun()

for i, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"], avatar=AVATARS[msg["role"]]):
        st.markdown(msg["content"])
        render_books(msg.get("books"), expanded=(i == len(st.session_state.messages) - 1))
        render_route(msg.get("route"))

if prompt and not st.session_state.is_generating:
    st.session_state.messages.append({"role": "user", "content": prompt})
    st.session_state.is_generating = True
    st.rerun()
if st.session_state.is_generating:
    last_prompt = st.session_state.messages[-1]["content"]
    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        try:
            with st.status("Mọt Sách đang tra cứu...", expanded=True) as status:
                result = bot.ask_stream(last_prompt, history=st.session_state.messages[:-1], on_status=st.write)
                route, books = result["route"], result["books"]
                status.update(label="Đã tra cứu xong!", state="complete", expanded=False)
            answer = st.write_stream(result["stream"])

            render_books(books, expanded=True)
            render_route(route)
            st.session_state.messages.append({"role": "assistant", "content": answer, "route": route, "books": books})
        except errors.APIError:
            if st.session_state.messages and st.session_state.messages[-1]["role"] == "user":
                st.session_state.messages.pop()
            st.session_state.last_error = "Mọt đang hơi quá tải một chút, bạn gửi lại sau vài giây nhé!"
        finally:
            st.session_state.is_generating = False
            st.rerun()

  

  
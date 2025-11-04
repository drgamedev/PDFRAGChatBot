from __future__ import annotations

from pathlib import Path

import streamlit as st

from backend.models.schemas import Citation


def load_custom_css(path: str | None = None) -> None:
    css_path = Path(path) if path else Path(__file__).resolve().parent / "styles.css"
    with css_path.open("r", encoding="utf-8") as handle:
        st.markdown(f"<style>{handle.read()}</style>", unsafe_allow_html=True)


def render_chat_message(message: str, role: str, citations: list[Citation] | None = None) -> None:
    bubble_class = "user-bubble" if role == "user" else "assistant-bubble"
    st.markdown(
        f"""
        <div class="chat-row {bubble_class}">
            <div class="chat-avatar">{'🧑' if role == 'user' else '🤖'}</div>
            <div class="chat-message">{message}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if citations and role != "user":
        render_citations(citations)


def render_citations(citations: list[Citation]) -> None:
    with st.expander("Sources", expanded=False):
        for citation in citations:
            st.markdown(
                f"<div class='source-card'><strong>{citation.doc_name}</strong> — p.{citation.page}<br/>{citation.text}</div>",
                unsafe_allow_html=True,
            )


def render_settings_sidebar() -> None:
    st.sidebar.subheader("Settings")
    st.sidebar.selectbox("Answer mode", ["concise", "steps", "quote-and-explain"], key="answer_mode")
    st.sidebar.slider("Top-k results", min_value=1, max_value=10, value=5, key="top_k")
    st.sidebar.checkbox("Enable reranker", key="rerank_toggle")
    st.sidebar.selectbox("Model provider", ["openai", "hf_local", "template"], key="model_provider")
    st.sidebar.slider("Temperature", 0.0, 1.0, 0.1, 0.05, key="temperature")


def render_admin_badge() -> None:
    st.markdown(
        """
        <div style="position: absolute; top: 1rem; right: 1rem;">
            <a class="admin-link" href="#admin">Admin</a>
        </div>
        """,
        unsafe_allow_html=True,
    )

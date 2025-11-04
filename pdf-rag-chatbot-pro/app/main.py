from __future__ import annotations

import os
import sys
from pathlib import Path

import requests
import streamlit as st


# Ensure the project root is on the Python path when executed via Streamlit.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from app import components
from backend.models.schemas import ChatRequest, ChatResponse, Citation, IngestResponse

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")

st.set_page_config(
    page_title="PDF RAG Chatbot Pro",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

components.load_custom_css()
components.render_admin_badge()
components.render_settings_sidebar()

st.sidebar.subheader("Upload PDFs")
uploaded_files = st.sidebar.file_uploader(
    "Drop 1-5 PDFs", type=["pdf"], accept_multiple_files=True, key="pdf_uploader"
)

if st.sidebar.button("Ingest PDFs", use_container_width=True) and uploaded_files:
    files = [("files", (file.name, file.getvalue(), "application/pdf")) for file in uploaded_files[:5]]
    try:
        response = requests.post(f"{BACKEND_URL}/ingest", files=files, timeout=120)
        if response.ok:
            data = IngestResponse(**response.json())
            st.toast(
                f"Ingested {len(data.doc_ids)} document(s), {data.chunks} chunks.",
                icon="✅",
            )
        else:
            st.toast("Ingestion failed. Check server logs.", icon="⚠️")
    except requests.RequestException:
        st.toast("Unable to reach backend for ingestion.", icon="⚠️")

st.sidebar.subheader("Collections")
try:
    doc_list = requests.get(f"{BACKEND_URL}/docs", timeout=10)
    if doc_list.ok:
        docs = doc_list.json().get("documents", [])
        if not docs:
            st.sidebar.caption("No documents ingested yet. Upload PDFs to start chatting.")
        for doc in docs:
            st.sidebar.caption(f"📄 {doc['name']} · {doc['pages']} pages")
    else:
        st.sidebar.caption("Unable to fetch documents.")
except requests.RequestException:
    st.sidebar.caption("Backend unreachable. Start the API to view collections.")

st.title("Chatbot with PDF Knowledge Base")
st.caption("Ask targeted questions and get cited answers in under 150 words.")

if "history" not in st.session_state:
    st.session_state.history = []

chat_container = st.container()
with chat_container:
    for entry in st.session_state.history:
        components.render_chat_message(entry["message"], entry["role"], entry.get("citations"))

query = st.text_input("Ask a question", key="chat_input", placeholder="Cmd/Ctrl+K to focus input")
st.markdown(
    """
    <script>
    document.addEventListener('keydown', (event) => {
        if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === 'k') {
            event.preventDefault();
            const input = window.parent.document.querySelector('input[data-testid="stTextInput"]');
            if (input) { input.focus(); }
        }
    });
    </script>
    """,
    unsafe_allow_html=True,
)

if st.button("Send", type="primary", use_container_width=True) and query:
    st.session_state.history.append({"role": "user", "message": query})
    payload = ChatRequest(
        question=query,
        mode=st.session_state.get("answer_mode", "concise"),
        model=st.session_state.get("model_provider"),
        k=st.session_state.get("top_k", 5),
        rerank=bool(st.session_state.get("rerank_toggle", False)),
        temperature=float(st.session_state.get("temperature", 0.1)),
    )
    try:
        response = requests.post(f"{BACKEND_URL}/chat", json=payload.dict(), timeout=60)
        if response.ok:
            response_payload = response.json()
            chat_response = ChatResponse(**response_payload)
            citations = [Citation(**citation) for citation in response_payload.get("citations", [])]
            st.session_state.history.append(
                {
                    "role": "assistant",
                    "message": chat_response.answer,
                    "citations": citations,
                }
            )
        else:
            st.session_state.history.append(
                {
                    "role": "assistant",
                    "message": "Something went wrong while contacting the server.",
                    "citations": [],
                }
            )
    except requests.RequestException:
        st.session_state.history.append(
            {
                "role": "assistant",
                "message": "Backend unreachable. Please ensure the API is running.",
                "citations": [],
            }
        )
    st.experimental_rerun()

st.markdown("---")
st.header("Admin Dashboard", anchor="admin")
admin_password = st.text_input("Admin password", type="password")
if admin_password:
    headers = {"X-Admin-Token": admin_password}
    stats_response = requests.get(f"{BACKEND_URL}/admin/stats", headers=headers, timeout=10)
    if stats_response.ok:
        stats = stats_response.json()
        col1, col2, col3 = st.columns(3)
        col1.metric("Requests (7d)", stats.get("requests_last_7d", 0))
        col2.metric("Avg latency (ms)", round(stats.get("avg_latency_ms", 0), 2))
        col3.metric("Top docs", ", ".join(stats.get("top_docs", [])))
        st.subheader("Feedback")
        feedback_response = requests.get(f"{BACKEND_URL}/admin/feedback", headers=headers, timeout=10)
        if feedback_response.ok:
            feedback_items = feedback_response.json()
            if not feedback_items:
                st.info("No feedback yet.")
            else:
                st.table(feedback_items)
        else:
            st.error("Unable to fetch feedback.")
    else:
        st.warning("Invalid admin token or server unavailable.")
else:
    st.info("Enter the admin password to view usage stats and feedback.")

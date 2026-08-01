"""
streamlit_app.py — Web UI for the RAG Chatbot

Run: streamlit run streamlit_app.py
Opens at: http://localhost:8501
"""

import streamlit as st
from src.vectorstore.chroma_store import load_vectorstore
from src.rag.chain import build_rag_chain, ask_question

# ─── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="RAG Chatbot",
    page_icon="🤖",
    layout="centered",
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header { color: #6C63FF; font-size: 2.5rem; font-weight: 700; }
    .source-badge {
        background: #f0f2f6;
        border-radius: 4px;
        padding: 4px 8px;
        font-size: 0.8rem;
        color: #555;
        margin: 2px;
        display: inline-block;
    }
</style>
""", unsafe_allow_html=True)

# ─── Header ───────────────────────────────────────────────────────────────────
st.markdown('<p class="main-header">🤖 RAG Chatbot</p>', unsafe_allow_html=True)
st.markdown("*Powered by LLMs + Vector Search + Embeddings*")
st.divider()

# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("ℹ️ How This Works")
    st.markdown("""
    **RAG Pipeline:**
    1. 📄 Your question is **embedded** into a vector
    2. 🔍 ChromaDB **searches** for similar document chunks  
    3. 📋 Retrieved chunks are **sent to the LLM** as context
    4. 🤖 LLM generates an answer **grounded in your documents**
    
    ---
    **Why RAG?**
    - ✅ No hallucination
    - ✅ Up-to-date knowledge
    - ✅ Answers from YOUR data
    
    ---
    **To add documents:**
    1. Add files to `data/`
    2. Run `python scripts/ingest_documents.py`
    3. Refresh this page
    """)

# ─── Load Model (cached) ──────────────────────────────────────────────────────
@st.cache_resource
def load_chain():
    vs = load_vectorstore()
    if vs is None:
        return None
    return build_rag_chain(vs)


chain = load_chain()

if chain is None:
    st.error("❌ No vectorstore found. Run `python scripts/ingest_documents.py` first!")
    st.stop()

# ─── Chat History ─────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
    st.session_state.messages.append({
        "role": "assistant",
        "content": "👋 Hi! I'm your RAG Chatbot. Ask me anything about your documents!",
        "sources": []
    })

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        if msg.get("sources"):
            st.markdown("📚 **Sources:**")
            for src in msg["sources"]:
                st.markdown(f'<span class="source-badge">{src}</span>', unsafe_allow_html=True)

# ─── Chat Input ───────────────────────────────────────────────────────────────
if user_input := st.chat_input("Ask a question about your documents..."):
    # Show user message
    st.session_state.messages.append({"role": "user", "content": user_input, "sources": []})
    with st.chat_message("user"):
        st.write(user_input)

    # Get RAG answer
    with st.chat_message("assistant"):
        with st.spinner("🔍 Searching documents and generating answer..."):
            try:
                result = ask_question(chain, user_input)
                answer = result["answer"]
                sources = result["sources"]

                st.write(answer)

                if sources:
                    st.markdown("📚 **Sources:**")
                    for src in sources:
                        st.markdown(f'<span class="source-badge">{src}</span>', unsafe_allow_html=True)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources
                })

            except Exception as e:
                error_msg = f"❌ Error: {str(e)}\n\nCheck your API key in .env file."
                st.error(error_msg)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_msg,
                    "sources": []
                })

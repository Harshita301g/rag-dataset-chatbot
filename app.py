"""Streamlit chat UI for the dataset-grounded RAG chatbot."""
import io
import os

import streamlit as st

from rag_core import (DEFAULT_GROQ_MODEL, DEFAULT_OLLAMA_MODEL, REFUSAL,
                      RAGEngine, load_dataset)

DEFAULT_DATA = "data/college_faq.csv"
st.set_page_config(page_title="Dataset RAG Chatbot", page_icon="🎓")


@st.cache_resource(show_spinner="Cleaning data and building the vector index...")
def build_engine(raw: bytes, filename: str):
    df, stats = load_dataset(io.BytesIO(raw), filename)
    return RAGEngine(df), stats


# ------------------------------------------------------------- sidebar ----
with st.sidebar:
    st.header("Settings")
    upload = st.file_uploader("Upload your own dataset (CSV/JSON)", type=["csv", "json"],
                              help="Needs 'question' and 'answer' columns; 'category' optional.")
    provider = st.selectbox("LLM provider", ["groq", "ollama"])
    model = st.text_input("Model", DEFAULT_GROQ_MODEL if provider == "groq" else DEFAULT_OLLAMA_MODEL)
    api_key = ""
    if provider == "groq":
        api_key = st.text_input("Groq API key", type="password",
                                value=os.getenv("GROQ_API_KEY", ""))
    top_k = st.slider("Top-k records", 1, 10, 4)
    min_score = st.slider("Min similarity (below = refuse)", 0.0, 0.8, 0.30, 0.01)
    show_sources = st.checkbox("Show retrieved sources", True)
    if st.button("Clear chat"):
        st.session_state.messages = []

if upload:
    raw, fname = upload.getvalue(), upload.name
else:
    fname = DEFAULT_DATA
    with open(DEFAULT_DATA, "rb") as f:
        raw = f.read()

try:
    engine, stats = build_engine(raw, fname)
except Exception as e:
    st.error(f"Could not load dataset: {e}")
    st.stop()

with st.sidebar:
    st.caption(f"**{fname}**: {stats['raw_rows']} raw rows → {stats['clean_rows']} clean records "
               f"({stats['raw_rows'] - stats['clean_rows']} removed as missing/duplicate)")

# ---------------------------------------------------------------- chat ----
st.title("🎓 Dataset Q&A Chatbot")
st.caption("Answers come only from the loaded dataset. "
           f'Anything else returns: "{REFUSAL}"')

st.session_state.setdefault("messages", [])


def render_sources(hits, used_ids):
    with st.expander(f"Sources ({len(hits)} retrieved, {len(used_ids)} sent to the LLM)"):
        for h in hits:
            tag = "✅ used" if h.row_id in used_ids else "⛔ below threshold"
            st.markdown(f"**[{h.rank}] Row {h.row_id} · {h.category}** · "
                        f"similarity `{h.score:.3f}` · {tag}\n\n"
                        f"*Q:* {h.question}\n\n*A:* {h.answer}")


for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if show_sources and m.get("hits"):
            render_sources(m["hits"], m["used_ids"])

if q := st.chat_input("Ask a question about the dataset..."):
    st.session_state.messages.append({"role": "user", "content": q})
    with st.chat_message("user"):
        st.markdown(q)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching and generating..."):
                res = engine.answer(q, top_k, min_score, provider, model, api_key or None)
            st.markdown(res.answer)
            used_ids = {h.row_id for h in res.used}
            if show_sources:
                render_sources(res.hits, used_ids)
            st.session_state.messages.append({"role": "assistant", "content": res.answer,
                                              "hits": res.hits, "used_ids": used_ids})
        except Exception as e:
            st.error(str(e))

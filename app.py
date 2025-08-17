# app.py
from __future__ import annotations
import os
import streamlit as st
from pathlib import Path
from typing import List, Dict

from src.index_build import main as build_index, DATA_DIR, CHUNK_DIR, VDB_DIR
from src.retriever import Retriever
from src.prompt import build_messages
from src.llm_ollama import stream_chat, LLM_MODEL, OLLAMA_URL

st.set_page_config(page_title="RAG Chatbot", page_icon="💬", layout="wide")

# --- Sidebar controls ---
with st.sidebar:
    st.title("RAG Chatbot")
    st.caption("Embeddings: Qwen3-Embedding-0.6B\nLLM: Meta-LLaMA-3.1-8B-Instruct (Q6_K) via Ollama")
    st.write(f"LLM model: `{LLM_MODEL}`")
    st.write(f"Ollama: `{OLLAMA_URL}`")
    rebuild = st.button("Rebuild Index")
    st.markdown("---")
    uploaded = st.file_uploader("Add documents (.pdf/.txt/.md)", accept_multiple_files=True)
    if uploaded:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        for f in uploaded:
            p = DATA_DIR / f.name
            p.write_bytes(f.read())
        st.success(f"Saved {len(uploaded)} file(s) to ./data")

# --- Build index on demand ---
if rebuild:
    with st.status("Indexing…", expanded=True) as status:
        st.write("Reading documents from ./data")
        try:
            build_index()
            status.update(label="Index rebuilt.", state="complete")
        except Exception as e:
            status.update(label="Index failed.", state="error")
            st.error(str(e))

# --- Warm checks / lazy retriever init ---
def get_retriever() -> Retriever | None:
    if not (VDB_DIR / "index.faiss").exists():
        st.warning("No vector index found. Put files in ./data and click **Rebuild Index**.")
        return None
    return Retriever(top_k=4)

if "history" not in st.session_state:
    st.session_state.history = []  # list of (role, content)

st.title("💬 Document-Grounded Chat")
st.caption("Answers are grounded in your files. Citations point to exact chunks.")

# --- Chat rendering ---
for role, content in st.session_state.history:
    with st.chat_message(role):
        st.write(content)

query = st.chat_input("Ask anything about your documents…")
if query:
    retriever = get_retriever()
    if retriever is None:
        st.stop()

    # retrieve
    hits = retriever.search(query)
    messages = build_messages(query, hits)

    # show retrieved sources ahead of time (to build user trust)
    with st.expander("Context used for this answer (top matches)", expanded=False):
        for h in hits:
            st.markdown(f"**{h['id']}**  ·  score={h['score']:.3f}  \n\n{h['text']}")

    st.session_state.history.append(("user", query))
    with st.chat_message("assistant"):
        stream_box = st.empty()
        acc = ""
        for token in stream_chat(messages, temperature=0.2):
            acc += token
            stream_box.markdown(acc)
        final_text = acc.strip()
    st.session_state.history.append(("assistant", final_text))

# reset button at the bottom
col1, col2, col3 = st.columns([1,1,2])
with col1:
    if st.button("Clear Chat"):
        st.session_state.history = []
        st.rerun()
with col2:
    if st.button("Clear & Rebuild"):
        st.session_state.history = []
        if (VDB_DIR / "index.faiss").exists():
            try:
                (VDB_DIR / "index.faiss").unlink()
                (VDB_DIR / "meta.json").unlink(missing_ok=True)
            except Exception:
                pass
        for p in (CHUNK_DIR / "chunks.jsonl",):
            try:
                Path(p).unlink()
            except Exception:
                pass
        st.rerun()

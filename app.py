"""Module 7: Streamlit interface for the Domain-Specific RAG Chatbot."""
import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from document_loader import DocumentError, MAX_UPLOAD_MB, load_and_chunk
from rag_pipeline import GroqLLM, RAGPipeline
from vector_store import Embedder, VectorStore

load_dotenv()
st.set_page_config(page_title="Domain RAG Chatbot", page_icon="📚", layout="wide")


def get_api_key() -> str:
    key = os.getenv("GROQ_API_KEY", "")
    if not key:
        try:
            key = st.secrets.get("GROQ_API_KEY", "")   # Streamlit Cloud secrets
        except Exception:
            key = ""
    return key


@st.cache_resource(show_spinner="Loading the embedding model (first run only)...")
def get_embedder() -> Embedder:
    return Embedder()


@st.cache_resource
def get_llm(key: str):
    return GroqLLM(key) if key else None


embedder = get_embedder()
api_key = get_api_key()
llm = get_llm(api_key)

if "store" not in st.session_state:
    st.session_state.store = VectorStore(embedder)
    st.session_state.messages = []
store: VectorStore = st.session_state.store


def process(files):
    try:
        with st.spinner("Reading, chunking and embedding documents..."):
            chunks = load_and_chunk(files)
            store.clear()
            store.add(chunks)
        st.session_state.messages = []
        st.success(f"Processed {len(files)} document(s) into {len(chunks)} chunks.")
    except DocumentError as e:
        st.error(str(e))


with st.sidebar:
    st.header("1. Documents")
    uploads = st.file_uploader(f"Upload PDF files (up to {MAX_UPLOAD_MB} MB each)", type=["pdf"],
                               accept_multiple_files=True)
    if uploads:
        st.caption("Selected: " + ", ".join(u.name for u in uploads))
    if st.button("Process Documents", type="primary", disabled=not uploads):
        process([(u.name, u.getvalue()) for u in uploads])
    if st.button("Use sample documents"):
        process([(p.name, p.read_bytes()) for p in sorted(Path("documents").glob("*.pdf"))])
    if st.button("Clear documents"):
        store.clear()
        st.session_state.messages = []
    if store.documents:
        st.success("Loaded: " + ", ".join(store.documents))
    st.divider()
    if st.button("Clear Chat"):
        st.session_state.messages = []
    st.divider()
    st.caption(f"Embeddings: {embedder.name}")
    if embedder.note:
        st.warning(embedder.note)
    if llm:
        st.caption(f"Answers by Groq: {llm.model}")
    else:
        st.info("No GROQ_API_KEY found. The app shows the most relevant passage instead of a generated answer.")
    st.caption("Do not upload confidential documents without permission. Files are kept in memory only.")

st.title("📚 Domain-Specific RAG Chatbot")
st.caption("Ask questions about your PDFs. Answers use only the uploaded documents. "
           "AI answers can be wrong, so please verify important or high-stakes information.")

if not store.documents:
    st.info("Upload PDFs in the sidebar and click **Process Documents**, or click **Use sample documents**.")

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("sources"):
            with st.expander("Sources"):
                for s in m["sources"]:
                    st.markdown(f"**{s['source']}**, page {s['page']} (similarity {s['score']})")
                    st.caption(s["snippet"] + "...")

question = st.chat_input("Ask a question about your documents", disabled=not store.documents)
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching the documents..."):
            ans = RAGPipeline(store, llm).ask(question)
        st.markdown(ans.text)
        if ans.sources:
            with st.expander("Sources"):
                for s in ans.sources:
                    st.markdown(f"**{s['source']}**, page {s['page']} (similarity {s['score']})")
                    st.caption(s["snippet"] + "...")
        st.caption(f"{ans.seconds:.1f}s | mode: {ans.mode}")
    st.session_state.messages.append({"role": "assistant", "content": ans.text, "sources": ans.sources})

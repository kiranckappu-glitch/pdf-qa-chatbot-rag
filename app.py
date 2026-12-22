"""
PDF Q&A Chatbot (RAG)

Upload one or more PDFs, ask questions, and get answers grounded in the
documents, with page-level sources.

Pipeline:
  1. Extract text from each PDF page
  2. Split the text into overlapping chunks
  3. Turn every chunk into a vector (embedding) with a local model
  4. For a question, find the most similar chunks (cosine similarity)
  5. Send those chunks + the question to Claude, which writes the answer

Without an API key the app still works in "search only" mode and shows
the most relevant passages.
"""

import os

import numpy as np
import streamlit as st
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

# ----------------------------- settings -----------------------------
EMBED_MODEL = "all-MiniLM-L6-v2"          # small, free, runs on CPU
CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5")
CHUNK_SIZE = 800                           # characters per chunk
CHUNK_OVERLAP = 150                        # characters shared between chunks
TOP_K = 4                                  # passages sent to the model

SYSTEM_PROMPT = (
    "You answer questions using ONLY the document excerpts provided. "
    "If the excerpts do not contain the answer, say you could not find it "
    "in the documents. Mention the source file and page number for the "
    "facts you use, like (report.pdf, p. 3). Keep answers clear and short."
)


# ----------------------------- pipeline -----------------------------
@st.cache_resource(show_spinner="Loading embedding model...")
def load_embedder():
    return SentenceTransformer(EMBED_MODEL)


def read_pdf(uploaded_file):
    """Return a list of (page_number, text) for one uploaded PDF."""
    reader = PdfReader(uploaded_file)
    pages = []
    for i, page in enumerate(reader.pages):
        pages.append((i + 1, page.extract_text() or ""))
    return pages


def chunk_text(source, pages, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Split page text into overlapping chunks, remembering file and page."""
    chunks = []
    for page_number, text in pages:
        text = " ".join(text.split())  # collapse extra whitespace
        start = 0
        while start < len(text):
            piece = text[start:start + size]
            if piece.strip():
                chunks.append({"source": source, "page": page_number, "text": piece})
            if start + size >= len(text):
                break
            start += size - overlap
    return chunks


def build_index(files, embedder):
    """Read all files, chunk them, and embed every chunk."""
    chunks = []
    for f in files:
        chunks.extend(chunk_text(f.name, read_pdf(f)))
    if not chunks:
        return [], None
    vectors = embedder.encode(
        [c["text"] for c in chunks],
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return chunks, np.array(vectors)


def retrieve(question, chunks, vectors, embedder, k=TOP_K):
    """Return the k most similar chunks with their similarity scores."""
    q = embedder.encode([question], normalize_embeddings=True)[0]
    scores = vectors @ q                      # cosine similarity (vectors are normalized)
    best = np.argsort(scores)[::-1][:k]
    return [(chunks[i], float(scores[i])) for i in best]


def ask_claude(question, passages, api_key):
    """Send the retrieved passages and the question to Claude."""
    import anthropic

    context = "\n\n".join(
        f"[{c['source']}, p. {c['page']}]\n{c['text']}" for c, _ in passages
    )
    client = anthropic.Anthropic(api_key=api_key)
    response = client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=700,
        system=SYSTEM_PROMPT,
        messages=[
            {
                "role": "user",
                "content": f"Document excerpts:\n\n{context}\n\nQuestion: {question}",
            }
        ],
    )
    return "".join(block.text for block in response.content if block.type == "text")


# --------------------------------- UI ---------------------------------
st.set_page_config(page_title="PDF Q&A Chatbot", page_icon="📄")
st.title("📄 PDF Q&A Chatbot")
st.caption("Ask questions about your documents. Answers come with sources.")

with st.sidebar:
    st.header("Setup")
    api_key = st.text_input(
        "Anthropic API key (optional)",
        type="password",
        value=os.getenv("ANTHROPIC_API_KEY", ""),
        help="Leave empty to use search-only mode.",
    )
    files = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)
    if st.button("Clear chat"):
        st.session_state.messages = []

if "messages" not in st.session_state:
    st.session_state.messages = []

embedder = load_embedder()

# Rebuild the index only when the uploaded files change
if files:
    key = tuple((f.name, f.size) for f in files)
    if st.session_state.get("index_key") != key:
        with st.spinner("Reading and indexing your PDFs..."):
            chunks, vectors = build_index(files, embedder)
        st.session_state.index_key = key
        st.session_state.chunks = chunks
        st.session_state.vectors = vectors
        st.session_state.messages = []
    if not st.session_state.chunks:
        st.warning(
            "No text found. The PDF may be scanned images, which this "
            "version cannot read."
        )
    else:
        st.sidebar.success(f"Indexed {len(st.session_state.chunks)} chunks.")
else:
    st.info("Upload a PDF in the sidebar to start.")

# Show the chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("Sources"):
                for s in message["sources"]:
                    st.markdown(f"**{s['source']}, page {s['page']}** (score {s['score']:.2f})")
                    st.caption(s["text"])

# Handle a new question
question = st.chat_input("Ask something about your documents")
if question and files and st.session_state.get("chunks"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    passages = retrieve(
        question, st.session_state.chunks, st.session_state.vectors, embedder
    )
    sources = [
        {**c, "score": score} for c, score in passages
    ]

    with st.chat_message("assistant"):
        if api_key:
            try:
                with st.spinner("Thinking..."):
                    answer = ask_claude(question, passages, api_key)
            except Exception as error:
                answer = f"The model call failed: {error}"
        else:
            answer = (
                "No API key, so here are the most relevant passages "
                "from your documents:"
            )
        st.markdown(answer)
        with st.expander("Sources", expanded=not api_key):
            for s in sources:
                st.markdown(f"**{s['source']}, page {s['page']}** (score {s['score']:.2f})")
                st.caption(s["text"])

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources}
    )
elif question:
    st.warning("Upload a PDF with readable text first.")

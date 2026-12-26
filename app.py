from __future__ import annotations

import hashlib
import io
import os
from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np
import streamlit as st
from google import genai
from google.genai import types
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------------------------------
# Configuration & Constants
# ---------------------------------------------------------------------------
DEFAULT_MODELS = [
    "gemini-helium",
    "gemini-3.5-flash-lite",
    "gemini-4-neon",
    "gemini-4-carbon",
]

ANSWER_MODES = {
    "Q&A (Strict)": (
        "Answer clearly and concisely using only the provided PDF excerpts. "
        "Preserve formulas, units, and technical terminology exactly as stated."
    ),
    "PYQ Exam-Ready Answer": (
        "Format the response like a structured university exam answer using only "
        "the provided PDF excerpts: include a crisp definition/overview, "
        "key derivation steps/formulas or bullet points, and a short summary."
    ),
    "Quick Revision Notes": (
        "Summarize the relevant material into scannable bullet points, key "
        "equations, and important exam-worthy terms found in the excerpts."
    ),
}

SYSTEM_INSTRUCTION = """You are an EXTC (Electronics & Telecommunication Engineering) Notes & PYQ AI Assistant.

STRICT GROUNDING RULES:
1. Answer ONLY using facts, formulas, derivations, definitions, and details explicitly present in the provided PDF EXCERPTS.
2. Do NOT use outside knowledge to fill in missing details, assumptions, or unstated derivations.
3. Every factual claim, equation, or bullet point MUST include an inline citation matching the exact excerpt label, e.g. [notes.pdf, p. 4] or [pyq_2025.pdf, p. 2]. Combine multiple sources like [notes.pdf, p. 4; notes.pdf, p. 5].
4. If the provided PDF excerpts do not contain enough information to answer the question, explicitly state: "I couldn't find this information in the uploaded PDF(s)." Do not guess or fabricate an answer.
5. Keep technical notation, mathematical symbols (using LaTeX `$...$` / `$$...$$`), units, and circuit/signal terminology accurate to the excerpts.
"""


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------
@dataclass
class TextChunk:
    chunk_id: int
    source: str
    page: int
    text: str


@dataclass
class RetrievalIndex:
    fingerprint: str
    chunks: List[TextChunk]
    vectorizer: TfidfVectorizer | None
    matrix: np.ndarray
    total_pages: int
    empty_pages: int
    scanned_files: List[str] = field(default_factory=list)
    failed_files: List[Tuple[str, str]] = field(default_factory=list)
    warning_message: str | None = None


# ---------------------------------------------------------------------------
# API Key & Client Helpers
# ---------------------------------------------------------------------------
def load_api_key() -> str | None:
    """Load Gemini API key from GEMINI_API_KEY env var or Streamlit secrets."""
    env_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if env_key:
        return env_key

    try:
        secret_key = st.secrets.get("GEMINI_API_KEY", "")
        if isinstance(secret_key, str) and secret_key.strip():
            return secret_key.strip()
    except Exception:
        # Raised when no secrets.toml exists locally; ignore cleanly.
        pass

    return None


@st.cache_resource(show_spinner=False)
def get_genai_client(api_key: str) -> genai.Client:
    return genai.Client(api_key=api_key)


# ---------------------------------------------------------------------------
# PDF Extraction, Chunking & TF-IDF Indexing
# ---------------------------------------------------------------------------
def compute_files_fingerprint(
    files_data: List[Tuple[str, bytes]], chunk_size: int, chunk_overlap: int
) -> str:
    hasher = hashlib.sha256()
    hasher.update(f"{chunk_size}:{chunk_overlap}".encode("utf-8"))
    for name, raw in sorted(files_data, key=lambda x: x[0]):
        hasher.update(name.encode("utf-8"))
        hasher.update(str(len(raw)).encode("utf-8"))
        hasher.update(hashlib.sha256(raw).digest())
    return hasher.hexdigest()


def split_text_overlapping(text: str, chunk_size: int, chunk_overlap: int) -> List[str]:
    """Split text into overlapping character windows while preserving exact line breaks."""
    raw = text.strip()
    if not raw:
        return []
    if len(raw) <= chunk_size:
        return [raw]

    chunks: List[str] = []
    step = max(1, chunk_size - chunk_overlap)
    start = 0
    text_len = len(raw)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        if end < text_len:
            # Prefer breaking at a newline or space in the last 20% of the window.
            search_start = start + int(chunk_size * 0.8)
            boundary = max(raw.rfind("\n", search_start, end), raw.rfind(" ", search_start, end))
            if boundary > start:
                end = boundary

        piece = raw[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= text_len:
            break
        start = max(end - chunk_overlap, start + step)

    return chunks


def build_index(
    files_data: List[Tuple[str, bytes]],
    chunk_size: int,
    chunk_overlap: int,
    fingerprint: str,
) -> RetrievalIndex:
    chunks: List[TextChunk] = []
    total_pages = 0
    empty_pages = 0
    scanned_files: List[str] = []
    failed_files: List[Tuple[str, str]] = []
    warning_message: str | None = None
    chunk_id = 0

    for filename, raw_bytes in files_data:
        try:
            reader = PdfReader(io.BytesIO(raw_bytes))
            if reader.is_encrypted:
                failed_files.append((filename, "PDF is encrypted / password-protected."))
                continue
        except Exception as exc:
            failed_files.append((filename, f"Could not read PDF: {exc}"))
            continue

        file_extracted_chars = 0
        for page_idx, page in enumerate(reader.pages, start=1):
            total_pages += 1
            try:
                page_text = page.extract_text() or ""
            except Exception:
                page_text = ""

            if not page_text.strip():
                empty_pages += 1
                continue

            file_extracted_chars += len(page_text.strip())
            for piece in split_text_overlapping(page_text, chunk_size, chunk_overlap):
                chunk_id += 1
                chunks.append(
                    TextChunk(
                        chunk_id=chunk_id,
                        source=filename,
                        page=page_idx,
                        text=piece,
                    )
                )

        if file_extracted_chars == 0:
            scanned_files.append(filename)

    vectorizer: TfidfVectorizer | None = None
    matrix = np.empty((0, 0))

    if chunks:
        try:
            vectorizer = TfidfVectorizer(
                lowercase=True,
                stop_words="english",
                ngram_range=(1, 2),
                sublinear_tf=True,
            )
            matrix = vectorizer.fit_transform([c.text for c in chunks])
        except ValueError:
            # Handle PDFs that contain only stop words, single symbols, or numbers.
            try:
                vectorizer = TfidfVectorizer(lowercase=True, token_pattern=r"(?u)\b\w+\b")
                matrix = vectorizer.fit_transform([c.text for c in chunks])
                warning_message = (
                    "Limited searchable text was extracted; fell back to basic word indexing."
                )
            except ValueError:
                vectorizer = None
                matrix = np.empty((0, 0))
                chunks = []
                warning_message = (
                    "Extracted text contained no indexable words (the PDF may be scanned or image-only)."
                )

    return RetrievalIndex(
        fingerprint=fingerprint,
        chunks=chunks,
        vectorizer=vectorizer,
        matrix=matrix,
        total_pages=total_pages,
        empty_pages=empty_pages,
        scanned_files=scanned_files,
        failed_files=failed_files,
        warning_message=warning_message,
    )


def retrieve_relevant_chunks(
    index: RetrievalIndex,
    query: str,
    top_k: int,
    min_score: float,
) -> List[Tuple[TextChunk, float]]:
    if not index.chunks or index.vectorizer is None or not query.strip():
        return []

    query_vec = index.vectorizer.transform([query])
    scores = cosine_similarity(query_vec, index.matrix).ravel()
    top_indices = np.argsort(scores)[::-1][:top_k]

    results: List[Tuple[TextChunk, float]] = []
    for idx in top_indices:
        score = float(scores[idx])
        if score >= min_score:
            results.append((index.chunks[int(idx)], score))
    return results


# ---------------------------------------------------------------------------
# Prompt Building & Gemini Generation
# ---------------------------------------------------------------------------
def format_context(retrieved: List[Tuple[TextChunk, float]]) -> str:
    blocks = []
    for chunk, score in retrieved:
        blocks.append(
            f"[Excerpt | Source: {chunk.source}, p. {chunk.page} | Score: {score:.3f}]\n"
            f"{chunk.text}"
        )
    return "\n\n---\n\n".join(blocks)


def generate_grounded_answer(
    client: genai.Client,
    model: str,
    question: str,
    retrieved: List[Tuple[TextChunk, float]],
    answer_mode: str,
    temperature: float,
) -> str:
    context = format_context(retrieved)
    mode_instruction = ANSWER_MODES[answer_mode]

    user_prompt = (
        f"RESPONSE STYLE:\n{mode_instruction}\n\n"
        f"PDF EXCERPTS:\n{context}\n\n"
        f"STUDENT QUESTION:\n{question}\n\n"
        "Remember: answer strictly from the PDF EXCERPTS above and cite every "
        "claim with [filename, p. page_number]."
    )

    response = client.models.generate_content(
        model=model,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            temperature=temperature,
        ),
    )
    return response.text or "No response text was returned by the model."


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------
def init_session_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "index" not in st.session_state:
        st.session_state.index = None


def render_citations(citations: List[dict]) -> None:
    if not citations:
        return
    with st.expander(
        f"Exact retrieved PDF text snippets ({len(citations)})",
        expanded=False,
    ):
        for i, item in enumerate(citations, start=1):
            st.markdown(
                f"**{i}. {item['source']} — Page {item['page']}** "
                f"(chunk #{item['chunk_id']}, similarity `{item['score']:.3f}`)"
            )
            st.text(item["text"])
            if i < len(citations):
                st.divider()


def main() -> None:
    st.set_page_config(
        page_title="EXTC Notes & PYQ AI Assistant",
        page_icon="📡",
        layout="wide",
    )
    init_session_state()

    api_key = load_api_key()

    with st.sidebar:
        st.header("Settings")

        if api_key:
            st.success("API key loaded from environment / secrets.")
        else:
            st.warning(
                "No API key found in `GEMINI_API_KEY` or `st.secrets`."
            )
            api_key = st.text_input(
                "Enter Gemini API key (session only)",
                type="password",
                placeholder="AIza...",
            ).strip() or None

        model_choice = st.selectbox("Gemini Model", DEFAULT_MODELS + ["Custom..."], index=0)
        if model_choice == "Custom...":
            model_name = st.text_input("Custom Model ID", value=DEFAULT_MODELS[0]).strip()
        else:
            model_name = model_choice

        answer_mode = st.selectbox("Answer Mode", list(ANSWER_MODES.keys()), index=0)

        st.divider()
        st.subheader("Retrieval Parameters")
        chunk_size = st.slider("Chunk size (chars)", min_value=300, max_value=2000, value=900, step=100)
        chunk_overlap = st.slider("Chunk overlap (chars)", min_value=0, max_value=500, value=180, step=20)
        top_k = st.slider("Top-K chunks to retrieve", min_value=1, max_value=12, value=5)
        min_score = st.slider(
            "Min TF-IDF cosine similarity",
            min_value=0.0,
            max_value=0.5,
            value=0.05,
            step=0.01,
        )
        temperature = st.slider("Temperature", min_value=0.0, max_value=1.0, value=0.1, step=0.05)

        st.divider()
        uploaded_files = st.file_uploader(
            "Upload EXTC PDF Notes / PYQs",
            type=["pdf"],
            accept_multiple_files=True,
        )

        if st.button("Clear chat history", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    st.title("📡 EXTC Notes & PYQ AI Assistant")
    st.caption(
        "Upload lecture notes, textbooks, or previous year question papers (PDF). "
        "Answers are retrieved via TF-IDF cosine similarity and grounded strictly in your PDFs with page citations."
    )

    # Build or reuse retrieval index when files or chunk parameters change
    if uploaded_files:
        files_data = [(f.name, f.getvalue()) for f in uploaded_files]
        fingerprint = compute_files_fingerprint(files_data, chunk_size, chunk_overlap)

        if st.session_state.index is None or st.session_state.index.fingerprint != fingerprint:
            with st.spinner("Extracting text and building TF-IDF index..."):
                try:
                    st.session_state.index = build_index(
                        files_data, chunk_size, chunk_overlap, fingerprint
                    )
                except Exception as exc:
                    st.error(f"Failed to process uploaded PDF(s): {exc}")
                    st.session_state.index = None

        index: RetrievalIndex | None = st.session_state.index
        if index is not None:
            col1, col2, col3 = st.columns(3)
            col1.metric("PDF Files", len(uploaded_files))
            col2.metric("Pages Read", index.total_pages)
            col3.metric("Indexed Chunks", len(index.chunks))

            for filename, reason in index.failed_files:
                st.error(f"**{filename}**: {reason}")

            if index.scanned_files:
                names = ", ".join(f"`{name}`" for name in index.scanned_files)
                st.warning(
                    f"No extractable text found in: {names}. "
                    "These PDF(s) appear to be scanned or image-only. `pypdf` only extracts embedded text."
                )
            elif index.empty_pages > 0:
                st.warning(
                    f"{index.empty_pages} of {index.total_pages} page(s) had no extractable text "
                    "(likely scanned images). `pypdf` only extracts embedded text."
                )

            if index.warning_message:
                st.warning(index.warning_message)

            if not index.chunks:
                st.error(
                    "No searchable text was extracted from the uploaded PDF(s). "
                    "Please upload text-based PDFs or run OCR on scanned notes first."
                )
    else:
        st.session_state.index = None
        st.info("Upload one or more PDF files from the sidebar to get started.")

    # Render existing chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("citations"):
                render_citations(msg["citations"])

    # Handle new user query
    is_searchable = bool(
        st.session_state.index is not None
        and st.session_state.index.chunks
        and st.session_state.index.vectorizer is not None
    )
    prompt = st.chat_input(
        "Ask a question or paste a PYQ from your uploaded PDFs...",
        disabled=not is_searchable,
    )

    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            if not api_key:
                reply = (
                    "Please configure `GEMINI_API_KEY` in your environment variables, "
                    "`.streamlit/secrets.toml`, or enter it in the sidebar."
                )
                st.warning(reply)
                st.session_state.messages.append({"role": "assistant", "content": reply})
            elif not model_name:
                reply = "Please specify a valid Gemini model ID in the sidebar."
                st.warning(reply)
                st.session_state.messages.append({"role": "assistant", "content": reply})
            else:
                index = st.session_state.index
                retrieved = retrieve_relevant_chunks(index, prompt, top_k=top_k, min_score=min_score)

                if not retrieved:
                    reply = (
                        "I couldn't find relevant excerpts in the uploaded PDF(s) matching "
                        "your question above the current similarity threshold. Try rephrasing "
                        "with exact keywords from your notes or lowering the minimum similarity slider."
                    )
                    st.markdown(reply)
                    st.session_state.messages.append({"role": "assistant", "content": reply})
                else:
                    citations = [
                        {
                            "chunk_id": chunk.chunk_id,
                            "source": chunk.source,
                            "page": chunk.page,
                            "score": score,
                            "text": chunk.text,
                        }
                        for chunk, score in retrieved
                    ]
                    with st.spinner("Generating cited answer from PDF excerpts..."):
                        try:
                            client = get_genai_client(api_key)
                            reply = generate_grounded_answer(
                                client=client,
                                model=model_name,
                                question=prompt,
                                retrieved=retrieved,
                                answer_mode=answer_mode,
                                temperature=temperature,
                            )
                            st.markdown(reply)
                            render_citations(citations)
                            st.session_state.messages.append(
                                {
                                    "role": "assistant",
                                    "content": reply,
                                    "citations": citations,
                                }
                            )
                        except Exception as exc:
                            error_msg = f"Gemini API error: {exc}"
                            st.error(error_msg)
                            st.session_state.messages.append(
                                {"role": "assistant", "content": error_msg, "citations": citations}
                            )


if __name__ == "__main__":
    main()
import os
import re
import streamlit as st
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from groq import Groq

st.set_page_config(page_title="EXTC AI Notes & PYQ Assistant", page_icon="📡", layout="wide")
st.title("📡 EXTC Notes & PYQ AI Assistant")
st.caption("Upload your EXTC PDF notes or PYQs and ask questions with exact page citations.")

api_key = st.secrets.get("GROQ_API_KEY", os.environ.get("GROQ_API_KEY", ""))

with st.sidebar:
    st.header("⚙️ Settings")
    if api_key:
        st.success("API Key loaded securely!")
    else:
        api_key = st.text_input("Enter Groq API Key", type="password")
    uploaded_files = st.file_uploader("Upload EXTC PDFs (Notes / PYQs)", type=["pdf"], accept_multiple_files=True)
    chunk_size = st.slider("Chunk Size (chars)", 500, 1500, 900, step=100)

def extract_and_chunk(files, size=900, overlap=150):
    chunks = []
    for file in files:
        reader = PdfReader(file)
        for page_num, page in enumerate(reader.pages, start=1):
            text = re.sub(r"\s+", " ", page.extract_text() or "").strip()
            if not text:
                continue
            start = 0
            while start < len(text):
                chunks.append({"source": file.name, "page": page_num, "text": text[start:start+size]})
                start += size - overlap
    return chunks

def retrieve_chunks(query, chunks, k=4):
    if not chunks:
        return []
    corpus = [c["text"] for c in chunks]
    vectorizer = TfidfVectorizer(stop_words="english")
    try:
        tfidf_matrix = vectorizer.fit_transform(corpus + [query])
        scores = cosine_similarity(tfidf_matrix[-1], tfidf_matrix[:-1]).flatten()
        top_indices = scores.argsort()[::-1][:k]
        return [chunks[i] for i in top_indices if scores[i] > 0.05]
    except ValueError:
        return chunks[:k]

if uploaded_files:
    chunks = extract_and_chunk(uploaded_files, size=chunk_size)
    if not chunks:
        st.error("No readable text found. Please upload a text-based PDF.")
    else:
        st.success(f"Indexed {len(chunks)} chunks from {len(uploaded_files)} PDF(s).")
        if "messages" not in st.session_state:
            st.session_state.messages = []
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        user_query = st.chat_input("Ask a question from your uploaded PDF...")
        if user_query:
            if not api_key:
                st.warning("Please add GROQ_API_KEY in Streamlit Secrets.")
                st.stop()
            st.session_state.messages.append({"role": "user", "content": user_query})
            with st.chat_message("user"):
                st.markdown(user_query)

            relevant = retrieve_chunks(user_query, chunks, k=4)
            with st.chat_message("assistant"):
                if not relevant:
                    reply = "I could not find relevant details for this question in the uploaded PDFs."
                    st.markdown(reply)
                else:
                    context_str = "\n\n".join(
                        [f"[Source: {c['source']} | Page {c['page']}]\n{c['text']}" for c in relevant]
                    )
                    prompt = (
                        "You are an EXTC engineering teaching assistant. Answer strictly using the context below. "
                        "Always cite the source file and page number (e.g., [notes.pdf, Page 4]). "
                        "If the answer is not in the context, say so clearly.\n\n"
                        f"Context:\n{context_str}\n\nQuestion: {user_query}"
                    )
                    try:
                        client = Groq(api_key=api_key)
                        res = client.chat.completions.create(
                            model="llama-3.3-70b-versatile",
                            messages=[{"role": "user", "content": prompt}],
                            temperature=0.2,
                        )
                        reply = res.choices[0].message.content
                        st.markdown(reply)
                        with st.expander("📄 Exact Retrieved PDF Snippets"):
                            for c in relevant:
                                st.markdown(f"**{c['source']} (Page {c['page']}):** {c['text']}")
                    except Exception as e:
                        reply = f"Error: {str(e)}"
                        st.error(reply)
            st.session_state.messages.append({"role": "assistant", "content": reply})
else:
    st.info("👈 Upload your EXTC PDF notes or PYQs from the left sidebar to begin.")

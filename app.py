import streamlit as st
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import faiss
import numpy as np

st.set_page_config(page_title="AI PDF Q&A Assistant", page_icon="📄", layout="wide")

# Cache models so they load only once
@st.cache_resource
def load_models():
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-base")
    llm = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-base")
    return embedder, tokenizer, llm

def extract_and_chunk(pdf_files, chunk_size=500, overlap=100):
    chunks = []
    sources = []
    for pdf in pdf_files:
        reader = PdfReader(pdf)
        for page_num, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            text = " ".join(text.split())
            for i in range(0, len(text), chunk_size - overlap):
                chunk = text[i:i + chunk_size]
                if len(chunk) > 40:
                    chunks.append(chunk)
                    sources.append(f"{pdf.name} (Page {page_num})")
    return chunks, sources

def build_vector_index(chunks, embedder):
    embeddings = embedder.encode(chunks, convert_to_numpy=True)
    faiss.normalize_L2(embeddings)
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return index

def generate_answer(question, context_chunks, tokenizer, llm):
    context = "\n\n".join(context_chunks)
    prompt = (
        f"Answer the question based only on the provided context. "
        f"If the answer is not in the context, say 'Not found in the document.'\n\n"
        f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
    )
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)
    outputs = llm.generate(**inputs, max_new_tokens=200, num_beams=3)
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

# --- UI Layout ---
st.title("📄 AI Document & PDF Q&A Assistant (RAG)")
st.caption("Upload PDFs, build a FAISS vector index, and ask questions with source citations.")

with st.sidebar:
    st.header("1. Upload Documents")
    uploaded_files = st.file_uploader("Select one or more PDF files", type=["pdf"], accept_multiple_files=True)
    process_btn = st.button("Process & Index PDFs", type="primary", use_container_width=True)

embedder, tokenizer, llm = load_models()

if process_btn:
    if not uploaded_files:
        st.sidebar.warning("Please upload at least one PDF file.")
    else:
        with st.spinner("Extracting text & building FAISS vector database..."):
            chunks, sources = extract_and_chunk(uploaded_files)
            if not chunks:
                st.error("No readable text found in the uploaded PDFs.")
            else:
                index = build_vector_index(chunks, embedder)
                st.session_state["chunks"] = chunks
                st.session_state["sources"] = sources
                st.session_state["index"] = index
                st.session_state["messages"] = []
                st.sidebar.success(f"Indexed {len(chunks)} text chunks from {len(uploaded_files)} PDF(s)!")

# Chat Interface
if "messages" not in st.session_state:
    st.session_state["messages"] = []

for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "citations" in msg:
            with st.expander("View Retrieved Source Chunks"):
                for cite, snippet in msg["citations"]:
                    st.markdown(f"**{cite}:** {snippet}")

user_question = st.chat_input("Ask a question about your uploaded PDFs...")

if user_question:
    if "index" not in st.session_state:
        st.warning("First upload PDFs in the left sidebar and click 'Process & Index PDFs'.")
    else:
        st.session_state["messages"].append({"role": "user", "content": user_question})
        with st.chat_message("user"):
            st.markdown(user_question)

        with st.chat_message("assistant"):
            with st.spinner("Searching vector index & generating answer..."):
                q_emb = embedder.encode([user_question], convert_to_numpy=True)
                faiss.normalize_L2(q_emb)
                scores, indices = st.session_state["index"].search(q_emb, k=3)

                top_chunks = [st.session_state["chunks"][i] for i in indices[0]]
                top_sources = [st.session_state["sources"][i] for i in indices[0]]
                answer = generate_answer(user_question, top_chunks, tokenizer, llm)

                st.markdown(answer)
                citations = list(zip(top_sources, top_chunks))
                with st.expander("View Retrieved Source Chunks"):
                    for cite, snippet in citations:
                        st.markdown(f"**{cite}:** {snippet}")

                st.session_state["messages"].append({
                    "role": "assistant",
                    "content": answer,
                    "citations": citations
                })
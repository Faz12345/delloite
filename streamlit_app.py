import streamlit as st
import os
from rag import build_index, query_rag
from voice_utils import listen, speak
from pdf_utils import extract_text_from_pdf

DATA_PATH = "data"
os.makedirs(DATA_PATH, exist_ok=True)

st.set_page_config(page_title="🎤 Gen-AI Voice Assistant with PDF & RAG", layout="centered")

st.title("🤖 Gen-AI Voice Assistant with PDF, RAG & Speech")

uploaded_file = st.file_uploader("📄 Upload a PDF document", type=["pdf"])
if uploaded_file:
    pdf_path = os.path.join(DATA_PATH, uploaded_file.name)
    with open(pdf_path, "wb") as f:
        f.write(uploaded_file.read())
    txt_path = os.path.splitext(pdf_path)[0] + ".txt"
    st.info("🔍 Extracting text from PDF...")
    extract_text_from_pdf(pdf_path, txt_path)
    st.success(f"✅ Text extracted and saved: {txt_path}")

if st.button("⚙️ Build Knowledge Index"):
    try:
        index, texts = build_index()
        st.success("FAISS index built successfully! You can now ask questions.")
    except Exception as e:
        st.error(f"Error building index: {e}")

if "index" not in locals():
    try:
        from faiss import read_index
        index = read_index("app/faiss_index.bin")
        texts = []
        for fname in os.listdir(DATA_PATH):
            if fname.endswith(".txt"):
                with open(os.path.join(DATA_PATH, fname), "r") as f:
                    texts.append(f.read())
    except:
        index, texts = None, []

st.markdown("### 🎙️ Ask your question (by voice or text)")
col1, col2 = st.columns(2)

with col1:
    if st.button("🎤 Speak"):
        query = listen()
        if query and index:
            answer = query_rag(query, index, texts)
            st.write("🧠 **AI Response:**", answer)
            speak(answer)

with col2:
    query_text = st.text_input("💬 Or type your question here:")
    if st.button("Ask"):
        if query_text and index:
            answer = query_rag(query_text, index, texts)
            st.write("🧠 **AI Response:**", answer)
            speak(answer)

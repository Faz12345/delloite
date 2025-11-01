from transformers import pipeline
import faiss, numpy as np, os

from sentence_transformers import SentenceTransformer

DATA_DIR = "data"
INDEX_PATH = "data/faiss_index.bin"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
GEN_MODEL = "facebook/bart-large-cnn"

embedder = SentenceTransformer(MODEL_NAME)
generator = pipeline("text2text-generation", model=GEN_MODEL)

def build_faiss_index():
    texts = []
    for fname in os.listdir(DATA_DIR):
        with open(os.path.join(DATA_DIR, fname), "r", encoding="utf-8") as f:
            texts.append(f.read())

    embeddings = embedder.encode(texts, show_progress_bar=True)
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(np.array(embeddings))
    faiss.write_index(index, INDEX_PATH)
    print("✅ FAISS index built successfully.")
    return texts, index

def query_rag(question, texts, index):
    q_embed = embedder.encode([question])
    D, I = index.search(q_embed, k=2)
    retrieved_docs = [texts[i] for i in I[0]]

    # Combine retrieved context into one passage
    context = " ".join(retrieved_docs)

    # Use the generator model to produce detailed answer
    prompt = f"Question: {question}\nContext: {context}\nAnswer in detail:"
    result = generator(prompt, max_length=250, num_beams=4, do_sample=False)[0]["generated_text"]

    return result

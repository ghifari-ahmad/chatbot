import streamlit as st
import os
import hashlib
import glob
from langchain_core.documents import Document
from embedding import get_embedding_function
from qdrant_client import QdrantClient
from langchain_qdrant import QdrantVectorStore
from qdrant_client.http.models import VectorParams, Distance
from FlagEmbedding import FlagReranker 
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
# === PERUBAHAN ===
# Mengganti ChatOllama dengan ChatOpenAI untuk terhubung ke vLLM
from langchain_openai import ChatOpenAI
# =================
import nest_asyncio

# Terapkan patch asyncio
nest_asyncio.apply()

# --- Konfigurasi ---
# Path di dalam kontainer (sesuai Dockerfile dan docker-compose.yml)
QDRANT_PATH = "./db" 
COLLECTION_NAME = "doc_collection"
DATA_PATH = "./markdown"

# === PERUBAHAN ===
# --- Konfigurasi Server vLLM (diambil dari Environment Variables) ---
VLLM_API_BASE = os.getenv("VLLM_API_BASE", "http://localhost:8000/v1")
# Nama model ini hanya untuk tampilan, vLLM sudah melayani model yg benar
VLLM_MODEL_NAME = "openai/gpt-oss-20b" 
# vLLM tidak butuh API Key, tapi class ChatOpenAI memerlukannya.
OPENAI_API_KEY = "dummy-key" 
# ==========================================================


# ==========================================================
# --- PROMPT TEMPLATE (TETAP SAMA) ---
# Format prompt ini sudah bagus dan akan bekerja dengan Mistral
# ==========================================================
SYSTEM_PROMPT = """Gunakan potongan informasi berikut untuk menjawab pertanyaan pengguna.
Jika Anda tidak tahu jawabannya, katakan saja bahwa Anda tidak tahu.

Konteks:
{context}

---
Jawablah pertanyaan dalam bahasa Indonesia.
Pertanyaan: {question}"""
# ==========================================================


# --- FUNGSI RAG (HANYA QUERY) ---

@st.cache_resource
def load_all_components():
    """Memuat DB, Ranker, dan RAG Chain."""
    print("--- ⚠️ MEMUAT KOMPONEN (DB, RANKER, LLM CHAIN) ---")

    # 1. Muat Qdrant DB
    # === PERUBAHAN ===
    # Gunakan host dan port dari environment variable untuk Qdrant
    # Ini memastikan aplikasi terhubung ke kontainer 'qdrant'
    qdrant_host = os.getenv("QDRANT_HOST", "localhost")
    qdrant_port = int(os.getenv("QDRANT_PORT", 6333))

    print(f"--- ⚠️ Menghubungi Qdrant di {qdrant_host}:{qdrant_port} ---")
    
    # Opsi 1: Jika Qdrant di-host (lebih disarankan dalam Docker)
    client = QdrantClient(host=qdrant_host, port=qdrant_port)
    
    # Opsi 2: Jika Anda masih ingin pakai file lokal (sesuaikan volume)
    # client = QdrantClient(path=QDRANT_PATH) 
    # Pastikan path QDRANT_PATH benar di dalam kontainer
    
    # =================
    
    embedding_function = get_embedding_function()
    qdrant_db = QdrantVectorStore(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding=embedding_function
    )

    # 2. Muat Ranker (Tetap Sama)
    print("--- ⚠️ Memuat FlagReranker ---")
    ranker = FlagReranker(
        'BAAI/bge-reranker-v2-m3', 
        use_fp16=True 
    )
    print("--- ✅ FlagReranker berhasil dimuat ---")

    # === PERUBAHAN ===
    # 3. Hubungkan ke vLLM Server (via ChatOpenAI)
    print(f"--- ⚠️ Menghubungi vLLM di {VLLM_API_BASE} ---")
    model = ChatOpenAI(
        model_name=VLLM_MODEL_NAME,      # Nama model yang dilayani vLLM
        openai_api_base=VLLM_API_BASE,  # URL endpoint vLLM
        openai_api_key=OPENAI_API_KEY,  # Placeholder, tidak wajib
        temperature=0.1,
        max_tokens=1024 # Atur batas token jika perlu
    )
    # =================

    # === PERUBAHAN (Tetap Sama, sudah benar) ===
    # 4. Buat RAG Chain dengan prompt yang benar (System + Human)
    prompt_template = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "{question}")
    ])
    # =================
    
    parser = StrOutputParser()
    chain = prompt_template | model | parser

    print("--- ✅ Komponen dan RAG chain berhasil dimuat ---")
    return qdrant_db, ranker, chain

# Fungsi get_rag_response (TETAP SAMA, tidak perlu diubah)
def get_rag_response(query_text, db, ranker, chain):
    """Menjalankan pipeline RAG (Retrieve, Rerank, Generate)."""
    
    # 1. Retrieve
    try:
        retrieved_docs = db.similarity_search(query_text, k=20) 
    except Exception as e:
        return f"Error: Gagal mengambil data dari Qdrant ({e}). Pastikan database sudah terisi.", []
        
    if not retrieved_docs:
        return "Maaf, saya tidak menemukan dokumen yang relevan.", []

    # 2. Rerank (Logika FlagReranker tetap sama)
    sentence_pairs = [[query_text, doc.page_content] for doc in retrieved_docs]
    scores = ranker.compute_score(sentence_pairs)
    doc_with_scores = list(zip(retrieved_docs, scores))
    sorted_docs_with_scores = sorted(doc_with_scores, key=lambda x: x[1], reverse=True)
    
    top_k = 3
    top_reranked_docs = [doc for doc, score in sorted_docs_with_scores[:top_k]]

    if not top_reranked_docs:
            return "Tidak ditemukan hasil yang relevan setelah proses reranking.", []

    # 3. Siapkan Konteks dan Sumber (Logika tetap sama)
    sources = []
    context_text = ""
    
    for doc in top_reranked_docs:
        context_text += doc.page_content + "\n\n---\n\n"
        meta = doc.metadata 
        source_file = os.path.basename(meta.get("source", "N/A"))
        sources.append(source_file)
    
    unique_sources = sorted(list(set(sources)))

    # 4. Generate respon
    response_text = chain.invoke({
        "context": context_text,
        "question": query_text
    })
    
    return response_text, unique_sources

# --------------------------------------------
# --- INTERFACE STREAMLIT ---
# --------------------------------------------

st.set_page_config(page_title="Chat RAG vLLM", page_icon="🚀")
st.title("🚀 Chatbot RAG (vLLM Server)") # === JUDUL DIGANTI ===

# --- Sidebar (Info disesuaikan untuk vLLM) ---
with st.sidebar:
    st.header("⚙️ Konfigurasi Sistem")
    st.write(f"Folder data: `{DATA_PATH}`")
    st.write(f"Database: `qdrant:{os.getenv('QDRANT_PORT', 6333)}`")
    # === PERUBAHAN ===
    st.caption(f"LLM Server (vLLM): `{VLLM_API_BASE}`")
    st.caption(f"Model: `{VLLM_MODEL_NAME}`")
    # =================
    st.divider()
    st.info("Database harus dibuat/diperbarui dengan menjalankan 'ingest_md.py' (atau skrip ingest Anda) terlebih dahulu.")
    if st.button("Hapus Cache & Muat Ulang Model"):
        st.cache_resource.clear()
        st.rerun() 


# --- Inisialisasi Chat ---
try:
    db, ranker, chain = load_all_components() 
except Exception as e:
    st.error(f"Gagal memuat komponen RAG: {e}")
    # === PERUBAHAN ===
    st.error(f"Pastikan server vLLM (layanan 'vllm') dan Qdrant (layanan 'qdrant') sudah berjalan di Docker.")
    # =================
    st.stop()


if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "assistant", "content": "Halo! Saya chatbot RAG Anda. Silakan tanya sesuatu dari dokumen Anda."}]

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Tulis pertanyaan Anda..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        # === PERUBAHAN ===
        with st.spinner("Sedang berpikir... 🚀 (Menghubungi server vLLM di GPU...)"):
        # =================
            try:
                response_text, sources = get_rag_response(prompt, db, ranker, chain)
                
                if sources:
                    source_list = "\n- ".join(sorted(list(set(sources))))
                    full_response = f"{response_text}\n\n---\n*Sumber:*\n- {source_list}"
                else:
                    full_response = response_text
                    
                st.markdown(full_response)
                st.session_state.messages.append({"role": "assistant", "content": full_response})

            except Exception as e:
                st.error(f"Gagal mendapat respons dari LLM: {e}")
                # === PERUBAHAN ===
                st.error("Pastikan layanan 'vllm' di Docker Compose masih berjalan.")
                # =================

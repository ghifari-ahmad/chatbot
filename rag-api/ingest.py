import os
from qdrant_client import QdrantClient
from langchain_qdrant import QdrantVectorStore
from embedding import get_embedding_function

# === IMPOR YANG DIPERLUKAN UNTUK MEMUAT DATA ===
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
# ===============================================

# === Konfigurasi (Tetap Sama) ===
QDRANT_HOST = os.getenv("QDRANT_HOST", "qdrant")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", 6333))

# Path data Anda DI DALAM kontainer
DATA_PATH = "./markdown"
COLLECTION_NAME = "doc_collection"
# ================================

# --- Konfigurasi Chunking (Pemecahan Teks) ---
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 100
# ---------------------------------------------

def main():
    print(f"--- ⚠️ Memulai proses ingest data dari {DATA_PATH} ---")
    
    # === INI ADALAH BAGIAN YANG HILANG (PERBAIKAN) ===
    
    # 1. Muat Dokumen (dari folder ./markdown)
    # Loader ini akan mencari semua file .md di dalam DATA_PATH
    print(f"--- ⚠️ Memuat dokumen dari {DATA_PATH} ---")
    loader = DirectoryLoader(
        DATA_PATH, 
        glob="**/*.md",       # Hanya cari file markdown
        loader_cls=TextLoader, # Gunakan TextLoader untuk membacanya
        show_progress=True
    )
    raw_documents = loader.load()
    if not raw_documents:
        print(f"--- 🛑 Error: Tidak ada dokumen .md ditemukan di {DATA_PATH} ---")
        return
        
    print(f"--- ✅ {len(raw_documents)} file dokumen berhasil dimuat ---")

    # 2. Pisah Dokumen (Chunking)
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )
    documents = text_splitter.split_documents(raw_documents)
    
    if not documents:
        print(f"--- 🛑 Error: Gagal memisah dokumen menjadi chunks ---")
        return
        
    print(f"--- ✅ Dokumen dipecah menjadi {len(documents)} chunks ---")
    # ===================================================
    
    # 3. Dapatkan fungsi embedding
    embedding_function = get_embedding_function()

    # 4. Hubungkan ke Qdrant
    print(f"--- ⚠️ Menghubungi Qdrant di {QDRANT_HOST}:{QDRANT_PORT} ---")
    client = QdrantClient(
        host=QDRANT_HOST,
        port=QDRANT_PORT
    )
    
    print("--- ⚠️ Membuat/Memperbarui database Qdrant... (Ini mungkin perlu waktu) ---")
    
    # 5. Buat/Update Vector Store
    # === PERBAIKAN: Masukkan variabel 'documents' di sini ===
    qdrant_db = QdrantVectorStore.from_documents(
        documents, # <== INI PERBAIKANNYA
        embedding=embedding_function,
        host=QDRANT_HOST,
        port=QDRANT_PORT,
        collection_name=COLLECTION_NAME,
        force_recreate=True 
    )
    # ====================================================

    print(f"--- ✅ Proses ingest selesai! {len(documents)} chunks disimpan di koleksi '{COLLECTION_NAME}'. ---")

if __name__ == "__main__":
    main()

import os
import sys
import nest_asyncio
import asyncio
import time
import uuid
from qdrant_client import QdrantClient, models
from langchain_qdrant import QdrantVectorStore
from embedding import get_embedding_function
from FlagEmbedding import FlagReranker 
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI

# Terapkan patch asyncio
nest_asyncio.apply()

# --- Konfigurasi ---
QDRANT_HOST = os.getenv("QDRANT_HOST", "qdrant")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", 6333))
DOCS_COLLECTION_NAME = "doc_collection"
CACHE_COLLECTION_NAME = "rag_semantic_cache" # Koleksi baru untuk cache
CACHE_THRESHOLD = 0.85 # Skor relevansi 95% untuk cache hit

VLLM_API_BASE = os.getenv("VLLM_API_BASE", "http://localhost:8000/v1")
VLLM_MODEL_ID = "RedHatAI/Mistral-7B-Instruct-v0.3-GPTQ-4bit" 
OPENAI_API_KEY = "dummy-key" 

MISTRAL_PROMPT_TEMPLATE = """[INST] 
Anda adalah asisten AI yang membantu menjawab pertanyaan seputar kebijakan perusahaan.
Gunakan konteks berikut untuk menjawab pertanyaan pengguna secara akurat dalam bahasa Indonesia.
Jika konteks tidak memuat jawaban, katakan bahwa Anda tidak tahu.

Konteks:
{context}

Pertanyaan: {question}
[/INST]"""

QUESTIONS_BATCH = [
    "Apa saja ketentuan cuti tahunan?", # Akan diproses
    "Toleransi keterlambatan sampai jam berapa?", # Akan diproses
    "Apa sanksi jika akumulasi kekurangan jam kerja 80 menit dalam sebulan?", # Akan diproses
    "Bagaimana nilai Top Of The Top baru ditentukan jika penjualan bulan ini 10% di atas nilai Top Of The Top terakhir?", # Akan diproses
    "Berapa nilai GOP Goal untuk unit Commercial Mal?", # Akan diproses
    "Karyawan Kantor Pusat bertugas di Metland Menteng sampai jam 14.00, apakah boleh langsung pulang?", # Akan diproses
    "Berapa persen insentif Top Record jika penjualan 60% di atas rekor sebelumnya?", # Akan diproses
    "Kapan usia pensiun untuk level General Manager (GM)?", # Akan diproses
    "Berapa hari ijin untuk istri lahiran?", # Akan diproses
    "Berapa hari ijin jika orang tua kandung meninggal dunia?", # Akan diproses
    
    # --- Pertanyaan Uji Coba Cache ---
    "Bagaimana aturan untuk jatah libur karyawan?", 
    "Bolehkah saya libur jika orang tua saya wafat?", 
]


def load_shared_components():
    """Memuat komponen bersama dan memastikan koleksi cache ada."""
    print("--- ⚠️ MEMUAT KOMPONEN BERSAMA ---")
    
    try:
        client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
        
        # 1. Muat Embedding Function
        embedding_function = get_embedding_function()
        
        try:
            test_embedding = embedding_function.embed_query("test")
            vector_size = len(test_embedding)
        except AttributeError:
            vector_size = embedding_function.client.get_sentence_embedding_dimension()

        print(f"--- Ukuran Vektor: {vector_size} ---")

        # 2. Pastikan Koleksi Cache Ada
        try:
            client.recreate_collection(
                collection_name=CACHE_COLLECTION_NAME,
                vectors_config=models.VectorParams(
                    size=vector_size, 
                    distance=models.Distance.COSINE
                )
            )
            print(f"--- Koleksi cache '{CACHE_COLLECTION_NAME}' dibuat (atau dibuat ulang) ---")
        except Exception:
            print(f"--- Koleksi cache '{CACHE_COLLECTION_NAME}' sudah ada ---")

        # 3. Muat LLM Chain
        model = ChatOpenAI(
            model_name=VLLM_MODEL_ID,
            openai_api_base=VLLM_API_BASE,
            openai_api_key=OPENAI_API_KEY,
            temperature=0.1,
            max_tokens=512 
        )
        prompt_template = PromptTemplate.from_template(MISTRAL_PROMPT_TEMPLATE)
        parser = StrOutputParser()
        chain = prompt_template | model | parser
        
        print("--- ✅ Komponen bersama berhasil dimuat ---")
        return client, chain, embedding_function

    except Exception as e:
        print(f"--- 🛑 Terjadi Error saat memuat komponen bersama ---")
        print(f"Error: {e}")
        print("Pastikan layanan 'vllm' dan 'qdrant' sudah berjalan.")
        sys.exit(1)


async def get_rag_response_concurrent(query_text, client, chain, embedding_function, task_id):
    """
    Menjalankan pipeline RAG LENGKAP (Cache Miss).
    """
    
    try:
        # 1. Buat Vector Store (untuk dokumen)
        db = QdrantVectorStore(
            client=client,
            collection_name=DOCS_COLLECTION_NAME,
            embedding=embedding_function
        )
        
        # 2. Muat Ranker (Instance sendiri, tidak thread-safe)
        ranker = FlagReranker('BAAI/bge-reranker-v2-m3', use_fp16=True)

        # 3. Retrieve (Asinkron)
        retrieved_docs = await db.asimilarity_search(query_text, k=20) 
        
        if not retrieved_docs:
            return "Maaf, saya tidak menemukan dokumen yang relevan.", [], 0.0

        # 4. Rerank (di thread terpisah)
        sentence_pairs = [[query_text, doc.page_content] for doc in retrieved_docs]
        loop = asyncio.get_event_loop()
        scores = await loop.run_in_executor(None, ranker.compute_score, sentence_pairs)
        
        doc_with_scores = list(zip(retrieved_docs, scores))
        sorted_docs_with_scores = sorted(doc_with_scores, key=lambda x: x[1], reverse=True)
        top_k = 3
        top_reranked_docs = [doc for doc, score in sorted_docs_with_scores[:top_k]]

        if not top_reranked_docs:
            return "Tidak ditemukan hasil yang relevan setelah proses reranking.", [], 0.0

        # 5. Siapkan Konteks
        sources = []
        context_text = ""
        for doc in top_reranked_docs:
            context_text += doc.page_content + "\n\n---\n\n"
            meta = doc.metadata 
            source_file = os.path.basename(meta.get("source", "N/A"))
            sources.append(source_file)
        unique_sources = sorted(list(set(sources)))

        # 6. Generate respon (vLLM)
        response_text = await chain.ainvoke({
            "context": context_text,
            "question": query_text
        })
        
        return response_text, unique_sources

    except Exception as e:
        print(f"--- 🛑 Terjadi Error RAG pada Task {task_id}: {query_text} ---")
        print(f"Error: {e}")
        return f"Terjadi error saat memproses pertanyaan ini: {e}", []


async def process_question_with_cache(query_text, client, chain, embedding_function, task_id):
    """
    Manajer permintaan: Cek cache dulu, baru jalankan RAG jika perlu.
    Sekarang mengembalikan durasi.
    """
    # === CATAT WAKTU MULAI ===
    start_time_task = time.time()
    
    # 1. Buat embedding untuk pertanyaan baru
    query_embedding = await embedding_function.aembed_query(query_text)
    
    # 2. Cek Cache (Semantic Search di koleksi cache)
    try:
        cached_results = await client.async_search(
            collection_name=CACHE_COLLECTION_NAME,
            query_vector=query_embedding,
            limit=1,
            score_threshold=CACHE_THRESHOLD 
        )
        
        if cached_results:
            # CACHE HIT!
            cached_result = cached_results[0]
            answer = cached_result.payload.get("answer")
            sources = cached_result.payload.get("sources")
            
            print(f"--- ✅ Task {task_id} [CACHE HIT] ---")
            
            # === KEMBALIKAN DURASI ===
            duration = time.time() - start_time_task
            return answer, sources, duration

    except Exception as e:
        print(f"--- ⚠️ Task {task_id} Gagal cek cache: {e} ---")
        
    # 3. CACHE MISS - Jalankan RAG penuh
    print(f"--- ⚠️ Task {task_id} [CACHE MISS] - Menjalankan RAG penuh... ---")
    response_text, unique_sources = await get_rag_response_concurrent(
        query_text, client, chain, embedding_function, task_id
    )
    
    # 4. Simpan hasil baru ke Cache (tanpa await)
    async def save_to_cache():
        try:
            await client.aadd(
                collection_name=CACHE_COLLECTION_NAME,
                points=[
                    models.PointStruct(
                        id=str(uuid.uuid4()),
                        vector=query_embedding,
                        payload={
                            "question": query_text,
                            "answer": response_text,
                            "sources": unique_sources
                        }
                    )
                ]
            )
            print(f"--- 💾 Task {task_id} [DISIMPAN KE CACHE] ---")
        except Exception as e:
            print(f"--- 🛑 Task {task_id} Gagal menyimpan ke cache: {e} ---")

    asyncio.create_task(save_to_cache())
    
    # === KEMBALIKAN DURASI ===
    duration = time.time() - start_time_task
    return response_text, unique_sources, duration


async def main():
    """Fungsi utama untuk menjalankan batch pertanyaan secara KONKUREN."""
    
    client, chain, embedding_function = load_shared_components()
    
    print(f"\n--- 🚀 Memulai proses batch untuk {len(QUESTIONS_BATCH)} pertanyaan (Cache Semantik Aktif) ---")
    start_time = time.time()
    
    tasks = []
    for i, question in enumerate(QUESTIONS_BATCH):
        tasks.append(process_question_with_cache(
            question, client, chain, embedding_function, task_id=i+1
        ))
    
    results = await asyncio.gather(*tasks)
    
    end_time = time.time()
    total_duration = end_time - start_time
    print(f"--- ✅ Proses batch selesai dalam {total_duration:.2f} detik ---")
    
    # === CETAK HASIL DENGAN DURASI INDIVIDUAL ===
    for i, (response, sources, duration) in enumerate(results):
        print("\n" + "="*50)
        print(f"PERTANYAAN {i+1}: {QUESTIONS_BATCH[i]}")
        print(f"(Waktu pemrosesan: {duration:.2f} detik)") # <-- TAMBAHAN
        print(f"\nJAWABAN:\n{response}")
        if sources:
            print(f"\nSumber: {', '.join(sources)}")
        print("="*50)

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except Exception as e:
        print(f"Terjadi error fatal: {e}")
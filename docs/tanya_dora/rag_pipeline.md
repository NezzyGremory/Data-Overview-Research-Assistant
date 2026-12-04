# Retrieval-Augmented Generation (RAG)

## Alur

1. `DoraKnowledgeBase.import_document()` menyimpan file lokal dan membuat chunk beserta metadata sumber.
2. (Opsional) `DoraKnowledgeBase.embed_document()` mengirim batch teks ke Ollama lokal melalui `OllamaLLMManager.embed_texts()`. Embedding disimpan sebagai float32 BLOB di SQLite per nama model.
3. Saat bertanya, `RAGPipeline` memanggil `DoraKnowledgeBase.search_smart()` — retrieval bertahap **tanpa LLM** (lihat bagian berikut).
4. Hasil didiversifikasi (chunk terbaik per dokumen dulu, maksimal dua chunk tidak bersebelahan per dokumen), lalu konteks berlabel `[S1]`, `[S2]`, … dirakit dengan batas karakter.
5. Model chat lokal hanya dipakai untuk menyusun jawaban akhir. Jika model memanggil tool `search_knowledge_base`, tool itu memakai retriever yang sama dan potongan baru mendapat nomor `[S#]` lanjutan (chunk yang sudah ada memakai nomor lamanya; total maksimal 10 sumber).
6. Penanda `[S#]` yang tidak dikenal dihapus. `RAGResponse.sources` berisi semua sumber (pra-retrieval + tool) dan `cited_source_ids` berisi sumber yang benar-benar dikutip.

## Retrieval cerdas tanpa LLM (`search_smart`)

Seluruh tahap berjalan di CPU dengan SQLite FTS5, standard library, dan NumPy (`app/ai/retrieval_text.py`):

| Tahap | Isi |
|---|---|
| Analisis query | Tokenisasi, buang stopword Indonesia/Inggris (termasuk bahasa santai: `yg`, `gimana`, `sih`), stemming ringan Indonesia/Inggris (`pengujian`/`menguji`/`diuji` → `uji`). |
| Sinonim | Kamus dua bahasa istilah data science, ML, riset, dan fitur DORA (`nilai kosong` ↔ `missing values`, `pencilan` ↔ `outlier`, `kebocoran data` ↔ `data leakage`, `melatih` ↔ `training`, …). Frasa multi-kata dicocokkan lebih dulu. |
| Koreksi typo | Kata yang tidak ada di indeks dikoreksi ke ejaan terdekat dari vocabulary FTS5 (`knowledge_vocab`, tabel `fts5vocab`), misalnya `leakge` → `leakage`. |
| Kandidat | BM25 FTS5 atas query yang diperluas (varian, frasa, prefix stem). Jika embedding lengkap tersedia, cosine NumPy ikut dan digabung dengan reciprocal-rank fusion. |
| Rerank | Cakupan konsep berbobot IDF (dari jumlah dokumen per term di FTS5), kedekatan antarkata query, kecocokan judul, kecocokan frasa, dan bonus kecil untuk sumber terverifikasi. |
| Filter | Buang chunk yang tidak memuat satu pun konsep query (kecuali hit semantik teratas) dan chunk dengan skor < 45% skor terbaik. |

Mode retrieval yang dilaporkan: `smart_lexical`, `smart_hybrid`, `smart_lexical_embedding_fallback` (embedding gagal dibuat, indeks belum lengkap, atau dimensi tidak cocok — chat tetap berjalan), dan `local_chat` (DKB dimatikan).

Pertanyaan lanjutan ("contohnya?", "lalu bagaimana dengan…", "kelebihannya", atau pertanyaan dengan ≤1 kata isi) digabung dengan pertanyaan pengguna sebelumnya untuk pencarian — berbasis pola, bukan rewrite oleh LLM.

`search()` memakai jalur yang sama tanpa ambang skor relatif, sehingga tetap cocok untuk filter daftar dokumen.

## Contoh penggunaan service

```python
from app.ai.knowledge_base import DoraKnowledgeBase
from app.ai.llm_manager import OllamaLLMManager
from app.ai.rag_pipeline import RAGPipeline

knowledge_base = DoraKnowledgeBase()
ollama = OllamaLLMManager()
ollama.select_model("qwen2.5:7b")

# Pilih model embedding lokal terpisah yang memang tersedia dan mendukung embed.
knowledge_base.embed_document(
    document_id,
    "embeddinggemma:latest",
    ollama,
)

assistant = RAGPipeline(
    knowledge_base,
    ollama,
    chat_model="qwen2.5:7b",
    embedding_model="embeddinggemma:latest",
)
response = assistant.answer("Apa temuan sumber tentang metode ini?")
```

Model chat dan model embedding harus sudah terpasang melalui tindakan pengguna. DORA tidak memanggil endpoint pull. Penggunaan keyword-only dapat dilakukan dengan `embedding_model=None`, tetapi semantic retrieval memerlukan vector untuk seluruh dokumen yang masuk ke filter pencarian.

## Batas implementasi saat ini

- Chunk default 3.200 karakter dengan overlap 480 karakter. Ini heuristik, bukan ukuran tokenizer.
- Stemmer bersifat ringan tanpa kamus kata dasar; beberapa kata dipotong berlebihan, tetapi konsisten di query dan dokumen. Kamus sinonim bersifat manual dan bisa ditambah di `_SYNONYM_GROUPS`.
- Cosine dihitung tepat (NumPy) dan dibatasi 10.000 chunk; belum ada ANN index.
- `search_hybrid()` (API lama) tetap berhenti dengan error bila embedding tidak lengkap; `search_smart()` turun ke mode leksikal.
- Jawaban hanya dianggap `grounded` bila mengutip `[S#]` atau memakai hasil tool data DORA; pencarian DKB yang tidak dikutip tidak dihitung.
- Kualitas diuji pada korpus kecil (`tests/test_smart_retrieval.py`) dan dokumentasi `docs/tanya_dora`; belum ada pengukuran relevansi formal dengan model Ollama nyata.

## Pengujian

```powershell
python -m pytest tests/test_local_llm.py tests/test_knowledge_base.py tests/test_rag_pipeline.py tests/test_smart_retrieval.py -v
```

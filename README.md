# AI Document Assistant (RAG from Scratch)

A PDF question-answering assistant built with **Retrieval-Augmented Generation (RAG)** from scratch in Python on Google Colab—without heavy RAG frameworks like LangChain or LlamaIndex—so the full retrieval and generation pipeline stays transparent and easy to audit.

## Key Features
- **Page-level PDF extraction** preserving `page_number` metadata with `pypdf`.
- **Overlapping text chunking** (`chunk_size=800`, `chunk_overlap=150`) with whitespace cleanup.
- **Semantic search** powered by `gemini-embedding-001` and `numpy` cosine similarity.
- **Grounded generation with page citations**, instructing the model to refuse answering when facts are missing from the retrieved context.
- **API resilience:** input validation, similarity score thresholding, retry with backoff, and model fallback (`gemini-3.5-flash-lite` → `gemini-4-hydrogen`).
- **Interactive web UI** built with `gradio`.

## System Architecture
1. **Indexing (run once per document):**  
   `PDF Upload` → `Per-Page Extraction` → `Cleaning & Chunking` → `Embedding (RETRIEVAL_DOCUMENT)` → `In-Memory NumPy Vector Store`
2. **Querying (per user question):**  
   `User Question` → `Embedding (RETRIEVAL_QUERY)` → `Top-K Cosine Similarity` → `Threshold Filter` → `Page-Labeled Context Prompt` → `LLM Generation + Citations`

## Tech Stack
- **Language / Environment:** Python (Google Colab)
- **PDF Parsing:** `pypdf`
- **AI SDK & Models:** `google-genai` (`gemini-embedding-001`, `gemini-3.5-flash-lite`, `gemini-4-hydrogen`)
- **Vector Math:** `numpy`
- **Web UI:** `gradio`

## How to Run in Google Colab
1. Open `ai_document_assistant_rag.ipynb` in Google Colab.
2. Add your Google AI Studio API key to Colab **Secrets** under the name `GEMINI_API_KEY` and enable **Notebook access**.
3. Run the cells sequentially from Stage 1 to Stage 7.
4. Upload a text-based PDF file when prompted.

## Test Results & Evaluation (NTPU Admission Brochure)
- **In-scope (AIAM English & document requirements):** Answered accurately with `[PDF Page: 9]` citation.
- **Cross-page synthesis (Master AIAM basic tuition fee):** Correctly combined `22,970` (`[PDF Page: 18]`) with `TWD` currency and semester context (`[PDF Page: 17]`).
- **Out-of-scope (flight price Jakarta–Taipei):** Properly refused without hallucinating.
- **Unavailable data (TOEFL ITP vs. CEFR B2):** Properly refused because Appendix IV only lists TOEFL iBT/CBT scores, not TOEFL ITP.

## Known Limitations / Blind Spots
- **Scanned / image-based PDFs:** `pypdf` cannot extract text embedded inside images (e.g., Appendix III on PDF page 29 returned empty). OCR or multimodal extraction is required to cover these pages.
- **Corrupted text layers / noise:** Decorative cover layers can produce garbage text and must be filtered before embedding.
- **Similarity threshold calibration:** Out-of-scope queries that still share domain keywords (such as city or university names) can produce relatively high cosine similarity scores (~0.60), so `min_score` must be tuned per dataset.
- **Top-K crowding:** Repeated phrases across multiple pages (such as `CEFR Level B2` on pages 9–11) can crowd out less dense tables (such as Appendix IV on page 30) from top-K vector retrieval.
- **RAG does not guarantee 100% accuracy:** It reduces hallucination risk and improves verifiability via page citations, but remains limited by extraction and retrieval quality.

## Future Improvements
- Add **OCR / Gemini Multimodal extraction** for image-heavy pages and complex tables.
- Implement **hybrid search** (keyword + vector) or a **reranker** to reduce top-K crowding.
- Persist embeddings in a **vector database** (e.g., ChromaDB or FAISS).
- Support **multi-document** indexing and querying.

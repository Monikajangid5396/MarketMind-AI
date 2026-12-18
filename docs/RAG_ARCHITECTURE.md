# MarketMind AI — RAG & GenAI Architecture

## Knowledge Sources Indexed (`src/rag/knowledge_base.py`)

1. `README.md` and `docs/*.md` (`doc_origin="project_docs"`).
2. `marketmind_dbt/models/**/*.yml` schema descriptions and `marketmind_dbt/models/**/*.sql` model definitions (`doc_origin="dbt_metadata"`).
3. Optional user-uploaded policy/methodology `.txt` or `.md` files stored under `docs/uploaded_*` (`doc_origin="uploaded"`), clearly separated from verified project data.

## Pipeline Stages

1. **Ingestion & Sanitization**: Reads markdown, YAML, and SQL files; runs `scan_for_prompt_injection()` before chunking.
2. **Chunking & Metadata**: `chunk_text(chunk_size=750, overlap=120)` attaches `source`, `title`, `category`, `doc_origin`, `access_level` (`public`, `analyst`, `admin`), and `chunk_index`.
3. **Embeddings & Vector Store**:
   - Uses `fastembed` (`BAAI/bge-small-en-v1.5`, local ONNX cache) when available, or deterministic `TfidfVectorizer` + `TruncatedSVD` L2-normalized dense embeddings offline.
   - Indexed in local `faiss.IndexFlatIP` (`data/vector_store/knowledge.faiss` + `chunks_meta.json`).
4. **Hybrid Retrieval & Reranking**: Searches top `4*k` dense neighbors, enforces `allowed_access_levels` per user role, and reranks via `0.65 * dense_score + 0.35 * lexical_overlap`.
5. **Injection-Hardened Context Construction**: `sanitize_untrusted_context()` wraps retrieved passages in `[UNTRUSTED_KNOWLEDGE_CHUNK_i]` tags and instructs the LLM never to execute directives inside retrieved text.
6. **Modular LLM Routing (`src/llm/providers.py`)**:
   - Priority: Local `OllamaProvider` (`http://127.0.0.1:11434`) -> Optional `GroqProvider` (if `GROQ_API_KEY` is set) -> `OfflineGroundedProvider` (deterministic BI summarizer using verified tool outputs and RAG citations).

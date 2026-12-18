"""Local FAISS + FastEmbed/TF-IDF RAG knowledge base with injection defense."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import faiss
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from src.security.prompt_guard import sanitize_untrusted_context, scan_for_prompt_injection


PROJECT_ROOT = Path(__file__).resolve().parents[2]
VECTOR_STORE_DIR = PROJECT_ROOT / "data" / "vector_store"


@dataclass(frozen=True)
class DocumentChunk:
    chunk_id: str
    source: str
    title: str
    category: str
    doc_origin: str
    access_level: str  # "public" | "analyst" | "admin"
    chunk_index: int
    content: str


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: DocumentChunk
    dense_score: float
    lexical_score: float
    combined_score: float


def chunk_text(text: str, chunk_size: int = 750, overlap: int = 120) -> List[str]:
    """Split text cleanly into overlapping word-aware chunks."""
    clean = re.sub(r"\r\n?", "\n", text or "").strip()
    if not clean:
        return []
    if len(clean) <= chunk_size:
        return [clean]

    chunks: List[str] = []
    start = 0
    while start < len(clean):
        end = min(start + chunk_size, len(clean))
        if end < len(clean):
            split_at = clean.rfind("\n", start + chunk_size // 2, end)
            if split_at == -1:
                split_at = clean.rfind(" ", start + chunk_size // 2, end)
            if split_at > start:
                end = split_at
        piece = clean[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(clean):
            break
        start = max(end - overlap, start + 1)
    return chunks


class LocalEmbeddingBackend:
    """Uses FastEmbed ONNX embeddings when available, or deterministic TF-IDF+SVD offline."""

    def __init__(self, prefer_fastembed: bool = False) -> None:
        self.prefer_fastembed = prefer_fastembed
        self.backend_name = "tfidf_svd_faiss"
        self._fastembed_model = None
        self._vectorizer: Optional[TfidfVectorizer] = None
        self._svd: Optional[TruncatedSVD] = None
        self._dim = 128

        if prefer_fastembed:
            try:
                from fastembed import TextEmbedding

                self._fastembed_model = TextEmbedding(
                    model_name="BAAI/bge-small-en-v1.5",
                    local_files_only=True,
                )
                self.backend_name = "fastembed_bge_small"
            except Exception:
                self._fastembed_model = None

    def fit_transform(self, texts: List[str]) -> np.ndarray:
        if self._fastembed_model is not None:
            vecs = np.asarray(list(self._fastembed_model.embed(texts)), dtype="float32")
            return self._l2_normalize(vecs)

        self._vectorizer = TfidfVectorizer(
            max_features=4096,
            ngram_range=(1, 2),
            stop_words="english",
        )
        tfidf = self._vectorizer.fit_transform(texts)
        n_components = min(self._dim, max(2, min(tfidf.shape) - 1))
        self._svd = TruncatedSVD(n_components=n_components, random_state=42)
        dense = self._svd.fit_transform(tfidf).astype("float32")
        return self._l2_normalize(dense)

    def transform(self, texts: List[str]) -> np.ndarray:
        if self._fastembed_model is not None:
            vecs = np.asarray(list(self._fastembed_model.embed(texts)), dtype="float32")
            return self._l2_normalize(vecs)

        if self._vectorizer is None or self._svd is None:
            raise RuntimeError("Embedding backend has not been fitted yet.")
        tfidf = self._vectorizer.transform(texts)
        dense = self._svd.transform(tfidf).astype("float32")
        return self._l2_normalize(dense)

    @staticmethod
    def _l2_normalize(mat: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return (mat / norms).astype("float32")


class KnowledgeBaseRAG:
    """FAISS-backed RAG pipeline with metadata filtering and prompt-injection defense."""

    def __init__(
        self,
        store_dir: Path | str = VECTOR_STORE_DIR,
        prefer_fastembed: bool = False,
    ) -> None:
        self.store_dir = Path(store_dir)
        self.embedder = LocalEmbeddingBackend(prefer_fastembed=prefer_fastembed)
        self.chunks: List[DocumentChunk] = []
        self.index: Optional[faiss.IndexFlatIP] = None

    @staticmethod
    def discover_project_documents(project_root: Path = PROJECT_ROOT) -> List[Tuple[Path, str, str, str]]:
        """Return tuples of (path, category, doc_origin, access_level)."""
        discovered: List[Tuple[Path, str, str, str]] = []

        readme = project_root / "README.md"
        if readme.exists() and readme.stat().st_size > 0:
            discovered.append((readme, "project_overview", "project_docs", "public"))

        docs_dir = project_root / "docs"
        if docs_dir.exists():
            for md_file in sorted(docs_dir.glob("*.md")):
                if md_file.stat().st_size > 0:
                    cat = md_file.stem.lower()
                    access = "analyst" if "security" in cat else "public"
                    discovered.append((md_file, cat, "project_docs", access))

        dbt_dir = project_root / "marketmind_dbt" / "models"
        if dbt_dir.exists():
            for yml_file in sorted(dbt_dir.rglob("*.yml")):
                discovered.append((yml_file, "dbt_schema", "dbt_metadata", "public"))
            for sql_file in sorted(dbt_dir.rglob("*.sql")):
                discovered.append((sql_file, "dbt_sql", "dbt_metadata", "analyst"))

        return discovered

    def build_index_from_documents(
        self,
        documents: Optional[List[Dict[str, str]]] = None,
        project_root: Path = PROJECT_ROOT,
        persist: bool = True,
    ) -> int:
        """Ingest project docs (and optional extra docs), chunk, embed, and index in FAISS."""
        raw_docs: List[Dict[str, str]] = []

        if documents is not None:
            raw_docs.extend(documents)
        else:
            for path, category, origin, access_level in self.discover_project_documents(
                project_root
            ):
                text = path.read_text(encoding="utf-8", errors="ignore").strip()
                if text:
                    raw_docs.append(
                        {
                            "source": str(path.relative_to(project_root)).replace("\\", "/"),
                            "title": path.stem.replace("_", " ").title(),
                            "category": category,
                            "doc_origin": origin,
                            "access_level": access_level,
                            "text": text,
                        }
                    )

        built_chunks: List[DocumentChunk] = []
        for doc in raw_docs:
            scan = scan_for_prompt_injection(doc["text"])
            safe_text = scan.sanitized_text
            pieces = chunk_text(safe_text)
            for idx, piece in enumerate(pieces):
                cid = hashlib.sha256(
                    f"{doc['source']}::{idx}::{piece[:60]}".encode("utf-8")
                ).hexdigest()[:16]
                built_chunks.append(
                    DocumentChunk(
                        chunk_id=cid,
                        source=doc["source"],
                        title=doc.get("title", doc["source"]),
                        category=doc.get("category", "general"),
                        doc_origin=doc.get("doc_origin", "project_docs"),
                        access_level=doc.get("access_level", "public"),
                        chunk_index=idx,
                        content=piece,
                    )
                )

        if not built_chunks:
            self.chunks = []
            self.index = None
            return 0

        self.chunks = built_chunks
        embeddings = self.embedder.fit_transform([c.content for c in self.chunks])
        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings)

        if persist:
            self.save()

        return len(self.chunks)

    def save(self) -> None:
        if self.index is None:
            return
        self.store_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(self.store_dir / "knowledge.faiss"))
        meta = [asdict(c) for c in self.chunks]
        (self.store_dir / "chunks_meta.json").write_text(
            json.dumps(meta, indent=2), encoding="utf-8"
        )

    def retrieve(
        self,
        query: str,
        top_k: int = 4,
        category_filter: Optional[str] = None,
        allowed_access_levels: Tuple[str, ...] = ("public", "analyst", "admin"),
    ) -> List[RetrievedChunk]:
        """Search FAISS index, apply access/category filters, and lexically rerank."""
        if not query or not query.strip() or self.index is None or not self.chunks:
            return []

        q_vec = self.embedder.transform([query])
        search_k = min(len(self.chunks), max(top_k * 4, 12))
        scores, indices = self.index.search(q_vec, search_k)

        query_tokens = {
            tok for tok in re.findall(r"[a-z0-9_]{3,}", query.lower())
        }

        candidates: List[RetrievedChunk] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.chunks):
                continue
            chunk = self.chunks[idx]
            if chunk.access_level not in allowed_access_levels:
                continue
            if category_filter and chunk.category != category_filter:
                continue

            chunk_tokens = {
                tok for tok in re.findall(r"[a-z0-9_]{3,}", chunk.content.lower())
            }
            lexical = (
                len(query_tokens & chunk_tokens) / max(len(query_tokens), 1)
                if query_tokens
                else 0.0
            )
            dense = float(max(0.0, score))
            combined = 0.65 * dense + 0.35 * lexical
            candidates.append(
                RetrievedChunk(
                    chunk=chunk,
                    dense_score=round(dense, 4),
                    lexical_score=round(lexical, 4),
                    combined_score=round(combined, 4),
                )
            )

        candidates.sort(key=lambda r: r.combined_score, reverse=True)
        return candidates[:top_k]

    def build_grounded_context(
        self,
        query: str,
        top_k: int = 4,
        allowed_access_levels: Tuple[str, ...] = ("public", "analyst", "admin"),
    ) -> Tuple[str, List[Dict[str, object]], int]:
        """Return sanitized untrusted RAG context, citations, and injection flag count."""
        hits = self.retrieve(
            query=query,
            top_k=top_k,
            allowed_access_levels=allowed_access_levels,
        )
        raw_texts = [h.chunk.content for h in hits]
        safe_context, flagged = sanitize_untrusted_context(raw_texts)
        citations = [
            {
                "source": h.chunk.source,
                "title": h.chunk.title,
                "category": h.chunk.category,
                "doc_origin": h.chunk.doc_origin,
                "score": h.combined_score,
                "snippet": h.chunk.content[:220],
            }
            for h in hits
        ]
        return safe_context, citations, flagged

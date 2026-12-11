"""Local Retrieval-Augmented Generation (RAG) pipeline using ChromaDB & local embeddings.

Loads PDF and TXT files entirely on-device, splits them into overlapping chunks
with filename/page provenance, embeds chunks locally using sentence-transformers
(with a zero-network deterministic fallback if weights are not cached yet),
stores vectors in persistent ChromaDB with telemetry disabled, and answers
questions with explicit filename and page citations via local Ollama.
"""

from __future__ import annotations

import hashlib
import io
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Protocol

import chromadb
from chromadb.config import Settings
from pypdf import PdfReader

from config import (
    CHROMA_COLLECTION_NAME,
    CHROMA_DIR,
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_TOP_K,
    EMBEDDING_MODEL_NAME,
    LANGUAGE_PRESETS,
)
from llm_client import CompletionMetrics, OllamaClient, StreamEvent


@dataclass(frozen=True)
class PageContent:
    """Extracted text from a single page of a TXT or PDF document."""

    source: str
    page: int
    text: str


@dataclass(frozen=True)
class DocumentChunk:
    """Single overlapping chunk ready for local embedding and vector indexing."""

    chunk_id: str
    source: str
    page: int
    chunk_index: int
    text: str


@dataclass(frozen=True)
class RetrievedChunk:
    """Retrieved document chunk with similarity score and source provenance."""

    chunk_id: str
    source: str
    page: int
    text: str
    score: float


@dataclass(frozen=True)
class Citation:
    """Structured citation referencing an exact source filename and page number."""

    source: str
    page: int
    snippet: str
    score: float

    def format_label(self) -> str:
        """Format citation cleanly for UI display."""
        return f"{self.source} (Page {self.page})"


@dataclass(frozen=True)
class RagAnswer:
    """Complete RAG response with grounded answer, citations, and metrics."""

    question: str
    answer: str
    citations: list[Citation]
    retrieved_chunks: list[RetrievedChunk]
    metrics: CompletionMetrics


class EmbeddingProvider(Protocol):
    """Protocol for local text embedding backends."""

    backend_name: str

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Encode a batch of strings into normalized dense float vectors."""


class HashFallbackEmbedder:
    """Zero-dependency offline fallback embedder using hashed word + character n-grams.

    Used automatically when sentence-transformers weights have not been downloaded
    yet in a strictly air-gapped environment or inside fast unit tests.
    """

    def __init__(self, dim: int = 384) -> None:
        """Initialize the deterministic local hash embedder."""
        self.dim = dim
        self.backend_name = f"local-hash-fallback-{dim}d"

    def _embed_single(self, text: str) -> list[float]:
        """Compute an L2-normalized bag-of-tokens + char-trigram vector."""
        vec = [0.0] * self.dim
        tokens = re.findall(r"[\w\u0B80-\u0BFF]+", text.lower())
        features: list[str] = []
        for tok in tokens:
            features.append(f"w:{tok}")
            if len(tok) >= 4:
                for i in range(len(tok) - 2):
                    features.append(f"c:{tok[i:i+3]}")
        if not features:
            return vec

        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign

        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of texts deterministically on CPU."""
        return [self._embed_single(t) for t in texts]


class SentenceTransformerEmbedder:
    """Local sentence-transformers embedding backend with offline cache preference."""

    def __init__(
        self,
        model_name: str = EMBEDDING_MODEL_NAME,
        local_files_only: bool = False,
    ) -> None:
        """Load a sentence-transformers model locally.

        Args:
            model_name: Hugging Face / local sentence-transformers model name.
            local_files_only: If True, never attempt network downloads.
        """
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.backend_name = f"sentence-transformers ({model_name})"
        self._model = SentenceTransformer(model_name, local_files_only=local_files_only)

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Encode strings into L2-normalized embeddings."""
        if not texts:
            return []
        embeddings = self._model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return [emb.tolist() for emb in embeddings]


def is_sentence_transformer_cached(model_name: str = EMBEDDING_MODEL_NAME) -> bool:
    """Return True if the local Hugging Face cache already contains the embedding model."""
    cache_root = Path.home() / ".cache" / "huggingface" / "hub"
    repo_dir = f"models--{model_name.replace('/', '--')}"
    return (cache_root / repo_dir / "snapshots").is_dir()


def create_default_embedder(prefer_offline_only: bool = True) -> EmbeddingProvider:
    """Create the best available local embedder without ever hanging on offline machines.

    When the sentence-transformers model is already cached locally, loads it strictly
    offline (`local_files_only=True`). If not cached yet and `prefer_offline_only=True`,
    uses HashFallbackEmbedder immediately with zero network attempts.
    """
    if is_sentence_transformer_cached(EMBEDDING_MODEL_NAME):
        try:
            return SentenceTransformerEmbedder(EMBEDDING_MODEL_NAME, local_files_only=True)
        except Exception:
            pass

    if not prefer_offline_only:
        try:
            return SentenceTransformerEmbedder(EMBEDDING_MODEL_NAME, local_files_only=False)
        except Exception:
            pass

    return HashFallbackEmbedder()


def extract_pages_from_bytes(filename: str, data: bytes) -> list[PageContent]:
    """Extract per-page text from uploaded PDF or TXT file bytes.

    Args:
        filename: Original filename (used for extension detection and citations).
        data: Raw file bytes.

    Returns:
        List of non-empty PageContent objects.

    Raises:
        ValueError: If file format is unsupported or contains no readable text.
    """
    suffix = Path(filename).suffix.lower()
    pages: list[PageContent] = []

    if suffix == ".pdf":
        reader = PdfReader(io.BytesIO(data))
        for page_num, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append(PageContent(source=filename, page=page_num, text=text))
    elif suffix in (".txt", ".md"):
        text = data.decode("utf-8", errors="replace").strip()
        if text:
            pages.append(PageContent(source=filename, page=1, text=text))
    else:
        raise ValueError(f"Unsupported file type '{suffix}'. Please upload PDF or TXT files.")

    if not pages:
        raise ValueError(f"No readable text could be extracted from '{filename}'.")
    return pages


def extract_pages_from_path(file_path: Path) -> list[PageContent]:
    """Read a local PDF or TXT file from disk and extract per-page text."""
    return extract_pages_from_bytes(file_path.name, file_path.read_bytes())


def chunk_text(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[str]:
    """Split text into overlapping character chunks aligned to word/line boundaries.

    Args:
        text: Input string to split.
        chunk_size: Maximum character length per chunk.
        chunk_overlap: Character overlap preserved between adjacent chunks.

    Returns:
        List of trimmed non-empty chunk strings.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and strictly less than chunk_size.")

    cleaned = re.sub(r"\r\n?", "\n", text).strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    text_len = len(cleaned)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        if end < text_len:
            # Prefer breaking on paragraph, sentence, or whitespace boundary near end
            window = cleaned[start:end]
            for sep in ("\n\n", "\n", ". ", " "):
                pos = window.rfind(sep)
                if pos > int(chunk_size * 0.5):
                    end = start + pos + len(sep)
                    break

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= text_len:
            break
        start = max(start + 1, end - chunk_overlap)

    return chunks


def chunk_pages(
    pages: list[PageContent],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[DocumentChunk]:
    """Convert extracted document pages into indexed DocumentChunk objects."""
    all_chunks: list[DocumentChunk] = []
    for page in pages:
        pieces = chunk_text(page.text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        for idx, piece in enumerate(pieces):
            raw_key = f"{page.source}::p{page.page}::c{idx}"
            short_hash = hashlib.sha1(raw_key.encode("utf-8")).hexdigest()[:12]
            all_chunks.append(
                DocumentChunk(
                    chunk_id=f"{short_hash}_{page.page}_{idx}",
                    source=page.source,
                    page=page.page,
                    chunk_index=idx,
                    text=piece,
                )
            )
    return all_chunks


def build_rag_messages(
    question: str,
    retrieved: list[RetrievedChunk],
    language: str = "English",
) -> list[dict[str, str]]:
    """Construct grounded system and user messages instructing the model to cite sources.

    Args:
        question: User's natural language question.
        retrieved: Ranked chunks retrieved from ChromaDB.
        language: Language preset key ('English', 'Tamil (தமிழ்)', etc.).

    Returns:
        List of role/content message dicts for Ollama chat.
    """
    lang_instruction = LANGUAGE_PRESETS.get(language, LANGUAGE_PRESETS["English"])
    context_blocks: list[str] = []
    for idx, chunk in enumerate(retrieved, start=1):
        context_blocks.append(
            f"[Source {idx}: {chunk.source}, Page {chunk.page}]\n{chunk.text}"
        )
    context_str = "\n\n".join(context_blocks) if context_blocks else "No matching context retrieved."

    system_prompt = (
        f"{lang_instruction}\n"
        "Answer the user's question using ONLY the provided local document excerpts. "
        "Cite the exact source filename and page number inline like [filename, Page X]. "
        "If the documents do not contain the answer, clearly state that it is not found in the uploaded documents."
    )
    user_prompt = (
        f"Local Document Context:\n{context_str}\n\n"
        f"Question: {question}\n\n"
        "Provide a clear answer grounded in the context with source citations."
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


class LocalRAGPipeline:
    """End-to-end local document ingestion, ChromaDB storage, retrieval, and cited QA."""

    def __init__(
        self,
        persist_dir: Path | None = CHROMA_DIR,
        collection_name: str = CHROMA_COLLECTION_NAME,
        embedder: EmbeddingProvider | None = None,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    ) -> None:
        """Initialize the persistent or ephemeral ChromaDB vector store.

        Args:
            persist_dir: Directory for persistent ChromaDB storage, or None for in-memory tests.
            collection_name: Name of the ChromaDB collection.
            embedder: Local embedding provider (auto-detected if omitted).
            chunk_size: Default character length per document chunk.
            chunk_overlap: Overlap characters between adjacent chunks.
        """
        self.persist_dir = persist_dir
        self.collection_name = collection_name
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.embedder = embedder or create_default_embedder()

        chroma_settings = Settings(anonymized_telemetry=False, allow_reset=True)
        if persist_dir is not None:
            persist_dir.mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=str(persist_dir), settings=chroma_settings)
        else:
            self._client = chromadb.EphemeralClient(settings=chroma_settings)

        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    @property
    def embedder_name(self) -> str:
        """Human-readable name of the active local embedding backend."""
        return self.embedder.backend_name

    def ingest_file_bytes(self, filename: str, data: bytes) -> list[DocumentChunk]:
        """Extract, chunk, embed, and upsert an uploaded PDF or TXT file into ChromaDB."""
        pages = extract_pages_from_bytes(filename, data)
        chunks = chunk_pages(pages, chunk_size=self.chunk_size, chunk_overlap=self.chunk_overlap)
        if not chunks:
            return []

        embeddings = self.embedder.embed_texts([c.text for c in chunks])
        self._collection.upsert(
            ids=[c.chunk_id for c in chunks],
            documents=[c.text for c in chunks],
            embeddings=embeddings,
            metadatas=[
                {"source": c.source, "page": c.page, "chunk_index": c.chunk_index}
                for c in chunks
            ],
        )
        return chunks

    def ingest_file_path(self, file_path: Path) -> list[DocumentChunk]:
        """Ingest a local PDF or TXT file from disk into ChromaDB."""
        return self.ingest_file_bytes(file_path.name, file_path.read_bytes())

    def count_chunks(self) -> int:
        """Return total number of chunks currently stored in ChromaDB."""
        return int(self._collection.count())

    def list_indexed_sources(self) -> list[dict[str, Any]]:
        """Return summary statistics (chunk count, pages) for each indexed document."""
        total = self.count_chunks()
        if total == 0:
            return []
        records = self._collection.get(include=["metadatas"])
        metadatas = records.get("metadatas") or []
        summary: dict[str, dict[str, Any]] = {}

        for meta in metadatas:
            if not meta:
                continue
            src = str(meta.get("source", "unknown"))
            page = int(meta.get("page", 1))
            if src not in summary:
                summary[src] = {"source": src, "chunks": 0, "pages": set()}
            summary[src]["chunks"] += 1
            summary[src]["pages"].add(page)

        return [
            {
                "Source File": item["source"],
                "Pages": len(item["pages"]),
                "Chunks": item["chunks"],
            }
            for item in sorted(summary.values(), key=lambda x: x["source"].lower())
        ]

    def preview_chunks(self, limit: int = 15) -> list[DocumentChunk]:
        """Return a preview slice of stored document chunks for inspection in the UI."""
        if self.count_chunks() == 0:
            return []
        records = self._collection.get(limit=limit, include=["documents", "metadatas"])
        ids = records.get("ids") or []
        docs = records.get("documents") or []
        metas = records.get("metadatas") or []

        preview: list[DocumentChunk] = []
        for cid, doc, meta in zip(ids, docs, metas):
            m = meta or {}
            preview.append(
                DocumentChunk(
                    chunk_id=str(cid),
                    source=str(m.get("source", "unknown")),
                    page=int(m.get("page", 1)),
                    chunk_index=int(m.get("chunk_index", 0)),
                    text=str(doc),
                )
            )
        return preview

    def clear_index(self) -> None:
        """Delete all indexed documents from the local ChromaDB collection."""
        self._client.delete_collection(name=self.collection_name)
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def retrieve(self, query: str, top_k: int = DEFAULT_TOP_K) -> list[RetrievedChunk]:
        """Retrieve the top-k most semantically relevant local document chunks."""
        total = self.count_chunks()
        if total == 0 or not query.strip():
            return []

        n_results = min(max(1, top_k), total)
        query_vec = self.embedder.embed_texts([query])[0]
        res = self._collection.query(
            query_embeddings=[query_vec],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )

        ids = (res.get("ids") or [[]])[0]
        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]

        retrieved: list[RetrievedChunk] = []
        for cid, doc, meta, dist in zip(ids, docs, metas, dists):
            m = meta or {}
            # Cosine distance in ChromaDB is in [0, 2]; convert to similarity score in [0, 1]
            similarity = max(0.0, min(1.0, 1.0 - float(dist)))
            retrieved.append(
                RetrievedChunk(
                    chunk_id=str(cid),
                    source=str(m.get("source", "unknown")),
                    page=int(m.get("page", 1)),
                    text=str(doc),
                    score=round(similarity, 3),
                )
            )
        return retrieved

    @staticmethod
    def extract_citations(retrieved: list[RetrievedChunk]) -> list[Citation]:
        """Deduplicate retrieved chunks into clean source/page citations."""
        seen: set[tuple[str, int]] = set()
        citations: list[Citation] = []
        for chunk in retrieved:
            key = (chunk.source, chunk.page)
            if key in seen:
                continue
            seen.add(key)
            snippet = chunk.text[:180].replace("\n", " ").strip()
            if len(chunk.text) > 180:
                snippet += "..."
            citations.append(
                Citation(
                    source=chunk.source,
                    page=chunk.page,
                    snippet=snippet,
                    score=chunk.score,
                )
            )
        return citations

    def answer_question(
        self,
        question: str,
        model: str,
        llm_client: OllamaClient,
        top_k: int = DEFAULT_TOP_K,
        language: str = "English",
    ) -> RagAnswer:
        """Retrieve relevant local chunks and generate a cited answer via local Ollama."""
        retrieved = self.retrieve(question, top_k=top_k)
        citations = self.extract_citations(retrieved)
        messages = build_rag_messages(question, retrieved, language=language)
        metrics = llm_client.chat_with_metrics(model=model, messages=messages, temperature=0.2, num_predict=512)
        return RagAnswer(
            question=question,
            answer=metrics.text,
            citations=citations,
            retrieved_chunks=retrieved,
            metrics=metrics,
        )

    def stream_answer_question(
        self,
        question: str,
        model: str,
        llm_client: OllamaClient,
        top_k: int = DEFAULT_TOP_K,
        language: str = "English",
    ) -> tuple[list[Citation], list[RetrievedChunk], Iterator[StreamEvent]]:
        """Retrieve chunks immediately and return citations plus a live token stream."""
        retrieved = self.retrieve(question, top_k=top_k)
        citations = self.extract_citations(retrieved)
        messages = build_rag_messages(question, retrieved, language=language)
        stream = llm_client.stream_chat(model=model, messages=messages, temperature=0.2, num_predict=512)
        return citations, retrieved, stream

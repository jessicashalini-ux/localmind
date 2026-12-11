"""Pytest suite for LocalMind RAG chunking, document ingestion, retrieval, and cited QA."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from llm_client import CompletionMetrics
from rag import (
    HashFallbackEmbedder,
    LocalRAGPipeline,
    PageContent,
    build_rag_messages,
    chunk_pages,
    chunk_text,
    extract_pages_from_bytes,
)


def test_chunk_text_creates_overlapping_chunks_within_bounds() -> None:
    """Chunking should produce overlapping segments and preserve full content."""
    sample = " ".join([f"Sentence number {i} explains local quantization." for i in range(40)])
    chunks = chunk_text(sample, chunk_size=220, chunk_overlap=40)

    assert len(chunks) >= 4
    assert all(len(c) <= 220 for c in chunks)
    # Check overlap continuity between chunk 0 and chunk 1
    tail_words = chunks[0].split()[-3:]
    assert any(word in chunks[1] for word in tail_words)


def test_chunk_text_validates_invalid_arguments() -> None:
    """Invalid chunk_size or chunk_overlap >= chunk_size should raise ValueError."""
    with pytest.raises(ValueError):
        chunk_text("hello", chunk_size=0, chunk_overlap=0)
    with pytest.raises(ValueError):
        chunk_text("hello", chunk_size=100, chunk_overlap=100)


def test_chunk_pages_preserves_filename_and_page_metadata() -> None:
    """Each generated DocumentChunk should retain source filename and page number."""
    pages = [
        PageContent(source="clinic_policy.pdf", page=1, text="Page one discusses local HIPAA compliance."),
        PageContent(source="clinic_policy.pdf", page=2, text="Page two sets a 7-year retention schedule."),
    ]
    chunks = chunk_pages(pages, chunk_size=500, chunk_overlap=50)

    assert len(chunks) == 2
    assert chunks[0].source == "clinic_policy.pdf"
    assert chunks[0].page == 1
    assert chunks[1].page == 2


def test_extract_pages_rejects_unsupported_extensions() -> None:
    """Uploading non-PDF/TXT extensions should raise a clear ValueError."""
    with pytest.raises(ValueError, match="Unsupported file type"):
        extract_pages_from_bytes("archive.zip", b"PK\x03\x04")


def test_rag_pipeline_ingests_retrieves_and_cites_with_mocked_ollama() -> None:
    """End-to-end local ChromaDB ingestion, semantic retrieval, and cited QA."""
    pipeline = LocalRAGPipeline(
        persist_dir=None,
        collection_name="test_rag_collection",
        embedder=HashFallbackEmbedder(dim=256),
        chunk_size=300,
        chunk_overlap=40,
    )

    doc1 = (
        b"Q4_K_M quantization uses 4.85 bits per weight and shrinks an 8B model from 16 GB to 4.9 GB.\n"
        b"Local inference keeps medical records strictly on localhost without cloud APIs."
    )
    doc2 = (
        b"Solar panel maintenance schedule: inspect inverters every 6 months and clean panels quarterly."
    )

    added1 = pipeline.ingest_file_bytes("quant_guide.txt", doc1)
    added2 = pipeline.ingest_file_bytes("solar_notes.txt", doc2)
    assert len(added1) >= 1 and len(added2) >= 1
    assert pipeline.count_chunks() == len(added1) + len(added2)

    retrieved = pipeline.retrieve("How much memory does Q4_K_M quantization use for an 8B model?", top_k=2)
    assert len(retrieved) >= 1
    assert retrieved[0].source == "quant_guide.txt"
    assert retrieved[0].page == 1

    # Verify RAG answer with mocked Ollama client
    mock_client = MagicMock()
    mock_client.chat_with_metrics.return_value = CompletionMetrics(
        text="Q4_K_M shrinks an 8B model to 4.9 GB [quant_guide.txt, Page 1].",
        model="llama3.2:3b",
        ttft_sec=0.18,
        total_sec=0.85,
        tokens_generated=18,
        tokens_per_sec=26.8,
    )

    result = pipeline.answer_question(
        question="How small is an 8B model with Q4_K_M?",
        model="llama3.2:3b",
        llm_client=mock_client,
        top_k=2,
    )
    assert "4.9 GB" in result.answer
    assert any(c.source == "quant_guide.txt" and c.page == 1 for c in result.citations)
    mock_client.chat_with_metrics.assert_called_once()


def test_bundled_sample_pdf_and_txt_ingest_and_cite_exact_page() -> None:
    """Bundled sample PDF (2 pages) and TXT should ingest cleanly and retrieve exact PDF page citations."""
    from config import DATA_DIR

    pipeline = LocalRAGPipeline(
        persist_dir=None,
        collection_name="test_bundled_samples",
        embedder=HashFallbackEmbedder(dim=384),
    )
    txt_chunks = pipeline.ingest_file_path(DATA_DIR / "local_llm_handbook.txt")
    pdf_chunks = pipeline.ingest_file_path(DATA_DIR / "clinic_privacy_policy.pdf")

    assert len(txt_chunks) >= 2
    assert len(pdf_chunks) >= 2
    assert {c.page for c in pdf_chunks} == {1, 2}

    retrieved = pipeline.retrieve("How long are medical compliance archives retained and what extension?", top_k=2)
    assert len(retrieved) >= 1
    assert any(r.source == "clinic_privacy_policy.pdf" and r.page == 2 for r in retrieved)


def test_build_rag_messages_supports_tamil_language_preset() -> None:
    """Tamil language preset should inject Tamil guidance and source citations into prompt."""
    pipeline = LocalRAGPipeline(
        persist_dir=None,
        collection_name="test_tamil_collection",
        embedder=HashFallbackEmbedder(dim=128),
    )
    pipeline.ingest_file_bytes("handbook.txt", "Local LLM keeps data offline and private.".encode("utf-8"))
    retrieved = pipeline.retrieve("private offline", top_k=1)

    messages = build_rag_messages("தனியார் AI நன்மை என்ன?", retrieved, language="Tamil (தமிழ்)")
    assert "தமிழ்" in messages[0]["content"]
    assert "[Source 1: handbook.txt, Page 1]" in messages[1]["content"]

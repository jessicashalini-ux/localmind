"""Central configuration, model catalog, defaults, and filesystem paths for LocalMind.

All paths are resolved relative to the project root so the application runs
predictably from any working directory without cloud keys or external telemetry.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# Disable third-party telemetry globally before importing ChromaDB / HF / Streamlit
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
os.environ.setdefault("CHROMA_TELEMETRY_IMPL", "none")
os.environ.setdefault("DO_NOT_TRACK", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

# Base directories
BASE_DIR: Path = Path(__file__).resolve().parent
DATA_DIR: Path = BASE_DIR / "data"
RESULTS_DIR: Path = BASE_DIR / "results"
CHROMA_DIR: Path = BASE_DIR / ".chroma_db"
BENCHMARK_PROMPTS_PATH: Path = DATA_DIR / "benchmark_prompts.json"
BENCHMARK_RESULTS_CSV: Path = RESULTS_DIR / "benchmark_results.csv"

# Ollama defaults (strictly local loopback)
OLLAMA_HOST: str = os.environ.get("LOCALMIND_OLLAMA_HOST", "http://127.0.0.1:11434")
OLLAMA_TIMEOUT_SEC: float = 5.0

# RAG defaults
EMBEDDING_MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"
CHROMA_COLLECTION_NAME: str = "localmind_documents"
DEFAULT_CHUNK_SIZE: int = 600
DEFAULT_CHUNK_OVERLAP: int = 100
DEFAULT_TOP_K: int = 4

# Language presets (English & Tamil support)
LANGUAGE_PRESETS: dict[str, str] = {
    "English": (
        "You are LocalMind, a private offline AI assistant running locally on the user's machine. "
        "Provide clear, accurate, and concise answers in English."
    ),
    "Tamil (தமிழ்)": (
        "You are LocalMind, a private offline AI assistant running locally on the user's machine. "
        "Respond naturally and clearly in Tamil (தமிழ்). Keep technical terms easy to understand."
    ),
    "Bilingual (English + தமிழ்)": (
        "You are LocalMind, a private offline AI assistant running locally on the user's machine. "
        "Match the user's language (English or Tamil / தமிழ்), and provide bilingual explanations when helpful."
    ),
}


@dataclass(frozen=True)
class ModelSpec:
    """Metadata describing a local Ollama model and its quantization footprint."""

    name: str
    ollama_tag: str
    family: str
    params_b: float
    quantization: str
    approx_ram_gb: float
    min_vram_gb: float
    quality_tier: str
    notes: str


# Curated catalog covering Q4, Q5, and Q8 quantization options across consumer hardware
MODEL_CATALOG: tuple[ModelSpec, ...] = (
    ModelSpec(
        name="Gemma 2 2B (Q4_K_M)",
        ollama_tag="gemma2:2b",
        family="Gemma 2",
        params_b=2.6,
        quantization="Q4_K_M (4-bit)",
        approx_ram_gb=2.4,
        min_vram_gb=2.5,
        quality_tier="Basic",
        notes="Ultra-lightweight model ideal for 4-8 GB RAM laptops and fast CPU inference.",
    ),
    ModelSpec(
        name="Llama 3.2 3B (Q4_K_M)",
        ollama_tag="llama3.2:3b",
        family="Llama 3.2",
        params_b=3.2,
        quantization="Q4_K_M (4-bit)",
        approx_ram_gb=3.2,
        min_vram_gb=3.5,
        quality_tier="Good",
        notes="Balanced everyday offline assistant for 8-16 GB RAM laptops; fast on CPU or entry GPUs.",
    ),
    ModelSpec(
        name="Qwen 2.5 3B (Q4_K_M)",
        ollama_tag="qwen2.5:3b",
        family="Qwen 2.5",
        params_b=3.1,
        quantization="Q4_K_M (4-bit)",
        approx_ram_gb=3.1,
        min_vram_gb=3.5,
        quality_tier="Good (Multilingual)",
        notes="Strong multilingual support (including Tamil & English) and structured JSON output.",
    ),
    ModelSpec(
        name="Phi-3 Mini 3.8B (Q4_K_M)",
        ollama_tag="phi3:mini",
        family="Phi-3",
        params_b=3.8,
        quantization="Q4_K_M (4-bit)",
        approx_ram_gb=3.8,
        min_vram_gb=4.0,
        quality_tier="Good (Reasoning)",
        notes="Compact reasoning and document summarization model for 8-16 GB systems.",
    ),
    ModelSpec(
        name="Llama 3.2 3B (Q8_0)",
        ollama_tag="llama3.2:3b-instruct-q8_0",
        family="Llama 3.2",
        params_b=3.2,
        quantization="Q8_0 (8-bit)",
        approx_ram_gb=4.6,
        min_vram_gb=4.8,
        quality_tier="High Precision 3B",
        notes="Near-lossless 8-bit quantization of Llama 3.2 3B for benchmark comparisons vs Q4.",
    ),
    ModelSpec(
        name="Qwen 2.5 7B (Q4_K_M)",
        ollama_tag="qwen2.5:7b",
        family="Qwen 2.5",
        params_b=7.6,
        quantization="Q4_K_M (4-bit)",
        approx_ram_gb=6.4,
        min_vram_gb=6.5,
        quality_tier="Strong (Multilingual)",
        notes="Excellent RAG grounding, coding, and Tamil/English understanding on 16 GB RAM or 8 GB VRAM.",
    ),
    ModelSpec(
        name="Llama 3.1 8B (Q4_K_M)",
        ollama_tag="llama3.1:8b",
        family="Llama 3.1",
        params_b=8.0,
        quantization="Q4_K_M (4-bit)",
        approx_ram_gb=6.8,
        min_vram_gb=7.0,
        quality_tier="Strong",
        notes="Industry standard 8B 4-bit model; great balance of speed and quality on 8 GB+ GPUs or 16 GB RAM.",
    ),
    ModelSpec(
        name="Llama 3.1 8B (Q5_K_M)",
        ollama_tag="llama3.1:8b-instruct-q5_K_M",
        family="Llama 3.1",
        params_b=8.0,
        quantization="Q5_K_M (5-bit)",
        approx_ram_gb=7.8,
        min_vram_gb=8.0,
        quality_tier="Very Strong",
        notes="5-bit K-quant offering tighter perplexity than Q4_K_M when 12+ GB VRAM or 16+ GB RAM is available.",
    ),
    ModelSpec(
        name="Llama 3.1 8B (Q8_0)",
        ollama_tag="llama3.1:8b-instruct-q8_0",
        family="Llama 3.1",
        params_b=8.0,
        quantization="Q8_0 (8-bit)",
        approx_ram_gb=10.5,
        min_vram_gb=11.0,
        quality_tier="Near-Lossless 8B",
        notes="8-bit precision with negligible quality loss vs FP16; ideal for 12-16 GB VRAM or 24+ GB RAM.",
    ),
    ModelSpec(
        name="Qwen 2.5 14B (Q4_K_M)",
        ollama_tag="qwen2.5:14b",
        family="Qwen 2.5",
        params_b=14.7,
        quantization="Q4_K_M (4-bit)",
        approx_ram_gb=11.5,
        min_vram_gb=12.0,
        quality_tier="Advanced",
        notes="High-capability local reasoning model for 16 GB VRAM GPUs or 32 GB RAM workstations.",
    ),
    ModelSpec(
        name="DeepSeek-R1 32B (Q4_K_M)",
        ollama_tag="deepseek-r1:32b",
        family="DeepSeek-R1",
        params_b=32.5,
        quantization="Q4_K_M (4-bit)",
        approx_ram_gb=23.0,
        min_vram_gb=24.0,
        quality_tier="Workstation Frontier",
        notes="Heavy local reasoning model requiring a 24 GB GPU (RTX 3090/4090) or 32-64 GB unified memory.",
    ),
)

DEFAULT_BENCHMARK_MODELS: list[str] = [
    "gemma2:2b",
    "llama3.2:3b",
    "llama3.2:3b-instruct-q8_0",
]


def ensure_directories() -> None:
    """Create required runtime directories (data, results, chroma db) if missing."""
    for directory in (DATA_DIR, RESULTS_DIR, CHROMA_DIR):
        directory.mkdir(parents=True, exist_ok=True)

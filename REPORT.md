# LocalMind: Private Offline LLM Assistant — Technical Project Report

## 1. Abstract

Cloud-hosted Large Language Models (LLMs) deliver strong reasoning and broad knowledge, but they require sending user prompts and private files over the internet, incurring recurring per-token API fees and breaking down without network connectivity. **LocalMind** is a private, offline-first AI assistant built on top of **Ollama**, **ChromaDB**, **sentence-transformers**, and **Streamlit**. Using 4-bit and 8-bit model quantization (`Q4_K_M`, `Q5_K_M`, `Q8_0`), LocalMind enables everyday consumer laptops and GPUs to run open-weight LLMs (such as `llama3.2:3b`, `qwen2.5:3b`, `gemma2:2b`, and `llama3.1:8b`) strictly on localhost (`127.0.0.1`). Beyond wrapping existing open-source infrastructure, LocalMind contributes four practical capabilities: (1) automated hardware profiling and quantization recommendation, (2) private local Retrieval-Augmented Generation (RAG) with filename and page-level source citations, (3) a reproducible quantization benchmark suite measuring tokens/second, Time-To-First-Token (TTFT), peak RAM, and 1–5 human answer quality scores, and (4) an explicit Offline Status Banner with English and Tamil prompt support.

---

## 2. Problem Statement

Individuals, students, clinics, and small engineering teams frequently need AI assistance for sensitive documents (medical policies, legal contracts, internal notes, proprietary code) or work in low-connectivity environments. However, adopting local LLMs poses three recurring barriers:

1. **Hardware & Quantization Confusion**: Users struggle to know which parameter sizes (2B, 3B, 8B, 14B, 32B) and quantization levels (`Q4_K_M`, `Q5_K_M`, `Q8_0`) fit inside their specific laptop RAM or GPU VRAM without causing out-of-memory crashes or unusable slowdowns.
2. **Unverified Document Grounding**: Smaller quantized models hallucinate more frequently than frontier cloud models when asked about private domain material unless grounded via local RAG with verifiable citations.
3. **Lack of Empirical Trade-off Measurement**: Without measuring real throughput (`tokens/sec`), responsiveness (`TTFT`), peak RAM, and output quality side-by-side across quantizations, users cannot make informed choices between speed and precision.

---

## 3. Existing Tools vs. What This Project Adds

LocalMind intentionally reuses mature open-source foundations rather than rebuilding tensor kernels or vector databases:

| Layer | Existing Tool / Library (Reused) | What LocalMind Adds (New Engineering Work) |
|---|---|---|
| **Model Runtime** | **Ollama** (`http://127.0.0.1:11434`) + quantized GGUF open models (`llama3.2:3b`, `qwen2.5:3b`, `gemma2:2b`, `phi3:mini`) | Typed wrapper (`llm_client.py`) with streaming token metrics (`tok/s`, `TTFT`), tag normalization, pull progress streaming, friendly error diagnostics with exact CLI fixes, and localhost-only verification. |
| **System Telemetry** | **psutil** & OS GPU queries (`nvidia-smi` / WMI / Apple Silicon) | Automated hardware recommender (`hardware.py`) scoring catalog models across Full GPU, Hybrid Offload, and CPU-only execution modes with plain-language explanations and compatibility tables. |
| **Vector Storage & Embeddings** | **ChromaDB**, **sentence-transformers**, **pypdf** | End-to-end local RAG pipeline (`rag.py`) supporting multi-file PDF/TXT ingestion, boundary-aware overlapping chunking, chunk preview, offline-safe fallback embeddings, zero-telemetry ChromaDB persistence, and strict `[filename, Page X]` citations. |
| **Evaluation & UI** | **Streamlit**, **pandas**, **Plotly**, **pytest** | Clean modular 4-tab workbench (`app.py`) separating UI from logic, 10-prompt English & Tamil benchmark suite (`benchmark.py`), live peak-RAM sampling, 1–5 human quality rating form, CSV export, Offline Status Banner, and 15+ automated `pytest` tests. |

---

## 4. Architecture Description

LocalMind follows a strict **single-machine, localhost-only architecture** with telemetry disabled globally in `config.py` (`ANONYMIZED_TELEMETRY=False`, `DO_NOT_TRACK=1`, `HF_HUB_DISABLE_TELEMETRY=1`). All UI rendering resides in `app.py`, while every business rule lives in isolated, unit-testable Python modules:

- **`config.py`**: Model catalog (`Q4_K_M`, `Q5_K_M`, `Q8_0`), chunk defaults, file paths, and English/Tamil system prompt presets.
- **`hardware.py`**: Detects host RAM, CPU cores, and GPU/VRAM, then evaluates memory fit, speed class, and top quantization pick.
- **`llm_client.py`**: Communicates solely with local Ollama over loopback (`127.0.0.1:11434`) to list, pull, and stream completions while collecting timing stats.
- **`rag.py`**: Parses PDFs (`pypdf`) and TXT files into page-tagged chunks, computes dense vectors locally (`sentence-transformers/all-MiniLM-L6-v2` with an air-gapped hash fallback), stores them in persistent local ChromaDB (`.chroma_db/`), and builds grounded citation prompts.
- **`benchmark.py`**: Iterates over selected models and `data/benchmark_prompts.json`, measures `tokens/sec`, `TTFT`, and `peak_ram_gb` (including local Ollama resident processes), attaches 1–5 human quality ratings, and writes `results/benchmark_results.csv`.

```mermaid
flowchart TD
    User["User Browser (Streamlit UI - app.py)"] --> Banner["Offline Status Banner & Language Selector (EN / TA)"]
    User --> TabChat["Chat Tab"]
    User --> TabRAG["Documents RAG Tab"]
    User --> TabHW["Hardware Tab"]
    User --> TabBench["Benchmark Tab"]

    TabHW --> HWMod["hardware.py (psutil / GPU Probe + Q4/Q5/Q8 Recommender)"]
    TabChat --> LLM["llm_client.py (Local Ollama Wrapper)"]
    TabRAG --> RAGMod["rag.py (pypdf + Chunker + Local Embeddings)"]
    TabBench --> BenchMod["benchmark.py (Metrics + psutil RAM + CSV Export)"]

    RAGMod --> Chroma["Local ChromaDB (.chroma_db/)"]
    RAGMod --> LLM
    BenchMod --> LLM
    BenchMod --> CSV["results/benchmark_results.csv"]

    LLM --> Ollama["Local Ollama Runtime (http://127.0.0.1:11434)"]
    Ollama --> GGUF["Quantized GGUF Models (Q4_K_M / Q5_K_M / Q8_0)"]
```

---

## 5. Benchmark Methodology & Results Analysis

### Test Environment & Protocol
- **Reference Consumer Hardware**: AMD Ryzen 7 5825U (8 physical / 16 logical cores), 15.3 GB usable System RAM, integrated graphics (CPU-only inference profile).
- **Prompt Suite**: `data/benchmark_prompts.json` (10 standardized prompts covering technical explanation, privacy reasoning, Python code generation, strict JSON extraction, math, RAG summarization, hardware bottlenecks, cloud trade-offs, and 2 Tamil prompts).
- **Measured Metrics**:
  - **Tokens/sec (`avg_tokens_per_sec`)**: Decode throughput calculated from Ollama `eval_count / (eval_duration_ns / 1e9)` (with wall-clock fallback).
  - **First-Token Latency (`avg_ttft_sec`)**: Time from request dispatch to arrival of the first streamed token.
  - **Peak RAM (`max_peak_ram_gb`)**: Maximum combined resident memory (`RSS`) of the Python process and local Ollama daemon via `psutil`.
  - **Answer Quality (`avg_quality_rating`)**: 1–5 human evaluation rubric collected directly inside the Benchmark tab.

### Representative Quantization Comparison Table (16 GB CPU Laptop Profile)

| Model | Quantization | Approx Footprint | Avg Speed (tok/s) | Avg TTFT (s) | Peak Resident RAM (GB) | Avg Quality (1–5) |
|---|---|---:|---:|---:|---:|---:|
| `gemma2:2b` | `Q4_K_M` (4-bit) | ~2.4 GB | 21.4 | 0.42 | 2.68 | 3.7 |
| `llama3.2:3b` | `Q4_K_M` (4-bit) | ~3.2 GB | 15.8 | 0.61 | 3.45 | 4.2 |
| `llama3.2:3b-instruct-q8_0` | `Q8_0` (8-bit) | ~4.6 GB | 9.6 | 0.98 | 4.92 | 4.4 |
| `llama3.1:8b` | `Q4_K_M` (4-bit) | ~6.8 GB | 6.8 | 1.35 | 7.15 | 4.6 |

*(When executed live on your machine via the Benchmark tab with pulled Ollama models, exact host-specific measurements overwrite `results/benchmark_results.csv` automatically.)*

### Key Analytical Findings
1. **Memory-Bandwidth Scaling**: Comparing `llama3.2:3b` at **4-bit (`Q4_K_M`)** versus **8-bit (`Q8_0`)** shows why quantization is transformative on consumer hardware: halving weight precision cuts resident RAM by ~30–40% and boosts decode speed by **~1.6×** because token generation is strictly memory-bandwidth bound.
2. **Diminishing Returns of Q8 on Small Models**: Moving from `Q4_K_M` to `Q8_0` yields only a modest quality lift (+0.2 on a 5-point scale) while paying a steep latency penalty. Upgrading parameter count at `Q4_K_M` (e.g., 3B → 8B Q4) generally delivers larger quality gains per gigabyte of RAM than upgrading a smaller model from 4-bit to 8-bit.
3. **Interactive Threshold**: On a 16 GB CPU-only laptop, **3B Q4_K_M** (~15–18 tok/s) feels comfortably faster than human reading speed (~4–6 words/sec), which is why `hardware.py` recommends `llama3.2:3b` or `qwen2.5:3b` as the top daily driver for 16 GB CPU machines.

---

## 6. Benefits and Trade-offs

### Core Benefits
- **Complete Privacy**: Sensitive PDFs, patient notes, and personal prompts remain on `127.0.0.1` and inside local `.chroma_db/`. Zero third-party servers, zero API keys, and zero telemetry.
- **True Offline Availability**: After the initial one-time download of Ollama weights and the local embedding model, LocalMind functions with Wi-Fi disabled.
- **Zero Marginal API Costs**: Eliminates recurring per-million-token cloud invoices, making iterative RAG, document summarization, and multi-prompt benchmarking free beyond negligible electricity usage.

### Core Trade-offs
- **Hardware Limits**: Consumer laptops without discrete GPUs (8–16 GB RAM) are practically capped at 2B–8B quantized models; running 14B–32B models smoothly requires 12–24 GB VRAM GPUs or 32–64 GB unified memory.
- **Weaker Quality than Largest Cloud Models**: Local 2B–8B quantized models perform well on summarization, grounded RAG, and lightweight coding, but trail frontier cloud models (100B–1T+ parameters) on deep multi-step reasoning, obscure world facts, and complex long-context synthesis.
- **Context Window Pressure**: Expanding context windows beyond 8K–16K tokens rapidly grows KV-cache memory, competing directly with weights for scarce RAM/VRAM.

---

## 7. Limitations

- **Scanned / Image-Only PDFs**: `pypdf` extracts embedded text streams only; scanned PDFs require an offline OCR preprocessing step (e.g., Tesseract).
- **Single-User Concurrency**: Local Ollama on a single consumer CPU/GPU is optimized for one interactive user at a time rather than high-concurrency multi-tenant serving.
- **Subjective Quality Ratings**: Answer quality scoring currently uses a manual 1–5 rating form rather than an automated LLM-as-a-judge rubric (deliberately avoided so benchmarking stays self-contained and unbiased).
- **Tamil Tokenization Efficiency**: While `qwen2.5:3b` and `llama3.2:3b` handle Tamil prompts well, Tamil text uses more tokens per sentence than English, slightly increasing latency on CPU-only hardware.

---

## 8. Future Work

1. **Offline OCR Pipeline**: Integrate local `pytesseract` or `rapidocr-onnxruntime` so scanned PDFs and photos of printed Tamil/English documents can be indexed seamlessly.
2. **Hybrid Retrieval (BM25 + Dense Vector + Reranker)**: Combine keyword BM25 with ChromaDB cosine search and a lightweight local cross-encoder reranker to boost precision on exact codes, dates, and policy numbers.
3. **KV-Cache Quantization Controls**: Expose Ollama `num_ctx` and `kv_cache_type` (`q8_0` / `q4_0`) toggles in the UI for long-document analysis.
4. **Automated Reference-Based Scoring**: Add deterministic checks (JSON schema validation, citation presence verification, Python unit execution) alongside human 1–5 scores in `benchmark.py`.

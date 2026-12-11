# LocalMind: Private Offline LLM Assistant

**LocalMind** is a 100% local, zero-cloud, zero-telemetry AI assistant built on top of **Ollama**, **ChromaDB**, **sentence-transformers**, and **Streamlit**. Once your quantized models and local embedding weights are downloaded, you can disconnect from the internet and chat, query private PDF/TXT documents with citations, inspect your hardware fit, and benchmark quantization levels completely offline.

---

## Features

- **Offline Status Banner**: Verifies localhost-only inference (`127.0.0.1:11434`), zero API keys, and disabled telemetry.
- **Hardware Detector & Quantization Recommender (`hardware.py`)**: Detects system RAM, CPU cores, and GPU/VRAM (`psutil` + `nvidia-smi` / WMI / Apple Silicon) and recommends the best model and quantization tier (`Q4_K_M`, `Q5_K_M`, `Q8_0`) with plain-language reasoning.
- **Private Document Chat / Local RAG (`rag.py`)**: Upload multiple PDF/TXT files (or load the 2 bundled sample documents), inspect chunks, store embeddings locally in ChromaDB, and ask questions with exact **filename + page citations**.
- **Quantization Benchmark Suite (`benchmark.py`)**: Run up to 10 standardized English & Tamil prompts across 2–3 models/quantizations, measure **tokens/sec**, **time to first token (TTFT)**, and **peak RAM**, score answer quality (1–5), view Plotly charts, and export `results/benchmark_results.csv`.
- **Tamil & English Support**: Built-in language presets (English, Tamil / தமிழ், and Bilingual) across Chat, RAG, and Benchmark prompts.

---

## Project Structure

```text
localmind/
├── app.py                  # Streamlit UI (4 tabs: Chat, Documents RAG, Hardware, Benchmark)
├── hardware.py             # RAM/CPU/GPU detector + Q4/Q5/Q8 model recommender
├── llm_client.py           # Typed wrapper around local Ollama (stream, list, pull, errors)
├── rag.py                  # PDF/TXT loader, overlapping chunker, local embedder, ChromaDB RAG
├── benchmark.py            # Quantization benchmark runner, psutil peak RAM, CSV export
├── config.py               # Model catalog, chunk size, paths, language presets, telemetry off
├── data/
│   ├── local_llm_handbook.txt       # Sample TXT document (with English + Tamil summary)
│   ├── clinic_privacy_policy.pdf    # Sample 2-page PDF document for page-level RAG citations
│   └── benchmark_prompts.json       # 10 standardized benchmark prompts (8 English + 2 Tamil)
├── results/
│   └── benchmark_results.csv        # Exported benchmark metrics and quality ratings
├── tests/
│   ├── conftest.py
│   ├── test_hardware.py             # Hardware recommendation rules tests
│   ├── test_rag.py                  # Chunking, PDF/TXT extraction, ChromaDB retrieval & citation tests
│   └── test_benchmark.py            # Benchmark metrics, 1-5 ratings, CSV & error message tests
├── requirements.txt
├── README.md
└── REPORT.md
```

---

## Quick Start

### 1. Install Ollama
Download and install Ollama for your operating system from [https://ollama.com](https://ollama.com):
- **Windows**: `winget install Ollama.Ollama` (or run the official Windows installer)
- **macOS**: `brew install ollama`
- **Linux**: `curl -fsSL https://ollama.com/install.sh | sh`

Start the local Ollama server (if not already running in the background):
```bash
ollama serve
```

### 2. Pull Quantized Local Models (One-Time Download)
Pull a compact 4-bit model to start quickly, plus a second/third quantization for benchmarking:
```bash
# Recommended 4-bit (Q4_K_M) starter models for 8-16 GB RAM laptops
ollama pull llama3.2:3b
ollama pull qwen2.5:3b      # Great for Tamil + English prompts
ollama pull gemma2:2b       # Ultra-fast lightweight baseline

# Optional 8-bit (Q8_0) build for Q4 vs Q8 quantization benchmarking
ollama pull llama3.2:3b-instruct-q8_0
```

### 3. Install Python Dependencies (Python 3.10+)
From the `localmind/` directory:
```bash
# Option A: Standard venv + pip
python -m venv .venv
# Windows: .venv\Scripts\activate   |   macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# Option B: Fast install with uv
uv venv .venv --python 3.12
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
```

### 4. Run LocalMind
```bash
streamlit run app.py
```
Open **`http://localhost:8501`** in your browser.

*(Optional: to pre-cache the local `sentence-transformers/all-MiniLM-L6-v2` embedding model once before disconnecting Wi-Fi, click **Load Sample Docs** in the Documents tab while online. Afterwards, LocalMind runs 100% offline.)*

### 5. Run the Automated Test Suite
```bash
pytest -v
```

---

## Screenshots & Interface Walkthrough

| Tab / View | What You See |
|---|---|
| **Top Offline Banner & Sidebar** | Green **OFFLINE VERIFIED** banner confirming `127.0.0.1:11434`, zero API keys, and disabled telemetry; sidebar with Ollama latency, **Language Preset** (English / Tamil / Bilingual), and one-click **Pull Model** progress bar. |
| **💬 Chat Tab** | Real-time streaming responses, model selector, editable system prompt, temperature slider, Clear Chat button, and per-message `tok/s` + `TTFT` telemetry footer. |
| **📄 Documents (RAG) Tab** | Multi-file PDF/TXT uploader, one-click **Load Sample Docs**, indexed sources table, expandable **Chunk Preview**, and **Ask Your Documents** panel returning grounded answers with exact `[filename, Page X]` citations and relevance scores. |
| **🖥️ Hardware Tab** | Live RAM, CPU cores, and GPU/VRAM metrics, plain-language top quantization recommendation card, full compatibility table (`Fits: Yes/No`), and Plotly memory-vs-budget bar chart. |
| **⚡ Benchmark Tab** | Multi-model & prompt selector (`benchmark_prompts.json`), live progress bar, summary comparison table, 3 Plotly charts (`Tokens/sec`, `TTFT`, `Peak RAM`), 1–5 Answer Quality Rating form, and **Export Benchmark Results CSV** button. |

*(To attach your own screenshots for a submission, save captures of each tab into `docs/screenshots/` and link them here.)*

---

## Troubleshooting

| Issue | Cause | Fix |
|---|---|---|
| **Ollama Offline warning in UI** | Local Ollama daemon is not running on port `11434`. | Launch the Ollama app or run `ollama serve` in a terminal, then click **Refresh Ollama Status**. |
| **Model not found (404)** | The selected model tag has not been pulled yet. | Run `ollama pull llama3.2:3b` (or the exact tag shown in the UI error message), or use the sidebar **Pull Model** button. |
| **Slow CPU generation (<5 tok/s)** | Model is too large for system RAM or spills out of GPU VRAM. | Open the **Hardware** tab and switch to the recommended `Q4_K_M` model (e.g., `gemma2:2b` or `llama3.2:3b`). |
| **Offline before downloading MiniLM embeddings** | `all-MiniLM-L6-v2` wasn't cached prior to going offline. | LocalMind automatically falls back to its built-in deterministic local hash embedder so RAG still works offline; reconnect once and re-run to cache `all-MiniLM-L6-v2` permanently. |
| **ChromaDB telemetry / cloud privacy concerns** | Default third-party library telemetry. | `config.py` explicitly sets `ANONYMIZED_TELEMETRY=False`, `CHROMA_TELEMETRY_IMPL=none`, `DO_NOT_TRACK=1`, and `HF_HUB_DISABLE_TELEMETRY=1`. |

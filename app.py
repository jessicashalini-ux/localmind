"""LocalMind: Private Offline LLM Assistant (Streamlit UI).

All core logic lives in hardware.py, llm_client.py, rag.py, benchmark.py, and config.py.
This module focuses strictly on rendering the 4-tab Streamlit interface:
  1. Chat
  2. Documents (RAG)
  3. Hardware
  4. Benchmark
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Iterator

import pandas as pd
import plotly.express as px
import streamlit as st

from benchmark import (
    BenchmarkRecord,
    apply_quality_ratings,
    export_csv_bytes,
    load_benchmark_prompts,
    load_results_csv,
    records_to_dataframe,
    run_benchmark_suite,
    save_results_csv,
    summarize_benchmark_df,
)
from config import (
    BENCHMARK_RESULTS_CSV,
    DATA_DIR,
    DEFAULT_BENCHMARK_MODELS,
    DEFAULT_TOP_K,
    LANGUAGE_PRESETS,
    MODEL_CATALOG,
    OLLAMA_HOST,
    ensure_directories,
)
from hardware import detect_hardware, recommend_models
from llm_client import OllamaClient, friendly_error_message
from rag import LocalRAGPipeline, SentenceTransformerEmbedder, is_sentence_transformer_cached


st.set_page_config(
    page_title="LocalMind — Private Offline LLM Assistant",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner=False)
def get_ollama_client(host: str = OLLAMA_HOST) -> OllamaClient:
    """Return a cached local OllamaClient instance."""
    return OllamaClient(host=host)


@st.cache_resource(show_spinner="Initializing local vector store & embeddings...")
def get_rag_pipeline() -> LocalRAGPipeline:
    """Return a cached LocalRAGPipeline backed by local ChromaDB."""
    ensure_directories()
    return LocalRAGPipeline()


def init_session_state() -> None:
    """Initialize Streamlit session state keys once per session."""
    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = []
    if "language_preset" not in st.session_state:
        st.session_state.language_preset = "English"
    if "system_prompt" not in st.session_state:
        st.session_state.system_prompt = LANGUAGE_PRESETS["English"]
    if "benchmark_records" not in st.session_state:
        st.session_state.benchmark_records = []
    if "rag_history" not in st.session_state:
        st.session_state.rag_history = []


def render_offline_banner(client: OllamaClient) -> None:
    """Render the top offline verification banner proving zero cloud dependency."""
    offline = client.get_offline_status()
    if offline.ollama_running and offline.installed_model_count > 0:
        st.success(
            f"**OFFLINE VERIFIED** · {offline.summary} "
            f"(Endpoint: `{offline.ollama_host}` | Telemetry Disabled: `{offline.telemetry_disabled}`)",
            icon="🔒",
        )
    elif offline.ollama_running:
        st.info(
            f"**LOCAL-ONLY MODE** · {offline.summary} "
            f"(Endpoint: `{offline.ollama_host}` | Zero API keys)",
            icon="🛡️",
        )
    else:
        st.warning(
            f"**OFFLINE LOCAL-ONLY MODE** · {offline.summary} "
            f"(No cloud calls or API keys are used anywhere in LocalMind.)",
            icon="⚠️",
        )


def render_sidebar(client: OllamaClient) -> tuple[list[str], bool]:
    """Render sidebar with Ollama status, model pull helper, and language selector.

    Returns:
        Tuple of (installed_model_names, is_ollama_online).
    """
    with st.sidebar:
        st.title("🧠 LocalMind")
        st.caption("Private Offline LLM Assistant · Zero Cloud Calls")

        status = client.check_connection()
        if status.online:
            st.success(f"Ollama Online ({status.latency_ms} ms)")
            installed_names = [m.name for m in status.models]
            st.caption(f"Local models found: **{len(installed_names)}**")
        else:
            st.error("Ollama Offline")
            st.code("ollama serve", language="bash")
            installed_names = []

        if st.button("Refresh Ollama Status", width="stretch"):
            st.rerun()

        st.divider()
        st.subheader("Language Support")
        chosen_lang = st.selectbox(
            "Prompt Language Preset",
            options=list(LANGUAGE_PRESETS.keys()),
            index=list(LANGUAGE_PRESETS.keys()).index(st.session_state.language_preset),
        )
        if chosen_lang != st.session_state.language_preset:
            st.session_state.language_preset = chosen_lang
            st.session_state.system_prompt = LANGUAGE_PRESETS[chosen_lang]

        st.divider()
        st.subheader("Download Local Model")
        st.caption("Requires internet once; afterwards disconnect and run 100% offline.")
        pull_tag = st.selectbox(
            "Select Model to Pull",
            options=[m.ollama_tag for m in MODEL_CATALOG],
            index=1,
        )
        if st.button("Pull Model via Ollama", width="stretch", disabled=not status.online):
            progress_bar = st.progress(0.0, text=f"Pulling {pull_tag}...")
            try:
                for update in client.pull_model(pull_tag):
                    total = float(update.get("total") or 0)
                    completed = float(update.get("completed") or 0)
                    msg = str(update.get("status") or "downloading")
                    frac = min(1.0, completed / total) if total > 0 else 0.0
                    progress_bar.progress(frac, text=f"{pull_tag}: {msg}")
                progress_bar.progress(1.0, text=f"Downloaded {pull_tag}!")
                st.success(f"`{pull_tag}` is ready for offline use.")
                st.rerun()
            except Exception as exc:
                st.error(friendly_error_message(exc, model=pull_tag))

        return installed_names, status.online


def render_chat_tab(client: OllamaClient, installed_models: list[str], ollama_online: bool) -> None:
    """Render Tab 1: Streaming local chat with system prompt and clear button."""
    st.subheader("Private Offline Chat")

    col1, col2, col3 = st.columns([2, 1, 1])
    with col1:
        model_options = installed_models if installed_models else [m.ollama_tag for m in MODEL_CATALOG]
        selected_model = st.selectbox("Model", options=model_options, key="chat_model_select")
    with col2:
        temperature = st.slider("Temperature", min_value=0.0, max_value=1.5, value=0.7, step=0.1)
    with col3:
        st.write("")
        st.write("")
        if st.button("Clear Chat", width="stretch"):
            st.session_state.chat_messages = []
            st.rerun()

    st.session_state.system_prompt = st.text_area(
        "System Prompt (English / Tamil supported)",
        value=st.session_state.system_prompt,
        height=72,
    )

    if not ollama_online:
        st.warning("Ollama is not running. Start it with `ollama serve` to chat locally.")
    elif not installed_models:
        st.info(f"No models downloaded yet. Run `ollama pull {selected_model}` or use the sidebar Pull button.")

    # Render history
    for msg in st.session_state.chat_messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("telemetry"):
                st.caption(msg["telemetry"])

    prompt = st.chat_input("Ask anything in English or Tamil (தமிழ்) — stays 100% on your machine...")
    if prompt:
        st.session_state.chat_messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            if not ollama_online:
                err_text = friendly_error_message(ConnectionError("connection refused"), model=selected_model)
                st.error(err_text)
                return

            payload_messages = [{"role": "system", "content": st.session_state.system_prompt}] + [
                {"role": m["role"], "content": m["content"]} for m in st.session_state.chat_messages
            ]

            start_t = time.perf_counter()
            stats: dict[str, float | int | None] = {
                "first_token": None,
                "tokens": 0,
                "eval_count": 0,
                "eval_ns": 0,
            }

            def token_generator() -> Iterator[str]:
                for ev in client.stream_chat(
                    model=selected_model,
                    messages=payload_messages,
                    temperature=temperature,
                ):
                    if ev.token:
                        if stats["first_token"] is None:
                            stats["first_token"] = time.perf_counter()
                        stats["tokens"] = int(stats["tokens"] or 0) + 1
                        yield ev.token
                    if ev.done:
                        stats["eval_count"] = ev.eval_count
                        stats["eval_ns"] = ev.eval_duration_ns

            try:
                full_reply = st.write_stream(token_generator())
                end_t = time.perf_counter()
                ttft = (float(stats["first_token"]) - start_t) if stats["first_token"] else (end_t - start_t)
                tok_count = int(stats["eval_count"] or stats["tokens"] or 0)
                if int(stats["eval_ns"] or 0) > 0 and tok_count > 0:
                    tok_sec = tok_count / (int(stats["eval_ns"]) / 1e9)
                else:
                    tok_sec = tok_count / max(0.01, end_t - start_t - ttft)
                telemetry_str = (
                    f"Model: `{selected_model}` · Speed: **{tok_sec:.1f} tok/s** · "
                    f"TTFT: **{ttft:.2f}s** · Tokens: {tok_count} · 100% Local"
                )
                st.caption(telemetry_str)
                st.session_state.chat_messages.append(
                    {"role": "assistant", "content": str(full_reply), "telemetry": telemetry_str}
                )
            except Exception as exc:
                st.error(friendly_error_message(exc, model=selected_model))


def render_documents_tab(client: OllamaClient, installed_models: list[str], ollama_online: bool) -> None:
    """Render Tab 2: Private local RAG with PDF/TXT upload, chunk preview, and citations."""
    st.subheader("Private Document Chat (Local RAG)")
    rag = get_rag_pipeline()
    st.caption(f"Vector Store: **ChromaDB (Local)** · Embedder: `{rag.embedder_name}` · Zero data leaves your PC")
    if not is_sentence_transformer_cached():
        if st.button("Download sentence-transformers Embedding Model (One-Time Setup)", key="dl_embedder_btn"):
            with st.spinner("Downloading all-MiniLM-L6-v2 to local cache..."):
                try:
                    SentenceTransformerEmbedder(local_files_only=False)
                    get_rag_pipeline.clear()
                    st.success("Embedding model cached locally! You can now run RAG 100% offline.")
                    st.rerun()
                except Exception as exc:
                    st.warning(f"Could not download while offline ({exc}). Continuing with built-in local fallback embedder.")

    left, right = st.columns([1, 1.35], gap="large")

    with left:
        st.markdown("#### 1. Index Local Documents")
        uploaded_files = st.file_uploader(
            "Upload PDF or TXT files",
            type=["pdf", "txt"],
            accept_multiple_files=True,
        )
        btn_col1, btn_col2 = st.columns(2)
        with btn_col1:
            if st.button("Index Uploaded Files", width="stretch", disabled=not uploaded_files):
                total_added = 0
                for uf in uploaded_files or []:
                    try:
                        chunks = rag.ingest_file_bytes(uf.name, uf.getvalue())
                        total_added += len(chunks)
                    except Exception as exc:
                        st.error(f"{uf.name}: {exc}")
                if total_added > 0:
                    st.success(f"Indexed {total_added} local chunks into ChromaDB.")
        with btn_col2:
            if st.button("Load Sample Docs", width="stretch"):
                sample_files = sorted(
                    [p for p in DATA_DIR.iterdir() if p.suffix.lower() in (".pdf", ".txt")]
                )
                total_added = 0
                for sample_path in sample_files:
                    chunks = rag.ingest_file_path(sample_path)
                    total_added += len(chunks)
                st.success(f"Loaded {len(sample_files)} sample document(s) ({total_added} chunks).")

        sources = rag.list_indexed_sources()
        if sources:
            st.dataframe(pd.DataFrame(sources), width="stretch", hide_index=True)
            if st.button("Clear Document Index", width="stretch"):
                rag.clear_index()
                st.session_state.rag_history = []
                st.rerun()
        else:
            st.info("No documents indexed yet. Upload PDF/TXT files or click **Load Sample Docs**.")

        with st.expander(f"Chunk Preview ({rag.count_chunks()} total chunks)"):
            chunks_preview = rag.preview_chunks(limit=12)
            if not chunks_preview:
                st.caption("Index a document to inspect chunks.")
            for ch in chunks_preview:
                st.markdown(f"**{ch.source} · Page {ch.page} · Chunk #{ch.chunk_index}**")
                st.text(ch.text[:350] + ("..." if len(ch.text) > 350 else ""))
                st.divider()

    with right:
        st.markdown("#### 2. Ask Your Documents (With Source Citations)")
        model_options = installed_models if installed_models else [m.ollama_tag for m in MODEL_CATALOG]
        rag_model = st.selectbox("RAG Answer Model", options=model_options, key="rag_model_select")
        top_k = st.slider("Retrieved Chunks (Top-K)", min_value=1, max_value=8, value=DEFAULT_TOP_K)

        question = st.text_input(
            "Ask a question about your indexed documents (English or Tamil):",
            placeholder="e.g., How much memory does Q4_K_M save, or what is the clinic data retention policy?",
        )

        if st.button("Ask Documents", type="primary", disabled=not question.strip()):
            if rag.count_chunks() == 0:
                st.warning("Please upload files or click **Load Sample Docs** first.")
            else:
                citations, retrieved, stream = rag.stream_answer_question(
                    question=question.strip(),
                    model=rag_model,
                    llm_client=client,
                    top_k=top_k,
                    language=st.session_state.language_preset,
                )

                if not ollama_online:
                    st.error(friendly_error_message(ConnectionError("connection refused"), model=rag_model))
                    st.markdown("**Retrieved Local Chunks (works even without Ollama):**")
                    for cit in citations:
                        st.info(f"**{cit.format_label()}** (similarity {cit.score}) — {cit.snippet}")
                else:
                    try:
                        def rag_stream() -> Iterator[str]:
                            for ev in stream:
                                if ev.token:
                                    yield ev.token

                        st.markdown("##### Answer")
                        answer_text = str(st.write_stream(rag_stream()))
                        st.markdown("##### Cited Sources")
                        for cit in citations:
                            st.success(f"**{cit.format_label()}** (relevance: {cit.score}) — _{cit.snippet}_")

                        st.session_state.rag_history.insert(
                            0,
                            {
                                "question": question.strip(),
                                "answer": answer_text,
                                "citations": [c.format_label() for c in citations],
                            },
                        )
                    except Exception as exc:
                        st.error(friendly_error_message(exc, model=rag_model))

        if st.session_state.rag_history:
            with st.expander("Previous Document Q&A"):
                for item in st.session_state.rag_history[:5]:
                    st.markdown(f"**Q:** {item['question']}")
                    st.markdown(item["answer"])
                    st.caption("Sources: " + ", ".join(item["citations"]))
                    st.divider()


def render_hardware_tab() -> None:
    """Render Tab 3: Live hardware detection and quantization model recommender."""
    st.subheader("Hardware Profile & Quantization Recommender")
    hw = detect_hardware()
    best_rec, all_recs = recommend_models(hw)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total RAM", f"{hw.total_ram_gb} GB", f"{hw.available_ram_gb} GB free")
    c2.metric("CPU Cores", f"{hw.cpu_physical_cores} Physical", f"{hw.cpu_logical_cores} Logical")
    c3.metric("GPU VRAM", f"{hw.gpu_vram_gb} GB" if hw.has_discrete_gpu else "CPU Mode", hw.gpu_name[:28])
    c4.metric("Top Quant Pick", best_rec.quantization, best_rec.ollama_tag)

    st.success(
        f"**Recommended Starting Model:** `{best_rec.ollama_tag}` ({best_rec.quantization})\n\n"
        f"{best_rec.reason}\n\n"
        f"Install once with: `ollama pull {best_rec.ollama_tag}`",
        icon="✅",
    )

    table_df = pd.DataFrame([r.to_table_row() for r in all_recs])
    st.markdown("#### Full Model & Quantization Compatibility Table")
    st.dataframe(table_df, width="stretch", hide_index=True)

    fig = px.bar(
        table_df,
        x="Model",
        y="Approx RAM Needed (GB)",
        color="Fits",
        color_discrete_map={"Yes": "#10b981", "No": "#ef4444"},
        title="Estimated Memory Footprint vs. Your Local Hardware",
    )
    fig.add_hline(
        y=hw.gpu_vram_gb if hw.has_discrete_gpu else round(hw.total_ram_gb * 0.78, 1),
        line_dash="dash",
        line_color="#f59e0b",
        annotation_text="GPU VRAM Budget" if hw.has_discrete_gpu else "Safe Usable RAM (~78%)",
    )
    st.plotly_chart(fig, width="stretch")


def render_benchmark_tab(client: OllamaClient, installed_models: list[str], ollama_online: bool) -> None:
    """Render Tab 4: Quantization benchmark runner, Plotly charts, 1-5 rating form, and CSV export."""
    st.subheader("Quantization Benchmark Suite")
    prompts = load_benchmark_prompts()

    candidate_models = list(dict.fromkeys(installed_models + DEFAULT_BENCHMARK_MODELS + [m.ollama_tag for m in MODEL_CATALOG]))
    default_selection = installed_models[:3] if len(installed_models) >= 2 else DEFAULT_BENCHMARK_MODELS[:2]

    selected_models = st.multiselect(
        "Select 2-3 Models / Quantization Levels to Compare",
        options=candidate_models,
        default=[m for m in default_selection if m in candidate_models][:3],
    )

    col_f1, col_f2 = st.columns([1, 2])
    with col_f1:
        lang_filter = st.selectbox("Filter Prompts by Language", ["All", "English", "Tamil"])
    filtered_prompts = [p for p in prompts if lang_filter == "All" or p.language == lang_filter]
    with col_f2:
        selected_prompt_ids = st.multiselect(
            "Benchmark Prompts (from data/benchmark_prompts.json)",
            options=[p.id for p in filtered_prompts],
            default=[p.id for p in filtered_prompts[:3]],
            format_func=lambda pid: next(f"{p.id} ({p.category})" for p in prompts if p.id == pid),
        )

    chosen_prompts = [p for p in prompts if p.id in selected_prompt_ids]

    # Warn cleanly if any selected model is missing from Ollama
    missing = [m for m in selected_models if ollama_online and not client.is_model_installed(m)]
    if not ollama_online:
        st.warning("Ollama is not running. Start Ollama (`ollama serve`) to execute live benchmarks.")
    elif missing:
        cmds = " && ".join(f"ollama pull {m}" for m in missing)
        st.warning(f"Selected model(s) not yet downloaded locally: `{', '.join(missing)}`.\nFix:\n```\n{cmds}\n```")

    run_disabled = (not ollama_online) or (not selected_models) or (not chosen_prompts)
    if st.button("Run Benchmark Suite", type="primary", disabled=run_disabled):
        prog = st.progress(0.0, text="Starting local benchmark...")

        def on_progress(done: int, total: int, model: str, pid: str) -> None:
            prog.progress(done / max(1, total), text=f"Completed {done}/{total}: {model} on {pid}")

        try:
            records = run_benchmark_suite(
                llm_client=client,
                models=selected_models,
                prompts=chosen_prompts,
                progress_callback=on_progress,
            )
            st.session_state.benchmark_records = records
            save_results_csv(records)
            st.success(f"Completed {len(records)} benchmark runs and saved to `{BENCHMARK_RESULTS_CSV.name}`.")
        except Exception as exc:
            st.error(friendly_error_message(exc, model=selected_models[0] if selected_models else None))

    records: list[BenchmarkRecord] = st.session_state.benchmark_records
    if records:
        df = records_to_dataframe(records)
    else:
        df = load_results_csv()

    if df.empty:
        st.info("No benchmark results yet. Select models and click **Run Benchmark Suite** above.")
        return

    summary_df = summarize_benchmark_df(df)
    st.markdown("#### Summary Comparison by Model & Quantization")
    st.dataframe(summary_df, width="stretch", hide_index=True)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.plotly_chart(
            px.bar(summary_df, x="model", y="avg_tokens_per_sec", color="quantization", title="Avg Speed (Tokens/sec ↑)"),
            width="stretch",
        )
    with c2:
        st.plotly_chart(
            px.bar(summary_df, x="model", y="avg_ttft_sec", color="quantization", title="Avg First-Token Latency (sec ↓)"),
            width="stretch",
        )
    with c3:
        st.plotly_chart(
            px.bar(summary_df, x="model", y="max_peak_ram_gb", color="quantization", title="Peak Resident RAM (GB ↓)"),
            width="stretch",
        )

    # Human 1-5 quality rating form for active session records
    if records:
        st.markdown("#### Rate Answer Quality (1 = Poor, 5 = Excellent)")
        with st.form("quality_rating_form"):
            ratings_input: dict[tuple[str, str], int] = {}
            for idx, rec in enumerate(records):
                st.markdown(f"**{rec.model}** (`{rec.quantization}`) — _{rec.prompt_id}: {rec.prompt}_")
                st.text_area(
                    "Model Response",
                    value=rec.response,
                    height=100,
                    disabled=True,
                    key=f"resp_view_{idx}",
                )
                ratings_input[(rec.model, rec.prompt_id)] = st.slider(
                    f"Quality Score (1-5) for {rec.model} on {rec.prompt_id}",
                    min_value=1,
                    max_value=5,
                    value=rec.quality_rating or 4,
                    key=f"rate_{idx}",
                )
                st.divider()
            submitted = st.form_submit_button("Save Quality Ratings to CSV")
            if submitted:
                apply_quality_ratings(records, ratings_input)
                save_results_csv(records)
                st.success(f"Updated quality ratings and saved to `{BENCHMARK_RESULTS_CSV}`.")
                st.rerun()

    st.markdown("#### Detailed Benchmark Table & CSV Export")
    st.dataframe(df, width="stretch", hide_index=True)
    csv_bytes = export_csv_bytes(records) if records else df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Export Benchmark Results CSV",
        data=csv_bytes,
        file_name="benchmark_results.csv",
        mime="text/csv",
    )


def main() -> None:
    """Entry point for the LocalMind Streamlit application."""
    ensure_directories()
    init_session_state()
    client = get_ollama_client()

    installed_models, ollama_online = render_sidebar(client)
    render_offline_banner(client)

    tab_chat, tab_docs, tab_hw, tab_bench = st.tabs(
        ["💬 Chat", "📄 Documents (RAG)", "🖥️ Hardware", "⚡ Benchmark"]
    )
    with tab_chat:
        render_chat_tab(client, installed_models, ollama_online)
    with tab_docs:
        render_documents_tab(client, installed_models, ollama_online)
    with tab_hw:
        render_hardware_tab()
    with tab_bench:
        render_benchmark_tab(client, installed_models, ollama_online)


if __name__ == "__main__":
    main()

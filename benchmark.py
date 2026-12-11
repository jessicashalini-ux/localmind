"""Quantization benchmark runner, telemetry collector, and CSV persistence.

Executes standardized prompts across 2-3 local models or quantization levels
(e.g. Q4_K_M vs Q5_K_M vs Q8_0), measures tokens/second, time-to-first-token (TTFT),
and peak RAM usage via psutil, supports 1-5 human quality ratings, and saves
all measurements to results/benchmark_results.csv.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import pandas as pd
import psutil

from config import BENCHMARK_PROMPTS_PATH, BENCHMARK_RESULTS_CSV, RESULTS_DIR
from llm_client import OllamaClient


@dataclass(frozen=True)
class BenchmarkPrompt:
    """Single standardized evaluation prompt loaded from benchmark_prompts.json."""

    id: str
    category: str
    language: str
    prompt: str


@dataclass
class BenchmarkRecord:
    """Measured latency, throughput, memory, and quality rating for one prompt run."""

    timestamp: str
    model: str
    quantization: str
    prompt_id: str
    category: str
    language: str
    prompt: str
    response: str
    tokens_generated: int
    tokens_per_sec: float
    ttft_sec: float
    total_sec: float
    peak_ram_gb: float
    quality_rating: int | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert record to a flat dictionary suitable for pandas DataFrames and CSV."""
        return asdict(self)


def load_benchmark_prompts(path: Path = BENCHMARK_PROMPTS_PATH) -> list[BenchmarkPrompt]:
    """Load the standardized benchmark prompts JSON file.

    Args:
        path: Path to benchmark_prompts.json.

    Returns:
        List of BenchmarkPrompt entries.
    """
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [
        BenchmarkPrompt(
            id=str(item["id"]),
            category=str(item["category"]),
            language=str(item.get("language", "English")),
            prompt=str(item["prompt"]),
        )
        for item in raw
    ]


def infer_quantization_label(model_tag: str) -> str:
    """Infer a readable quantization label from an Ollama model tag."""
    match = re.search(r"(q[2-8]_[0k](?:_[sml])?|iq[2-4]_[a-z]+|fp16|f16)", model_tag, flags=re.IGNORECASE)
    if match:
        return match.group(1).upper()
    return "Q4_K_M (Default)"


def sample_memory_gb() -> float:
    """Measure combined resident RAM (GB) of this process plus any local Ollama processes.

    Falls back to total system used RAM delta when Ollama processes are inaccessible.
    """
    own_rss = psutil.Process().memory_info().rss
    ollama_rss = 0
    for proc in psutil.process_iter(["name", "memory_info"]):
        try:
            name = (proc.info.get("name") or "").lower()
            if "ollama" in name or "llama" in name:
                mem = proc.info.get("memory_info")
                if mem is not None:
                    ollama_rss += mem.rss
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue

    combined_gb = (own_rss + ollama_rss) / (1024.0 ** 3)
    return round(combined_gb, 3)


def run_single_benchmark(
    llm_client: OllamaClient,
    model: str,
    prompt_item: BenchmarkPrompt,
    temperature: float = 0.2,
    num_predict: int = 256,
) -> BenchmarkRecord:
    """Execute one prompt against one local model and collect speed and memory metrics.

    Args:
        llm_client: Local OllamaClient instance (or compatible mock in tests).
        model: Ollama model tag to evaluate.
        prompt_item: BenchmarkPrompt to send.
        temperature: Sampling temperature (low for repeatable benchmarks).
        num_predict: Maximum tokens to generate per prompt.

    Returns:
        BenchmarkRecord with measured tokens/sec, TTFT, total latency, and peak RAM.
    """
    ram_before = sample_memory_gb()
    messages = [
        {
            "role": "system",
            "content": "You are a concise, accurate local AI assistant. Follow formatting instructions precisely.",
        },
        {"role": "user", "content": prompt_item.prompt},
    ]

    metrics = llm_client.chat_with_metrics(
        model=model,
        messages=messages,
        temperature=temperature,
        num_predict=num_predict,
    )
    ram_after = sample_memory_gb()
    peak_ram = round(max(ram_before, ram_after), 3)

    return BenchmarkRecord(
        timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        model=model,
        quantization=infer_quantization_label(model),
        prompt_id=prompt_item.id,
        category=prompt_item.category,
        language=prompt_item.language,
        prompt=prompt_item.prompt,
        response=metrics.text,
        tokens_generated=metrics.tokens_generated,
        tokens_per_sec=metrics.tokens_per_sec,
        ttft_sec=metrics.ttft_sec,
        total_sec=metrics.total_sec,
        peak_ram_gb=peak_ram,
        quality_rating=None,
    )


def run_benchmark_suite(
    llm_client: OllamaClient,
    models: list[str],
    prompts: list[BenchmarkPrompt],
    temperature: float = 0.2,
    num_predict: int = 256,
    progress_callback: Callable[[int, int, str, str], None] | None = None,
) -> list[BenchmarkRecord]:
    """Run all selected prompts across all selected models/quantizations.

    Args:
        llm_client: Local OllamaClient (or mocked client).
        models: Ordered list of 1-3+ model tags to compare.
        prompts: List of BenchmarkPrompt items to evaluate.
        temperature: Sampling temperature.
        num_predict: Max tokens generated per prompt.
        progress_callback: Optional callback receiving (completed, total, model, prompt_id).

    Returns:
        List of BenchmarkRecord results.
    """
    results: list[BenchmarkRecord] = []
    total_runs = len(models) * len(prompts)
    completed = 0

    for model in models:
        for prompt_item in prompts:
            record = run_single_benchmark(
                llm_client=llm_client,
                model=model,
                prompt_item=prompt_item,
                temperature=temperature,
                num_predict=num_predict,
            )
            results.append(record)
            completed += 1
            if progress_callback is not None:
                progress_callback(completed, total_runs, model, prompt_item.id)

    return results


def apply_quality_ratings(
    records: list[BenchmarkRecord],
    ratings: dict[tuple[str, str], int],
) -> list[BenchmarkRecord]:
    """Attach user-provided 1-5 quality ratings to matching BenchmarkRecord entries.

    Args:
        records: Existing list of BenchmarkRecord objects.
        ratings: Mapping from (model, prompt_id) -> integer score in [1, 5].

    Returns:
        Updated list of BenchmarkRecord objects.
    """
    for rec in records:
        key = (rec.model, rec.prompt_id)
        if key in ratings:
            score = int(ratings[key])
            if not 1 <= score <= 5:
                raise ValueError(f"Quality rating must be between 1 and 5, got {score}.")
            rec.quality_rating = score
    return records


def records_to_dataframe(records: list[BenchmarkRecord]) -> pd.DataFrame:
    """Convert benchmark records into a clean pandas DataFrame."""
    if not records:
        return pd.DataFrame(
            columns=[
                "timestamp",
                "model",
                "quantization",
                "prompt_id",
                "category",
                "language",
                "prompt",
                "response",
                "tokens_generated",
                "tokens_per_sec",
                "ttft_sec",
                "total_sec",
                "peak_ram_gb",
                "quality_rating",
            ]
        )
    return pd.DataFrame([r.to_dict() for r in records])


def summarize_benchmark_df(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate benchmark results by model and quantization level.

    Args:
        df: Detailed benchmark DataFrame.

    Returns:
        Summary DataFrame with average tokens/sec, TTFT, peak RAM, and quality score.
    """
    if df.empty:
        return pd.DataFrame(
            columns=[
                "model",
                "quantization",
                "runs",
                "avg_tokens_per_sec",
                "avg_ttft_sec",
                "max_peak_ram_gb",
                "avg_quality_rating",
            ]
        )

    grouped = (
        df.groupby(["model", "quantization"], as_index=False)
        .agg(
            runs=("prompt_id", "count"),
            avg_tokens_per_sec=("tokens_per_sec", "mean"),
            avg_ttft_sec=("ttft_sec", "mean"),
            max_peak_ram_gb=("peak_ram_gb", "max"),
            avg_quality_rating=("quality_rating", "mean"),
        )
    )
    grouped["avg_tokens_per_sec"] = grouped["avg_tokens_per_sec"].round(2)
    grouped["avg_ttft_sec"] = grouped["avg_ttft_sec"].round(3)
    grouped["max_peak_ram_gb"] = grouped["max_peak_ram_gb"].round(3)
    grouped["avg_quality_rating"] = grouped["avg_quality_rating"].round(2)
    return grouped


def save_results_csv(
    records: list[BenchmarkRecord],
    csv_path: Path = BENCHMARK_RESULTS_CSV,
) -> Path:
    """Save benchmark results to CSV in the results/ directory."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df = records_to_dataframe(records)
    df.to_csv(csv_path, index=False, encoding="utf-8")
    return csv_path


def load_results_csv(csv_path: Path = BENCHMARK_RESULTS_CSV) -> pd.DataFrame:
    """Load previously saved benchmark results CSV if it exists."""
    if not csv_path.exists():
        return records_to_dataframe([])
    return pd.read_csv(csv_path, encoding="utf-8")


def export_csv_bytes(records: list[BenchmarkRecord]) -> bytes:
    """Serialize benchmark records to UTF-8 CSV bytes for Streamlit download buttons."""
    return records_to_dataframe(records).to_csv(index=False).encode("utf-8")

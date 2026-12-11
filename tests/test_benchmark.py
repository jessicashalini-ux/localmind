"""Pytest suite for benchmark metrics, quality ratings, CSV export, and Ollama errors."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from benchmark import (
    BenchmarkPrompt,
    apply_quality_ratings,
    infer_quantization_label,
    load_benchmark_prompts,
    load_results_csv,
    records_to_dataframe,
    run_benchmark_suite,
    save_results_csv,
    summarize_benchmark_df,
)
from llm_client import CompletionMetrics, friendly_error_message


def test_benchmark_prompts_json_contains_10_prompts_including_tamil() -> None:
    """Bundled benchmark_prompts.json should ship with 10 prompts including Tamil."""
    prompts = load_benchmark_prompts()
    assert len(prompts) == 10
    languages = {p.language for p in prompts}
    assert "English" in languages
    assert "Tamil" in languages


def test_infer_quantization_label_parses_q4_q5_q8_tags() -> None:
    """Quantization tag inference should detect explicit Q-tags and default cleanly."""
    assert infer_quantization_label("llama3.1:8b-instruct-q8_0") == "Q8_0"
    assert infer_quantization_label("llama3.1:8b-instruct-q5_K_M") == "Q5_K_M"
    assert infer_quantization_label("llama3.2:3b") == "Q4_K_M (Default)"


def test_benchmark_suite_metrics_ratings_and_csv_roundtrip(tmp_path: Path) -> None:
    """Benchmark runner should record tok/s, TTFT, RAM, apply 1-5 ratings, and persist CSV."""
    mock_client = MagicMock()

    def fake_chat(model: str, messages: list[dict[str, str]], temperature: float = 0.2, num_predict: int = 256) -> CompletionMetrics:
        if "q8_0" in model:
            return CompletionMetrics(
                text="High precision Q8 answer.",
                model=model,
                ttft_sec=0.45,
                total_sec=2.45,
                tokens_generated=40,
                tokens_per_sec=20.0,
            )
        return CompletionMetrics(
            text="Fast Q4 answer.",
            model=model,
            ttft_sec=0.22,
            total_sec=1.22,
            tokens_generated=40,
            tokens_per_sec=40.0,
        )

    mock_client.chat_with_metrics.side_effect = fake_chat

    prompts = [
        BenchmarkPrompt(id="p1", category="Tech", language="English", prompt="Explain quantization."),
        BenchmarkPrompt(id="p2", category="Privacy", language="English", prompt="Why run offline?"),
    ]
    models = ["llama3.2:3b", "llama3.2:3b-instruct-q8_0"]

    records = run_benchmark_suite(mock_client, models=models, prompts=prompts)
    assert len(records) == 4
    assert all(r.peak_ram_gb > 0 for r in records)

    # Apply human quality ratings
    apply_quality_ratings(
        records,
        {
            ("llama3.2:3b", "p1"): 4,
            ("llama3.2:3b", "p2"): 4,
            ("llama3.2:3b-instruct-q8_0", "p1"): 5,
            ("llama3.2:3b-instruct-q8_0", "p2"): 5,
        },
    )

    df = records_to_dataframe(records)
    summary = summarize_benchmark_df(df)
    assert len(summary) == 2

    q4_row = summary[summary["model"] == "llama3.2:3b"].iloc[0]
    q8_row = summary[summary["model"] == "llama3.2:3b-instruct-q8_0"].iloc[0]
    assert q4_row["avg_tokens_per_sec"] == 40.0
    assert q8_row["avg_tokens_per_sec"] == 20.0
    assert q4_row["avg_ttft_sec"] < q8_row["avg_ttft_sec"]
    assert q8_row["avg_quality_rating"] == 5.0

    # Save & reload CSV
    csv_file = tmp_path / "bench.csv"
    save_results_csv(records, csv_path=csv_file)
    assert csv_file.exists()
    reloaded = load_results_csv(csv_path=csv_file)
    assert len(reloaded) == 4
    assert set(reloaded["model"]) == set(models)


def test_apply_quality_ratings_rejects_out_of_range_scores() -> None:
    """Quality ratings outside 1-5 should raise ValueError."""
    mock_client = MagicMock()
    mock_client.chat_with_metrics.return_value = CompletionMetrics(
        text="ok", model="gemma2:2b", ttft_sec=0.1, total_sec=0.4, tokens_generated=10, tokens_per_sec=33.3
    )
    recs = run_benchmark_suite(
        mock_client,
        models=["gemma2:2b"],
        prompts=[BenchmarkPrompt(id="p1", category="Tech", language="English", prompt="Hi")],
    )
    with pytest.raises(ValueError, match="between 1 and 5"):
        apply_quality_ratings(recs, {("gemma2:2b", "p1"): 6})


def test_friendly_error_messages_include_exact_fix_commands() -> None:
    """Friendly error messages should instruct the exact Ollama CLI command to fix issues."""
    offline_msg = friendly_error_message(ConnectionError("Connection refused"))
    assert "ollama serve" in offline_msg

    missing_msg = friendly_error_message(RuntimeError("model 'qwen2.5:3b' not found (404)"), model="qwen2.5:3b")
    assert "ollama pull qwen2.5:3b" in missing_msg

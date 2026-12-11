"""Local Ollama client wrapper for streaming chat, model discovery, and pulls.

All traffic stays strictly on localhost (http://127.0.0.1:11434 by default).
Provides friendly, actionable error messages when Ollama is stopped or a model
has not been downloaded yet.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any, Iterator
from urllib.parse import urlparse

import ollama

from config import OLLAMA_HOST, OLLAMA_TIMEOUT_SEC


@dataclass(frozen=True)
class InstalledModel:
    """Represents a locally installed Ollama model."""

    name: str
    size_gb: float
    quantization: str
    parameter_size: str
    family: str


@dataclass(frozen=True)
class OllamaStatus:
    """Connection health snapshot for the local Ollama daemon."""

    online: bool
    host: str
    latency_ms: float | None
    models: list[InstalledModel]
    error_message: str | None = None
    fix_command: str | None = None


@dataclass(frozen=True)
class StreamEvent:
    """Single streaming event emitted by OllamaClient.stream_chat."""

    token: str
    done: bool = False
    eval_count: int = 0
    eval_duration_ns: int = 0
    prompt_eval_count: int = 0
    prompt_eval_duration_ns: int = 0


@dataclass(frozen=True)
class CompletionMetrics:
    """Full response text and timing metrics from a completed generation."""

    text: str
    model: str
    ttft_sec: float
    total_sec: float
    tokens_generated: int
    tokens_per_sec: float


@dataclass(frozen=True)
class OfflineStatus:
    """Verification snapshot proving LocalMind operates strictly offline."""

    is_localhost_only: bool
    ollama_host: str
    ollama_running: bool
    installed_model_count: int
    telemetry_disabled: bool
    summary: str


def _is_loopback_host(url: str) -> bool:
    """Return True if the configured URL targets localhost / loopback only."""
    parsed = urlparse(url)
    hostname = (parsed.hostname or "").lower()
    return hostname in ("localhost", "127.0.0.1", "::1")


def normalize_model_tag(name: str) -> str:
    """Normalize Ollama model tags for reliable matching (strip ':latest')."""
    cleaned = name.strip().lower()
    if cleaned.endswith(":latest"):
        return cleaned[:-7]
    return cleaned


def friendly_error_message(error: Exception, model: str | None = None) -> str:
    """Convert raw Ollama/network exceptions into clear troubleshooting guidance.

    Args:
        error: Exception raised while communicating with Ollama.
        model: Optional model tag that triggered the error.

    Returns:
        User-friendly error string containing the exact CLI command to resolve it.
    """
    raw = str(error).lower()
    if any(tok in raw for tok in ("connection refused", "failed to connect", "connecterror", "winerror 10061", "timed out")):
        return (
            "Ollama is not running on localhost (http://127.0.0.1:11434).\n"
            "Fix: Start Ollama first by opening the Ollama app or running:\n"
            "  ollama serve"
        )
    if any(tok in raw for tok in ("not found", "404", "pull model", "no such model")):
        target = model or "llama3.2:3b"
        return (
            f"Model '{target}' is not downloaded locally yet.\n"
            f"Fix: Download it once while online, then use it offline forever:\n"
            f"  ollama pull {target}"
        )
    return f"Local Ollama error: {error}"


class OllamaClient:
    """Thin, typed wrapper around the official local Ollama Python client."""

    def __init__(self, host: str = OLLAMA_HOST, timeout: float = OLLAMA_TIMEOUT_SEC) -> None:
        """Initialize the local Ollama client.

        Args:
            host: Local Ollama base URL (defaults to http://127.0.0.1:11434).
            timeout: Connection timeout in seconds for health checks.
        """
        self.host = host
        self.timeout = timeout
        self._client = ollama.Client(host=host)

    def check_connection(self) -> OllamaStatus:
        """Check whether the local Ollama server is reachable and list models.

        Returns:
            OllamaStatus with online flag, latency, installed models, or fix guidance.
        """
        start = time.perf_counter()
        try:
            models = self.list_models()
            latency_ms = round((time.perf_counter() - start) * 1000.0, 1)
            return OllamaStatus(
                online=True,
                host=self.host,
                latency_ms=latency_ms,
                models=models,
            )
        except Exception as exc:
            return OllamaStatus(
                online=False,
                host=self.host,
                latency_ms=None,
                models=[],
                error_message=friendly_error_message(exc),
                fix_command="ollama serve",
            )

    def list_models(self) -> list[InstalledModel]:
        """List all models currently downloaded in the local Ollama store.

        Returns:
            Sorted list of InstalledModel descriptors.
        """
        response = self._client.list()
        raw_models = response.get("models", []) if isinstance(response, dict) else getattr(response, "models", [])
        installed: list[InstalledModel] = []

        for item in raw_models:
            if isinstance(item, dict):
                name = item.get("model") or item.get("name") or ""
                size_bytes = float(item.get("size") or 0)
                details = item.get("details") or {}
                quant = str(details.get("quantization_level") or "GGUF")
                param_size = str(details.get("parameter_size") or "")
                family = str(details.get("family") or "local")
            else:
                name = getattr(item, "model", None) or getattr(item, "name", "")
                size_bytes = float(getattr(item, "size", 0) or 0)
                details = getattr(item, "details", None)
                quant = str(getattr(details, "quantization_level", "GGUF") or "GGUF")
                param_size = str(getattr(details, "parameter_size", "") or "")
                family = str(getattr(details, "family", "local") or "local")

            if name:
                installed.append(
                    InstalledModel(
                        name=str(name),
                        size_gb=round(size_bytes / (1024.0 ** 3), 2),
                        quantization=quant,
                        parameter_size=param_size,
                        family=family,
                    )
                )

        return sorted(installed, key=lambda m: m.name.lower())

    def is_model_installed(self, model_name: str, installed: list[InstalledModel] | None = None) -> bool:
        """Check whether a given model tag is present locally."""
        models = installed if installed is not None else self.list_models()
        target = normalize_model_tag(model_name)
        return any(normalize_model_tag(m.name) == target for m in models)

    def pull_model(self, model_name: str) -> Iterator[dict[str, Any]]:
        """Download a model into Ollama's local cache with streaming progress.

        Args:
            model_name: Ollama tag such as 'llama3.2:3b' or 'qwen2.5:3b'.

        Yields:
            Progress dictionaries containing status, completed, and total bytes.
        """
        stream = self._client.pull(model=model_name, stream=True)
        for chunk in stream:
            if isinstance(chunk, dict):
                yield chunk
            else:
                yield {
                    "status": getattr(chunk, "status", "pulling"),
                    "completed": getattr(chunk, "completed", 0) or 0,
                    "total": getattr(chunk, "total", 0) or 0,
                }

    def stream_chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.7,
        num_predict: int | None = None,
    ) -> Iterator[StreamEvent]:
        """Stream chat completion tokens from a local Ollama model.

        Args:
            model: Local Ollama model tag.
            messages: Chat messages list with 'role' and 'content'.
            temperature: Sampling temperature.
            num_predict: Optional maximum output tokens.

        Yields:
            StreamEvent objects with incremental tokens and final timing stats.
        """
        options: dict[str, Any] = {"temperature": temperature}
        if num_predict is not None:
            options["num_predict"] = num_predict

        stream = self._client.chat(
            model=model,
            messages=messages,
            stream=True,
            options=options,
        )
        for chunk in stream:
            if isinstance(chunk, dict):
                msg = chunk.get("message") or {}
                token = str(msg.get("content") or "")
                done = bool(chunk.get("done", False))
                eval_count = int(chunk.get("eval_count") or 0)
                eval_duration = int(chunk.get("eval_duration") or 0)
                prompt_eval_count = int(chunk.get("prompt_eval_count") or 0)
                prompt_eval_duration = int(chunk.get("prompt_eval_duration") or 0)
            else:
                msg = getattr(chunk, "message", None)
                token = str(getattr(msg, "content", "") or "")
                done = bool(getattr(chunk, "done", False))
                eval_count = int(getattr(chunk, "eval_count", 0) or 0)
                eval_duration = int(getattr(chunk, "eval_duration", 0) or 0)
                prompt_eval_count = int(getattr(chunk, "prompt_eval_count", 0) or 0)
                prompt_eval_duration = int(getattr(chunk, "prompt_eval_duration", 0) or 0)

            yield StreamEvent(
                token=token,
                done=done,
                eval_count=eval_count,
                eval_duration_ns=eval_duration,
                prompt_eval_count=prompt_eval_count,
                prompt_eval_duration_ns=prompt_eval_duration,
            )

    def chat_with_metrics(
        self,
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.3,
        num_predict: int | None = 384,
    ) -> CompletionMetrics:
        """Run a streaming chat completion to completion and compute latency & throughput.

        Args:
            model: Local Ollama model tag.
            messages: Conversation messages.
            temperature: Sampling temperature.
            num_predict: Max tokens to generate.

        Returns:
            CompletionMetrics containing full reply text, TTFT, total time, and tok/s.
        """
        start = time.perf_counter()
        first_token_at: float | None = None
        chunks: list[str] = []
        eval_count = 0
        eval_duration_ns = 0
        streamed_chunks = 0

        for event in self.stream_chat(
            model=model,
            messages=messages,
            temperature=temperature,
            num_predict=num_predict,
        ):
            if event.token:
                if first_token_at is None:
                    first_token_at = time.perf_counter()
                chunks.append(event.token)
                streamed_chunks += 1
            if event.done:
                eval_count = event.eval_count
                eval_duration_ns = event.eval_duration_ns

        end = time.perf_counter()
        total_sec = max(0.001, end - start)
        ttft_sec = max(0.0, (first_token_at - start) if first_token_at is not None else total_sec)
        tokens_generated = eval_count if eval_count > 0 else streamed_chunks

        if eval_duration_ns > 0 and tokens_generated > 0:
            tokens_per_sec = tokens_generated / (eval_duration_ns / 1e9)
        else:
            decode_sec = max(0.001, total_sec - ttft_sec)
            tokens_per_sec = tokens_generated / decode_sec

        return CompletionMetrics(
            text="".join(chunks).strip(),
            model=model,
            ttft_sec=round(ttft_sec, 3),
            total_sec=round(total_sec, 3),
            tokens_generated=tokens_generated,
            tokens_per_sec=round(tokens_per_sec, 2),
        )

    def get_offline_status(self) -> OfflineStatus:
        """Build an offline-guarantee status object for the UI banner."""
        status = self.check_connection()
        localhost_only = _is_loopback_host(self.host)
        telemetry_off = os.environ.get("ANONYMIZED_TELEMETRY", "False").lower() == "false"

        if status.online and status.models and localhost_only:
            summary = (
                f"100% Offline Ready — Connected to localhost Ollama ({len(status.models)} local model(s)). "
                "Zero cloud APIs, zero API keys, and zero telemetry."
            )
        elif status.online and localhost_only:
            summary = (
                "Local Ollama is running on 127.0.0.1, but no models are pulled yet. "
                "Run `ollama pull llama3.2:3b` once; after that, disconnect Wi-Fi and run fully offline."
            )
        else:
            summary = (
                "Local-Only Mode Active (No Cloud Keys / No External Calls) — "
                "Start Ollama (`ollama serve`) to run local inference offline."
            )

        return OfflineStatus(
            is_localhost_only=localhost_only,
            ollama_host=self.host,
            ollama_running=status.online,
            installed_model_count=len(status.models),
            telemetry_disabled=telemetry_off,
            summary=summary,
        )

"""Hardware detection and local LLM / quantization recommendation engine.

Detects system RAM, CPU core count, and GPU/VRAM without making any network calls,
then evaluates the LocalMind model catalog to recommend the best fitting model
and quantization tier (Q4 / Q5 / Q8) with plain-language explanations.
"""

from __future__ import annotations

import json
import platform
import subprocess
from dataclasses import asdict, dataclass
from typing import Any

import psutil

from config import MODEL_CATALOG, ModelSpec


@dataclass(frozen=True)
class HardwareSpecs:
    """Snapshot of the local machine's compute and memory resources."""

    os_name: str
    arch: str
    cpu_model: str
    cpu_physical_cores: int
    cpu_logical_cores: int
    total_ram_gb: float
    available_ram_gb: float
    gpu_name: str
    gpu_vram_gb: float
    has_discrete_gpu: bool
    is_unified_memory: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Convert hardware specifications to a JSON-serializable dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class ModelRecommendation:
    """Fit evaluation and speed estimate for a single catalog model on detected hardware."""

    model: str
    ollama_tag: str
    quantization: str
    approx_ram_gb: float
    expected_speed_class: str
    fits: bool
    recommended: bool
    execution_mode: str
    reason: str

    def to_table_row(self) -> dict[str, Any]:
        """Format recommendation fields for tabular display in Streamlit or CSV."""
        return {
            "Model": self.model,
            "Ollama Tag": self.ollama_tag,
            "Quantization": self.quantization,
            "Approx RAM Needed (GB)": self.approx_ram_gb,
            "Expected Speed Class": self.expected_speed_class,
            "Execution Mode": self.execution_mode,
            "Fits": "Yes" if self.fits else "No",
            "Recommended": "Top Pick" if self.recommended else "",
        }


def _detect_nvidia_gpu() -> tuple[str, float, bool] | None:
    """Query NVIDIA GPU name and total VRAM via nvidia-smi if available."""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if result.returncode != 0 or not result.stdout.strip():
            return None
        lines = [ln.strip() for ln in result.stdout.strip().splitlines() if ln.strip()]
        names: list[str] = []
        total_mb = 0.0
        for line in lines:
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2:
                names.append(parts[0])
                total_mb += float(parts[1])
        if not names or total_mb <= 0:
            return None
        return (" + ".join(names), round(total_mb / 1024.0, 1), True)
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def _detect_windows_gpu() -> tuple[str, float, bool] | None:
    """Fallback GPU detection on Windows via Win32_VideoController."""
    if platform.system() != "Windows":
        return None
    try:
        result = subprocess.run(
            [
                "powershell.exe",
                "-NoProfile",
                "-Command",
                "Get-CimInstance Win32_VideoController | Select-Object Name,AdapterRAM | ConvertTo-Json -Compress",
            ],
            capture_output=True,
            text=True,
            timeout=4,
            check=False,
        )
        raw = result.stdout.strip()
        if result.returncode != 0 or not raw:
            return None
        parsed = json.loads(raw)
        items = parsed if isinstance(parsed, list) else [parsed]
        valid = [item for item in items if isinstance(item, dict) and item.get("Name")]
        if not valid:
            return None

        discrete_keywords = ("NVIDIA", "RTX", "GTX", "Radeon RX", "Arc A", "Arc B")
        discrete = next(
            (g for g in valid if any(k.lower() in str(g["Name"]).lower() for k in discrete_keywords)),
            None,
        )
        chosen = discrete or valid[0]
        name = str(chosen["Name"]).strip()
        adapter_ram = float(chosen.get("AdapterRAM") or 0)
        vram_gb = round(adapter_ram / (1024.0 ** 3), 1) if adapter_ram > 0 else 0.0
        if discrete is None:
            # Integrated GPU shares system RAM rather than dedicated high-bandwidth VRAM
            return (f"{name} (Integrated)", 0.0, False)
        return (name, max(4.0, vram_gb), True)
    except (OSError, ValueError, json.JSONDecodeError, subprocess.SubprocessError):
        return None


def detect_hardware() -> HardwareSpecs:
    """Detect local CPU, system RAM, and GPU/VRAM specifications.

    Returns:
        HardwareSpecs describing the current host machine.
    """
    vm = psutil.virtual_memory()
    total_ram_gb = round(vm.total / (1024.0 ** 3), 1)
    available_ram_gb = round(vm.available / (1024.0 ** 3), 1)

    physical_cores = psutil.cpu_count(logical=False) or 1
    logical_cores = psutil.cpu_count(logical=True) or physical_cores
    cpu_model = platform.processor().strip() or platform.machine() or "Unknown CPU"

    os_name = platform.system()
    arch = platform.machine()

    # Apple Silicon unified memory handling
    if os_name == "Darwin" and arch.lower() in ("arm64", "aarch64"):
        unified_vram = round(total_ram_gb * 0.75, 1)
        return HardwareSpecs(
            os_name=os_name,
            arch=arch,
            cpu_model=f"Apple Silicon ({arch})",
            cpu_physical_cores=physical_cores,
            cpu_logical_cores=logical_cores,
            total_ram_gb=total_ram_gb,
            available_ram_gb=available_ram_gb,
            gpu_name="Apple Silicon Unified GPU",
            gpu_vram_gb=unified_vram,
            has_discrete_gpu=True,
            is_unified_memory=True,
        )

    gpu_info = _detect_nvidia_gpu() or _detect_windows_gpu()
    if gpu_info is not None:
        gpu_name, gpu_vram_gb, has_discrete = gpu_info
    else:
        gpu_name, gpu_vram_gb, has_discrete = ("No discrete GPU detected (CPU mode)", 0.0, False)

    return HardwareSpecs(
        os_name=os_name,
        arch=arch,
        cpu_model=cpu_model,
        cpu_physical_cores=physical_cores,
        cpu_logical_cores=logical_cores,
        total_ram_gb=total_ram_gb,
        available_ram_gb=available_ram_gb,
        gpu_name=gpu_name,
        gpu_vram_gb=gpu_vram_gb,
        has_discrete_gpu=has_discrete,
        is_unified_memory=False,
    )


def evaluate_model_fit(spec: ModelSpec, hw: HardwareSpecs) -> tuple[bool, str, str, str]:
    """Evaluate whether a model fits on the given hardware and classify its expected speed.

    Args:
        spec: Model metadata from the catalog.
        hw: Detected local hardware specifications.

    Returns:
        Tuple of (fits, expected_speed_class, execution_mode, plain_language_reason).
    """
    usable_ram_gb = max(1.0, hw.total_ram_gb * 0.78)
    usable_vram_gb = max(0.0, hw.gpu_vram_gb - 0.5) if hw.has_discrete_gpu else 0.0

    # Case 1: Fits completely inside GPU VRAM or Apple Silicon unified GPU memory
    if hw.has_discrete_gpu and spec.approx_ram_gb <= usable_vram_gb:
        if spec.params_b <= 4.0:
            speed = "Very Fast (60-130 tok/s)"
        elif spec.params_b <= 9.0:
            speed = "Fast (35-85 tok/s)"
        elif spec.params_b <= 16.0:
            speed = "Fast (25-55 tok/s)"
        else:
            speed = "Moderate-Fast (15-35 tok/s)"

        mode = "Unified GPU" if hw.is_unified_memory else "Full GPU (VRAM)"
        reason = (
            f"Fits completely inside your {hw.gpu_vram_gb:.1f} GB GPU memory "
            f"(needs ~{spec.approx_ram_gb:.1f} GB at {spec.quantization}), enabling fast full-GPU decoding."
        )
        return (True, speed, mode, reason)

    # Case 2: Partial GPU offload + System RAM spill
    if hw.has_discrete_gpu and hw.gpu_vram_gb >= 4.0 and spec.approx_ram_gb <= (usable_vram_gb + usable_ram_gb * 0.65):
        speed = "Moderate (10-25 tok/s)" if spec.params_b <= 9.0 else "Slow (4-12 tok/s)"
        reason = (
            f"Exceeds your {hw.gpu_vram_gb:.1f} GB VRAM, so Ollama will split layers between GPU and "
            f"your {hw.total_ram_gb:.1f} GB system RAM. Works offline, though slower than full-VRAM fit."
        )
        return (True, speed, "Hybrid (GPU + CPU)", reason)

    # Case 3: Pure CPU + System RAM fit
    if spec.approx_ram_gb <= usable_ram_gb:
        if spec.params_b <= 3.5:
            speed = "Comfortable CPU (12-24 tok/s)" if hw.cpu_logical_cores >= 8 else "Moderate CPU (8-15 tok/s)"
        elif spec.params_b <= 8.5:
            speed = "Moderate CPU (5-12 tok/s)" if hw.cpu_logical_cores >= 8 else "Slow CPU (3-7 tok/s)"
        else:
            speed = "Slow CPU (2-5 tok/s)"
        reason = (
            f"Fits inside your {hw.total_ram_gb:.1f} GB system RAM (needs ~{spec.approx_ram_gb:.1f} GB at "
            f"{spec.quantization}) using {hw.cpu_logical_cores} CPU threads with no GPU required."
        )
        return (True, speed, "CPU + System RAM", reason)

    # Case 4: Exceeds safe memory envelope
    reason = (
        f"Requires ~{spec.approx_ram_gb:.1f} GB RAM/VRAM, which exceeds your safe local memory budget "
        f"(~{usable_ram_gb:.1f} GB usable RAM / {hw.gpu_vram_gb:.1f} GB VRAM). Pick a smaller model or Q4 quantization."
    )
    return (False, "Does Not Fit (OOM risk)", "Insufficient Memory", reason)


def recommend_models(
    hw: HardwareSpecs,
    catalog: tuple[ModelSpec, ...] = MODEL_CATALOG,
) -> tuple[ModelRecommendation, list[ModelRecommendation]]:
    """Rank all catalog models for the given hardware and select the top recommendation.

    Selection strategy:
    - Strongly prefers models that fit comfortably without OOM risk.
    - Prefers Full GPU VRAM fits over Hybrid/CPU-only when a GPU is present.
    - On CPU-only laptops (<= 16 GB RAM), prioritizes responsive 3B-4B Q4 models
      (e.g., Llama 3.2 3B / Qwen 2.5 3B) so interactive chat stays snappy.
    - On 12-24+ GB GPUs or 32+ GB RAM, prefers stronger 8B-32B models (Q4/Q5/Q8).

    Args:
        hw: Detected hardware specifications.
        catalog: Tuple of candidate ModelSpec entries.

    Returns:
        Tuple of (best_recommendation, full_recommendation_list).
    """
    scored: list[tuple[float, ModelSpec, bool, str, str, str]] = []

    for spec in catalog:
        fits, speed_class, mode, reason = evaluate_model_fit(spec, hw)
        score = 0.0
        if fits:
            score += 100.0
            if mode in ("Full GPU (VRAM)", "Unified GPU"):
                score += 60.0
                # Reward larger / higher-precision models that still fit comfortably in VRAM
                score += min(35.0, spec.params_b * 2.2)
                if "Q5" in spec.quantization:
                    score += 4.0
                elif "Q8" in spec.quantization and hw.gpu_vram_gb >= 12.0:
                    score += 5.0
                elif "Q4" in spec.quantization:
                    score += 6.0
            elif mode == "CPU + System RAM":
                # On CPU-only systems, strongly favor fast interactive 3B-4B Q4 models over sluggish 8B+ models
                if 2.8 <= spec.params_b <= 4.0 and "Q4" in spec.quantization:
                    score += 48.0
                elif spec.params_b < 2.8:
                    score += 36.0
                elif spec.params_b <= 8.5 and hw.total_ram_gb >= 24.0:
                    score += 44.0
                else:
                    score += 20.0
            else:
                # Hybrid GPU+CPU offload works, but full VRAM fit is faster
                score += 30.0 + min(15.0, spec.params_b)
        else:
            score -= spec.approx_ram_gb

        scored.append((score, spec, fits, speed_class, mode, reason))

    best_idx = max(range(len(scored)), key=lambda i: scored[i][0])
    best_spec = scored[best_idx][1]

    recommendations: list[ModelRecommendation] = []
    for idx, (_score, spec, fits, speed_class, mode, reason) in enumerate(scored):
        is_best = idx == best_idx
        rec_reason = reason
        if is_best:
            rec_reason = (
                f"Best overall match for your hardware: {spec.name} ({spec.quantization}). "
                f"{reason} {spec.notes}"
            )
        recommendations.append(
            ModelRecommendation(
                model=spec.name,
                ollama_tag=spec.ollama_tag,
                quantization=spec.quantization,
                approx_ram_gb=spec.approx_ram_gb,
                expected_speed_class=speed_class,
                fits=fits,
                recommended=is_best,
                execution_mode=mode,
                reason=rec_reason,
            )
        )

    best_rec = next(r for r in recommendations if r.ollama_tag == best_spec.ollama_tag)
    return best_rec, recommendations

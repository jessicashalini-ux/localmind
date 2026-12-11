"""Pytest suite for hardware detection and model/quantization recommendation rules."""

from __future__ import annotations

from hardware import HardwareSpecs, evaluate_model_fit, recommend_models
from config import MODEL_CATALOG


def test_low_ram_cpu_laptop_recommends_compact_q4_model() -> None:
    """A 6 GB RAM CPU-only laptop should recommend a small Q4 model and reject 8B/32B models."""
    hw = HardwareSpecs(
        os_name="Windows",
        arch="AMD64",
        cpu_model="Intel Core i5",
        cpu_physical_cores=4,
        cpu_logical_cores=8,
        total_ram_gb=6.0,
        available_ram_gb=4.2,
        gpu_name="Integrated Graphics",
        gpu_vram_gb=0.0,
        has_discrete_gpu=False,
    )
    best, all_recs = recommend_models(hw)

    assert best.fits is True
    assert "Q4" in best.quantization
    assert best.approx_ram_gb <= 4.6
    assert best.execution_mode == "CPU + System RAM"
    assert len(best.reason) > 20

    rec_32b = next(r for r in all_recs if r.ollama_tag == "deepseek-r1:32b")
    assert rec_32b.fits is False


def test_midrange_16gb_cpu_laptop_prefers_responsive_3b_or_4b_model() -> None:
    """A 16 GB RAM laptop with no discrete GPU should recommend a snappy 3B-4B Q4 model."""
    hw = HardwareSpecs(
        os_name="Windows",
        arch="AMD64",
        cpu_model="AMD Ryzen 7 5825U",
        cpu_physical_cores=8,
        cpu_logical_cores=16,
        total_ram_gb=16.0,
        available_ram_gb=10.0,
        gpu_name="AMD Radeon Graphics (Integrated)",
        gpu_vram_gb=0.0,
        has_discrete_gpu=False,
    )
    best, all_recs = recommend_models(hw)

    assert best.fits is True
    assert "Q4" in best.quantization
    assert best.approx_ram_gb <= 5.0
    assert any(r.ollama_tag == "llama3.1:8b" and r.fits for r in all_recs)
    assert any(r.ollama_tag == "deepseek-r1:32b" and not r.fits for r in all_recs)


def test_rtx_8gb_gpu_prefers_full_vram_fit_over_hybrid_spill() -> None:
    """An 8 GB VRAM GPU should pick a strong 7B/8B Q4 model that fits cleanly in VRAM."""
    hw = HardwareSpecs(
        os_name="Linux",
        arch="x86_64",
        cpu_model="AMD Ryzen 5 7600",
        cpu_physical_cores=6,
        cpu_logical_cores=12,
        total_ram_gb=32.0,
        available_ram_gb=24.0,
        gpu_name="NVIDIA GeForce RTX 4060",
        gpu_vram_gb=8.0,
        has_discrete_gpu=True,
    )
    best, all_recs = recommend_models(hw)

    assert best.fits is True
    assert best.execution_mode == "Full GPU (VRAM)"
    assert best.approx_ram_gb <= 7.5

    q8_8b = next(m for m in MODEL_CATALOG if m.ollama_tag == "llama3.1:8b-instruct-q8_0")
    fits, _speed, mode, _reason = evaluate_model_fit(q8_8b, hw)
    assert fits is True
    assert mode == "Hybrid (GPU + CPU)"


def test_high_vram_24gb_workstation_fits_32b_model_in_vram() -> None:
    """A 24 GB VRAM GPU workstation should fit 14B-32B models in Full GPU VRAM."""
    hw = HardwareSpecs(
        os_name="Linux",
        arch="x86_64",
        cpu_model="AMD Ryzen 9 7950X",
        cpu_physical_cores=16,
        cpu_logical_cores=32,
        total_ram_gb=64.0,
        available_ram_gb=50.0,
        gpu_name="NVIDIA GeForce RTX 4090",
        gpu_vram_gb=24.0,
        has_discrete_gpu=True,
    )
    best, all_recs = recommend_models(hw)

    assert best.fits is True
    assert best.execution_mode == "Full GPU (VRAM)"
    assert best.approx_ram_gb >= 11.0
    assert all(r.fits for r in all_recs)

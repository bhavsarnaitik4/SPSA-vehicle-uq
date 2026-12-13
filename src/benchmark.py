"""Repeatable clean-inference and SPSA runtime measurements."""

from __future__ import annotations

import statistics
import time
from typing import Dict, Iterable, List

import torch
import torch.nn as nn

from src.spsa import compute_spsa_sensitivity


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def benchmark_model(
    model: nn.Module,
    device: torch.device,
    batch_sizes: Iterable[int] = (1, 4, 8),
    warmup: int = 5,
    repetitions: int = 30,
    input_shape=(3, 224, 224),
    epsilon: float = 0.005,
    k: int = 2,
    seed: int = 42,
) -> List[Dict]:
    """Measure one clean forward and the full clean-plus-SPSA path per batch.

    Timing includes random direction generation and all model forwards. SPSA
    reuses clean logits, so K=2 uses one clean forward and four perturbed
    examples in one vectorized forward. No hardware-specific speed threshold is
    imposed; callers should compare measurements on the same device.
    """
    if warmup < 0:
        raise ValueError("warmup must be non-negative")
    if repetitions <= 0:
        raise ValueError("repetitions must be positive")
    batch_sizes = list(batch_sizes)
    if not batch_sizes or any(size <= 0 for size in batch_sizes):
        raise ValueError("batch_sizes must contain positive integers")
    if epsilon <= 0 or k <= 0:
        raise ValueError("epsilon and k must be positive")

    model.eval()
    rows: List[Dict] = []
    generator = torch.Generator(device=device).manual_seed(seed)
    for batch_size in batch_sizes:
        inputs = torch.randn((batch_size, *input_shape), device=device)

        def clean():
            return model(inputs)

        def spsa():
            logits = model(inputs)
            return compute_spsa_sensitivity(
                model, inputs, epsilon=epsilon, k=k, clean_logits=logits,
                generator=generator,
            )

        for mode, operation in (("single_pass", clean), ("spsa", spsa)):
            for _ in range(warmup):
                operation()
            _synchronize(device)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            durations = []
            for _ in range(repetitions):
                _synchronize(device)
                start = time.perf_counter()
                output = operation()
                _synchronize(device)
                durations.append(time.perf_counter() - start)
                if mode == "spsa":
                    valid = torch.isfinite(output["s_dir"]).all().item()
                else:
                    valid = torch.isfinite(output).all().item()
                if not valid:
                    raise RuntimeError(f"{mode} returned non-finite outputs")

            mean_seconds = statistics.mean(durations)
            row = {
                "mode": mode,
                "batch_size": batch_size,
                "k": k if mode == "spsa" else 0,
                "repetitions": repetitions,
                "warmup": warmup,
                "latency_batch_ms": mean_seconds * 1000.0,
                "latency_batch_std_ms": statistics.stdev(durations) * 1000.0 if len(durations) > 1 else 0.0,
                "latency_image_ms": mean_seconds * 1000.0 / batch_size,
                "throughput_images_per_second": batch_size / mean_seconds,
                "peak_memory_mb": (
                    torch.cuda.max_memory_allocated(device) / (1024 ** 2)
                    if device.type == "cuda" else None
                ),
                "device": str(device),
            }
            rows.append(row)
    return rows


def add_overhead(rows: List[Dict]) -> List[Dict]:
    """Attach SPSA-to-clean latency ratios for matching batch sizes."""
    baselines = {row["batch_size"]: row for row in rows if row["mode"] == "single_pass"}
    result = []
    for source in rows:
        row = dict(source)
        baseline = baselines[row["batch_size"]]
        if row["mode"] == "spsa":
            row["latency_overhead_ms"] = row["latency_batch_ms"] - baseline["latency_batch_ms"]
            row["latency_overhead_ratio"] = row["latency_batch_ms"] / baseline["latency_batch_ms"]
        else:
            row["latency_overhead_ms"] = 0.0
            row["latency_overhead_ratio"] = 1.0
        result.append(row)
    return result

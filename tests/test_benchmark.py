import math

import pytest
import torch
from torch import nn

from src.benchmark import add_overhead, benchmark_model


class TinyClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.head = nn.Linear(3, 7)

    def forward(self, inputs):
        return self.head(self.pool(inputs).flatten(1))


def test_benchmark_returns_finite_rows_and_correct_k_metadata():
    rows = benchmark_model(
        TinyClassifier(), torch.device("cpu"), batch_sizes=(1,), warmup=0,
        repetitions=2, input_shape=(3, 8, 8), k=2,
    )
    rows = add_overhead(rows)
    assert [row["mode"] for row in rows] == ["single_pass", "spsa"]
    for row in rows:
        assert row["latency_batch_ms"] > 0
        assert row["latency_image_ms"] > 0
        assert row["throughput_images_per_second"] > 0
        assert math.isfinite(row["latency_batch_std_ms"])
    assert rows[0]["k"] == 0
    assert rows[1]["k"] == 2
    assert rows[1]["latency_overhead_ratio"] > 0
    assert rows[0]["peak_memory_mb"] is None


@pytest.mark.parametrize("kwargs", [
    {"warmup": -1}, {"repetitions": 0}, {"batch_sizes": ()},
    {"batch_sizes": (0,)}, {"epsilon": 0}, {"k": 0},
])
def test_benchmark_rejects_invalid_configuration(kwargs):
    base = {"batch_sizes": (1,), "warmup": 0, "repetitions": 1}
    base.update(kwargs)
    with pytest.raises(ValueError):
        benchmark_model(TinyClassifier(), torch.device("cpu"), **base)

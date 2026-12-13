"""Benchmark clean inference against the full K-pair SPSA path and log to MLflow."""

import argparse
import csv
import json
import os
import platform
import subprocess
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import torch

from src import config
from src.benchmark import add_overhead, benchmark_model
from src.inference import load_classifier


def _git_revision():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _working_tree_dirty():
    try:
        return bool(subprocess.check_output(
            ["git", "status", "--porcelain"], text=True, stderr=subprocess.DEVNULL
        ).strip())
    except (OSError, subprocess.CalledProcessError):
        return None


def _cpu_model():
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as stream:
            for line in stream:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _write_csv(rows, path):
    with open(path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _plot(rows, path):
    sizes = sorted({row["batch_size"] for row in rows})
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for mode, label in (("single_pass", "Single pass"), ("spsa", "Full SPSA, K=2")):
        subset = [row for row in rows if row["mode"] == mode]
        axes[0].plot(sizes, [next(row["latency_image_ms"] for row in subset if row["batch_size"] == size)
                             for size in sizes], marker="o", label=label)
        axes[1].plot(sizes, [next(row["throughput_images_per_second"] for row in subset if row["batch_size"] == size)
                             for size in sizes], marker="o", label=label)
    axes[0].set(title="Latency per image", xlabel="Batch size", ylabel="Milliseconds")
    axes[1].set(title="Throughput", xlabel="Batch size", ylabel="Images/second")
    for axis in axes:
        axis.grid(True, alpha=0.3)
        axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="checkpoints/resnet50_7class_best.pt")
    parser.add_argument("--device", default=str(config.DEVICE))
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 4, 8])
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repetitions", type=int, default=30)
    parser.add_argument("--epsilon", type=float, default=0.005)
    parser.add_argument("--k", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="artifacts")
    args = parser.parse_args()

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable")
    os.makedirs(args.output_dir, exist_ok=True)
    model, checkpoint = load_classifier(args.checkpoint, device)
    rows = add_overhead(benchmark_model(
        model, device, args.batch_sizes, args.warmup, args.repetitions,
        epsilon=args.epsilon, k=args.k, seed=args.seed,
    ))
    output_json = os.path.join(args.output_dir, "phase4_benchmark_results.json")
    output_csv = os.path.join(args.output_dir, "phase4_benchmark_matrix.csv")
    output_plot = os.path.join(args.output_dir, "phase4_runtime_comparison.png")
    metadata = {
        "phase": 4,
        "model_name": checkpoint.get("model_name", "resnet50"),
        "checkpoint": args.checkpoint,
        "checkpoint_sha256": __import__("hashlib").sha256(Path(args.checkpoint).read_bytes()).hexdigest(),
        "code_revision": _git_revision(),
        "working_tree_dirty": _working_tree_dirty(),
        "dataset": "synthetic ImageNet-normalized tensors; dataset I/O excluded",
        "input_shape": [3, 224, 224],
        "device": str(device),
        "hardware": platform.platform(),
        "processor": _cpu_model(),
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
        "warmup": args.warmup,
        "repetitions": args.repetitions,
        "batch_sizes": args.batch_sizes,
        "epsilon": args.epsilon,
        "k": args.k,
        "seed": args.seed,
        "timing_note": "Synchronized wall clock; SPSA includes clean forward, random directions, and 2K perturbed examples.",
        "measurements": rows,
    }
    Path(output_json).write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    _write_csv(rows, output_csv)
    _plot(rows, output_plot)

    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow_phase4.db")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("SPSA-Vehicle-Uncertainty")
    with mlflow.start_run(run_name="Phase4_Runtime_Benchmark") as run:
        mlflow.log_params({
            "phase": 4, "model_name": metadata["model_name"],
            "checkpoint_sha256": metadata["checkpoint_sha256"],
            "code_revision": metadata["code_revision"], "device": str(device),
            "torch_version": torch.__version__, "warmup": args.warmup,
            "repetitions": args.repetitions, "batch_sizes": ",".join(map(str, args.batch_sizes)),
            "epsilon": args.epsilon, "k": args.k, "seed": args.seed,
            "input_shape": "3x224x224", "dataset_io_included": False,
        })
        for row in rows:
            prefix = f"{row['mode']}_batch_{row['batch_size']}"
            logged_metrics = {
                f"{prefix}_latency_batch_ms": row["latency_batch_ms"],
                f"{prefix}_latency_image_ms": row["latency_image_ms"],
                f"{prefix}_latency_std_ms": row["latency_batch_std_ms"],
                f"{prefix}_throughput_images_s": row["throughput_images_per_second"],
            }
            if row["peak_memory_mb"] is not None:
                logged_metrics[f"{prefix}_peak_memory_mb"] = row["peak_memory_mb"]
            mlflow.log_metrics(logged_metrics)
            if row["mode"] == "spsa":
                mlflow.log_metric(f"spsa_batch_{row['batch_size']}_latency_overhead_ratio",
                                  row["latency_overhead_ratio"])
        for path in (output_json, output_csv, output_plot):
            mlflow.log_artifact(path, artifact_path="phase4")
        run_id = run.info.run_id

    print(json.dumps({"results": output_json, "matrix": output_csv,
                      "plot": output_plot, "mlflow_run_id": run_id}, indent=2))


if __name__ == "__main__":
    main()

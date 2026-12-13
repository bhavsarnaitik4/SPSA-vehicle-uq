"""Create a compact figure from the saved Phase 2–4 result matrices."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def generate_summary(output_path: Path, root: Path = ROOT) -> Path:
    phase2 = json.loads((root / "artifacts/phase2_test_results.json").read_text())
    phase3 = json.loads((root / "artifacts/phase3_calibration_results.json").read_text())
    phase4 = json.loads((root / "artifacts/phase4_benchmark_results.json").read_text())

    conditions = phase2["conditions"]
    names = list(conditions)
    labels = [name.replace("blur_sigma_", "blur ").replace("resolution_", "res ") for name in names]
    positions = np.arange(len(names))

    figure, axes = plt.subplots(1, 3, figsize=(17, 5.2))
    for method, label, color in (
        ("s_dir", "SPSA s_dir", "darkorange"),
        ("msp_uncertainty", "MSP", "steelblue"),
        ("entropy", "Entropy", "forestgreen"),
    ):
        axes[0].plot(
            positions,
            [conditions[name]["error_detection"][method]["auroc"] for name in names],
            marker="o", label=label, color=color,
        )
    axes[0].axhline(0.5, linestyle="--", color="gray", linewidth=1)
    axes[0].set_title("Error ranking under degradation")
    axes[0].set_ylabel("Misclassification AUROC")
    axes[0].set_ylim(0.4, 1.0)
    axes[0].set_xticks(positions, labels, rotation=45, ha="right")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    calibration = phase3["primary_model_conditions"]
    calibration_names = list(calibration)
    calibration_labels = [name.replace("_", "\n") for name in calibration_names]
    x = np.arange(len(calibration_names))
    width = 0.36
    axes[1].bar(
        x - width / 2,
        [calibration[name]["uncalibrated"]["ece"] for name in calibration_names],
        width, label="Before", color="slateblue",
    )
    axes[1].bar(
        x + width / 2,
        [calibration[name]["temperature_scaled"]["ece"] for name in calibration_names],
        width, label="After clean-val temperature", color="darkorange",
    )
    axes[1].set_title("ResNet-50 test calibration")
    axes[1].set_ylabel("ECE (lower is better)")
    axes[1].set_xticks(x, calibration_labels)
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].legend(fontsize=8)

    rows = phase4["measurements"]
    batch_sizes = sorted({row["batch_size"] for row in rows})
    overhead = [next(row["latency_overhead_ratio"] for row in rows
                     if row["mode"] == "spsa" and row["batch_size"] == size)
                for size in batch_sizes]
    axes[2].bar([str(size) for size in batch_sizes], overhead,
                color="firebrick", width=0.58)
    axes[2].axhline(1.0, linestyle="--", color="gray", linewidth=1)
    axes[2].set_title("Full K=2 CPU latency cost")
    axes[2].set_xlabel("Batch size")
    axes[2].set_ylabel("SPSA / single-pass latency")
    axes[2].grid(axis="y", alpha=0.3)
    for index, value in enumerate(overhead):
        axes[2].text(index, value + 0.08, f"{value:.2f}×", ha="center")

    figure.suptitle("SPSA Vehicle Classifier: Cross-Phase Evidence", fontsize=15)
    figure.tight_layout(rect=(0, 0, 1, 0.93))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180)
    plt.close(figure)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=str(ROOT / "artifacts/final_synthesis_summary.png"))
    args = parser.parse_args()
    print(generate_summary(Path(args.output)))


if __name__ == "__main__":
    main()

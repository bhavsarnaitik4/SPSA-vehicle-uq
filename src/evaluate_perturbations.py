"""Evaluate uncertainty reliability under deterministic image degradations."""

import json
import os
from typing import Dict

import mlflow
import numpy as np
import torch
from tqdm import tqdm

from src import config
import matplotlib.pyplot as plt
from src.dataset import get_dataloaders, load_stanford_cars_7class
from src.degradations import apply_degradation, degradation_specs
from src.metrics import compute_classification_metrics, evaluate_misclassification_detection
from src.model import build_model
from src.evaluate_spsa import run_batched_evaluation


class DegradedLoader:
    """Apply one deterministic transform to each batch from a data loader."""

    def __init__(self, dataloader, kind: str, severity: float):
        self.dataloader = dataloader
        self.kind = kind
        self.severity = severity

    def __iter__(self):
        for images, targets in self.dataloader:
            yield apply_degradation(images, self.kind, self.severity), targets

    def __len__(self):
        return len(self.dataloader)


def summarize_condition(output: Dict[str, np.ndarray]) -> Dict:
    """Compute classification, error-detection and score-distribution summaries."""
    classification = compute_classification_metrics(output["targets"], output["preds"])
    scores = {name: output[name] for name in
              ("s_dir", "s_grad", "msp_uncertainty", "entropy")}
    detection = evaluate_misclassification_detection(
        output["targets"], output["preds"], scores
    )
    is_correct = output["targets"] == output["preds"]
    distributions = {}
    for name, values in scores.items():
        distributions[name] = {
            "mean": float(np.mean(values)),
            "correct_mean": float(np.mean(values[is_correct])) if np.any(is_correct) else None,
            "incorrect_mean": float(np.mean(values[~is_correct])) if np.any(~is_correct) else None,
        }
    return {
        "sample_count": int(len(output["targets"])),
        "classification": classification,
        "error_detection": detection["metrics"],
        "score_distributions": distributions,
    }


def plot_condition_metrics(result: Dict, output_path: str) -> str:
    """Plot classification accuracy and error-detection AUROC by condition."""
    names = list(result["conditions"])
    labels = [name.replace("_", "\n") for name in names]
    accuracy = [result["conditions"][name]["classification"]["top1_accuracy"] for name in names]
    methods = ("s_dir", "s_grad", "msp_uncertainty", "entropy")
    colors = ("darkorange", "purple", "steelblue", "forestgreen")

    figure, axes = plt.subplots(2, 1, figsize=(12, 9), sharex=True)
    axes[0].plot(range(len(names)), accuracy, marker="o", color="black")
    axes[0].set_ylabel("Top-1 accuracy")
    axes[0].set_ylim(0, 1)
    axes[0].set_title("Classifier accuracy under image degradation")
    axes[0].grid(True, linestyle="--", alpha=0.4)

    for method, color in zip(methods, colors):
        aurocs = [result["conditions"][name]["error_detection"][method]["auroc"]
                  for name in names]
        axes[1].plot(range(len(names)), aurocs, marker="o", label=method, color=color)
    axes[1].axhline(0.5, linestyle="--", color="gray", linewidth=1)
    axes[1].set_ylabel("Misclassification AUROC")
    axes[1].set_ylim(0, 1)
    axes[1].set_xticks(range(len(names)), labels, rotation=0)
    axes[1].set_title("Uncertainty error detection under image degradation")
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend(ncol=2)
    figure.tight_layout()
    figure.savefig(output_path, dpi=200)
    plt.close(figure)
    return output_path


def run_perturbation_evaluation(
    checkpoint_path: str = os.path.join(config.CHECKPOINT_DIR, f"{config.MODEL_NAME}_7class_best.pt"),
    batch_size: int = config.BATCH_SIZE,
    epsilon: float = 0.005,
    k: int = config.SPSA_K,
    seed: int = config.SPSA_SEED,
    split: str = "test",
) -> Dict:
    """Evaluate clean/degraded reliability using fixed settings and sample IDs.

    Epsilon is selected on validation data by the Phase 1 procedure and passed
    explicitly (default 0.005 from the recorded baseline). No Phase 2 choice is
    tuned on the test results.
    """
    if split not in {"val", "test"}:
        raise ValueError("split must be 'val' or 'test'")
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    # Keep split construction identical to Phase 1.
    train_ds, val_ds, test_ds, _, _, dataset_meta = load_stanford_cars_7class()
    _, val_loader, test_loader = get_dataloaders(train_ds, val_ds, test_ds, batch_size)
    base_loader = val_loader if split == "val" else test_loader

    device = config.DEVICE
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model_name = checkpoint.get("model_name", config.MODEL_NAME)
    model = build_model(model_name=model_name, num_classes=config.NUM_CLASSES, pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()

    conditions = {}
    for spec in tqdm(degradation_specs(config.IMAGE_SIZE), desc="Degradation conditions"):
        loader = (base_loader if spec["kind"] == "identity" else
                  DegradedLoader(base_loader, spec["kind"], spec["severity"]))
        output = run_batched_evaluation(
            model, loader, device, epsilon=epsilon, k=k, seed=seed
        )
        conditions[spec["name"]] = summarize_condition(output)

    result = {
        "model_name": model_name,
        "checkpoint": checkpoint_path,
        "split": split,
        "epsilon": epsilon,
        "spsa_k": k,
        "spsa_seed": seed,
        "input_coordinates": "ImageNet-normalized tensors; degradations applied in RGB [0,1]",
        "dataset": dataset_meta,
        "conditions": conditions,
    }

    os.makedirs(config.ARTIFACTS_DIR, exist_ok=True)
    result_path = os.path.join(config.ARTIFACTS_DIR, f"phase2_{split}_results.json")
    plot_path = os.path.join(config.ARTIFACTS_DIR, f"phase2_{split}_reliability.png")
    result["plot"] = plot_path
    plot_condition_metrics(result, plot_path)
    with open(result_path, "w") as result_file:
        json.dump(result, result_file, indent=2)

    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(config.EXPERIMENT_NAME)
    with mlflow.start_run(run_name=f"Phase2_Perturbation_{split}") as run:
        mlflow.log_params({
            "phase": "2",
            "model_name": model_name,
            "split": split,
            "epsilon": epsilon,
            "spsa_k": k,
            "spsa_seed": seed,
            "conditions": ",".join(conditions),
            "blur_sigmas": "0.5,1.5,3.0",
            "resolution_sizes": "112,56,28",
            **{f"dataset_{key}": value for key, value in dataset_meta.items()},
        })
        for condition, summary in conditions.items():
            mlflow.log_metric(f"{condition}_accuracy", summary["classification"]["top1_accuracy"])
            mlflow.log_metric(f"{condition}_macro_f1", summary["classification"]["macro_f1"])
            for method, metrics in summary["error_detection"].items():
                mlflow.log_metric(f"{condition}_{method}_auroc", metrics["auroc"])
                mlflow.log_metric(f"{condition}_{method}_auprc", metrics["auprc"])
        result["mlflow_run_id"] = run.info.run_id
        with open(result_path, "w") as result_file:
            json.dump(result, result_file, indent=2)
        mlflow.log_artifact(result_path, artifact_path="results")
        mlflow.log_artifact(plot_path, artifact_path="plots")
    return result

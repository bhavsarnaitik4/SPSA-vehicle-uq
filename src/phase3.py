"""Calibration and controlled backbone-comparison workflow (Phase 3)."""

import json
import os
from typing import Dict, Tuple

import mlflow
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch.optim import AdamW

from src import config
import matplotlib.pyplot as plt
from src.calibration import calibration_metrics, fit_temperature, reliability_bins
from src.dataset import get_dataloaders, load_stanford_cars_7class
from src.degradations import apply_degradation
from src.model import build_model


COMPARISON_MODELS = ("resnet50", "resnet18", "mobilenet_v3_small")
CALIBRATION_CONDITIONS = (
    ("clean", "identity", 0),
    ("blur_sigma_1.5", "blur", 1.5),
    ("resolution_56", "resolution", 56),
)


def _evaluate_logits(model, loader, device, degradation="identity", severity=0,
                     spsa_ensemble=False, epsilon=0.005, k=2, seed=42):
    model.eval()
    logits_parts, label_parts = [], []
    generator = torch.Generator(device=device).manual_seed(seed)
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            if degradation != "identity":
                images = apply_degradation(images, degradation, severity)
            if spsa_ensemble:
                batch, channels, height, width = images.shape
                delta = torch.randint(
                    0, 2, (batch, k, channels, height, width),
                    device=device, dtype=images.dtype, generator=generator,
                ) * 2.0 - 1.0
                expanded = images.unsqueeze(1).expand(batch, k, channels, height, width)
                plus = expanded + epsilon * delta
                minus = expanded - epsilon * delta
                points = torch.cat((plus, minus), dim=1).reshape(
                    batch * 2 * k, channels, height, width
                )
                batch_logits = model(points).view(batch, 2 * k, -1).mean(dim=1)
            else:
                batch_logits = model(images)
            logits_parts.append(batch_logits.cpu())
            label_parts.append(labels.cpu())
    return torch.cat(logits_parts), torch.cat(label_parts)


def _classification_metrics(logits: torch.Tensor, labels: torch.Tensor) -> Dict[str, float]:
    predictions = logits.argmax(dim=1)
    return {
        "accuracy": float((predictions == labels).float().mean().item()),
        "macro_f1": float(f1_score(labels.numpy(), predictions.numpy(), average="macro", zero_division=0)),
    }


def _train_comparison_model(model_name: str, train_loader, val_loader,
                            class_weights: torch.Tensor, epochs: int,
                            learning_rate: float, seed: int, output_dir: str) -> Dict:
    """Fine-tune each supported backbone with the same seeded epoch budget."""
    config.set_seed(seed)
    model = build_model(model_name=model_name, num_classes=config.NUM_CLASSES, pretrained=True)
    model.to(config.DEVICE)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    if model_name.startswith("resnet"):
        classifier = model.fc
    else:
        classifier = model.classifier[3]
    for parameter in classifier.parameters():
        parameter.requires_grad_(True)
    optimizer = AdamW(classifier.parameters(), lr=learning_rate, weight_decay=config.WEIGHT_DECAY)
    best_f1, best_epoch = -1.0, 0
    checkpoint_path = os.path.join(output_dir, f"{model_name}_phase3_best.pt")
    history = []

    for epoch in range(1, epochs + 1):
        # Keep the pretrained feature extractor and its batch-normalization
        # statistics frozen; only the replacement classification head learns.
        model.eval()
        for images, labels in train_loader:
            images = images.to(config.DEVICE)
            labels = labels.to(config.DEVICE)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(images), labels, weight=class_weights.to(config.DEVICE))
            loss.backward()
            optimizer.step()

        val_logits, val_labels = _evaluate_logits(model, val_loader, config.DEVICE)
        epoch_f1 = _classification_metrics(val_logits, val_labels)["macro_f1"]
        history.append({"epoch": epoch, "val_macro_f1": epoch_f1})
        if epoch_f1 > best_f1:
            best_f1, best_epoch = epoch_f1, epoch
            torch.save({
                "model_name": model_name,
                "model_state_dict": model.state_dict(),
                "seed": seed,
                "epochs": epochs,
                "best_epoch": best_epoch,
                "val_macro_f1": best_f1,
                "class_names": config.BODY_TYPES,
            }, checkpoint_path)

    return {"checkpoint": checkpoint_path, "best_epoch": best_epoch,
            "best_val_macro_f1": best_f1, "history": history}


def _load_model(checkpoint_path: str):
    checkpoint = torch.load(checkpoint_path, map_location=config.DEVICE, weights_only=False)
    model = build_model(checkpoint["model_name"], config.NUM_CLASSES, pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.to(config.DEVICE).eval(), checkpoint


def _plot_results(result: Dict, output_path: str) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(13, 5))
    models = list(result["model_comparison"])
    for metric, label in (("ece", "ECE"), ("brier_score", "Brier score"), ("nll", "NLL")):
        values = [result["model_comparison"][name]["test_clean"]["uncalibrated"][metric]
                  for name in models]
        axes[0].plot(models, values, marker="o", label=label)
    axes[0].set_title("Clean test calibration by backbone")
    axes[0].tick_params(axis="x", rotation=20)
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend()

    primary = result["primary_model_conditions"]
    names = list(primary)
    positions = np.arange(len(names))
    for key, label, color in (("uncalibrated", "Before scaling", "steelblue"),
                              ("temperature_scaled", "After scaling", "darkorange")):
        values = [primary[name][key]["ece"] for name in names]
        axes[1].plot(positions, values, marker="o", label=label, color=color)
    axes[1].set_xticks(positions, [name.replace("_", "\n") for name in names])
    axes[1].set_title("ResNet-50 ECE under corruption and SPSA inputs")
    axes[1].set_ylabel("Expected calibration error")
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=200)
    plt.close(figure)


def _plot_reliability_diagrams(reliability: Dict, output_path: str) -> None:
    """Plot top-label reliability curves before/after temperature scaling."""
    names = list(reliability)
    figure, axes = plt.subplots(2, 2, figsize=(11, 9), squeeze=False)
    for axis, name in zip(axes.flat, names):
        axis.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect")
        for key, label, color in (("uncalibrated", "Before scaling", "steelblue"),
                                  ("temperature_scaled", "After scaling", "darkorange")):
            bins = reliability[name][key]
            axis.plot(bins["confidence"], bins["accuracy"], marker="o",
                      label=label, color=color)
        axis.set_title(name.replace("_", " "))
        axis.set_xlabel("Mean confidence")
        axis.set_ylabel("Accuracy")
        axis.set_xlim(0, 1)
        axis.set_ylim(0, 1)
        axis.grid(True, linestyle="--", alpha=0.4)
        axis.legend()
    figure.suptitle("ResNet-50 reliability under perturbations")
    figure.tight_layout()
    figure.savefig(output_path, dpi=200)
    plt.close(figure)


def run_phase3(
    epochs: int = 3,
    batch_size: int = 64,
    learning_rate: float = 2e-4,
    seed: int = 42,
    calibration_bins: int = 15,
    spsa_epsilon: float = 0.005,
    spsa_k: int = 2,
) -> Dict:
    """Train controlled model variants, fit validation temperatures, and compare.

    Temperature is fit against clean validation logits for each model and
    applied unchanged to clean and perturbed test logits. The main ResNet-50
    model also gets blur, resolution, and two-sided SPSA-logit-ensemble
    calibration evaluation.
    """
    config.set_seed(seed)
    train_ds, val_ds, test_ds, _, class_weights, dataset_meta = load_stanford_cars_7class()
    train_loader, val_loader, test_loader = get_dataloaders(
        train_ds, val_ds, test_ds, batch_size=batch_size
    )
    checkpoint_dir = os.path.join(config.CHECKPOINT_DIR, "phase3")
    os.makedirs(checkpoint_dir, exist_ok=True)

    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(config.EXPERIMENT_NAME)
    with mlflow.start_run(run_name="Phase3_Calibration_Model_Comparison") as run:
        mlflow.log_params({
            "phase": "3", "comparison_models": ",".join(COMPARISON_MODELS),
            "epochs": epochs, "batch_size": batch_size,
            "learning_rate": learning_rate, "seed": seed,
            "calibration_bins": calibration_bins,
            "temperature_fit_split": "validation_clean_only",
            "spsa_epsilon": spsa_epsilon, "spsa_k": spsa_k,
            **{f"dataset_{key}": value for key, value in dataset_meta.items()},
        })
        trained = {}
        for model_name in COMPARISON_MODELS:
            trained[model_name] = _train_comparison_model(
                model_name, train_loader, val_loader, class_weights,
                epochs=epochs, learning_rate=learning_rate, seed=seed,
                output_dir=checkpoint_dir,
            )
            mlflow.log_metric(f"{model_name}_best_val_macro_f1", trained[model_name]["best_val_macro_f1"])
            mlflow.log_metric(f"{model_name}_best_epoch", trained[model_name]["best_epoch"])

        model_comparison = {}
        cached_logits = {}
        temperatures = {}
        for model_name, info in trained.items():
            model, _ = _load_model(info["checkpoint"])
            val_logits, val_labels = _evaluate_logits(model, val_loader, config.DEVICE)
            test_logits, test_labels = _evaluate_logits(model, test_loader, config.DEVICE)
            temperature, temp_fit_metrics = fit_temperature(val_logits, val_labels)
            temperatures[model_name] = temperature
            cached_logits[model_name] = {
                "val_logits": val_logits, "val_labels": val_labels,
                "test_logits": test_logits, "test_labels": test_labels,
            }
            probabilities = torch.softmax(test_logits, dim=1)
            scaled_probabilities = torch.softmax(test_logits / temperature, dim=1)
            model_comparison[model_name] = {
                "training": info,
                "temperature": temperature,
                "temperature_fit_validation": temp_fit_metrics,
                "test_clean": {
                    "classification": _classification_metrics(test_logits, test_labels),
                    "uncalibrated": calibration_metrics(probabilities, test_labels, calibration_bins),
                    "temperature_scaled": calibration_metrics(scaled_probabilities, test_labels, calibration_bins),
                },
            }

        primary_name = "resnet50"
        primary_model, _ = _load_model(trained[primary_name]["checkpoint"])
        primary_logits = cached_logits[primary_name]
        primary_condition_test_logits = {
            "clean": (primary_logits["test_logits"], primary_logits["test_labels"])
        }
        primary_conditions = {}
        # Reuse already collected clean val/test logits.
        for name, split_logits, labels in (
            ("clean", primary_logits["test_logits"], primary_logits["test_labels"]),
        ):
            temperature = temperatures[primary_name]
            primary_conditions[name] = {
                "uncalibrated": calibration_metrics(torch.softmax(split_logits, 1), labels, calibration_bins),
                "temperature_scaled": calibration_metrics(torch.softmax(split_logits / temperature, 1), labels, calibration_bins),
            }

        for condition, kind, severity in CALIBRATION_CONDITIONS[1:]:
            val_logits, val_labels = _evaluate_logits(
                primary_model, val_loader, config.DEVICE, kind, severity
            )
            test_logits, test_labels = _evaluate_logits(
                primary_model, test_loader, config.DEVICE, kind, severity
            )
            primary_condition_test_logits[condition] = (test_logits, test_labels)
            val_probs, test_probs = torch.softmax(val_logits, 1), torch.softmax(test_logits, 1)
            temperature = temperatures[primary_name]
            primary_conditions[condition] = {
                "validation_uncalibrated": calibration_metrics(val_probs, val_labels, calibration_bins),
                "uncalibrated": calibration_metrics(test_probs, test_labels, calibration_bins),
                "temperature_scaled": calibration_metrics(
                    torch.softmax(test_logits / temperature, 1), test_labels, calibration_bins
                ),
            }

        # Two-sided SPSA input perturbations, averaged over 2K logits per image.
        val_logits, val_labels = _evaluate_logits(
            primary_model, val_loader, config.DEVICE, spsa_ensemble=True,
            epsilon=spsa_epsilon, k=spsa_k, seed=seed,
        )
        test_logits, test_labels = _evaluate_logits(
            primary_model, test_loader, config.DEVICE, spsa_ensemble=True,
            epsilon=spsa_epsilon, k=spsa_k, seed=seed,
        )
        primary_condition_test_logits["spsa_input_ensemble"] = (test_logits, test_labels)
        temperature = temperatures[primary_name]
        primary_conditions["spsa_input_ensemble"] = {
            "validation_uncalibrated": calibration_metrics(torch.softmax(val_logits, 1), val_labels, calibration_bins),
            "uncalibrated": calibration_metrics(torch.softmax(test_logits, 1), test_labels, calibration_bins),
            "temperature_scaled": calibration_metrics(
                torch.softmax(test_logits / temperature, 1), test_labels, calibration_bins
            ),
        }

        # Reliability diagram data for unscaled and scaled ResNet-50 test logits.
        reliability = {}
        for condition in primary_conditions:
            logits, labels = primary_condition_test_logits[condition]
            reliability[condition] = {
                "uncalibrated": reliability_bins(torch.softmax(logits, 1), labels, calibration_bins),
                "temperature_scaled": reliability_bins(torch.softmax(logits / temperature, 1), labels, calibration_bins),
            }

        result = {
            "seed": seed, "epochs": epochs, "batch_size": batch_size,
            "calibration_bins": calibration_bins,
            "brier_convention": "mean over samples of sum over class squared errors",
            "ece_convention": "top-label, equal-width bins on [0,1], final endpoint included",
            "temperature_fit_split": "clean validation logits only",
            "temperature_application": "same fitted scalar applied without refitting to all test conditions",
            "spsa_perturbation": {
                "epsilon": spsa_epsilon,
                "k": spsa_k,
                "seed": seed,
                "aggregation": "mean logits over x+epsilon*delta and x-epsilon*delta for all K directions",
            },
            "dataset": dataset_meta,
            "model_comparison": model_comparison,
            "primary_model_conditions": primary_conditions,
            "reliability_bins": reliability,
            "mlflow_run_id": run.info.run_id,
        }

        os.makedirs(config.ARTIFACTS_DIR, exist_ok=True)
        result_path = os.path.join(config.ARTIFACTS_DIR, "phase3_calibration_results.json")
        plot_path = os.path.join(config.ARTIFACTS_DIR, "phase3_calibration_comparison.png")
        reliability_plot_path = os.path.join(config.ARTIFACTS_DIR, "phase3_reliability_diagrams.png")
        _plot_results(result, plot_path)
        _plot_reliability_diagrams(reliability, reliability_plot_path)
        with open(result_path, "w") as output:
            json.dump(result, output, indent=2)
        mlflow.log_artifact(result_path, artifact_path="results")
        mlflow.log_artifact(plot_path, artifact_path="plots")
        mlflow.log_artifact(reliability_plot_path, artifact_path="plots")
        for model_name, summary in model_comparison.items():
            for scope in ("uncalibrated", "temperature_scaled"):
                for metric, value in summary["test_clean"][scope].items():
                    mlflow.log_metric(f"{model_name}_test_clean_{scope}_{metric}", value)
        for condition, metrics in primary_conditions.items():
            for calibration, values in metrics.items():
                if calibration in {"uncalibrated", "temperature_scaled"}:
                    for metric, value in values.items():
                        mlflow.log_metric(f"resnet50_{condition}_{calibration}_{metric}", value)
        for model_name, temperature in temperatures.items():
            mlflow.log_param(f"{model_name}_temperature", temperature)
        mlflow.log_param("primary_temperature", temperatures[primary_name])
        result["plots"] = [plot_path, reliability_plot_path]
        with open(result_path, "w") as output:
            json.dump(result, output, indent=2)
        mlflow.log_artifact(result_path, artifact_path="results")
    return result

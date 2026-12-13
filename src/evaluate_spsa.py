import json
import os
from typing import Dict, List, Tuple
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix
import torch
from tqdm import tqdm
import mlflow
from mlflow.tracking import MlflowClient

from src import config
from src.dataset import load_stanford_cars_7class, get_dataloaders
from src.model import build_model
from src.spsa import compute_spsa_sensitivity
from src.metrics import (
    compute_classification_metrics,
    compute_uncertainty_baselines,
    evaluate_misclassification_detection
)

@torch.no_grad()
def run_batched_evaluation(
    model: torch.nn.Module,
    dataloader,
    device: torch.device,
    epsilon: float,
    k: int,
    seed: int = config.SPSA_SEED
) -> Dict[str, np.ndarray]:
    """
    Runs evaluation over dataloader computing clean logits, top-1 predictions,
    clean margins, SPSA directional sensitivity, SPSA gradient norm, MSP, and Entropy.
    """
    model.eval()
    all_targets = []
    all_preds = []
    all_margins = []
    all_s_dir = []
    all_s_grad = []
    all_msp = []
    all_entropy = []
    generator = torch.Generator(device=device).manual_seed(seed)

    for images, targets in tqdm(dataloader, desc=f"Eval (eps={epsilon}, K={k})", leave=False):
        images = images.to(device)
        targets = targets.to(device)

        # 1. Clean forward pass
        clean_logits = model(images)
        top1_preds = torch.argmax(clean_logits, dim=-1)

        # 2. Uncertainty baselines
        baselines = compute_uncertainty_baselines(clean_logits)

        # 3. Vectorized batched SPSA sensitivity
        spsa_out = compute_spsa_sensitivity(
            model=model,
            x=images,
            epsilon=epsilon,
            k=k,
            clean_logits=clean_logits,
            generator=generator
        )

        all_targets.extend(targets.cpu().numpy())
        all_preds.extend(top1_preds.cpu().numpy())
        all_margins.extend(spsa_out["clean_margin"].detach().cpu().numpy())
        all_s_dir.extend(spsa_out["s_dir"].detach().cpu().numpy())
        all_s_grad.extend(spsa_out["s_grad"].detach().cpu().numpy())
        all_msp.extend(baselines["msp_uncertainty"].detach().cpu().numpy())
        all_entropy.extend(baselines["entropy"].detach().cpu().numpy())

    return {
        "targets": np.array(all_targets),
        "preds": np.array(all_preds),
        "margins": np.array(all_margins),
        "s_dir": np.array(all_s_dir),
        "s_grad": np.array(all_s_grad),
        "msp_uncertainty": np.array(all_msp),
        "entropy": np.array(all_entropy)
    }


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, save_path: str):
    """Plots and saves normalized 7x7 confusion matrix."""
    cm = confusion_matrix(y_true, y_pred, normalize="true")
    plt.figure(figsize=(9, 7))
    sns.heatmap(
        cm,
        annot=True,
        fmt=".2%",
        cmap="Blues",
        xticklabels=config.BODY_TYPES,
        yticklabels=config.BODY_TYPES,
        cbar=True
    )
    plt.title("Normalized Confusion Matrix on Clean Test Set (7 Body Types)", fontsize=13, fontweight="bold")
    plt.xlabel("Predicted Class", fontsize=11)
    plt.ylabel("True Class", fontsize=11)
    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[*] Saved plot: {save_path}")


def plot_sensitivity_distribution(
    s_dir: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    mwu_pval: float,
    save_path: str
):
    """
    Plots side-by-side KDE/histogram + boxplot comparing S_dir for Correct vs Incorrect
    with median and Mann-Whitney U test p-value annotations.
    """
    is_correct = (y_true == y_pred)
    correct_vals = s_dir[is_correct]
    incorrect_vals = s_dir[~is_correct]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: KDE / Histogram
    sns.histplot(
        correct_vals,
        color="steelblue",
        label=f"Correct (n={len(correct_vals)})",
        kde=True,
        stat="density",
        common_norm=False,
        ax=axes[0],
        alpha=0.4
    )
    sns.histplot(
        incorrect_vals,
        color="crimson",
        label=f"Misclassified (n={len(incorrect_vals)})",
        kde=True,
        stat="density",
        common_norm=False,
        ax=axes[0],
        alpha=0.4
    )
    axes[0].set_title("SPSA Directional Sensitivity Density", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("SPSA Directional Sensitivity S_dir(x)", fontsize=11)
    axes[0].set_ylabel("Density", fontsize=11)
    axes[0].legend(loc="upper right")
    axes[0].grid(True, linestyle="--", alpha=0.5)

    # Right: Boxplot
    box_data = [correct_vals, incorrect_vals]
    bp = axes[1].boxplot(
        box_data,
        labels=["Correct", "Misclassified"],
        patch_artist=True,
        showmeans=True,
        medianprops=dict(color="black", linewidth=2),
        meanprops=dict(marker="o", markeredgecolor="black", markerfacecolor="gold")
    )
    colors = ["lightblue", "lightcoral"]
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)

    med_corr = np.median(correct_vals) if len(correct_vals) > 0 else 0
    med_inc = np.median(incorrect_vals) if len(incorrect_vals) > 0 else 0

    axes[1].text(
        0.05, 0.90,
        f"Correct Median: {med_corr:.4f}\nMisclass Median: {med_inc:.4f}\nMWU p-value: {mwu_pval:.2e}",
        transform=axes[1].transAxes,
        fontsize=10,
        bbox=dict(boxstyle="round,pad=0.5", facecolor="wheat", alpha=0.5)
    )
    axes[1].set_title("SPSA Directional Sensitivity Boxplot", fontsize=12, fontweight="bold")
    axes[1].set_ylabel("S_dir(x)", fontsize=11)
    axes[1].grid(True, linestyle="--", alpha=0.5)

    plt.suptitle("SPSA Margin Sensitivity: Correct vs. Misclassified Predictions", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[*] Saved plot: {save_path}")


def plot_margin_vs_sensitivity(
    margins: np.ndarray,
    s_dir: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    save_path: str
):
    """Plots scatter of clean logit margin M(x) vs S_dir(x), color-coded by correctness."""
    is_correct = (y_true == y_pred)
    plt.figure(figsize=(9, 6))

    plt.scatter(
        margins[is_correct],
        s_dir[is_correct],
        color="steelblue",
        alpha=0.5,
        s=20,
        label="Correct"
    )
    plt.scatter(
        margins[~is_correct],
        s_dir[~is_correct],
        color="crimson",
        alpha=0.7,
        s=30,
        label="Misclassified",
        edgecolors="black",
        linewidths=0.5
    )

    plt.xlabel("Clean Logit Margin M(x) = z_{c1} - z_{c2}", fontsize=11)
    plt.ylabel("SPSA Directional Sensitivity S_dir(x)", fontsize=11)
    plt.title("Clean Margin vs. SPSA Directional Sensitivity", fontsize=13, fontweight="bold")
    plt.legend(loc="upper right", frameon=True)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[*] Saved plot: {save_path}")


def plot_misclassification_roc(roc_curves: Dict[str, Dict], metrics: Dict[str, Dict], save_path: str):
    """Plots overlaid ROC curves comparing S_dir, S_grad, MSP, and Entropy."""
    plt.figure(figsize=(8, 6))

    labels_map = {
        "s_dir": "SPSA Dir Sensitivity",
        "s_grad": "SPSA Grad Norm",
        "msp_uncertainty": "MSP Uncertainty",
        "entropy": "Predictive Entropy"
    }
    colors_map = {
        "s_dir": "darkorange",
        "s_grad": "purple",
        "msp_uncertainty": "steelblue",
        "entropy": "forestgreen"
    }

    for key in ["s_dir", "s_grad", "msp_uncertainty", "entropy"]:
        if key in roc_curves and key in metrics:
            fpr = roc_curves[key]["fpr"]
            tpr = roc_curves[key]["tpr"]
            auroc = metrics[key]["auroc"]
            label = f"{labels_map.get(key, key)} (AUROC = {auroc:.3f})"
            color = colors_map.get(key, "gray")
            plt.plot(fpr, tpr, label=label, color=color, linewidth=2)

    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", alpha=0.7, label="Chance (AUROC = 0.500)")
    plt.xlabel("False Positive Rate (1 - Specificity)", fontsize=11)
    plt.ylabel("True Positive Rate (Sensitivity)", fontsize=11)
    plt.title("Misclassification Detection ROC Curves", fontsize=13, fontweight="bold")
    plt.legend(loc="lower right", frameon=True, fontsize=10)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[*] Saved plot: {save_path}")


def run_evaluation(
    checkpoint_path: str = os.path.join(config.CHECKPOINT_DIR, f"{config.MODEL_NAME}_7class_best.pt"),
    k: int = config.SPSA_K,
    batch_size: int = config.BATCH_SIZE
) -> Dict:
    """
    Executes Phase 2:
    - Step A: Epsilon sweep on validation set to find optimal epsilon*
    - Step B: Final evaluation on clean test set using epsilon* and K
    - Generates 4 diagnostic plots and logs everything to MLflow
    """
    device = config.DEVICE
    print(f"[Phase 2] Initializing evaluation on device: {device}")
    os.makedirs(config.ARTIFACTS_DIR, exist_ok=True)

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found at '{checkpoint_path}'. Run training first.")

    # Load dataset splits
    train_ds, val_ds, test_ds, orig_to_target, _, meta = load_stanford_cars_7class()
    _, val_loader, test_loader = get_dataloaders(train_ds, val_ds, test_ds, batch_size=batch_size)

    # Load model checkpoint
    print(f"Loading checkpoint from: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = build_model(
        model_name=checkpoint.get("model_name", config.MODEL_NAME),
        num_classes=config.NUM_CLASSES,
        pretrained=False
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(config.EXPERIMENT_NAME)

    with mlflow.start_run(run_name="Phase2_SPSA_Evaluation") as run:
        print(f"[MLflow Phase 2] Active Run ID: {run.info.run_id}")
        mlflow.log_params({
            "model_name": checkpoint.get("model_name", config.MODEL_NAME),
            "spsa_k": k,
            "spsa_seed": config.SPSA_SEED,
            "epsilon_candidates": ",".join(map(str, config.SPSA_EPSILONS)),
            "epsilon_selection_metric": "validation_s_dir_auroc",
            "spsa_input_coordinates": "ImageNet-normalized tensor values"
        })

        # -------------------------------------------------------------
        # Step A: Epsilon Sweep on Validation Set
        # -------------------------------------------------------------
        print("\n=== Step A: Epsilon Sweep on Validation Set ===")
        sweep_results = {}
        best_eps = config.SPSA_EPSILONS[0]
        best_val_auroc = -1.0

        for eps in config.SPSA_EPSILONS:
            print(f"Evaluating epsilon={eps} with K={k} on val set...")
            val_out = run_batched_evaluation(model, val_loader, device, epsilon=eps, k=k)
            scores_dict = {
                "s_dir": val_out["s_dir"],
                "s_grad": val_out["s_grad"],
                "msp_uncertainty": val_out["msp_uncertainty"],
                "entropy": val_out["entropy"]
            }
            det_results = evaluate_misclassification_detection(
                y_true=val_out["targets"],
                y_pred=val_out["preds"],
                uncertainty_scores=scores_dict
            )
            s_dir_auroc = det_results["metrics"]["s_dir"]["auroc"]
            s_grad_auroc = det_results["metrics"]["s_grad"]["auroc"]
            sweep_results[str(eps)] = {
                "s_dir_auroc": s_dir_auroc,
                "s_grad_auroc": s_grad_auroc,
                "msp_auroc": det_results["metrics"]["msp_uncertainty"]["auroc"],
                "entropy_auroc": det_results["metrics"]["entropy"]["auroc"]
            }
            print(f"Val eps={eps} -> S_dir AUROC: {s_dir_auroc:.4f}, S_grad AUROC: {s_grad_auroc:.4f}")
            mlflow.log_metrics({
                f"val_eps_{eps}_s_dir_auroc": s_dir_auroc,
                f"val_eps_{eps}_s_grad_auroc": s_grad_auroc
            })

            # Track optimal epsilon by directional sensitivity AUROC
            if s_dir_auroc > best_val_auroc:
                best_val_auroc = s_dir_auroc
                best_eps = eps

        print(f"\n[*] Optimal Epsilon selected: eps* = {best_eps} (Val S_dir AUROC: {best_val_auroc:.4f})")
        mlflow.log_params({
            "optimal_epsilon": best_eps,
            "val_best_s_dir_auroc": best_val_auroc
        })

        # -------------------------------------------------------------
        # Step B: Final Evaluation on Clean Test Set
        # -------------------------------------------------------------
        print("\n=== Step B: Clean Test Set Evaluation ===")
        test_out = run_batched_evaluation(model, test_loader, device, epsilon=best_eps, k=k)
        
        # Classification performance
        cls_metrics = compute_classification_metrics(test_out["targets"], test_out["preds"])
        test_acc = cls_metrics["top1_accuracy"]
        test_f1 = cls_metrics["macro_f1"]
        print(f"Clean Test Top-1 Accuracy: {test_acc:.4f} ({test_acc*100:.2f}%)")
        print(f"Clean Test Macro F1 Score: {test_f1:.4f}")

        # Misclassification detection metrics
        test_scores = {
            "s_dir": test_out["s_dir"],
            "s_grad": test_out["s_grad"],
            "msp_uncertainty": test_out["msp_uncertainty"],
            "entropy": test_out["entropy"]
        }
        test_eval = evaluate_misclassification_detection(
            y_true=test_out["targets"],
            y_pred=test_out["preds"],
            uncertainty_scores=test_scores
        )

        # Log metrics to MLflow
        mlflow.log_metrics({
            "test_top1_accuracy": test_acc,
            "test_macro_f1": test_f1,
            "test_s_dir_auroc": test_eval["metrics"]["s_dir"]["auroc"],
            "test_s_dir_auprc": test_eval["metrics"]["s_dir"]["auprc"],
            "test_s_grad_auroc": test_eval["metrics"]["s_grad"]["auroc"],
            "test_s_grad_auprc": test_eval["metrics"]["s_grad"]["auprc"],
            "test_msp_auroc": test_eval["metrics"]["msp_uncertainty"]["auroc"],
            "test_msp_auprc": test_eval["metrics"]["msp_uncertainty"]["auprc"],
            "test_entropy_auroc": test_eval["metrics"]["entropy"]["auroc"],
            "test_entropy_auprc": test_eval["metrics"]["entropy"]["auprc"]
        })

        # -------------------------------------------------------------
        # Diagnostic Visualizations
        # -------------------------------------------------------------
        cm_path = os.path.join(config.ARTIFACTS_DIR, "confusion_matrix_clean.png")
        plot_confusion_matrix(test_out["targets"], test_out["preds"], cm_path)

        dist_path = os.path.join(config.ARTIFACTS_DIR, "spsa_sensitivity_distribution.png")
        plot_sensitivity_distribution(
            s_dir=test_out["s_dir"],
            y_true=test_out["targets"],
            y_pred=test_out["preds"],
            mwu_pval=test_eval["metrics"]["s_dir"]["mann_whitney_u_pvalue"],
            save_path=dist_path
        )

        scatter_path = os.path.join(config.ARTIFACTS_DIR, "margin_vs_sensitivity_scatter.png")
        plot_margin_vs_sensitivity(
            margins=test_out["margins"],
            s_dir=test_out["s_dir"],
            y_true=test_out["targets"],
            y_pred=test_out["preds"],
            save_path=scatter_path
        )

        roc_path = os.path.join(config.ARTIFACTS_DIR, "misclassification_roc.png")
        plot_misclassification_roc(
            roc_curves=test_eval["roc_curves"],
            metrics=test_eval["metrics"],
            save_path=roc_path
        )

        # Log all plots to MLflow
        for p in [cm_path, dist_path, scatter_path, roc_path]:
            mlflow.log_artifact(p, artifact_path="plots")

        # Compile final results JSON
        final_results = {
            "model_name": checkpoint.get("model_name", config.MODEL_NAME),
            "optimal_epsilon": best_eps,
            "spsa_k": k,
            "spsa_seed": config.SPSA_SEED,
            "spsa_input_coordinates": "ImageNet-normalized tensor values",
            "epsilon_sweep_val": sweep_results,
            "classification_metrics": cls_metrics,
            "misclassification_detection": {
                "total_test_samples": test_eval["total_samples"],
                "correct_samples": test_eval["correct_samples"],
                "misclassified_samples": test_eval["misclassified_samples"],
                "metrics": test_eval["metrics"]
            }
        }

        results_json_path = os.path.join(config.ARTIFACTS_DIR, "phase1_2_results.json")
        with open(results_json_path, "w") as f:
            json.dump(final_results, f, indent=2)
        print(f"[*] Saved results summary to: {results_json_path}")
        mlflow.log_artifact(results_json_path, artifact_path="results")

    return final_results

if __name__ == "__main__":
    run_evaluation()


from typing import Dict, Tuple
import numpy as np
import torch
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve
)

def compute_uncertainty_baselines(logits: torch.Tensor) -> Dict[str, torch.Tensor]:
    """
    Computes single-pass uncertainty baselines from clean logits:
    - MSP Uncertainty: u_MSP(x) = 1 - max_c p_c(x)
    - Predictive Entropy: H(x) = - sum_{c=1}^C p_c(x) * log(p_c(x) + 1e-12)
    """
    probs = torch.softmax(logits, dim=-1)
    msp_uncertainty = 1.0 - torch.max(probs, dim=-1).values
    entropy = -torch.sum(probs * torch.log(probs + 1e-12), dim=-1)
    return {
        "probs": probs,
        "msp_uncertainty": msp_uncertainty,
        "entropy": entropy
    }


def compute_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Computes Top-1 Accuracy and Macro F1 score."""
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    return {
        "top1_accuracy": float(acc),
        "macro_f1": float(macro_f1)
    }


def compute_distribution_stats(values: np.ndarray) -> Dict[str, float]:
    """Computes sample count, mean, std, median, and IQR (Q3 - Q1)."""
    if len(values) == 0:
        return {"count": 0, "mean": 0.0, "std": 0.0, "median": 0.0, "iqr": 0.0}
    q75, q25 = np.percentile(values, [75, 25])
    return {
        "count": int(len(values)),
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "median": float(np.median(values)),
        "iqr": float(q75 - q25)
    }


def evaluate_misclassification_detection(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    uncertainty_scores: Dict[str, np.ndarray]
) -> Dict:
    """
    Evaluates misclassification detection where binary target y_misc = (y_pred != y_true).
    Computes AUROC, AUPRC, bucket stats (Correct vs Incorrect), and Mann-Whitney U test p-value.
    """
    y_misc = (y_pred != y_true).astype(int)
    correct_mask = (y_misc == 0)
    incorrect_mask = (y_misc == 1)

    results = {
        "total_samples": int(len(y_true)),
        "correct_samples": int(np.sum(correct_mask)),
        "misclassified_samples": int(np.sum(incorrect_mask)),
        "metrics": {},
        "roc_curves": {}
    }

    num_misclassified = np.sum(incorrect_mask)
    can_compute_roc = (num_misclassified > 0) and (num_misclassified < len(y_true))

    for score_name, scores in uncertainty_scores.items():
        correct_vals = scores[correct_mask]
        incorrect_vals = scores[incorrect_mask]

        correct_stats = compute_distribution_stats(correct_vals)
        incorrect_stats = compute_distribution_stats(incorrect_vals)

        # Mann-Whitney U test
        if len(correct_vals) > 0 and len(incorrect_vals) > 0:
            mwu_stat, mwu_pval = stats.mannwhitneyu(
                incorrect_vals, correct_vals, alternative="two-sided"
            )
        else:
            mwu_stat, mwu_pval = 0.0, 1.0

        if can_compute_roc:
            auroc = float(roc_auc_score(y_misc, scores))
            auprc = float(average_precision_score(y_misc, scores))
            fpr, tpr, thresholds = roc_curve(y_misc, scores)
            roc_data = {
                "fpr": fpr.tolist(),
                "tpr": tpr.tolist()
            }
        else:
            auroc = 0.5
            auprc = float(np.mean(y_misc))
            roc_data = {"fpr": [0.0, 1.0], "tpr": [0.0, 1.0]}

        results["metrics"][score_name] = {
            "auroc": auroc,
            "auprc": auprc,
            "mann_whitney_u_statistic": float(mwu_stat),
            "mann_whitney_u_pvalue": float(mwu_pval),
            "correct_stats": correct_stats,
            "incorrect_stats": incorrect_stats
        }
        results["roc_curves"][score_name] = roc_data

    return results


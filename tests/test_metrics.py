import numpy as np
import pytest

from src.metrics import evaluate_misclassification_detection


def test_misclassification_detection_uses_high_score_for_error():
    result = evaluate_misclassification_detection(
        y_true=np.array([0, 1, 0, 1]),
        y_pred=np.array([0, 0, 0, 0]),
        uncertainty_scores={"toy": np.array([0.1, 0.9, 0.2, 0.8])},
    )
    assert result["total_samples"] == 4
    assert result["correct_samples"] == 2
    assert result["misclassified_samples"] == 2
    assert result["metrics"]["toy"]["auroc"] == pytest.approx(1.0)
    assert result["metrics"]["toy"]["auprc"] == pytest.approx(1.0)


@pytest.mark.parametrize("y_true,y_pred", [
    (np.array([0, 1]), np.array([0, 1])),
    (np.array([0, 1]), np.array([1, 0])),
])
def test_degenerate_correctness_labels_return_documented_roc_fallback(y_true, y_pred):
    result = evaluate_misclassification_detection(
        y_true, y_pred, {"score": np.array([0.2, 0.8])}
    )
    assert result["metrics"]["score"]["auroc"] == pytest.approx(0.5)
    assert result["roc_curves"]["score"] == {"fpr": [0.0, 1.0], "tpr": [0.0, 1.0]}

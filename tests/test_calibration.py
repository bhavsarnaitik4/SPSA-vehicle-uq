import pytest
import torch
from torch import nn

from src.calibration import calibration_metrics, fit_temperature, reliability_bins
from src.model import build_model
from src.phase3 import _evaluate_logits, _plot_reliability_diagrams


def test_calibration_metrics_match_hand_computed_multiclass_example():
    probabilities = torch.tensor([[0.8, 0.2], [0.4, 0.6], [0.6, 0.4]])
    labels = torch.tensor([0, 0, 1])
    metrics = calibration_metrics(probabilities, labels, bins=10)
    assert metrics["brier_score"] == pytest.approx((0.08 + 0.72 + 0.72) / 3)
    assert metrics["accuracy"] == pytest.approx(1 / 3)
    assert metrics["ece"] > 0
    assert metrics["nll"] > 0


def test_ece_includes_confidence_one_in_last_bin():
    probabilities = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    metrics = calibration_metrics(probabilities, torch.tensor([0, 1]), bins=5)
    bins = reliability_bins(probabilities, torch.tensor([0, 1]), bins=5)
    assert metrics["ece"] == pytest.approx(0.0)
    assert sum(bins["count"]) == 2
    assert bins["confidence"] == [1.0]


def test_temperature_is_positive_and_reduces_nll_on_overconfident_logits():
    logits = torch.tensor([[4.0, 0.0], [0.0, 4.0], [3.0, 0.0], [0.0, 3.0]])
    labels = torch.tensor([0, 0, 0, 1])
    temperature, fit = fit_temperature(logits, labels)
    assert temperature > 0
    assert torch.equal(logits.argmax(1), (logits / temperature).argmax(1))
    assert fit["after"]["nll"] < fit["before"]["nll"]


@pytest.mark.parametrize("probabilities,labels,bins", [
    (torch.tensor([[0.4, 0.4]]), torch.tensor([0]), 10),
    (torch.tensor([[0.5, 0.5]]), torch.tensor([0, 1]), 10),
    (torch.tensor([[0.5, 0.5]]), torch.tensor([0]), 0),
])
def test_calibration_metrics_reject_invalid_inputs(probabilities, labels, bins):
    with pytest.raises(ValueError):
        calibration_metrics(probabilities, labels, bins)


def test_temperature_fit_requires_nonempty_matching_validation_data():
    with pytest.raises(ValueError):
        fit_temperature(torch.empty(0, 2), torch.empty(0, dtype=torch.long))
    with pytest.raises(ValueError):
        fit_temperature(torch.ones(2, 2), torch.ones(1, dtype=torch.long))


def test_spsa_logit_ensemble_is_repeatable_and_preserves_labels():
    model = nn.Sequential(nn.Flatten(), nn.Linear(12, 3))
    images = torch.arange(24, dtype=torch.float32).reshape(2, 3, 2, 2) / 24
    labels = torch.tensor([0, 2])
    loader = [(images, labels)]
    first = _evaluate_logits(model, loader, torch.device("cpu"), spsa_ensemble=True,
                             epsilon=0.01, k=2, seed=5)
    second = _evaluate_logits(model, loader, torch.device("cpu"), spsa_ensemble=True,
                              epsilon=0.01, k=2, seed=5)
    assert first[0].shape == (2, 3)
    torch.testing.assert_close(first[0], second[0])
    torch.testing.assert_close(first[1], labels)


def test_reliability_diagram_plotter_writes_image(tmp_path):
    bins = {"confidence": [0.6, 0.9], "accuracy": [0.5, 1.0], "count": [4, 2]}
    data = {name: {"uncalibrated": bins, "temperature_scaled": bins}
            for name in ("clean", "blur", "resolution", "spsa_input_ensemble")}
    target = tmp_path / "reliability.png"
    _plot_reliability_diagrams(data, str(target))
    assert target.is_file() and target.stat().st_size > 0


def test_supported_backbones_share_seven_logit_calibration_contract():
    images = torch.randn(1, 3, 64, 64)
    labels = torch.tensor([2])
    for name in ("resnet50", "resnet18", "mobilenet_v3_small"):
        model = build_model(name, num_classes=7, pretrained=False).eval()
        with torch.no_grad():
            logits = model(images)
            probabilities = torch.softmax(logits, dim=1)
        assert logits.shape == (1, 7)
        metrics = calibration_metrics(probabilities, labels, bins=5)
        assert all(torch.isfinite(torch.tensor(value)) for value in metrics.values())

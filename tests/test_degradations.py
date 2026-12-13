import numpy as np
import pytest
import torch

from src.degradations import apply_degradation, degradation_specs
from src.evaluate_perturbations import plot_condition_metrics, summarize_condition


def normalized_checkerboard(batch=2, size=32):
    coordinates = torch.arange(size)
    pattern = ((coordinates[:, None] // 4 + coordinates[None, :] // 4) % 2).float()
    pixels = pattern.view(1, 1, size, size).expand(batch, 3, size, size).clone()
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    return (pixels - mean) / std


def total_variation(images):
    return ((images[..., 1:, :] - images[..., :-1, :]).abs().mean() +
            (images[..., :, 1:] - images[..., :, :-1]).abs().mean())


def test_identity_is_exact_and_does_not_mutate_input():
    image = normalized_checkerboard(batch=1)
    before = image.clone()
    output = apply_degradation(image, "identity", 0)
    torch.testing.assert_close(output, image, rtol=0, atol=0)
    torch.testing.assert_close(image, before, rtol=0, atol=0)
    assert output.shape == image.shape and output.dtype == image.dtype


@pytest.mark.parametrize("kind,severity", [("blur", 1.5), ("resolution", 8)])
def test_degradations_preserve_batch_contract_and_reduce_high_frequency(kind, severity):
    image = normalized_checkerboard()
    output = apply_degradation(image, kind, severity)
    assert output.shape == image.shape
    assert output.dtype == image.dtype
    assert torch.isfinite(output).all()
    assert total_variation(output) < total_variation(image)


def test_single_image_input_is_supported_and_output_is_repeatable():
    image = normalized_checkerboard(batch=1)[0]
    a = apply_degradation(image, "blur", 0.5)
    b = apply_degradation(image, "blur", 0.5)
    assert a.shape == image.shape
    torch.testing.assert_close(a, b)


def test_invalid_degradation_inputs_are_rejected():
    with pytest.raises(ValueError, match="Unsupported"):
        apply_degradation(normalized_checkerboard(1), "noise", 1)
    with pytest.raises(ValueError, match="severity"):
        apply_degradation(normalized_checkerboard(1), "blur", 0)
    with pytest.raises(ValueError, match="3 RGB"):
        apply_degradation(torch.zeros(1, 1, 8, 8), "blur", 1)


def test_condition_specs_have_clean_and_six_declared_levels():
    specs = degradation_specs()
    assert len(specs) == 7
    assert specs[0]["name"] == "clean"
    assert [s["severity"] for s in specs if s["kind"] == "blur"] == [0.5, 1.5, 3.0]
    assert [s["severity"] for s in specs if s["kind"] == "resolution"] == [112, 56, 28]


@pytest.mark.parametrize("kind,severities", [
    ("blur", [0.5, 1.5, 3.0]),
    ("resolution", [16, 8, 4]),
])
def test_increasing_degradation_severity_reduces_checkerboard_detail(kind, severities):
    image = normalized_checkerboard(batch=1)
    detail = [total_variation(apply_degradation(image, kind, s)).item() for s in severities]
    assert detail[0] > detail[1] > detail[2]


def test_condition_summary_reports_all_uncertainty_methods():
    output = {
        "targets": np.array([0, 1, 0, 1]),
        "preds": np.array([0, 0, 0, 0]),
        "s_dir": np.array([0.1, 0.9, 0.2, 0.8]),
        "s_grad": np.array([0.2, 0.8, 0.3, 0.7]),
        "msp_uncertainty": np.array([0.1, 0.9, 0.2, 0.8]),
        "entropy": np.array([0.1, 0.9, 0.2, 0.8]),
    }
    result = summarize_condition(output)
    assert result["sample_count"] == 4
    assert result["classification"]["top1_accuracy"] == pytest.approx(0.5)
    assert set(result["error_detection"]) == {"s_dir", "s_grad", "msp_uncertainty", "entropy"}
    assert result["error_detection"]["s_dir"]["auroc"] == pytest.approx(1.0)
    assert result["score_distributions"]["s_dir"]["incorrect_mean"] == pytest.approx(0.85)


def test_plotter_writes_a_visual_summary(tmp_path):
    summary = {
        "conditions": {
            "clean": {
                "classification": {"top1_accuracy": 0.8},
                "error_detection": {m: {"auroc": 0.7} for m in
                                     ("s_dir", "s_grad", "msp_uncertainty", "entropy")},
            }
        }
    }
    target = tmp_path / "phase2.png"
    plot_condition_metrics(summary, str(target))
    assert target.is_file() and target.stat().st_size > 0

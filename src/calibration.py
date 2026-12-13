"""Probability calibration metrics and validation-only temperature scaling."""

from typing import Dict, Tuple

import torch
import torch.nn.functional as F


def calibration_metrics(
    probabilities: torch.Tensor,
    labels: torch.Tensor,
    bins: int = 15,
) -> Dict[str, float]:
    """Return top-label ECE, multiclass Brier score, NLL, and accuracy.

    ECE uses equal-width confidence bins on [0,1], with the right endpoint
    included in the final bin. Brier score is the mean per-example sum of
    squared class-probability errors (range 0..2 for multiclass probabilities).
    """
    if probabilities.ndim != 2 or labels.ndim != 1:
        raise ValueError("Expected probabilities (N,C) and labels (N,)")
    if probabilities.shape[0] != labels.shape[0] or probabilities.shape[0] == 0:
        raise ValueError("Probabilities and labels must have the same non-zero sample count")
    if bins <= 0:
        raise ValueError("bins must be positive")
    if not torch.isfinite(probabilities).all():
        raise ValueError("Probabilities must be finite")
    expected_sums = torch.ones(probabilities.shape[0], device=probabilities.device, dtype=probabilities.dtype)
    if not torch.allclose(probabilities.sum(dim=1), expected_sums, atol=1e-5):
        raise ValueError("Each probability row must sum to one")

    labels = labels.to(device=probabilities.device, dtype=torch.long)
    confidences, predictions = probabilities.max(dim=1)
    correctness = predictions.eq(labels).to(probabilities.dtype)
    bin_ids = torch.clamp((confidences * bins).long(), max=bins - 1)
    ece = probabilities.new_zeros(())
    for bin_idx in range(bins):
        mask = bin_ids == bin_idx
        if mask.any():
            ece += mask.float().mean() * torch.abs(correctness[mask].mean() - confidences[mask].mean())

    one_hot = F.one_hot(labels, num_classes=probabilities.shape[1]).to(probabilities.dtype)
    brier = torch.sum((probabilities - one_hot) ** 2, dim=1).mean()
    nll = F.nll_loss(torch.log(probabilities.clamp_min(1e-12)), labels)
    accuracy = correctness.mean()
    return {
        "ece": float(ece.item()),
        "brier_score": float(brier.item()),
        "nll": float(nll.item()),
        "accuracy": float(accuracy.item()),
    }


def fit_temperature(
    validation_logits: torch.Tensor,
    validation_labels: torch.Tensor,
    max_iter: int = 100,
) -> Tuple[float, Dict[str, float]]:
    """Fit one positive scalar temperature by minimizing validation NLL only."""
    if validation_logits.ndim != 2 or validation_labels.ndim != 1:
        raise ValueError("Expected validation logits (N,C) and labels (N,)")
    if validation_logits.shape[0] != validation_labels.shape[0] or validation_logits.shape[0] == 0:
        raise ValueError("Validation logits and labels need matching non-zero sample counts")
    if max_iter <= 0:
        raise ValueError("max_iter must be positive")

    logits = validation_logits.detach()
    labels = validation_labels.to(device=logits.device, dtype=torch.long)
    log_temperature = torch.zeros((), device=logits.device, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_temperature], lr=0.1, max_iter=max_iter)

    def closure():
        optimizer.zero_grad()
        loss = F.cross_entropy(logits / log_temperature.exp(), labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    temperature = float(log_temperature.detach().exp().clamp(1e-3, 1e3).item())
    before = calibration_metrics(torch.softmax(logits, dim=1), labels)
    after = calibration_metrics(torch.softmax(logits / temperature, dim=1), labels)
    return temperature, {"before": before, "after": after}


def reliability_bins(probabilities: torch.Tensor, labels: torch.Tensor, bins: int = 15) -> Dict[str, list]:
    """Return populated equal-width top-label confidence bins for reliability plots."""
    confidences, predictions = probabilities.max(dim=1)
    correctness = predictions.eq(labels.to(predictions.device)).float()
    bin_ids = torch.clamp((confidences * bins).long(), max=bins - 1)
    result = {"confidence": [], "accuracy": [], "count": []}
    for bin_idx in range(bins):
        mask = bin_ids == bin_idx
        if mask.any():
            result["confidence"].append(float(confidences[mask].mean().item()))
            result["accuracy"].append(float(correctness[mask].mean().item()))
            result["count"].append(int(mask.sum().item()))
    return result

import pytest
import torch
from torch import nn

from src.spsa import compute_spsa_sensitivity


class LinearMargin(nn.Module):
    """Two-class linear model whose class-0 minus class-1 margin is 2*x0-x1."""

    def forward(self, x):
        margin = 2 * x.flatten(1)[:, 0] - x.flatten(1)[:, 1]
        return torch.stack((margin, torch.zeros_like(margin)), dim=1)


class ConstantModel(nn.Module):
    def forward(self, x):
        return torch.zeros((x.shape[0], 2), dtype=x.dtype, device=x.device)


def test_spsa_matches_finite_difference_for_linear_model():
    x = torch.tensor([[[[1.0, 0.0]]]])
    seed, epsilon, k = 17, 0.1, 3
    generator = torch.Generator().manual_seed(seed)

    result = compute_spsa_sensitivity(
        LinearMargin(), x, epsilon=epsilon, k=k, generator=generator
    )

    replay = torch.Generator().manual_seed(seed)
    delta = torch.randint(0, 2, (1, k, 1, 1, 2), generator=replay).float() * 2 - 1
    expected_slopes = 2 * delta[:, :, 0, 0, 0] - delta[:, :, 0, 0, 1]
    assert result["clean_margin"].tolist() == pytest.approx([2.0])
    assert result["top1_class"].tolist() == [0]
    assert result["runner_up_class"].tolist() == [1]
    assert result["s_dir"].item() == pytest.approx(expected_slopes.abs().mean().item())
    expected_grad = (expected_slopes[:, :, None] * delta.flatten(2)).mean(1)
    assert result["s_grad"].item() == pytest.approx(expected_grad.square().mean().sqrt().item())


def test_spsa_is_reproducible_with_seeded_generator_and_batch_one():
    model = LinearMargin()
    x = torch.ones((1, 1, 1, 2))
    a = compute_spsa_sensitivity(model, x, generator=torch.Generator().manual_seed(8))
    b = compute_spsa_sensitivity(model, x, generator=torch.Generator().manual_seed(8))
    for key in ("s_dir", "s_grad", "clean_margin"):
        assert a[key].shape == (1,)
        torch.testing.assert_close(a[key], b[key])
        assert torch.isfinite(a[key]).all()
    assert a["s_dir"].item() >= 0 and a["s_grad"].item() >= 0


def test_constant_logits_have_zero_margin_sensitivity():
    result = compute_spsa_sensitivity(ConstantModel(), torch.randn(2, 3, 4, 4))
    torch.testing.assert_close(result["s_dir"], torch.zeros(2))
    torch.testing.assert_close(result["s_grad"], torch.full((2,), 1e-6))


@pytest.mark.parametrize("epsilon,k", [(0, 2), (-0.1, 2), (0.1, 0), (0.1, -1)])
def test_rejects_invalid_epsilon_or_pair_count(epsilon, k):
    with pytest.raises(ValueError):
        compute_spsa_sensitivity(LinearMargin(), torch.ones(1, 1, 1, 2), epsilon, k)


def test_rejects_non_batched_image_tensor():
    with pytest.raises(ValueError, match="shape"):
        compute_spsa_sensitivity(LinearMargin(), torch.ones(1, 2))

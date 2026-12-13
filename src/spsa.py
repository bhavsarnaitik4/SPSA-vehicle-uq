from typing import Dict, Optional
import torch
import torch.nn as nn

@torch.no_grad()
def compute_spsa_sensitivity(
    model: nn.Module,
    x: torch.Tensor,
    epsilon: float = 0.01,
    k: int = 2,
    clean_logits: Optional[torch.Tensor] = None,
    generator: Optional[torch.Generator] = None
) -> Dict[str, torch.Tensor]:
    """
    Vectorized batched SPSA logit margin sensitivity estimator.

    Given ImageNet-normalized input batch x in R^(B x C x H x W), perturbation scale epsilon
    in normalized-tensor coordinates,
    and perturbation pairs K (default 2):
    1. Computes clean logits z = f(x) (if not provided) and finds top-1 class c1 and runner-up c2.
    2. Samples K Rademacher perturbations Delta in {-1, +1}^(B x K x 3 x 224 x 224) directly on device.
    3. Stacks all 2K perturbed inputs (x + eps*Delta and x - eps*Delta) into a single tensor of shape
       (B * 2K, 3, 224, 224) and executes a single batched forward pass for maximal throughput.
    4. Evaluates finite-difference margin slope:
           d_k(x) = [ M_{c1,c2}(x + eps*Delta_k) - M_{c1,c2}(x - eps*Delta_k) ] / (2 * eps)
    5. Returns both:
       - Mean Directional Sensitivity:
           S_dir(x) = (1 / K) * sum_{k=1}^K |d_k(x)|
       - SPSA Gradient L2 Norm (RMS-normalized):
           bar_g(x) = (1 / K) * sum_{k=1}^K d_k(x) * Delta_k
           S_grad(x) = ||bar_g(x)||_2 / sqrt(D) = sqrt( mean(bar_g(x)^2) )
    """
    if x.ndim != 4:
        raise ValueError(f"Expected x with shape (B, C, H, W), got {tuple(x.shape)}")
    if epsilon <= 0:
        raise ValueError("epsilon must be greater than zero")
    if k <= 0:
        raise ValueError("k must be greater than zero")

    model.eval()
    b_size, c_in, height, width = x.shape
    device = x.device

    # 1. Clean forward pass
    if clean_logits is None:
        clean_logits = model(x)

    top2 = torch.topk(clean_logits, k=2, dim=-1)
    c1 = top2.indices[:, 0]  # (B,)
    c2 = top2.indices[:, 1]  # (B,)
    clean_margin = top2.values[:, 0] - top2.values[:, 1]  # (B,)

    # 2. Sample K Rademacher perturbations Delta in {-1, +1}
    # Shape: (B, K, C, H, W)
    delta = (torch.randint(
        0, 2, (b_size, k, c_in, height, width), device=device,
        dtype=x.dtype, generator=generator
    ) * 2.0 - 1.0)

    # 3. Form perturbed inputs: x + eps * Delta and x - eps * Delta
    x_expanded = x.unsqueeze(1).expand(b_size, k, c_in, height, width)
    x_plus = x_expanded + epsilon * delta   # (B, K, C, H, W)
    x_minus = x_expanded - epsilon * delta  # (B, K, C, H, W)

    # Concatenate along perturbation dimension: (B, 2*K, C, H, W) -> (B * 2 * K, C, H, W)
    x_perturbed = torch.cat([x_plus, x_minus], dim=1).reshape(b_size * 2 * k, c_in, height, width)

    # Single batched forward pass
    z_perturbed = model(x_perturbed)  # (B * 2 * K, Num_Classes)
    z_perturbed = z_perturbed.view(b_size, 2 * k, -1)  # (B, 2 * K, Num_Classes)

    z_plus = z_perturbed[:, :k, :]   # (B, K, Num_Classes)
    z_minus = z_perturbed[:, k:, :]  # (B, K, Num_Classes)

    # Gather margins of the predicted pair (c1, c2)
    c1_gather = c1.view(b_size, 1, 1).expand(b_size, k, 1)
    c2_gather = c2.view(b_size, 1, 1).expand(b_size, k, 1)

    m_plus = (z_plus.gather(-1, c1_gather) - z_plus.gather(-1, c2_gather)).squeeze(-1)   # (B, K)
    m_minus = (z_minus.gather(-1, c1_gather) - z_minus.gather(-1, c2_gather)).squeeze(-1) # (B, K)

    # Finite difference slope
    d_k = (m_plus - m_minus) / (2.0 * epsilon)  # (B, K)

    # Mean Directional Sensitivity
    s_dir = torch.mean(torch.abs(d_k), dim=1)  # (B,)

    # SPSA Gradient Norm (RMS-normalized: ||bar_g||_2 / sqrt(D))
    d_k_unsq = d_k.view(b_size, k, 1, 1, 1)  # (B, K, 1, 1, 1)
    bar_g = torch.mean(d_k_unsq * delta, dim=1)  # (B, C, H, W)
    s_grad = torch.sqrt(torch.mean(bar_g ** 2, dim=(1, 2, 3)) + 1e-12)  # (B,)

    return {
        "s_dir": s_dir,
        "s_grad": s_grad,
        "clean_margin": clean_margin,
        "top1_class": c1,
        "runner_up_class": c2,
        "clean_logits": clean_logits
    }


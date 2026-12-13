"""Deterministic image degradations for robustness evaluation."""

import math
from typing import Dict, List

import torch
import torch.nn.functional as F
from torchvision.transforms.functional import gaussian_blur


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def degradation_specs(image_size: int = 224) -> List[Dict[str, object]]:
    """Return clean input plus explicit blur and down/up-resolution severities."""
    return ([{"name": "clean", "kind": "identity", "severity": 0}] +
            [{"name": f"blur_sigma_{sigma:g}", "kind": "blur", "severity": sigma}
             for sigma in (0.5, 1.5, 3.0)] +
            [{"name": f"resolution_{size}", "kind": "resolution", "severity": size}
             for size in (image_size // 2, image_size // 4, image_size // 8)])


def apply_degradation(images: torch.Tensor, kind: str, severity: float) -> torch.Tensor:
    """Degrade ImageNet-normalized RGB tensors and return the same normalized format.

    Accepts `(C,H,W)` or `(B,C,H,W)`. Blur severity is Gaussian sigma in pixels;
    resolution severity is the shorter square side used before bilinear upscaling.
    Values are clamped to the RGB pixel range before ImageNet normalization.
    """
    if images.ndim not in (3, 4):
        raise ValueError(f"Expected a (C,H,W) or (B,C,H,W) tensor, got {tuple(images.shape)}")
    was_unbatched = images.ndim == 3
    batch = images.unsqueeze(0) if was_unbatched else images
    if batch.shape[1] != 3:
        raise ValueError(f"Expected 3 RGB channels, got {batch.shape[1]}")
    if kind == "identity":
        return images.clone()
    if severity <= 0:
        raise ValueError("severity must be greater than zero for blur and resolution")

    mean = batch.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = batch.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
    pixels = (batch * std + mean).clamp(0.0, 1.0)

    if kind == "blur":
        radius = math.ceil(3 * severity)
        kernel = 2 * radius + 1
        degraded = gaussian_blur(pixels, kernel_size=[kernel, kernel], sigma=[severity, severity])
    elif kind == "resolution":
        size = int(severity)
        if size < 1:
            raise ValueError("resolution severity must be at least one pixel")
        small = F.interpolate(pixels, size=(size, size), mode="bilinear", align_corners=False)
        degraded = F.interpolate(small, size=pixels.shape[-2:], mode="bilinear", align_corners=False)
    else:
        raise ValueError(f"Unsupported degradation kind: {kind!r}")

    normalized = (degraded.clamp(0.0, 1.0) - mean) / std
    return normalized.squeeze(0) if was_unbatched else normalized

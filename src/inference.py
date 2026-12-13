"""Single-image classifier and SPSA uncertainty inference helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import torch
from PIL import Image
from torchvision import transforms

from src import config
from src.model import build_model
from src.spsa import compute_spsa_sensitivity


def load_classifier(checkpoint_path: str, device: Optional[torch.device] = None):
    device = device or config.get_device()
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model_name = checkpoint.get("model_name", config.MODEL_NAME)
    model = build_model(model_name, num_classes=config.NUM_CLASSES, pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.to(device).eval(), checkpoint


def preprocess_image(image_path: str) -> torch.Tensor:
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(config.IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    with Image.open(image_path) as image:
        return transform(image.convert("RGB")).unsqueeze(0)


@torch.no_grad()
def predict_image(model, image: torch.Tensor, device: torch.device,
                  epsilon: float = 0.005, k: int = 2, seed: int = 42) -> Dict:
    if image.ndim != 4 or image.shape[0] != 1:
        raise ValueError("image must have shape (1, C, H, W)")
    if k <= 0 or epsilon <= 0:
        raise ValueError("k and epsilon must be positive")
    image = image.to(device)
    model.eval()
    logits = model(image)
    probabilities = torch.softmax(logits, dim=-1)[0]
    sensitivity = compute_spsa_sensitivity(
        model, image, epsilon=epsilon, k=k, clean_logits=logits,
        generator=torch.Generator(device=device).manual_seed(seed),
    )
    prediction = int(probabilities.argmax().item())
    second = int(torch.topk(probabilities, k=2).indices[1].item())
    return {
        "predicted_class_index": prediction,
        "predicted_class": config.BODY_TYPES[prediction],
        "runner_up_class": config.BODY_TYPES[second],
        "confidence": float(probabilities[prediction].item()),
        "probabilities": {name: float(value) for name, value in zip(config.BODY_TYPES, probabilities.tolist())},
        "clean_margin": float(sensitivity["clean_margin"][0].item()),
        "s_dir": float(sensitivity["s_dir"][0].item()),
        "s_grad": float(sensitivity["s_grad"][0].item()),
        "epsilon": epsilon,
        "k": k,
        "seed": seed,
    }


def log_prediction(result: Dict, image_path: str, tracking_uri: str) -> str:
    """Log one prediction as an MLflow run using the configured tracking URI."""
    import mlflow

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(config.EXPERIMENT_NAME)
    with mlflow.start_run(run_name="phase4_single_image_inference") as run:
        mlflow.log_params({key: result[key] for key in ("epsilon", "k", "seed", "predicted_class")})
        mlflow.log_metrics({key: result[key] for key in ("confidence", "clean_margin", "s_dir", "s_grad")})
        mlflow.log_param("image_name", Path(image_path).name)
        mlflow.log_dict(result, "prediction.json")
        return run.info.run_id

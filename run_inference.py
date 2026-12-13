"""Classify one image and estimate SPSA margin sensitivity."""

import argparse
import json
import os
from pathlib import Path

import torch

from src import config
from src.inference import load_classifier, log_prediction, predict_image, preprocess_image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", help="Path to an RGB-readable image")
    parser.add_argument("--checkpoint", default="checkpoints/resnet50_7class_best.pt")
    parser.add_argument("--device", default=str(config.DEVICE))
    parser.add_argument("--epsilon", type=float, default=0.005)
    parser.add_argument("--k", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="prediction.json")
    parser.add_argument("--mlflow", action="store_true", help="Log prediction metadata to MLflow")
    args = parser.parse_args()
    if not Path(args.image).is_file():
        parser.error(f"image does not exist: {args.image}")
    if not Path(args.checkpoint).is_file():
        parser.error(f"checkpoint does not exist: {args.checkpoint}")
    device = torch.device(args.device)
    model, _ = load_classifier(args.checkpoint, device)
    result = predict_image(model, preprocess_image(args.image), device,
                          epsilon=args.epsilon, k=args.k, seed=args.seed)
    result["image"] = Path(args.image).name
    result["checkpoint"] = Path(args.checkpoint).name
    if args.mlflow:
        result["mlflow_run_id"] = log_prediction(
            result, args.image,
            os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow_phase4.db"),
        )
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

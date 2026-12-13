"""Run Phase 2 image perturbation reliability evaluation."""

import argparse
import json

from src.evaluate_perturbations import run_perturbation_evaluation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="checkpoints/resnet50_7class_best.pt")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epsilon", type=float, default=0.005)
    parser.add_argument("--k", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    args = parser.parse_args()
    result = run_perturbation_evaluation(
        checkpoint_path=args.checkpoint,
        batch_size=args.batch_size,
        epsilon=args.epsilon,
        k=args.k,
        seed=args.seed,
        split=args.split,
    )
    for name, summary in result["conditions"].items():
        print(name, json.dumps({
            "accuracy": summary["classification"]["top1_accuracy"],
            "macro_f1": summary["classification"]["macro_f1"],
            "auroc": {m: v["auroc"] for m, v in summary["error_detection"].items()},
        }))
    print(f"MLflow run: {result['mlflow_run_id']}")


if __name__ == "__main__":
    main()

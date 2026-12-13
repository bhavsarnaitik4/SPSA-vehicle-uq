"""Run Phase 3 calibration and model comparison."""

import argparse
import json

from src.phase3 import run_phase3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=3, help="Equal classifier-head training epochs per backbone")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--calibration_bins", type=int, default=15)
    parser.add_argument("--spsa_epsilon", type=float, default=0.005)
    parser.add_argument("--spsa_k", type=int, default=2)
    args = parser.parse_args()
    result = run_phase3(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        seed=args.seed,
        calibration_bins=args.calibration_bins,
        spsa_epsilon=args.spsa_epsilon,
        spsa_k=args.spsa_k,
    )
    print(json.dumps({
        model: {
            "temperature": values["temperature"],
            "test_clean": values["test_clean"],
        }
        for model, values in result["model_comparison"].items()
    }, indent=2))
    print(f"Results: artifacts/phase3_calibration_results.json\nMLflow run: {result['mlflow_run_id']}")


if __name__ == "__main__":
    main()

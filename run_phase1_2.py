import argparse
import os
import sys
import torch

from src import config
from src.dataset import load_stanford_cars_7class, get_dataloaders
from src.model import build_model
from src.spsa import compute_spsa_sensitivity
from src.train import run_training
from src.evaluate_spsa import run_evaluation

def run_preflight_sanity_check(device: torch.device, log_to_mlflow: bool = True):
    """
    Executes a fast 1-batch sanity check to confirm:
    1. Dataset filtering (Option 2 strict mapping, zero dirty labels).
    2. Tensor shapes and RGB 3-channel enforcement.
    3. Model forward pass on device producing raw logits z in R^(B x 7).
    4. Vectorized SPSA sensitivity calculation producing valid S_dir and S_grad.
    5. Optionally logs the sanity check run to MLflow.
    """
    print("\n" + "="*70)
    print(">>> RUNNING PRE-FLIGHT 1-BATCH SANITY CHECK <<<")
    print(f"Device: {device}")
    print("="*70)

    train_ds, val_ds, test_ds, orig_to_target, class_weights, meta = load_stanford_cars_7class(preload=False)
    train_loader, _, _ = get_dataloaders(train_ds, val_ds, test_ds, batch_size=4)

    # Fetch 1 batch
    images, targets = next(iter(train_loader))
    print(f"[Sanity] Batch images shape: {images.shape} (Expected: (4, 3, 224, 224))")
    print(f"[Sanity] Batch targets: {targets.tolist()} (Expected values in [0..6])")

    assert images.shape == (4, 3, 224, 224), f"Unexpected image shape: {images.shape}"
    assert images.dtype == torch.float32, f"Unexpected image dtype: {images.dtype}"
    assert all(0 <= t < config.NUM_CLASSES for t in targets), f"Invalid targets found: {targets}"

    # Build model and run forward pass
    model = build_model(model_name="resnet50", num_classes=config.NUM_CLASSES, pretrained=True)
    model = model.to(device)
    model.eval()

    images_dev = images.to(device)
    logits = model(images_dev)
    print(f"[Sanity] Forward logits shape: {logits.shape} (Expected: (4, 7))")
    assert logits.shape == (4, 7), f"Unexpected logits shape: {logits.shape}"

    # Test SPSA computation
    spsa_out = compute_spsa_sensitivity(model, images_dev, epsilon=0.01, k=2, clean_logits=logits)
    s_dir = spsa_out["s_dir"]
    s_grad = spsa_out["s_grad"]
    clean_margin = spsa_out["clean_margin"]

    print(f"[Sanity] SPSA S_dir: {s_dir.cpu().numpy()} (Shape: {s_dir.shape})")
    print(f"[Sanity] SPSA S_grad: {s_grad.cpu().numpy()} (Shape: {s_grad.shape})")
    print(f"[Sanity] Clean Margins: {clean_margin.cpu().numpy()}")

    assert s_dir.shape == (4,), f"Unexpected S_dir shape: {s_dir.shape}"
    assert s_grad.shape == (4,), f"Unexpected S_grad shape: {s_grad.shape}"
    assert torch.all(s_dir >= 0), "S_dir must be non-negative"
    assert torch.all(s_grad >= 0), "S_grad must be non-negative"
    assert not torch.any(torch.isnan(s_dir)), "S_dir contains NaN"
    assert not torch.any(torch.isnan(s_grad)), "S_grad contains NaN"

    if log_to_mlflow:
        import mlflow
        from mlflow.tracking import MlflowClient
        client = MlflowClient(tracking_uri=config.MLFLOW_TRACKING_URI)
        exp = client.get_experiment_by_name(config.EXPERIMENT_NAME)
        if exp is None:
            client.create_experiment(
                name=config.EXPERIMENT_NAME,
                artifact_location=os.path.abspath(config.ARTIFACT_LOCATION)
            )
        mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
        mlflow.set_experiment(config.EXPERIMENT_NAME)

        with mlflow.start_run(run_name="Preflight_Sanity_Check_1Batch") as run:
            mlflow.log_params({
                "run_type": "preflight_sanity_check",
                "model_name": "resnet50",
                "device": str(device),
                "batch_size": 4,
                "epsilon": 0.01,
                "spsa_k": 2,
                **meta
            })
            mlflow.log_metrics({
                "mean_clean_margin": float(clean_margin.mean()),
                "mean_s_dir": float(s_dir.mean()),
                "mean_s_grad": float(s_grad.mean())
            })
            for i in range(4):
                mlflow.log_metric(f"sample_{i}_clean_margin", float(clean_margin[i]))
                mlflow.log_metric(f"sample_{i}_s_dir", float(s_dir[i]))
                mlflow.log_metric(f"sample_{i}_s_grad", float(s_grad[i]))
            print(f"[MLflow] Preflight check logged under run ID: {run.info.run_id}")

    print("\n[Pre-flight Check] >>> ALL CHECKS PASSED SUCCESSFULLY! <<<\n")


def print_summary_table(results: dict):
    """Prints a clean summary table of the final Phase 1 and Phase 2 evaluation metrics."""
    cls_m = results["classification_metrics"]
    misc_m = results["misclassification_detection"]["metrics"]

    print("\n" + "="*75)
    print(" " * 20 + "FINAL EXPERIMENT SUMMARY TABLE")
    print("="*75)
    print(f"{'Metric':<35} | {'Value':<15} | {'Description'}")
    print("-" * 75)
    print(f"{'Clean Test Top-1 Accuracy':<35} | {cls_m['top1_accuracy']*100:>13.2f}% | Overall accuracy on clean test set")
    print(f"{'Clean Test Macro F1':<35} | {cls_m['macro_f1']:>14.4f} | Balanced F1 across 7 body classes")
    print(f"{'Selected Optimal Epsilon (eps*)':<35} | {str(results['optimal_epsilon']):>14} | Tuned via AUROC on validation set")
    print(f"{'SPSA Directional Sensitivity AUROC':<35} | {misc_m['s_dir']['auroc']:>14.4f} | Misclassification detection (S_dir)")
    print(f"{'SPSA Directional Sensitivity AUPRC':<35} | {misc_m['s_dir']['auprc']:>14.4f} | Precision-Recall curve area (S_dir)")
    print(f"{'SPSA Gradient Norm AUROC':<35} | {misc_m['s_grad']['auroc']:>14.4f} | Misclassification detection (S_grad)")
    print(f"{'SPSA Gradient Norm AUPRC':<35} | {misc_m['s_grad']['auprc']:>14.4f} | Precision-Recall curve area (S_grad)")
    print(f"{'MSP Uncertainty Baseline AUROC':<35} | {misc_m['msp_uncertainty']['auroc']:>14.4f} | 1 - max_c p_c baseline")
    print(f"{'Predictive Entropy Baseline AUROC':<35} | {misc_m['entropy']['auroc']:>14.4f} | Entropy of predictive distribution")
    print(f"{'S_dir Mann-Whitney U p-value':<35} | {misc_m['s_dir']['mann_whitney_u_pvalue']:>14.2e} | Correct vs Incorrect separation")
    print("="*75 + "\n")


def main():
    parser = argparse.ArgumentParser(description="SPSA Vehicle Uncertainty Estimation Orchestrator")
    parser.add_argument("--model_name", type=str, default="resnet50", help="Model backbone (resnet50, resnet18, mobilenet_v3_small)")
    parser.add_argument("--epochs", type=int, default=15, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size for training and eval")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate for AdamW")
    parser.add_argument("--weight_decay", type=float, default=1e-4, help="Weight decay for AdamW")
    parser.add_argument("--k", type=int, default=2, help="Number of SPSA perturbation pairs")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--skip_training", action="store_true", help="Skip training if checkpoint exists")

    args = parser.parse_args()

    # Step 0: Sanity Check
    device = config.DEVICE
    run_preflight_sanity_check(device)

    # Step 1: Phase 1 Training
    checkpoint_path = os.path.join(config.CHECKPOINT_DIR, f"{args.model_name}_7class_best.pt")
    if not args.skip_training:
        print("\n>>> STARTING PHASE 1: Fine-Tuning Classifier with MLflow Logging <<<")
        train_res = run_training(
            model_name=args.model_name,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            seed=args.seed
        )
        checkpoint_path = train_res["best_checkpoint_path"]
    else:
        print(f"\n[Phase 1] Skipping training. Using existing checkpoint: {checkpoint_path}")

    # Step 2: Phase 2 Evaluation
    print("\n>>> STARTING PHASE 2: SPSA Epsilon Sweep & Clean Test Uncertainty Evaluation <<<")
    eval_results = run_evaluation(
        checkpoint_path=checkpoint_path,
        k=args.k,
        batch_size=args.batch_size
    )

    # Step 3: Print Final Summary Table
    print_summary_table(eval_results)


if __name__ == "__main__":
    main()


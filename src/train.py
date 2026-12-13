import os
from typing import Dict, Tuple
import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
import mlflow
from mlflow.tracking import MlflowClient

from src import config
from src.dataset import load_stanford_cars_7class, get_dataloaders
from src.model import build_model
from src.metrics import compute_classification_metrics

def setup_mlflow():
    """Initializes MLflow tracking with SQLite persistent backend."""
    client = MlflowClient(tracking_uri=config.MLFLOW_TRACKING_URI)
    exp = client.get_experiment_by_name(config.EXPERIMENT_NAME)
    if exp is None:
        client.create_experiment(
            name=config.EXPERIMENT_NAME,
            artifact_location=os.path.abspath(config.ARTIFACT_LOCATION)
        )
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(config.EXPERIMENT_NAME)


def train_one_epoch(
    model: nn.Module,
    dataloader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device
) -> Tuple[float, float, float]:
    """Runs a single training epoch."""
    model.train()
    running_loss = 0.0
    all_preds = []
    all_targets = []

    for images, targets in tqdm(dataloader, desc="Training", leave=False):
        images = images.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        preds = torch.argmax(logits, dim=-1).detach().cpu().numpy()
        all_preds.extend(preds)
        all_targets.extend(targets.cpu().numpy())

    epoch_loss = running_loss / len(dataloader.dataset)
    metrics = compute_classification_metrics(np.array(all_targets), np.array(all_preds))
    return epoch_loss, metrics["top1_accuracy"], metrics["macro_f1"]


@torch.no_grad()
def evaluate_epoch(
    model: nn.Module,
    dataloader,
    criterion: nn.Module,
    device: torch.device
) -> Tuple[float, float, float]:
    """Evaluates the model on validation set."""
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_targets = []

    for images, targets in tqdm(dataloader, desc="Validation", leave=False):
        images = images.to(device)
        targets = targets.to(device)

        logits = model(images)
        loss = criterion(logits, targets)

        running_loss += loss.item() * images.size(0)
        preds = torch.argmax(logits, dim=-1).cpu().numpy()
        all_preds.extend(preds)
        all_targets.extend(targets.cpu().numpy())

    epoch_loss = running_loss / len(dataloader.dataset)
    metrics = compute_classification_metrics(np.array(all_targets), np.array(all_preds))
    return epoch_loss, metrics["top1_accuracy"], metrics["macro_f1"]


def run_training(
    model_name: str = config.MODEL_NAME,
    epochs: int = config.EPOCHS,
    batch_size: int = config.BATCH_SIZE,
    lr: float = config.LR,
    weight_decay: float = config.WEIGHT_DECAY,
    seed: int = config.SEED
) -> Dict:
    """
    Executes Phase 1: fine-tunes classifier, logs to MLflow, and saves the best checkpoint.
    """
    config.set_seed(seed)
    device = config.DEVICE
    print(f"[Phase 1] Initializing training on device: {device}")

    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(config.ARTIFACTS_DIR, exist_ok=True)
    setup_mlflow()

    # Load filtered dataset and dataloaders
    train_ds, val_ds, test_ds, orig_to_target, class_weights, meta = load_stanford_cars_7class()
    train_loader, val_loader, test_loader = get_dataloaders(train_ds, val_ds, test_ds, batch_size=batch_size)

    # Build model, criterion, optimizer, scheduler
    model = build_model(model_name=model_name, num_classes=config.NUM_CLASSES, pretrained=True)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_f1 = -1.0
    best_val_acc = -1.0
    best_epoch = -1
    best_checkpoint_path = os.path.join(config.CHECKPOINT_DIR, f"{model_name}_7class_best.pt")

    with mlflow.start_run(run_name="Phase1_FineTune_ResNet50") as run:
        print(f"[MLflow] Active Run ID: {run.info.run_id}")
        
        # Log hyperparameters and dataset metadata
        mlflow.log_params({
            "model_name": model_name,
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": lr,
            "weight_decay": weight_decay,
            "seed": seed,
            "device": str(device),
            "num_classes": config.NUM_CLASSES,
            **meta
        })

        for epoch in range(1, epochs + 1):
            train_loss, train_acc, train_f1 = train_one_epoch(model, train_loader, criterion, optimizer, device)
            val_loss, val_acc, val_f1 = evaluate_epoch(model, val_loader, criterion, device)
            scheduler.step()

            print(
                f"Epoch {epoch:02d}/{epochs:02d} | "
                f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f}, F1: {train_f1:.4f} | "
                f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.4f}, F1: {val_f1:.4f}"
            )

            mlflow.log_metrics({
                "train_loss": train_loss,
                "train_top1_accuracy": train_acc,
                "train_macro_f1": train_f1,
                "val_loss": val_loss,
                "val_top1_accuracy": val_acc,
                "val_macro_f1": val_f1,
                "learning_rate": float(scheduler.get_last_lr()[0])
            }, step=epoch)

            # Save best checkpoint according to Macro F1
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_val_acc = val_acc
                best_epoch = epoch
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "model_name": model_name,
                    "val_macro_f1": val_f1,
                    "val_top1_acc": val_acc,
                    "class_names": config.BODY_TYPES,
                    "orig_to_target": orig_to_target,
                    "seed": seed
                }, best_checkpoint_path)
                print(f"[*] Checkpoint saved: {best_checkpoint_path} (Val F1: {val_f1:.4f})")

        mlflow.log_metrics({
            "best_val_macro_f1": best_val_f1,
            "best_val_top1_accuracy": best_val_acc,
            "best_epoch": best_epoch
        })
        mlflow.log_artifact(best_checkpoint_path, artifact_path="checkpoints")

    print(f"[Phase 1 Finished] Best Epoch: {best_epoch}, Best Val F1: {best_val_f1:.4f}, Best Val Acc: {best_val_acc:.4f}")
    return {
        "best_checkpoint_path": best_checkpoint_path,
        "best_val_macro_f1": best_val_f1,
        "best_val_top1_accuracy": best_val_acc,
        "best_epoch": best_epoch
    }

if __name__ == "__main__":
    run_training()


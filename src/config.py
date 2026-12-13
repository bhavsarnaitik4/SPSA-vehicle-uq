import os
import random
from typing import List
import numpy as np
import torch

# Prevent non-writable directory warnings and disable MLflow agent telemetry hints
os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
os.environ["MPLCONFIGDIR"] = "/tmp/matplotlib_cache"
os.makedirs("/tmp/matplotlib_cache", exist_ok=True)

SEED = 42

def get_device() -> torch.device:
    """
    Selects device prioritizing MPS (Apple Silicon), then CUDA, then CPU.
    """
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    else:
        return torch.device("cpu")

DEVICE = get_device()

# MLflow SQLite Persistent Backend Configuration
MLFLOW_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
EXPERIMENT_NAME = "SPSA-Vehicle-Uncertainty"
ARTIFACT_LOCATION = "./mlartifacts"

# Target 7-Class Vehicle Taxonomy
BODY_TYPES: List[str] = [
    "Sedan",
    "SUV",
    "Coupe",
    "Convertible",
    "Pickup",
    "Van/Minivan",
    "Hatchback/Wagon"
]
NUM_CLASSES = len(BODY_TYPES)

def match_body_types(class_name: str) -> List[str]:
    """
    Applies strict keyword matching on Stanford Cars 196 class names to target BODY_TYPES.
    Option 2 Strict Filter keeps classes with len(matches) == 1.
    """
    matches = []
    if "SUV" in class_name:
        matches.append("SUV")
    if "Convertible" in class_name:
        matches.append("Convertible")
    if "Cab" in class_name:
        matches.append("Pickup")
    if "Minivan" in class_name or "Van" in class_name:
        matches.append("Van/Minivan")
    if "Hatchback" in class_name or "Wagon" in class_name:
        matches.append("Hatchback/Wagon")
    if "Sedan" in class_name:
        matches.append("Sedan")
    if "Coupe" in class_name:
        matches.append("Coupe")
    return matches

# Hyperparameters & Paths
BATCH_SIZE = 64
EPOCHS = 15
LR = 2e-4
WEIGHT_DECAY = 1e-4
MODEL_NAME = "resnet50"
SPSA_K = 2
SPSA_SEED = 42
SPSA_EPSILONS = [0.001, 0.005, 0.01, 0.02]

CHECKPOINT_DIR = "checkpoints"
ARTIFACTS_DIR = "artifacts"
IMAGE_SIZE = 224

def set_seed(seed: int = SEED) -> None:
    """Sets random seeds across random, numpy, and torch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch, "mps") and torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


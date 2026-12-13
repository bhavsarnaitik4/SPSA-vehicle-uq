from typing import Dict, List, Tuple
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from datasets import load_dataset
from sklearn.model_selection import train_test_split
from PIL import Image

from src import config

class StanfordCars7ClassDataset(Dataset):
    """
    PyTorch Dataset wrapper around Hugging Face Stanford Cars dataset.
    Enforces RGB conversion on every image to guard against occasional grayscale images.
    Preloads all split images into unified memory via multithreading for maximum training throughput.
    """
    def __init__(self, hf_split, indices: List[int], targets: List[int], transform=None, preload: bool = True):
        self.indices = indices
        self.targets = targets
        self.transform = transform
        
        if preload:
            print(f"Preloading and resizing {len(indices)} images into memory...")
            _resizer = transforms.Resize(256)
            def _load_single(i):
                raw = hf_split[i]["image"]
                if not isinstance(raw, Image.Image):
                    raw = Image.fromarray(raw)
                return _resizer(raw.convert("RGB"))
            
            with ThreadPoolExecutor(max_workers=8) as ex:
                self.images = list(ex.map(_load_single, indices))
            print(f"Preloaded and resized {len(self.images)} images successfully.")
        else:
            self.hf_split = hf_split
            self.images = None

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        if self.images is not None:
            img = self.images[idx]
        else:
            real_idx = self.indices[idx]
            raw = self.hf_split[real_idx]["image"]
            if not isinstance(raw, Image.Image):
                raw = Image.fromarray(raw)
            img = raw.convert("RGB")

        target = self.targets[idx]
        if self.transform:
            img = self.transform(img)
            
        return img, target


def get_data_transforms() -> Tuple[transforms.Compose, transforms.Compose]:
    """Returns train and val/test transforms with standard ImageNet normalization."""
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(config.IMAGE_SIZE, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    eval_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(config.IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    return train_transform, eval_transform


def load_stanford_cars_7class(preload: bool = True) -> Tuple[
    StanfordCars7ClassDataset,
    StanfordCars7ClassDataset,
    StanfordCars7ClassDataset,
    Dict[int, int],
    torch.Tensor,
    Dict[str, int]
]:
    """
    Loads train and test splits from Hugging Face 'tanganke/stanford_cars'.
    Applies Option 2 deterministic filtering (exact 1 target match, discarding 0 or >1 matches).
    Performs 85/15 stratified train/val split.
    Computes class weights normalized to mean 1.0.
    """
    print("Loading Stanford Cars dataset from Hugging Face (train & test splits only)...")
    data_files = {
        "train": [
            "data/train-00000-of-00002.parquet",
            "data/train-00001-of-00002.parquet"
        ],
        "test": [
            "data/test-00000-of-00002.parquet",
            "data/test-00001-of-00002.parquet"
        ]
    }
    raw_dataset = load_dataset("tanganke/stanford_cars", data_files=data_files)
    raw_train = raw_dataset["train"]
    raw_test = raw_dataset["test"]

    orig_names = raw_train.features["label"].names
    orig_to_target: Dict[int, int] = {}
    retained_orig_classes: List[Tuple[int, str, str]] = []
    dropped_orig_classes: List[Tuple[int, str, List[str]]] = []

    for orig_idx, name in enumerate(orig_names):
        matches = config.match_body_types(name)
        if len(matches) == 1:
            target_idx = config.BODY_TYPES.index(matches[0])
            orig_to_target[orig_idx] = target_idx
            retained_orig_classes.append((orig_idx, name, matches[0]))
        else:
            dropped_orig_classes.append((orig_idx, name, matches))

    print(f"Option 2 Strict Filter: Retained {len(retained_orig_classes)}/{len(orig_names)} classes.")
    print(f"Dropped {len(dropped_orig_classes)} classes (ambiguous or no keyword match).")

    # Filter train and test sample indices using fast columnar access
    raw_train_labels = raw_train["label"]
    raw_test_labels = raw_test["label"]

    train_indices = [i for i, lbl in enumerate(raw_train_labels) if lbl in orig_to_target]
    test_indices = [i for i, lbl in enumerate(raw_test_labels) if lbl in orig_to_target]

    train_labels = [orig_to_target[raw_train_labels[i]] for i in train_indices]
    test_labels = [orig_to_target[raw_test_labels[i]] for i in test_indices]

    # Stratified 85% / 15% train/val split
    train_sub_idx, val_sub_idx = train_test_split(
        np.arange(len(train_indices)),
        test_size=0.15,
        stratify=train_labels,
        random_state=config.SEED
    )

    final_train_indices = [train_indices[i] for i in train_sub_idx]
    final_train_targets = [train_labels[i] for i in train_sub_idx]

    final_val_indices = [train_indices[i] for i in val_sub_idx]
    final_val_targets = [train_labels[i] for i in val_sub_idx]

    train_transform, eval_transform = get_data_transforms()

    train_ds = StanfordCars7ClassDataset(raw_train, final_train_indices, final_train_targets, transform=train_transform, preload=preload)
    val_ds = StanfordCars7ClassDataset(raw_train, final_val_indices, final_val_targets, transform=eval_transform, preload=preload)
    test_ds = StanfordCars7ClassDataset(raw_test, test_indices, test_labels, transform=eval_transform, preload=preload)

    # Class counts and inverse-frequency weights
    train_targets_arr = np.array(train_ds.targets)
    class_counts = {
        config.BODY_TYPES[c]: int(np.sum(train_targets_arr == c))
        for c in range(config.NUM_CLASSES)
    }
    counts_vec = np.array([class_counts[config.BODY_TYPES[c]] for c in range(config.NUM_CLASSES)], dtype=np.float32)
    
    # Inverse class frequency normalized to mean 1.0
    weights = len(train_ds) / (config.NUM_CLASSES * counts_vec)
    weights = weights / weights.mean()
    class_weights = torch.tensor(weights, dtype=torch.float32)

    print(f"Dataset summary: Train={len(train_ds)}, Val={len(val_ds)}, Test={len(test_ds)}")
    print(f"Train class distribution: {class_counts}")

    meta = {
        "retained_orig_classes_count": len(retained_orig_classes),
        "total_orig_classes_count": len(orig_names),
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "test_samples": len(test_ds),
        **{f"class_count_{k.replace('/', '_')}": v for k, v in class_counts.items()}
    }

    return train_ds, val_ds, test_ds, orig_to_target, class_weights, meta


def get_dataloaders(
    train_ds: StanfordCars7ClassDataset,
    val_ds: StanfordCars7ClassDataset,
    test_ds: StanfordCars7ClassDataset,
    batch_size: int = config.BATCH_SIZE
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Creates DataLoaders with num_workers=0 and pin_memory=False for safe execution on macOS MPS.
    """
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=False
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False
    )
    return train_loader, val_loader, test_loader


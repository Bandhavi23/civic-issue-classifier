import argparse
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import models, transforms
from PIL import Image


@dataclass
class Config:
    images_root: Path
    splits_csv: Path
    out_dir: Path
    epochs: int = 12
    batch_size: int = 32
    lr: float = 1e-3
    weight_decay: float = 1e-4
    num_workers: int = 2
    use_weighted_sampler: bool = False
    use_class_weights: bool = True
    model_name: str = "resnet18"
    pretrained: bool = True
    input_size: int = 224
    seed: int = 42


class CsvImageDataset(Dataset):
    def __init__(self, df: pd.DataFrame, label_to_id: Dict[str, int], input_size: int):
        self.df = df.reset_index(drop=True)
        self.label_to_id = label_to_id
        self.input_size = input_size
        self.transform_train = transforms.Compose([
            transforms.Resize((input_size, input_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        self.transform_eval = transforms.Compose([
            transforms.Resize((input_size, input_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        path = Path(row["filepath"])  # absolute path already
        label = self.label_to_id[str(row["label"])]
        img = Image.open(path).convert("RGB")
        # Split column may be absent; caller should set mode
        if hasattr(self, "mode") and self.mode == "train":
            img = self.transform_train(img)
        else:
            img = self.transform_eval(img)
        return img, label


def build_model(model_name: str, num_classes: int, pretrained: bool) -> nn.Module:
    if model_name == "resnet18":
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
    elif model_name == "resnet50":
        model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT if pretrained else None)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
    else:
        raise ValueError(f"Unsupported model: {model_name}")
    return model


def set_seed(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_class_weights(train_df: pd.DataFrame, label_to_id: Dict[str, int]) -> torch.Tensor:
    counts = train_df["label"].value_counts().to_dict()
    num_classes = len(label_to_id)
    weight_vec = np.zeros(num_classes, dtype=np.float32)
    total = sum(counts.values())
    for label, idx in label_to_id.items():
        c = counts.get(label, 0)
        # Inverse frequency with smoothing
        weight_vec[idx] = 1.0 / math.sqrt(max(c, 1))
    # Normalize to mean=1 for stability
    weight_vec = weight_vec * (num_classes / weight_vec.sum())
    return torch.tensor(weight_vec, dtype=torch.float32)


def build_sampler(train_df: pd.DataFrame, label_to_id: Dict[str, int]) -> WeightedRandomSampler:
    # Sample weights inverse to class frequency (per example)
    counts = train_df["label"].value_counts().to_dict()
    weights = [1.0 / math.sqrt(max(counts[str(lbl)], 1)) for lbl in train_df["label"]]
    return WeightedRandomSampler(torch.tensor(weights, dtype=torch.float32), num_samples=len(weights), replacement=True)


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[float, float]:
    model.eval()
    correct = 0
    total = 0
    running_loss = 0.0
    criterion = nn.CrossEntropyLoss()
    with torch.inference_mode():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            logits = model(imgs)
            loss = criterion(logits, labels)
            running_loss += loss.item() * imgs.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return running_loss / max(total, 1), correct / max(total, 1)


def train(cfg: Config):
    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df = pd.read_csv(cfg.splits_csv)
    # Sanity: ensure absolute paths
    if not df["filepath"].apply(lambda p: Path(p).is_file()).all():
        missing = df[~df["filepath"].apply(lambda p: Path(p).is_file())].head(5)
        raise FileNotFoundError(f"Some file paths in splits.csv do not exist. Sample:\n{missing}")

    labels = sorted(df["label"].unique().tolist())
    label_to_id: Dict[str, int] = {str(lbl): i for i, lbl in enumerate(labels)}

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)

    ds_train = CsvImageDataset(train_df, label_to_id, cfg.input_size)
    ds_train.mode = "train"
    ds_val = CsvImageDataset(val_df, label_to_id, cfg.input_size)
    ds_val.mode = "val"

    if cfg.use_weighted_sampler:
        sampler = build_sampler(train_df, label_to_id)
        train_loader = DataLoader(ds_train, batch_size=cfg.batch_size, sampler=sampler, num_workers=cfg.num_workers)
    else:
        train_loader = DataLoader(ds_train, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers)
    val_loader = DataLoader(ds_val, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers)

    model = build_model(cfg.model_name, num_classes=len(labels), pretrained=cfg.pretrained).to(device)

    # Loss
    if cfg.use_class_weights:
        class_weights = compute_class_weights(train_df, label_to_id).to(device)
        criterion = nn.CrossEntropyLoss(weight=class_weights)
    else:
        criterion = nn.CrossEntropyLoss()

    optimizer = optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)

    best_val_acc = 0.0
    best_ckpt_path = cfg.out_dir / "best.ckpt"
    cfg.out_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        for imgs, labels_idx in train_loader:
            imgs, labels_idx = imgs.to(device), labels_idx.to(device)
            optimizer.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, labels_idx)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * imgs.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == labels_idx).sum().item()
            total += labels_idx.size(0)

        scheduler.step()
        train_loss = running_loss / max(total, 1)
        train_acc = correct / max(total, 1)

        val_loss, val_acc = evaluate(model, val_loader, device)

        print(f"Epoch {epoch:02d}/{cfg.epochs} | train_loss={train_loss:.4f} acc={train_acc:.4f} | val_loss={val_loss:.4f} acc={val_acc:.4f}")

        # Save last and best
        torch.save({
            "model_name": cfg.model_name,
            "num_classes": len(labels),
            "state_dict": model.state_dict(),
        }, cfg.out_dir / "last.ckpt")

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            torch.save({
                "model_name": cfg.model_name,
                "num_classes": len(labels),
                "state_dict": model.state_dict(),
            }, best_ckpt_path)

    # Save label mapping for inference
    mapping = {
        "label_to_id": {k: int(v) for k, v in label_to_id.items()},
        "id_to_label": {str(v): k for k, v in label_to_id.items()},
    }
    with (cfg.out_dir / "label_mapping.json").open("w", encoding="utf-8") as f:
        json.dump(mapping, f, indent=2)

    print(f"Training complete. Best val acc={best_val_acc:.4f}. Saved best to {best_ckpt_path}")


def parse_args() -> Config:
    ap = argparse.ArgumentParser(description="Train a classifier from splits.csv with class-weighting/weighted-sampling")
    ap.add_argument("--images-root", type=Path, required=True)
    ap.add_argument("--splits", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--use-weighted-sampler", action="store_true")
    ap.add_argument("--no-class-weights", action="store_true", help="Disable class-weighted loss")
    ap.add_argument("--model", type=str, default="resnet18", choices=["resnet18", "resnet50"])
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--input-size", type=int, default=224)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    return Config(
        images_root=args.images_root,
        splits_csv=args.splits,
        out_dir=args.out,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        num_workers=args.num_workers,
        use_weighted_sampler=args.use_weighted_sampler,
        use_class_weights=not args.no_class_weights,
        model_name=args.model,
        pretrained=not args.no_pretrained,
        input_size=args.input_size,
        seed=args.seed,
    )


if __name__ == "__main__":
    cfg = parse_args()
    train(cfg)

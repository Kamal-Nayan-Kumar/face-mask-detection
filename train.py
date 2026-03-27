#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
from tqdm import tqdm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train MobileNetV2 for mask detection."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed_faces"))
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/run_mobilenetv2")
    )
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--freeze-epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--lr-head", type=float, default=1e-3)
    parser.add_argument("--lr-finetune", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--checkpoint-every", type=int, default=5)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device", type=str, default="auto", choices=["auto", "mps", "cpu", "cuda"]
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def resolve_device(requested: str) -> torch.device:
    if requested == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError(
                "MPS requested but not available. Check your PyTorch install."
            )
        return torch.device("mps")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available.")
        return torch.device("cuda")
    if requested == "cpu":
        return torch.device("cpu")

    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def make_dataloaders(data_dir: Path, img_size: int, batch_size: int, num_workers: int):
    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
    )

    train_tfms = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15),
            transforms.RandomRotation(degrees=12),
            transforms.ToTensor(),
            normalize,
        ]
    )
    eval_tfms = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            normalize,
        ]
    )

    train_ds = datasets.ImageFolder(data_dir / "train", transform=train_tfms)
    val_ds = datasets.ImageFolder(data_dir / "val", transform=eval_tfms)
    test_ds = datasets.ImageFolder(data_dir / "test", transform=eval_tfms)

    if train_ds.classes != val_ds.classes or train_ds.classes != test_ds.classes:
        raise RuntimeError("Class mismatch across train/val/test folders.")

    common_kwargs = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": False,
    }
    if num_workers > 0:
        common_kwargs["persistent_workers"] = True

    train_dl = DataLoader(train_ds, shuffle=True, **common_kwargs)
    val_dl = DataLoader(val_ds, shuffle=False, **common_kwargs)
    test_dl = DataLoader(test_ds, shuffle=False, **common_kwargs)
    return train_ds, val_ds, test_ds, train_dl, val_dl, test_dl


def build_model(num_classes: int) -> nn.Module:
    weights = models.MobileNet_V2_Weights.IMAGENET1K_V2
    model = models.mobilenet_v2(weights=weights)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model


def set_backbone_trainable(model: nn.Module, trainable: bool) -> None:
    for param in model.features.parameters():
        param.requires_grad = trainable


def compute_metrics(
    y_true: list[int], y_pred: list[int], average: str = "macro"
) -> dict[str, float]:
    acc = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average=average,
        zero_division=0,
    )
    return {
        "accuracy": float(acc),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def run_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
) -> tuple[float, dict[str, float], list[int], list[int]]:
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    y_true: list[int] = []
    y_pred: list[int] = []

    phase = "train" if is_train else "eval"
    for images, labels in tqdm(dataloader, desc=phase, leave=False):
        images = images.to(device)
        labels = labels.to(device)

        if is_train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_train):
            logits = model(images)
            loss = criterion(logits, labels)
            if is_train:
                loss.backward()
                optimizer.step()

        total_loss += float(loss.item()) * images.size(0)
        preds = torch.argmax(logits, dim=1)
        y_true.extend(labels.detach().cpu().tolist())
        y_pred.extend(preds.detach().cpu().tolist())

    avg_loss = total_loss / len(dataloader.dataset)
    metrics = compute_metrics(y_true, y_pred, average="macro")
    return avg_loss, metrics, y_true, y_pred


def save_checkpoint(
    path: Path,
    epoch: int,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    best_val_f1: float,
    class_to_idx: dict[str, int],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "best_val_f1": best_val_f1,
            "class_to_idx": class_to_idx,
        },
        path,
    )


def save_history_csv(history: list[dict], path: Path) -> None:
    fieldnames = [
        "epoch",
        "phase",
        "loss",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "lr",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history)


def plot_curves(history: list[dict], output_dir: Path) -> None:
    train_rows = [r for r in history if r["phase"] == "train"]
    val_rows = [r for r in history if r["phase"] == "val"]

    epochs = [r["epoch"] for r in train_rows]
    train_loss = [r["loss"] for r in train_rows]
    val_loss = [r["loss"] for r in val_rows]
    train_f1 = [r["f1"] for r in train_rows]
    val_f1 = [r["f1"] for r in val_rows]

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_loss, label="train_loss")
    plt.plot(epochs, val_loss, label="val_loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Loss Curve")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "loss_curve.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_f1, label="train_f1")
    plt.plot(epochs, val_f1, label="val_f1")
    plt.xlabel("Epoch")
    plt.ylabel("Macro F1")
    plt.title("F1 Curve")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "f1_curve.png", dpi=150)
    plt.close()


def plot_confusion(cm: np.ndarray, class_names: list[str], output_path: Path) -> None:
    plt.figure(figsize=(6, 5))
    plt.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.title("Confusion Matrix")
    plt.colorbar()
    ticks = np.arange(len(class_names))
    plt.xticks(ticks, class_names, rotation=45, ha="right")
    plt.yticks(ticks, class_names)

    threshold = cm.max() / 2.0 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color="white" if cm[i, j] > threshold else "black",
            )

    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    if not args.data_dir.exists():
        raise FileNotFoundError(f"Data directory does not exist: {args.data_dir}")

    device = resolve_device(args.device)
    print(f"Using device: {device}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = args.output_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    train_ds, val_ds, test_ds, train_dl, val_dl, test_dl = make_dataloaders(
        data_dir=args.data_dir,
        img_size=args.img_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    class_names = train_ds.classes
    print(f"Classes: {class_names}")
    print(f"Train/Val/Test sizes: {len(train_ds)}/{len(val_ds)}/{len(test_ds)}")

    model = build_model(num_classes=len(class_names)).to(device)
    set_backbone_trainable(model, trainable=False)

    targets = np.array(train_ds.targets)
    class_counts = np.bincount(targets, minlength=len(class_names))
    class_weights = class_counts.sum() / (
        len(class_counts) * np.maximum(class_counts, 1)
    )
    class_weights_t = torch.tensor(class_weights, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights_t)

    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=args.lr_head,
        weight_decay=args.weight_decay,
    )

    best_val_f1 = -1.0
    history: list[dict] = []

    for epoch in range(1, args.epochs + 1):
        if args.freeze_epochs >= 0 and epoch == args.freeze_epochs + 1:
            set_backbone_trainable(model, trainable=True)
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=args.lr_finetune,
                weight_decay=args.weight_decay,
            )
            print(
                f"Epoch {epoch}: backbone unfrozen, switched lr to {args.lr_finetune}"
            )

        train_loss, train_metrics, _, _ = run_epoch(
            model=model,
            dataloader=train_dl,
            criterion=criterion,
            device=device,
            optimizer=optimizer,
        )
        val_loss, val_metrics, _, _ = run_epoch(
            model=model,
            dataloader=val_dl,
            criterion=criterion,
            device=device,
            optimizer=None,
        )

        lr = optimizer.param_groups[0]["lr"]
        history.append(
            {
                "epoch": epoch,
                "phase": "train",
                "loss": train_loss,
                "accuracy": train_metrics["accuracy"],
                "precision": train_metrics["precision"],
                "recall": train_metrics["recall"],
                "f1": train_metrics["f1"],
                "lr": lr,
            }
        )
        history.append(
            {
                "epoch": epoch,
                "phase": "val",
                "loss": val_loss,
                "accuracy": val_metrics["accuracy"],
                "precision": val_metrics["precision"],
                "recall": val_metrics["recall"],
                "f1": val_metrics["f1"],
                "lr": lr,
            }
        )

        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"train_loss={train_loss:.4f} train_f1={train_metrics['f1']:.4f} "
            f"val_loss={val_loss:.4f} val_f1={val_metrics['f1']:.4f} val_acc={val_metrics['accuracy']:.4f}"
        )

        save_checkpoint(
            path=ckpt_dir / "last.pt",
            epoch=epoch,
            model=model,
            optimizer=optimizer,
            best_val_f1=best_val_f1,
            class_to_idx=train_ds.class_to_idx,
        )

        if epoch % args.checkpoint_every == 0:
            save_checkpoint(
                path=ckpt_dir / f"epoch_{epoch:03d}.pt",
                epoch=epoch,
                model=model,
                optimizer=optimizer,
                best_val_f1=best_val_f1,
                class_to_idx=train_ds.class_to_idx,
            )

        if val_metrics["f1"] > best_val_f1:
            best_val_f1 = val_metrics["f1"]
            save_checkpoint(
                path=ckpt_dir / "best.pt",
                epoch=epoch,
                model=model,
                optimizer=optimizer,
                best_val_f1=best_val_f1,
                class_to_idx=train_ds.class_to_idx,
            )

    history_path = args.output_dir / "history.csv"
    save_history_csv(history, history_path)
    plot_curves(history, args.output_dir)

    best_ckpt = torch.load(ckpt_dir / "best.pt", map_location=device)
    model.load_state_dict(best_ckpt["model_state"])

    test_loss, test_metrics, y_true, y_pred = run_epoch(
        model=model,
        dataloader=test_dl,
        criterion=criterion,
        device=device,
        optimizer=None,
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    plot_confusion(cm, class_names, args.output_dir / "confusion_matrix.png")

    per_class = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=list(range(len(class_names))),
        average=None,
        zero_division=0,
    )
    per_class_rows = []
    for idx, class_name in enumerate(class_names):
        per_class_rows.append(
            {
                "class": class_name,
                "precision": float(per_class[0][idx]),
                "recall": float(per_class[1][idx]),
                "f1": float(per_class[2][idx]),
                "support": int(per_class[3][idx]),
            }
        )

    metrics_payload = {
        "device": str(device),
        "test_loss": float(test_loss),
        "test_accuracy": float(test_metrics["accuracy"]),
        "test_precision_macro": float(test_metrics["precision"]),
        "test_recall_macro": float(test_metrics["recall"]),
        "test_f1_macro": float(test_metrics["f1"]),
        "class_names": class_names,
        "per_class": per_class_rows,
        "confusion_matrix": cm.tolist(),
    }
    (args.output_dir / "test_metrics.json").write_text(
        json.dumps(metrics_payload, indent=2),
        encoding="utf-8",
    )

    print("Training complete.")
    print(f"Best validation F1: {best_val_f1:.4f}")
    print(
        "Test metrics: "
        f"loss={test_loss:.4f}, acc={test_metrics['accuracy']:.4f}, "
        f"precision_macro={test_metrics['precision']:.4f}, "
        f"recall_macro={test_metrics['recall']:.4f}, f1_macro={test_metrics['f1']:.4f}"
    )
    print(f"Artifacts saved to: {args.output_dir}")


if __name__ == "__main__":
    main()

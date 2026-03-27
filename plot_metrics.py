#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Regenerate training plots from history CSV."
    )
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def load_history(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(
                {
                    "epoch": int(row["epoch"]),
                    "phase": row["phase"],
                    "loss": float(row["loss"]),
                    "f1": float(row["f1"]),
                }
            )
    return rows


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    history = load_history(args.history)
    train_rows = [r for r in history if r["phase"] == "train"]
    val_rows = [r for r in history if r["phase"] == "val"]

    epochs = [r["epoch"] for r in train_rows]

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, [r["loss"] for r in train_rows], label="train_loss")
    plt.plot(epochs, [r["loss"] for r in val_rows], label="val_loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Loss Curve")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(args.output_dir / "loss_curve.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, [r["f1"] for r in train_rows], label="train_f1")
    plt.plot(epochs, [r["f1"] for r in val_rows], label="val_f1")
    plt.xlabel("Epoch")
    plt.ylabel("Macro F1")
    plt.title("F1 Curve")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(args.output_dir / "f1_curve.png", dpi=150)
    plt.close()

    print(f"Plots written to: {args.output_dir}")


if __name__ == "__main__":
    main()

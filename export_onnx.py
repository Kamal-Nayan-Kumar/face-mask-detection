#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torchvision import models


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export trained MobileNetV2 checkpoint to ONNX."
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument(
        "--dynamo",
        action="store_true",
        help="Use new dynamo exporter (requires onnxscript).",
    )
    return parser.parse_args()


def build_model(num_classes: int) -> torch.nn.Module:
    model = models.mobilenet_v2(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier[1] = torch.nn.Linear(in_features, num_classes)
    return model


def main() -> None:
    args = parse_args()
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    class_to_idx = ckpt.get("class_to_idx")
    if not class_to_idx:
        raise RuntimeError("Checkpoint missing class_to_idx")

    class_names = [c for c, _ in sorted(class_to_idx.items(), key=lambda kv: kv[1])]
    model = build_model(num_classes=len(class_names))
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(1, 3, args.img_size, args.img_size, dtype=torch.float32)

    torch.onnx.export(
        model,
        dummy,
        str(args.output),
        export_params=True,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=args.opset,
        dynamo=args.dynamo,
    )

    labels_path = args.output.with_suffix(".labels.json")
    labels_path.write_text(
        json.dumps({"class_names": class_names}, indent=2), encoding="utf-8"
    )

    print(f"Exported ONNX model: {args.output}")
    print(f"Saved labels: {labels_path}")


if __name__ == "__main__":
    main()

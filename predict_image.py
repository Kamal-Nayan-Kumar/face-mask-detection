#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from inference_core import MaskClassifierONNX


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run mask prediction on a single image."
    )
    parser.add_argument(
        "--model", type=Path, default=Path("outputs/run_mobilenetv2/model_int8.onnx")
    )
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--no-mediapipe", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_path = args.model
    if not model_path.exists():
        fallback = Path("outputs/run_mobilenetv2/model_fp32.onnx")
        if fallback.exists():
            model_path = fallback
        else:
            raise FileNotFoundError(f"Model not found: {args.model}")

    image = cv2.imread(str(args.image))
    if image is None:
        raise FileNotFoundError(f"Unable to read image: {args.image}")

    predictor = MaskClassifierONNX(
        model_path=model_path, use_mediapipe=(not args.no_mediapipe)
    )
    result = predictor.predict_from_bgr(image)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

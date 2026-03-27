#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from inference_core import MaskClassifierONNX


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run mask prediction on local video.")
    parser.add_argument(
        "--model", type=Path, default=Path("outputs/run_mobilenetv2/model_int8.onnx")
    )
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--sample-every", type=int, default=15)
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

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise FileNotFoundError(f"Unable to open video: {args.video}")

    predictor = MaskClassifierONNX(
        model_path=model_path, use_mediapipe=(not args.no_mediapipe)
    )

    frame_idx = 0
    preds = []
    sample_every = max(1, args.sample_every)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx % sample_every == 0:
            result = predictor.predict_from_bgr(frame)
            if result["ok"]:
                preds.append(result)
        frame_idx += 1
    cap.release()

    if not preds:
        print(
            json.dumps(
                {"ok": False, "error": "No detectable face in sampled frames"}, indent=2
            )
        )
        return

    counts = {}
    conf_sum = {}
    for p in preds:
        label = p["label"]
        counts[label] = counts.get(label, 0) + 1
        conf_sum[label] = conf_sum.get(label, 0.0) + p["confidence"]

    top_label = max(counts, key=counts.get)
    avg_conf = conf_sum[top_label] / counts[top_label]
    payload = {
        "ok": True,
        "frames_scanned": frame_idx,
        "frames_predicted": len(preds),
        "label": top_label,
        "confidence": avg_conf,
        "label_counts": counts,
    }
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()

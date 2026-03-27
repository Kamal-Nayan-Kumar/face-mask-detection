#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from inference_core import MaskClassifierONNX


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run live face-mask detection from webcam."
    )
    parser.add_argument(
        "--model", type=Path, default=Path("outputs/run_mobilenetv2/model_int8.onnx")
    )
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--no-mediapipe", action="store_true")
    parser.add_argument("--show-probs", action="store_true")
    parser.add_argument(
        "--uncertain-threshold",
        type=float,
        default=0.60,
        help="If top confidence is below this, show 'uncertain' label.",
    )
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

    predictor = MaskClassifierONNX(
        model_path=model_path, use_mediapipe=(not args.no_mediapipe)
    )
    cap = cv2.VideoCapture(args.camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open camera index {args.camera_index}")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    print("Press 'q' to quit")
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        result = predictor.predict_from_bgr(frame)
        if result["ok"]:
            label = result["label"]
            conf = result["confidence"]

            display_label = label
            if conf < args.uncertain_threshold:
                display_label = "uncertain"

            text = f"{display_label}: {conf:.3f}"
            color = (0, 200, 0) if label == "with_mask" else (0, 180, 255)
            cv2.putText(
                frame,
                text,
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                color,
                2,
                cv2.LINE_AA,
            )

            bbox = result.get("face_bbox")
            if bbox:
                x1, y1, x2, y2 = bbox
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)

            for kp in result.get("face_keypoints") or []:
                cv2.circle(frame, (kp[0], kp[1]), 3, (255, 255, 0), -1)

            if args.show_probs and result.get("scores"):
                y = 75
                for cname, prob in sorted(
                    result["scores"].items(), key=lambda kv: kv[1], reverse=True
                ):
                    line = f"{cname}: {prob:.3f}"
                    cv2.putText(
                        frame,
                        line,
                        (20, y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (255, 255, 255),
                        2,
                        cv2.LINE_AA,
                    )
                    y += 26
        else:
            cv2.putText(
                frame,
                "No face detected",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )

        cv2.imshow("Face Mask Detection", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    predictor.detector.close()


if __name__ == "__main__":
    main()

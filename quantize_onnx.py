#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from onnxruntime.quantization import CalibrationDataReader, QuantType, quantize_static


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Post-training static INT8 quantization for ONNX model."
    )
    parser.add_argument("--model-fp32", type=Path, required=True)
    parser.add_argument(
        "--data-dir", type=Path, required=True, help="Calibration image folder"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--num-calib-samples", type=int, default=256)
    return parser.parse_args()


def preprocess(image_bgr: np.ndarray, image_size: int) -> np.ndarray:
    img = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (image_size, image_size), interpolation=cv2.INTER_AREA)
    arr = img.astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    arr = (arr - mean) / std
    arr = np.transpose(arr, (2, 0, 1))
    return np.expand_dims(arr, axis=0)


class ImageFolderCalibrationReader(CalibrationDataReader):
    def __init__(
        self, data_dir: Path, input_name: str, image_size: int, num_samples: int
    ):
        self.input_name = input_name
        self.paths = sorted(data_dir.rglob("*.jpg"))[:num_samples]
        self.image_size = image_size
        self.index = 0

    def get_next(self):
        while self.index < len(self.paths):
            p = self.paths[self.index]
            self.index += 1
            image = cv2.imread(str(p))
            if image is None:
                continue
            return {self.input_name: preprocess(image, self.image_size)}
        return None


def main() -> None:
    args = parse_args()

    import onnxruntime as ort

    sess = ort.InferenceSession(
        str(args.model_fp32), providers=["CPUExecutionProvider"]
    )
    input_name = sess.get_inputs()[0].name
    del sess

    reader = ImageFolderCalibrationReader(
        data_dir=args.data_dir,
        input_name=input_name,
        image_size=args.img_size,
        num_samples=args.num_calib_samples,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    quantize_static(
        model_input=str(args.model_fp32),
        model_output=str(args.output),
        calibration_data_reader=reader,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
    )

    print(f"Quantized INT8 model written to: {args.output}")


if __name__ == "__main__":
    main()

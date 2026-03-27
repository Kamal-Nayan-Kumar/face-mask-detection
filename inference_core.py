#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


class FaceDetector:
    def __init__(self, use_mediapipe: bool = True, min_confidence: float = 0.5):
        self._backend = "none"
        self._detector = None
        self._min_confidence = min_confidence

        if use_mediapipe:
            try:
                import mediapipe as mp

                self._detector = mp.solutions.face_detection.FaceDetection(
                    model_selection=1,
                    min_detection_confidence=min_confidence,
                )
                self._backend = "mediapipe"
            except Exception:
                self._detector = None

    def close(self) -> None:
        if self._backend == "mediapipe" and self._detector is not None:
            self._detector.close()

    def _largest_bbox(self, detections, width: int, height: int):
        largest = None
        largest_det = None
        area_max = -1.0
        for d in detections:
            bbox = d.location_data.relative_bounding_box
            w = max(0.0, bbox.width) * width
            h = max(0.0, bbox.height) * height
            area = w * h
            if area > area_max:
                area_max = area
                largest = bbox
                largest_det = d
        return largest, largest_det

    def detect_largest_face_with_meta(self, image_bgr: np.ndarray, margin: float = 0.2):
        h, w = image_bgr.shape[:2]

        if self._backend != "mediapipe" or self._detector is None:
            meta = {"bbox": [0, 0, w, h], "keypoints": []}
            return image_bgr, meta

        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        result = self._detector.process(rgb)
        if not result.detections:
            return None, None

        bbox, detection = self._largest_bbox(result.detections, w, h)
        if bbox is None:
            return None, None

        x = bbox.xmin * w
        y = bbox.ymin * h
        bw = bbox.width * w
        bh = bbox.height * h
        cx = x + bw / 2.0
        cy = y + bh / 2.0
        side = max(bw, bh) * (1.0 + margin)

        x1 = int(max(0, cx - side / 2.0))
        y1 = int(max(0, cy - side / 2.0))
        x2 = int(min(w, cx + side / 2.0))
        y2 = int(min(h, cy + side / 2.0))
        if x2 <= x1 or y2 <= y1:
            return None, None

        keypoints = []
        if detection is not None:
            for kp in detection.location_data.relative_keypoints:
                keypoints.append([int(kp.x * w), int(kp.y * h)])

        meta = {"bbox": [x1, y1, x2, y2], "keypoints": keypoints}
        return image_bgr[y1:y2, x1:x2], meta

    def detect_largest_face(
        self, image_bgr: np.ndarray, margin: float = 0.2
    ) -> np.ndarray | None:
        crop, _ = self.detect_largest_face_with_meta(image_bgr=image_bgr, margin=margin)
        return crop


class MaskClassifierONNX:
    def __init__(
        self,
        model_path: Path,
        labels_path: Path | None = None,
        use_mediapipe: bool = True,
    ):
        self.model_path = Path(model_path)
        providers = ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(self.model_path), providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.class_names = self._load_class_names(labels_path)
        self.detector = FaceDetector(use_mediapipe=use_mediapipe)

    def _load_class_names(self, labels_path: Path | None) -> list[str]:
        candidate = labels_path
        if candidate is None:
            candidate = self.model_path.with_suffix(".labels.json")
        if candidate.exists():
            payload = json.loads(candidate.read_text(encoding="utf-8"))
            if isinstance(payload, list):
                return payload
            if isinstance(payload, dict) and "class_names" in payload:
                return list(payload["class_names"])
        return ["with_mask", "incorrect_mask", "without_mask"]

    @staticmethod
    def preprocess(image_bgr: np.ndarray, image_size: int = 224) -> np.ndarray:
        img = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (image_size, image_size), interpolation=cv2.INTER_AREA)
        arr = img.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        arr = (arr - mean) / std
        arr = np.transpose(arr, (2, 0, 1))
        return np.expand_dims(arr, axis=0)

    @staticmethod
    def softmax(logits: np.ndarray) -> np.ndarray:
        z = logits - np.max(logits, axis=1, keepdims=True)
        exp = np.exp(z)
        return exp / np.sum(exp, axis=1, keepdims=True)

    def predict_from_bgr(self, image_bgr: np.ndarray) -> dict:
        face, meta = self.detector.detect_largest_face_with_meta(image_bgr, margin=0.2)
        if face is None:
            return {
                "ok": False,
                "error": "No face detected",
                "label": None,
                "confidence": None,
                "scores": None,
                "face_bbox": None,
                "face_keypoints": None,
            }

        inp = self.preprocess(face)
        logits = self.session.run([self.output_name], {self.input_name: inp})[0]
        probs = self.softmax(logits)[0]
        idx = int(np.argmax(probs))

        return {
            "ok": True,
            "label": self.class_names[idx],
            "confidence": float(probs[idx]),
            "scores": {
                name: float(probs[i]) for i, name in enumerate(self.class_names)
            },
            "face_bbox": meta.get("bbox") if meta else None,
            "face_keypoints": meta.get("keypoints") if meta else None,
        }

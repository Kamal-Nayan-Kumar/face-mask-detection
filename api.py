#!/usr/bin/env python3
from __future__ import annotations

import tempfile
from pathlib import Path

import cv2
from fastapi import FastAPI, File, HTTPException, UploadFile

from inference_core import MaskClassifierONNX


MODEL_PATH = Path("outputs/run_mobilenetv2/model_int8.onnx")
if not MODEL_PATH.exists():
    MODEL_PATH = Path("outputs/run_mobilenetv2/model_fp32.onnx")

classifier = MaskClassifierONNX(model_path=MODEL_PATH, use_mediapipe=True)
app = FastAPI(title="Face Mask Detection API", version="1.0.0")


@app.get("/health")
def health() -> dict:
    return {"ok": True, "model": str(MODEL_PATH)}


@app.post("/predict/image")
async def predict_image(file: UploadFile = File(...)) -> dict:
    contents = await file.read()
    arr = np_from_bytes(contents)
    if arr is None:
        raise HTTPException(status_code=400, detail="Invalid image")
    result = classifier.predict_from_bgr(arr)
    if not result["ok"]:
        raise HTTPException(status_code=422, detail=result["error"])
    return result


@app.post("/predict/video")
async def predict_video(
    file: UploadFile = File(...), sample_every_n_frames: int = 15
) -> dict:
    suffix = Path(file.filename or "upload.mp4").suffix or ".mp4"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as tempf:
        tempf.write(await file.read())
        tempf.flush()

        cap = cv2.VideoCapture(tempf.name)
        if not cap.isOpened():
            raise HTTPException(status_code=400, detail="Invalid video")

        frame_idx = 0
        preds = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % max(1, sample_every_n_frames) == 0:
                result = classifier.predict_from_bgr(frame)
                if result["ok"]:
                    preds.append(result)
            frame_idx += 1
        cap.release()

    if not preds:
        raise HTTPException(
            status_code=422, detail="No detectable face found in sampled frames"
        )

    counts = {}
    conf_sum = {}
    for p in preds:
        label = p["label"]
        counts[label] = counts.get(label, 0) + 1
        conf_sum[label] = conf_sum.get(label, 0.0) + p["confidence"]

    top_label = max(counts, key=counts.get)
    avg_conf = conf_sum[top_label] / counts[top_label]

    return {
        "ok": True,
        "frames_scanned": frame_idx,
        "frames_predicted": len(preds),
        "label": top_label,
        "confidence": avg_conf,
        "label_counts": counts,
    }


def np_from_bytes(contents: bytes):
    import numpy as np

    array = np.frombuffer(contents, dtype=np.uint8)
    return cv2.imdecode(array, cv2.IMREAD_COLOR)

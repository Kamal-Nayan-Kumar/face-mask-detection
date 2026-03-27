#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path

import cv2
import gradio as gr

from inference_core import MaskClassifierONNX


MODEL_PATH = Path("outputs/run_mobilenetv2/model_int8.onnx")
if not MODEL_PATH.exists():
    MODEL_PATH = Path("outputs/run_mobilenetv2/model_fp32.onnx")

classifier = MaskClassifierONNX(model_path=MODEL_PATH, use_mediapipe=True)


def predict_image(input_image):
    if input_image is None:
        return "No image provided", None

    image_bgr = cv2.cvtColor(input_image, cv2.COLOR_RGB2BGR)
    result = classifier.predict_from_bgr(image_bgr)
    if not result["ok"]:
        return result["error"], None

    scores = result["scores"]
    text = f"Label: {result['label']}\nConfidence: {result['confidence']:.4f}"
    return text, scores


def predict_video(video_path: str, sample_every_n_frames: int):
    if not video_path:
        return "No video provided"

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return "Could not open video"

    frame_idx = 0
    preds = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx % max(1, int(sample_every_n_frames)) == 0:
            result = classifier.predict_from_bgr(frame)
            if result["ok"]:
                preds.append(result)
        frame_idx += 1
    cap.release()

    if not preds:
        return "No detectable face found in sampled frames"

    counts = {}
    conf_sum = {}
    for p in preds:
        label = p["label"]
        counts[label] = counts.get(label, 0) + 1
        conf_sum[label] = conf_sum.get(label, 0.0) + p["confidence"]

    top_label = max(counts, key=counts.get)
    avg_conf = conf_sum[top_label] / counts[top_label]

    lines = [
        f"Frames scanned: {frame_idx}",
        f"Frames predicted: {len(preds)}",
        f"Final label: {top_label}",
        f"Avg confidence: {avg_conf:.4f}",
        f"Label counts: {counts}",
    ]
    return "\n".join(lines)


with gr.Blocks(title="Face Mask Detection") as demo:
    gr.Markdown("# Face Mask Detection (MobileNetV2 + ONNX INT8)")
    gr.Markdown("Upload an image or video to run mask classification.")

    with gr.Tab("Image"):
        image_input = gr.Image(type="numpy", label="Input Image")
        image_btn = gr.Button("Predict")
        image_text = gr.Textbox(label="Result")
        image_scores = gr.Label(label="Class Probabilities")
        image_btn.click(
            fn=predict_image, inputs=[image_input], outputs=[image_text, image_scores]
        )

    with gr.Tab("Video"):
        video_input = gr.Video(label="Input Video")
        frame_stride = gr.Slider(
            minimum=1, maximum=60, value=15, step=1, label="Sample every N frames"
        )
        video_btn = gr.Button("Predict")
        video_text = gr.Textbox(label="Result", lines=8)
        video_btn.click(
            fn=predict_video, inputs=[video_input, frame_stride], outputs=[video_text]
        )


if __name__ == "__main__":
    demo.launch()

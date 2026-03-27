# Face Mask Detection Project Plan (MediaPipe + MobileNetV2)

## 1) Objective

Build a robust face mask detector in two stages:

1. **Face localization** with MediaPipe face detection.
2. **Mask classification** with MobileNetV2 on cropped face images.

Target deployment context: training and experimentation on a **Mac mini M4 (16 GB RAM)**.

---

## 2) Hardware Feasibility (Mac mini M4, 16 GB)

Your machine is suitable for this project.

- Transfer learning with MobileNetV2 is lightweight and practical on Apple Silicon.
- Dataset size is manageable for local training (about 2.34 GB raw images).
- Recommended backend: **PyTorch with MPS** (`torch.backends.mps`).

Why this works on your hardware:

- MobileNetV2 has far fewer parameters and FLOPs than larger backbones.
- Fine-tuning converges faster than training a custom CNN from scratch.
- 16 GB unified memory is enough if batch size is tuned (for example 16 to 64 depending on framework and input pipeline).

---

## 3) Local Dataset Check (Current Directory)

Dataset root detected: `FMD_DATASET/`

Class folders found:

- `with_mask/`
- `without_mask/`
- `incorrect_mask/`

### Image counts

| Class | Count |
|---|---:|
| with_mask | 4,789 |
| without_mask | 4,747 |
| incorrect_mask | 5,000 |
| **Total** | **14,536** |

### Subfolder composition

| Class | Subfolders |
|---|---|
| with_mask | simple: 4,000, complex: 789 |
| without_mask | simple: 4,000, complex: 747 |
| incorrect_mask | mc: 2,500, mmc: 2,500 |

### File format and size

- All detected images are `.jpg`.
- Approx dataset size: **2.336 GB**.

### Labeling strategy decision

You have two valid choices:

1. **Binary**: `mask` vs `no_mask` (where `mask = with_mask + incorrect_mask`)
2. **Three-class**: `with_mask`, `incorrect_mask`, `without_mask`

Recommended for safety-focused apps: **three-class first**, then collapse to binary if needed.

Reason:

- Incorrectly worn masks should usually be treated differently from properly worn masks.
- It gives better operational control at inference time (for example: “Mask worn incorrectly” warning).

---

## 4) Why MobileNetV2 (Not Custom Conv+Pool as Baseline)

Use **MobileNetV2** as the primary model.

- Pretrained ImageNet features improve performance on limited data.
- Faster convergence and less hyperparameter pain.
- Better speed/accuracy tradeoff for edge or real-time use.
- Lower risk of overfitting compared with a custom CNN trained from scratch.

When custom Conv+Pool makes sense:

- You have very large domain-specific data and enough iteration time.
- You need architecture research, not just reliable production results.

For this project scope and hardware, MobileNetV2 is the right default.

---

## 5) Recommended End-to-End Pipeline

### Stage A: Data preparation

1. Read images from `FMD_DATASET/`.
2. Run MediaPipe face detector.
3. Crop face with margin (for example 20% padding around bbox).
4. Resize to `224x224`.
5. Save processed face crops into a clean training directory.
6. Track failures (`no_face_detected`, bad image, etc.) in a CSV log.

### Stage B: Split

- Stratified split by class: **70% train / 15% val / 15% test**.
- Keep split fixed using seed (for example `seed=42`).

Suggested split counts from current dataset:

| Class | Train | Val | Test |
|---|---:|---:|---:|
| with_mask (4,789) | 3,352 | 718 | 719 |
| without_mask (4,747) | 3,323 | 712 | 712 |
| incorrect_mask (5,000) | 3,500 | 750 | 750 |

### Stage C: Training strategy (transfer learning)

1. Load pretrained MobileNetV2.
2. Replace classifier head with project-specific head.
3. **Phase 1 (warm-up):** freeze backbone, train head for 5 to 10 epochs.
4. **Phase 2 (fine-tune):** unfreeze upper blocks, train with low LR for 10 to 25 epochs.
5. Use early stopping on validation F1 (patience 5 to 8).

### Stage D: Evaluation and thresholding

- Evaluate on untouched test set.
- Report:
  - Accuracy
  - Precision
  - Recall
  - F1-score
  - Confusion matrix
  - ROC-AUC (binary or one-vs-rest)
- Tune decision threshold from validation PR curve (do not blindly keep 0.5).

---

## 6) Training Configuration (Initial)

- Input size: `224x224`
- Batch size: `32` (adjust to `16` if memory pressure)
- Optimizer: `AdamW`
- LR phase 1: `1e-3`
- LR phase 2: `1e-4` or `5e-5`
- Weight decay: `1e-4`
- Loss:
  - Binary: `BCEWithLogitsLoss` (with class weight if imbalance persists)
  - 3-class: `CrossEntropyLoss`
- Augmentations (mild): horizontal flip, brightness/contrast jitter, small rotation (<= 12 deg), slight zoom/shift.

---

## 7) Dataset Graphs (Current Numbers)

### Class distribution (3-class)

```mermaid
xychart-beta
    title "Class Distribution (Raw Dataset)"
    x-axis [with_mask, without_mask, incorrect_mask]
    y-axis "Images" 0 --> 5500
    bar [4789, 4747, 5000]
```

### Binary mapping distribution (if used)

```mermaid
pie showData
    title Binary Mapping Distribution
    "mask (with + incorrect)" : 9789
    "no_mask" : 4747
```

Binary imbalance ratio:

- `mask / no_mask = 9789 / 4747 = 2.06`

Implication:

- For binary training, use class weighting or balanced sampler.

---

## 8) Performance Metrics Section (To Fill After Training)

Use this section at the end of experiments and keep one table per model version.

### Final test metrics

| Model Version | Task | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|
| MobileNetV2_v1 | 3-class | 0.9920 | 0.9911 (macro) | 0.9902 (macro) | 0.9906 (macro) | Not computed |
| MobileNetV2_fp32_merged_v3 (current) | 3-class | 0.9339 | 0.9525 (macro) | 0.9352 (macro) | 0.9421 (macro) | Not computed |

### Per-class metrics (3-class)

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| incorrect_mask | 0.9954 | 0.9954 | 0.9954 | 658 |
| with_mask | 0.9900 | 0.9802 | 0.9851 | 303 |
| without_mask | 0.9878 | 0.9951 | 0.9914 | 407 |

### Confusion matrix (example format)

| Actual \ Predicted | incorrect_mask | with_mask | without_mask |
|---|---:|---:|---:|
| incorrect_mask | 655 | 2 | 1 |
| with_mask | 2 | 297 | 4 |
| without_mask | 1 | 1 | 405 |

Current run confusion matrix (`run_mobilenetv2_fp32_merged_v3`):

| Actual \ Predicted | incorrect_mask | with_mask | without_mask |
|---|---:|---:|---:|
| incorrect_mask | 449 | 20 | 2 |
| with_mask | 6 | 2243 | 37 |
| without_mask | 1 | 240 | 1631 |

### Training curves to include

1. Train vs validation loss per epoch.
2. Train vs validation F1 per epoch.
3. Precision-Recall curve (validation and test).
4. ROC curve (binary or one-vs-rest).

---

## 9) Risks and Controls

- **Risk:** Face detector misses side-profile or tiny faces.
  - **Control:** Log miss rate and inspect failed samples.
- **Risk:** Class confusion between `with_mask` and `incorrect_mask`.
  - **Control:** Use per-class metrics and targeted augmentation.
- **Risk:** Overfitting on simple backgrounds.
  - **Control:** Keep moderate augmentation and monitor validation gap.

---

## 10) Final Recommendation

- Yes, train on your Mac mini M4.
- Use **MediaPipe for face cropping** + **MobileNetV2 for classification**.
- Use **PyTorch on MPS** for training and evaluation.
- Start with **3-class training**, then derive binary behavior by threshold/policy if needed.
- Track full metrics and graphs from the first run so architecture choices remain evidence-based.

---

## 11) Project Deliverables

### Deliverable A: Public project release

- Train a strong 3-class MobileNetV2 model with PyTorch + MPS.
- Publish full repo with architecture, pipeline, metrics, and reproducible commands.
- Deploy interactive demo using **Gradio** on **Hugging Face Spaces**.
- Expose inference endpoints using **FastAPI**.

### Deliverable B: Edge deployment for Raspberry Pi 4

- Export trained model to ONNX.
- Quantize ONNX model to **INT8** for CPU inference.
- Provide image and video inference scripts that do not require a camera module.
- Keep Pi runtime dependencies lightweight and separate from training dependencies.

---

## 12) Implementation Commands (PyTorch + uv)

```bash
# 1) create and use virtual environment
uv venv .venv
source .venv/bin/activate

# 2) install training + serving dependencies on Mac
uv pip install -r requirements-train.txt

# 3) prepare face crops and stratified splits
python prepare_data.py --input-dir FMD_DATASET --output-dir data/processed_faces --img-size 224

# 4) train MobileNetV2 on MPS with checkpoints every 5 epochs
python train.py --data-dir data/processed_faces --output-dir outputs/run_mobilenetv2 --epochs 25 --freeze-epochs 5 --batch-size 32 --checkpoint-every 5 --device mps

# 5) export ONNX and quantize to INT8
python export_onnx.py --checkpoint outputs/run_mobilenetv2/checkpoints/best.pt --output outputs/run_mobilenetv2/model_fp32.onnx
python quantize_onnx.py --model-fp32 outputs/run_mobilenetv2/model_fp32.onnx --data-dir data/processed_faces/train --output outputs/run_mobilenetv2/model_int8.onnx --num-calib-samples 256

# 6) run FastAPI locally (serves image/video endpoints)
uv run uvicorn api:app --host 0.0.0.0 --port 8000

# 7) run Gradio app locally
uv run python app_gradio.py

# 8) (optional) regenerate plots from metrics history
python plot_metrics.py --history outputs/run_mobilenetv2/history.csv --output-dir outputs/run_mobilenetv2
```

Expected saved artifacts:

- `outputs/run_mobilenetv2/checkpoints/epoch_*.pt`
- `outputs/run_mobilenetv2/checkpoints/best.pt`
- `outputs/run_mobilenetv2/history.csv`
- `outputs/run_mobilenetv2/test_metrics.json`
- `outputs/run_mobilenetv2/loss_curve.png`
- `outputs/run_mobilenetv2/f1_curve.png`
- `outputs/run_mobilenetv2/confusion_matrix.png`
- `outputs/run_mobilenetv2/model_fp32.onnx`
- `outputs/run_mobilenetv2/model_int8.onnx`

---

## 13) Dependency Profiles

### Training and Mac development

Use `requirements-train.txt` for:

- Data preparation and training (PyTorch + MediaPipe)
- Evaluation and plotting
- API and Gradio development
- ONNX export and quantization

### Raspberry Pi 4 runtime

Use `requirements-pi.txt` for:

- ONNX Runtime CPU inference (`model_int8.onnx`)
- OpenCV-based image/video I/O
- FastAPI service on device

Reason for split:

- Pi should avoid heavy training-only packages.
- Smaller dependency surface means easier setup and lower memory use.

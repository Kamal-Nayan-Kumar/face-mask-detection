# Dataset Source Analysis (FP32 First)

Goal: improve real-world FP32 behavior before quantization.

## Priority Ranking

1. **ashishjangra27/face-mask-12k-images-dataset** (Highest)
   - Usually structured as direct classification data (`with_mask`, `without_mask`).
   - Fastest to integrate with current pipeline.
   - Good immediate gain for mask vs no-mask robustness.

2. **vijaykumar1799/face-mask-detection** (High)
   - Often annotation-heavy dataset with multiple faces per image.
   - Useful after converting bbox annotations to face crops.
   - Strong for harder scenes and crowded images.

3. **wobotintelligence/face-mask-detection-dataset** (High)
   - Typically includes mask/no-mask style detection labels.
   - Good to diversify camera angles/backgrounds.

4. **mgmitesh/face-mask-detection-dataset** (Medium)
   - Useful as additional diversity source.
   - Often smaller/noisier than top sources.

5. **Roboflow mask-wearing public dataset** (Supplementary)
   - Very small (149 images), not enough as a primary training source.
   - Good as a small external validation or sanity-check set.

## Recommended FP32 Strategy

- Step 1: build strong **binary** model (`with_mask`, `without_mask`) with larger merged dataset.
- Step 2: evaluate live camera behavior and hard negatives (scarf/handkerchief/hands).
- Step 3: only after FP32 behavior is stable, do INT8 quantization and compare drop.

## Why binary first

- Your current pain is wrong live behavior, not benchmark score.
- Available new datasets are mostly mask vs no-mask, not reliable `incorrect_mask` class.
- Binary task is easier to stabilize and deploy.

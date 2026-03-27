#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import mediapipe as mp
from sklearn.model_selection import train_test_split
from tqdm import tqdm


CLASS_NAMES = ("with_mask", "incorrect_mask", "without_mask")


@dataclass
class SplitStats:
    attempted: int = 0
    saved: int = 0
    no_face: int = 0
    unreadable: int = 0
    failed_crop: int = 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare face-crop dataset with MediaPipe."
    )
    parser.add_argument("--input-dir", type=Path, default=Path("FMD_DATASET"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed_faces"))
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--margin", type=float, default=0.2)
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-confidence", type=float, default=0.5)
    parser.add_argument(
        "--fallback-full-image",
        action="store_true",
        help="If no face is detected, resize and keep full image instead of dropping sample.",
    )
    return parser.parse_args()


def collect_samples(input_dir: Path) -> tuple[list[Path], list[str]]:
    image_paths: list[Path] = []
    labels: list[str] = []
    for class_name in CLASS_NAMES:
        class_dir = input_dir / class_name
        if not class_dir.exists():
            raise FileNotFoundError(f"Missing class directory: {class_dir}")
        for image_path in sorted(class_dir.rglob("*.jpg")):
            image_paths.append(image_path)
            labels.append(class_name)
    return image_paths, labels


def split_samples(
    image_paths: list[Path],
    labels: list[str],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> dict[str, list[tuple[Path, str]]]:
    ratio_sum = train_ratio + val_ratio + test_ratio
    if abs(ratio_sum - 1.0) > 1e-6:
        raise ValueError("Split ratios must sum to 1.0")

    train_paths, temp_paths, train_labels, temp_labels = train_test_split(
        image_paths,
        labels,
        test_size=(1.0 - train_ratio),
        random_state=seed,
        stratify=labels,
    )
    val_fraction_of_temp = val_ratio / (val_ratio + test_ratio)
    val_paths, test_paths, val_labels, test_labels = train_test_split(
        temp_paths,
        temp_labels,
        test_size=(1.0 - val_fraction_of_temp),
        random_state=seed,
        stratify=temp_labels,
    )

    return {
        "train": list(zip(train_paths, train_labels)),
        "val": list(zip(val_paths, val_labels)),
        "test": list(zip(test_paths, test_labels)),
    }


def largest_face_bbox(detections, width: int, height: int):
    largest = None
    largest_area = -1.0
    for detection in detections:
        bbox = detection.location_data.relative_bounding_box
        w = max(0.0, bbox.width) * width
        h = max(0.0, bbox.height) * height
        area = w * h
        if area > largest_area:
            largest = bbox
            largest_area = area
    return largest


def crop_face(image_bgr, bbox, margin: float):
    height, width = image_bgr.shape[:2]
    x = bbox.xmin * width
    y = bbox.ymin * height
    w = bbox.width * width
    h = bbox.height * height

    cx = x + w / 2.0
    cy = y + h / 2.0
    side = max(w, h) * (1.0 + margin)

    x1 = int(max(0, cx - side / 2.0))
    y1 = int(max(0, cy - side / 2.0))
    x2 = int(min(width, cx + side / 2.0))
    y2 = int(min(height, cy + side / 2.0))

    if x2 <= x1 or y2 <= y1:
        return None
    return image_bgr[y1:y2, x1:x2]


def save_processed_split(
    split_name: str,
    samples: list[tuple[Path, str]],
    detector,
    input_dir: Path,
    output_dir: Path,
    img_size: int,
    margin: float,
    fallback_full_image: bool,
) -> SplitStats:
    split_stats = SplitStats()
    for class_name in CLASS_NAMES:
        (output_dir / split_name / class_name).mkdir(parents=True, exist_ok=True)

    for image_path, label in tqdm(samples, desc=f"Processing {split_name}"):
        split_stats.attempted += 1
        image_bgr = cv2.imread(str(image_path))
        if image_bgr is None:
            split_stats.unreadable += 1
            continue

        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        result = detector.process(image_rgb)
        if not result.detections:
            if fallback_full_image:
                resized = cv2.resize(
                    image_bgr, (img_size, img_size), interpolation=cv2.INTER_AREA
                )
                rel = image_path.relative_to(input_dir).as_posix()
                digest = hashlib.md5(rel.encode("utf-8")).hexdigest()[:10]
                out_name = f"{image_path.stem}_{digest}.jpg"
                out_path = output_dir / split_name / label / out_name
                ok = cv2.imwrite(str(out_path), resized)
                if ok:
                    split_stats.saved += 1
                else:
                    split_stats.failed_crop += 1
            else:
                split_stats.no_face += 1
            continue

        bbox = largest_face_bbox(
            result.detections, image_bgr.shape[1], image_bgr.shape[0]
        )
        if bbox is None:
            split_stats.no_face += 1
            continue

        crop = crop_face(image_bgr, bbox, margin=margin)
        if crop is None or crop.size == 0:
            split_stats.failed_crop += 1
            continue

        resized = cv2.resize(crop, (img_size, img_size), interpolation=cv2.INTER_AREA)
        rel = image_path.relative_to(input_dir).as_posix()
        digest = hashlib.md5(rel.encode("utf-8")).hexdigest()[:10]
        out_name = f"{image_path.stem}_{digest}.jpg"
        out_path = output_dir / split_name / label / out_name

        ok = cv2.imwrite(str(out_path), resized)
        if ok:
            split_stats.saved += 1
        else:
            split_stats.failed_crop += 1

    return split_stats


def main() -> None:
    args = parse_args()

    image_paths, labels = collect_samples(args.input_dir)
    splits = split_samples(
        image_paths,
        labels,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)

    mp_face_detection = mp.solutions.face_detection
    report: dict[str, dict] = {
        "input_dir": str(args.input_dir),
        "output_dir": str(args.output_dir),
        "img_size": args.img_size,
        "margin": args.margin,
        "seed": args.seed,
        "splits": {},
    }

    with mp_face_detection.FaceDetection(
        model_selection=1,
        min_detection_confidence=args.min_confidence,
    ) as detector:
        for split_name, split_samples_list in splits.items():
            stats = save_processed_split(
                split_name=split_name,
                samples=split_samples_list,
                detector=detector,
                input_dir=args.input_dir,
                output_dir=args.output_dir,
                img_size=args.img_size,
                margin=args.margin,
                fallback_full_image=args.fallback_full_image,
            )
            report["splits"][split_name] = {
                "items_in_split": len(split_samples_list),
                **asdict(stats),
            }

    report_path = args.output_dir / "prepare_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved preparation report: {report_path}")
    for split_name in ("train", "val", "test"):
        split = report["splits"][split_name]
        print(
            f"{split_name}: attempted={split['attempted']} saved={split['saved']} "
            f"no_face={split['no_face']} unreadable={split['unreadable']} failed_crop={split['failed_crop']}"
        )


if __name__ == "__main__":
    main()

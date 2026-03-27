#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CLASSES = ("with_mask", "without_mask", "incorrect_mask")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge multi-source mask datasets into unified class folders."
    )
    parser.add_argument(
        "--sources-root", type=Path, default=Path("data_sources/extracted")
    )
    parser.add_argument("--output-dir", type=Path, default=Path("data/merged_raw"))
    parser.add_argument("--max-per-class", type=int, default=30000)
    parser.add_argument("--include-incorrect", action="store_true")
    return parser.parse_args()


def infer_class_from_path(path: Path, include_incorrect: bool) -> str | None:
    s = str(path).lower().replace("-", "_").replace(" ", "_")
    if any(k in s for k in ["without_mask", "withoutmask", "no_mask", "nomask"]):
        return "without_mask"
    if include_incorrect and any(
        k in s
        for k in [
            "incorrect_mask",
            "mask_weared_incorrect",
            "maskwornincorrectly",
            "mask_incorrect",
        ]
    ):
        return "incorrect_mask"
    if any(k in s for k in ["with_mask", "withmask", "masked", "mask_on"]):
        return "with_mask"
    return None


def map_voc_label(label: str, include_incorrect: bool) -> str | None:
    x = label.lower().strip().replace("-", "_").replace(" ", "_")
    if x in {"without_mask", "no_mask", "nomask"}:
        return "without_mask"
    if include_incorrect and x in {
        "mask_weared_incorrect",
        "incorrect_mask",
        "mask_incorrect",
    }:
        return "incorrect_mask"
    if x in {"with_mask", "mask", "masked", "good_mask", "face_mask"}:
        return "with_mask"
    return None


def file_md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def save_image(dst: Path, image, prefix: str) -> Path:
    dst.mkdir(parents=True, exist_ok=True)
    digest = hashlib.md5(image.tobytes()).hexdigest()[:12]
    out = dst / f"{prefix}_{digest}.jpg"
    cv2.imwrite(str(out), image)
    return out


def map_supervisely_label(label: str, include_incorrect: bool) -> str | None:
    x = label.lower().strip().replace("-", "_").replace(" ", "_")

    proper_mask = {"face_with_mask", "mask_surgical", "mask_colorful"}
    incorrect_mask = {"face_with_mask_incorrect"}
    no_mask_or_covering = {
        "face_no_mask",
        "face_other_covering",
        "scarf_bandana",
        "hijab_niqab",
        "balaclava_ski_mask",
        "face_shield",
        "gas_mask",
        "other",
    }

    if x in proper_mask:
        return "with_mask"
    if x in incorrect_mask:
        return "incorrect_mask" if include_incorrect else "without_mask"
    if x in no_mask_or_covering:
        return "without_mask"
    return None


def collect_image_files(root: Path) -> list[Path]:
    return [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS]


def process_direct_classification(
    sources_root: Path,
    output_dir: Path,
    per_class_counts: dict[str, int],
    max_per_class: int,
    include_incorrect: bool,
    seen_hashes: set[str],
    report: dict,
) -> None:
    files = collect_image_files(sources_root)
    copied = 0
    skipped = 0

    for p in files:
        cls = infer_class_from_path(p, include_incorrect=include_incorrect)
        if cls is None:
            continue
        if per_class_counts[cls] >= max_per_class:
            skipped += 1
            continue

        h = file_md5(p)
        if h in seen_hashes:
            skipped += 1
            continue

        seen_hashes.add(h)
        out_dir = output_dir / cls
        out_dir.mkdir(parents=True, exist_ok=True)
        out_name = f"{p.stem}_{h[:10]}.jpg"
        shutil.copy2(p, out_dir / out_name)
        per_class_counts[cls] += 1
        copied += 1

    report["direct_classification"] = {"copied": copied, "skipped": skipped}


def find_image_for_xml(xml_path: Path) -> Path | None:
    stem = xml_path.stem
    candidates = [
        xml_path.with_suffix(ext) for ext in (".jpg", ".jpeg", ".png", ".bmp")
    ]
    for c in candidates:
        if c.exists():
            return c
    for c in xml_path.parent.glob(f"{stem}.*"):
        if c.suffix.lower() in IMG_EXTS:
            return c
    return None


def process_voc_annotations(
    sources_root: Path,
    output_dir: Path,
    per_class_counts: dict[str, int],
    max_per_class: int,
    include_incorrect: bool,
    report: dict,
) -> None:
    xml_files = list(sources_root.rglob("*.xml"))
    crops = 0
    invalid = 0

    for xml_path in xml_files:
        image_path = find_image_for_xml(xml_path)
        if image_path is None:
            continue

        image = cv2.imread(str(image_path))
        if image is None:
            continue

        h, w = image.shape[:2]
        try:
            root = ET.parse(xml_path).getroot()
        except ET.ParseError:
            invalid += 1
            continue

        for obj in root.findall("object"):
            label_node = obj.find("name")
            box = obj.find("bndbox")
            if label_node is None or box is None:
                continue

            cls = map_voc_label(
                label_node.text or "", include_incorrect=include_incorrect
            )
            if cls is None:
                continue
            if per_class_counts[cls] >= max_per_class:
                continue

            try:
                xmin = int(float(box.findtext("xmin", default="0")))
                ymin = int(float(box.findtext("ymin", default="0")))
                xmax = int(float(box.findtext("xmax", default="0")))
                ymax = int(float(box.findtext("ymax", default="0")))
            except ValueError:
                invalid += 1
                continue

            xmin = max(0, min(xmin, w - 1))
            ymin = max(0, min(ymin, h - 1))
            xmax = max(0, min(xmax, w))
            ymax = max(0, min(ymax, h))
            if xmax <= xmin or ymax <= ymin:
                continue

            crop = image[ymin:ymax, xmin:xmax]
            if crop.size == 0:
                continue

            save_image(output_dir / cls, crop, prefix=f"voc_{xml_path.stem}")
            per_class_counts[cls] += 1
            crops += 1

    report["voc_crops"] = {"crops": crops, "invalid_xml_or_box": invalid}


def process_supervisely_annotations(
    sources_root: Path,
    output_dir: Path,
    per_class_counts: dict[str, int],
    max_per_class: int,
    include_incorrect: bool,
    report: dict,
) -> None:
    json_files = [
        p
        for p in sources_root.rglob("*.json")
        if p.name.lower() != "meta.json"
        and "/annotations/" in str(p).replace("\\", "/")
    ]

    all_images = collect_image_files(sources_root)
    by_name: dict[str, list[Path]] = {}
    for img in all_images:
        by_name.setdefault(img.name, []).append(img)

    crops = 0
    invalid = 0
    missing_image = 0

    for jf in json_files:
        try:
            payload = json.loads(jf.read_text(encoding="utf-8"))
        except Exception:
            invalid += 1
            continue

        image_name = payload.get("FileName")
        if not image_name:
            invalid += 1
            continue

        candidates = by_name.get(image_name, [])
        if not candidates:
            missing_image += 1
            continue

        image = None
        for c in candidates:
            image = cv2.imread(str(c))
            if image is not None:
                break
        if image is None:
            missing_image += 1
            continue

        h, w = image.shape[:2]
        for ann in payload.get("Annotations", []):
            cls = map_supervisely_label(
                str(ann.get("classname", "")), include_incorrect
            )
            if cls is None:
                continue
            if per_class_counts[cls] >= max_per_class:
                continue

            box = ann.get("BoundingBox")
            if not isinstance(box, list) or len(box) != 4:
                invalid += 1
                continue

            try:
                xmin, ymin, xmax, ymax = [int(float(v)) for v in box]
            except ValueError:
                invalid += 1
                continue

            xmin = max(0, min(xmin, w - 1))
            ymin = max(0, min(ymin, h - 1))
            xmax = max(0, min(xmax, w))
            ymax = max(0, min(ymax, h))
            if xmax <= xmin or ymax <= ymin:
                continue

            crop = image[ymin:ymax, xmin:xmax]
            if crop.size == 0:
                continue

            save_image(output_dir / cls, crop, prefix=f"json_{jf.stem}")
            per_class_counts[cls] += 1
            crops += 1

    report["json_crops"] = {
        "crops": crops,
        "invalid_json_or_box": invalid,
        "missing_image": missing_image,
        "annotation_files": len(json_files),
    }


def main() -> None:
    args = parse_args()
    if not args.sources_root.exists():
        raise FileNotFoundError(f"Sources root not found: {args.sources_root}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for cls in CLASSES:
        (args.output_dir / cls).mkdir(parents=True, exist_ok=True)

    per_class_counts = {k: 0 for k in CLASSES}
    seen_hashes: set[str] = set()
    report = {
        "sources_root": str(args.sources_root),
        "output_dir": str(args.output_dir),
        "max_per_class": args.max_per_class,
        "include_incorrect": args.include_incorrect,
    }

    process_direct_classification(
        sources_root=args.sources_root,
        output_dir=args.output_dir,
        per_class_counts=per_class_counts,
        max_per_class=args.max_per_class,
        include_incorrect=args.include_incorrect,
        seen_hashes=seen_hashes,
        report=report,
    )

    process_voc_annotations(
        sources_root=args.sources_root,
        output_dir=args.output_dir,
        per_class_counts=per_class_counts,
        max_per_class=args.max_per_class,
        include_incorrect=args.include_incorrect,
        report=report,
    )

    process_supervisely_annotations(
        sources_root=args.sources_root,
        output_dir=args.output_dir,
        per_class_counts=per_class_counts,
        max_per_class=args.max_per_class,
        include_incorrect=args.include_incorrect,
        report=report,
    )

    counts = {}
    for cls in CLASSES:
        counts[cls] = len(list((args.output_dir / cls).glob("*.jpg")))

    report["final_counts"] = counts
    report_path = args.output_dir / "merge_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("Merged dataset created:")
    for cls in CLASSES:
        print(f"  {cls}: {counts[cls]}")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()

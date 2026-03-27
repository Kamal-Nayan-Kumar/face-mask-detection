#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inspect extracted source dataset structures."
    )
    parser.add_argument(
        "--sources-root", type=Path, default=Path("data_sources/extracted")
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("data_sources/source_structure_report.json"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.sources_root.exists():
        raise FileNotFoundError(f"Sources root not found: {args.sources_root}")

    datasets = [p for p in sorted(args.sources_root.iterdir()) if p.is_dir()]
    report = {"sources_root": str(args.sources_root), "datasets": []}

    for ds in datasets:
        image_files = [
            p for p in ds.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS
        ]
        xml_files = list(ds.rglob("*.xml"))
        txt_files = list(ds.rglob("*.txt"))
        json_files = list(ds.rglob("*.json"))

        parent_counts = Counter(p.parent.name for p in image_files)
        top_parents = parent_counts.most_common(15)

        report["datasets"].append(
            {
                "name": ds.name,
                "path": str(ds),
                "images": len(image_files),
                "xml_annotations": len(xml_files),
                "txt_files": len(txt_files),
                "json_files": len(json_files),
                "top_image_parent_folders": top_parents,
            }
        )

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Report written: {args.output_json}")
    for ds in report["datasets"]:
        print(
            f"{ds['name']}: images={ds['images']} xml={ds['xml_annotations']} "
            f"json={ds['json_files']} txt={ds['txt_files']}"
        )


if __name__ == "__main__":
    main()

#!/usr/bin/env bash
set -euo pipefail

# Requires: Kaggle API authentication configured (~/.kaggle/kaggle.json)
# Usage:
#   bash download_sources.sh

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
OUT_DIR="$ROOT_DIR/data_sources"
mkdir -p "$OUT_DIR"

KAGGLE_BIN="$ROOT_DIR/.venv/bin/kaggle"
if [ ! -x "$KAGGLE_BIN" ]; then
  echo "Kaggle CLI not found at $KAGGLE_BIN"
  echo "Run: source .venv/bin/activate && uv pip install kaggle"
  exit 1
fi

if [ ! -f "$HOME/.kaggle/kaggle.json" ]; then
  echo "Missing Kaggle API key: $HOME/.kaggle/kaggle.json"
  echo "Download kaggle.json from Kaggle account settings and place it there."
  exit 1
fi

chmod 600 "$HOME/.kaggle/kaggle.json" || true

echo "Downloading Kaggle datasets into: $OUT_DIR"

# Relevant-first selection for FP32 improvement
"$KAGGLE_BIN" datasets download -d ashishjangra27/face-mask-12k-images-dataset -p "$OUT_DIR"
"$KAGGLE_BIN" datasets download -d vijaykumar1799/face-mask-detection -p "$OUT_DIR"
"$KAGGLE_BIN" datasets download -d wobotintelligence/face-mask-detection-dataset -p "$OUT_DIR"

# Optional extra source (uncomment if you want more diversity)
# "$KAGGLE_BIN" datasets download -d mgmitesh/face-mask-detection-dataset -p "$OUT_DIR"

echo "Extracting archives..."
mkdir -p "$OUT_DIR/extracted"

for z in "$OUT_DIR"/*.zip; do
  [ -e "$z" ] || continue
  if ! unzip -tqq "$z" >/dev/null 2>&1; then
    echo "Skipping invalid zip: $(basename "$z")"
    continue
  fi
  name="$(basename "$z" .zip)"
  mkdir -p "$OUT_DIR/extracted/$name"
  unzip -o "$z" -d "$OUT_DIR/extracted/$name" >/dev/null
  echo "Extracted: $name"
done

echo "Done. Extracted datasets at: $OUT_DIR/extracted"

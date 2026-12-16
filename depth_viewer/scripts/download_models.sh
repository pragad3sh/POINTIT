#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_DIR="$ROOT/models"
TARGET="$MODEL_DIR/pose_landmarker.task"
URL="https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task"

mkdir -p "$MODEL_DIR"
if [[ ! -s "$TARGET" ]]; then
    curl --fail --location --retry 3 "$URL" --output "$TARGET.tmp"
    mv "$TARGET.tmp" "$TARGET"
fi
printf 'MediaPipe Pose Landmarker model ready: %s\n' "$TARGET"

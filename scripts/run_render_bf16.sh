#!/usr/bin/env bash
# Render a clip using full BF16 Diffusers backend (requires 80GB+ VRAM).
# --frames: exact count of form 17n+5 >= 22 (e.g. 73, 107, 124, 158); to use --seconds, pass --frames 0 --seconds N.
# Edit INPUT_DIR / OUT_VIDEO before running; trailing args override defaults.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

INPUT_DIR="/path/to/input_clip"         # expects structure.mp4, first.png (or first_masked.png), prompt.txt
OUT_VIDEO="/path/to/output/render.mp4"
FIRST_IMAGE="$INPUT_DIR/first.png"

FRAMES=73
DEVICE="cuda:0"

python "$REPO_ROOT/scripts/render.py" \
  --h3 "$REPO_ROOT/MiniMax-H3" \
  --quant none \
  --control "$REPO_ROOT/weights/solarrenderer_control_lora.safetensors" \
  --fewstep "$REPO_ROOT/weights/solarrenderer_4step_lora.safetensors" \
  --structure "$INPUT_DIR/structure.mp4" \
  --first "$FIRST_IMAGE" \
  --prompt "$INPUT_DIR/prompt.txt" \
  --frames "$FRAMES" \
  --ref-short-edge 1024 \
  --forwards 4 \
  --seed 0 \
  --device "$DEVICE" \
  --out "$OUT_VIDEO" \
  "$@"

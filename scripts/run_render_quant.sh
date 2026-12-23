#!/usr/bin/env bash
# Render a clip using headless ComfyUI quantized backend (fits 24GB GPUs).
# --quant: int8_nvfp4 (recommended) | fp8 (fastest on cu12x sm_89+) | int8 | w6a8 | int4_mixed | bf16.
# --frames: exact count of form 17n+5 >= 22 (e.g. 73, 107, 124, 158); to use --seconds, pass --frames 0 --seconds N.
# --max-vram-gb: cap DynamicVRAM on larger GPUs (set 0 on native 24GB GPUs for auto detection).
# Edit INPUT_DIR / OUT_VIDEO before running; trailing args override defaults.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

INPUT_DIR="/path/to/input_clip"         # expects structure.mp4, first.png (or first_masked.png), prompt.txt
OUT_VIDEO="/path/to/output/render.mp4"
FIRST_IMAGE="$INPUT_DIR/first.png"

QUANT="int8_nvfp4"
FRAMES=73
DEVICE="cuda:0"

python "$REPO_ROOT/scripts/render.py" \
  --h3 "$REPO_ROOT/MiniMax-H3" \
  --quant "$QUANT" \
  --max-vram-gb 23.5 \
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

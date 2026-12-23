#!/usr/bin/env bash
# Stream a clip block-by-block using the causal LoRA pair (--causal).
# Set QUANT="none" for full BF16 or keep "int8_nvfp4" for 24GB GPUs; override --seconds for longer clips.
# Edit INPUT_DIR / OUT_VIDEO before running; trailing args override defaults.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

INPUT_DIR="/path/to/input_clip"         # expects structure.mp4, first.png (or first_masked.png), prompt.txt
OUT_VIDEO="/path/to/output/render_causal.mp4"
FIRST_IMAGE="$INPUT_DIR/first.png"

QUANT="int8_nvfp4"
SECONDS_LEN=6.6
DEVICE="cuda:0"

python "$REPO_ROOT/scripts/render.py" \
  --h3 "$REPO_ROOT/MiniMax-H3" \
  --causal \
  --quant "$QUANT" \
  --causal-cache auto \
  --control "$REPO_ROOT/weights/solarrenderer_causal_control_lora.safetensors" \
  --fewstep "$REPO_ROOT/weights/solarrenderer_causal_4step_lora.safetensors" \
  --structure "$INPUT_DIR/structure.mp4" \
  --first "$FIRST_IMAGE" \
  --prompt "$INPUT_DIR/prompt.txt" \
  --seconds "$SECONDS_LEN" \
  --ref-short-edge 1024 \
  --forwards 4 \
  --seed 0 \
  --device "$DEVICE" \
  --out "$OUT_VIDEO" \
  "$@"

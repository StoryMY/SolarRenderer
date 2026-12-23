#!/usr/bin/env bash
# Prepare local MiniMax-H3 weights under ./MiniMax-H3 (ComfyUI quantized preset by default).
# --quant: int8_nvfp4 | fp8 | int8 | w6a8 | int4_mixed | bf16 | none (full Diffusers BF16).
# Pass --source /path/to/local_models to symlink existing local weights without downloading.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

H3_DIR="$REPO_ROOT/MiniMax-H3"
QUANT="int8_nvfp4"

python "$REPO_ROOT/scripts/prepare_h3.py" \
  --dir "$H3_DIR" \
  --quant "$QUANT" \
  "$@"

#!/usr/bin/env bash
# Run Allie evaluation in the allie-eval container. Extra arguments are passed
# through to move_predictor.allie_eval.
#
# Usage: scripts/allie/run.sh [extra args...]
# Env overrides: MODEL, THREADS, ENGINE_TAG
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CACHE="$ROOT/tools/hf-cache"
mkdir -p "$CACHE"

MODEL="${MODEL:-yimingzhang/allie-2.3}"
THREADS="${THREADS:-8}"
ENGINE_TAG="${ENGINE_TAG:-sf19_mpv8_n60k}"

docker run --rm \
  -v "$ROOT:/work" \
  -v "$CACHE:/cache" \
  -e HF_HOME=/cache/huggingface \
  -e HF_HUB_DISABLE_TELEMETRY=1 \
  -e PYTHONPATH=/work/src \
  allie-eval:latest \
  python -m move_predictor.allie_eval \
  --model "$MODEL" --threads "$THREADS" --engine-tag "$ENGINE_TAG" "$@"

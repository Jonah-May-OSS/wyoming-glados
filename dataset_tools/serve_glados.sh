#!/usr/bin/env bash
# Preview the exported voice on a Docker host with an NVIDIA GPU.
set -euo pipefail
repo="${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
models="${MODELS_DIR:-$HOME/glados_models}"
if [[ $# -gt 0 || ! -f "$models/glados.onnx" || ! -f "$models/glados.onnx.json" ]]; then
  echo "Export glados.onnx and glados.onnx.json first. Preview requires a GPU and takes no arguments." >&2
  exit 1
fi
export GLADOS_MODELS="$models" GLADOS_PORT="${PORT:-10201}"
compose=(docker compose -f "$repo/docker/docker-compose-github.yaml")
"${compose[@]}" build
# Never replace a newly trained voice with the pinned public release.
"${compose[@]}" run --rm engine-builder --local
exec "${compose[@]}" up --no-deps wyoming-glados

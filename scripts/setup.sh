#!/bin/bash
# Build the GPU environment (once per machine, or after FAST_DIR is wiped).
#
#   bash scripts/setup.sh [path/to/data.tgz]
#
# Uses pyproject-gpu.toml (vllm 0.7.2 / torch 2.5.1) as pyproject.toml.
# Reuses uv-gpu.lock when present, otherwise locks and saves it there.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
mkdir -p "$FAST_DIR" "$WANDB_DIR" "$HF_HOME"

cp pyproject-gpu.toml pyproject.toml
if [ -f uv-gpu.lock ]; then
    cp uv-gpu.lock uv.lock
else
    uv lock --python 3.12
    cp uv.lock uv-gpu.lock
fi
uv sync --frozen --python 3.12 --extra train
"$PY" -c "import torch, vllm, transformers; print('torch', torch.__version__, '| vllm', vllm.__version__, '| transformers', transformers.__version__, '| cuda', torch.cuda.is_available())"

# Course data bundle -> data/{countdown,intellect_math}
if [ -n "${1:-}" ] && [ ! -d data/countdown ]; then
    mkdir -p data
    tar -xzf "$1" -C data --strip-components=1 --no-same-owner
fi
ls data

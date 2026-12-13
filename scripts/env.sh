# Shared environment for the GPU scripts; source from the repo root.
# The venv, uv cache and Python go to FAST_DIR on local disk (rebuild with
# setup.sh if it is wiped). HF cache, data, results and checkpoints stay in the
# repo, which can live on a slower persistent volume.

FAST_DIR="${FAST_DIR:-$HOME/.cache/reasoning-rl}"
export UV_PROJECT_ENVIRONMENT="$FAST_DIR/venv"
export UV_CACHE_DIR="$FAST_DIR/uv-cache"
export UV_PYTHON_INSTALL_DIR="$FAST_DIR/python"
export WANDB_DIR="$FAST_DIR/wandb"
export HF_HOME="$PWD/hf_cache"
export TOKENIZERS_PARALLELISM=false
export VLLM_USE_V1=0
PY="$UV_PROJECT_ENVIRONMENT/bin/python"

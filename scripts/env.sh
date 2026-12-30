#!/usr/bin/env bash
# Strict containment environment variables for FaceHandVision
export PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export VENV_DIR="$PROJECT_ROOT/env/venv"

export CACHE_ROOT="$PROJECT_ROOT/cache"
export PIP_CACHE_DIR="$CACHE_ROOT/pip"
export HF_HOME="$CACHE_ROOT/huggingface"
export HF_DATASETS_CACHE="$CACHE_ROOT/huggingface/datasets"
export HUGGINGFACE_HUB_CACHE="$CACHE_ROOT/huggingface/hub"
export TORCH_HOME="$CACHE_ROOT/torch"
export TIMM_CACHE_DIR="$CACHE_ROOT/timm"
export XDG_CACHE_HOME="$CACHE_ROOT/xdg"
export XDG_CONFIG_HOME="$CACHE_ROOT/xdg/config"
export XDG_DATA_HOME="$CACHE_ROOT/xdg/data"
export MPLCONFIGDIR="$CACHE_ROOT/matplotlib"
export PYINSTALLER_CONFIG_DIR="$CACHE_ROOT/pyinstaller"
export TMPDIR="$CACHE_ROOT/tmp"
export TEMP="$TMPDIR"
export TMP="$TMPDIR"
export PYTHONPYCACHEPREFIX="$CACHE_ROOT/pycache"

export PIP_NO_BUILD_ISOLATION=0
export PYTHONUNBUFFERED=1
export PYTHONUTF8=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-8}"
export TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_TELEMETRY=1

export FACEHAND_OUTPUT_DIR="${FACEHAND_OUTPUT_DIR:-$PROJECT_ROOT/outputs}"
export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"

mkdir -p \
  "$PIP_CACHE_DIR" \
  "$HF_HOME" \
  "$HF_DATASETS_CACHE" \
  "$HUGGINGFACE_HUB_CACHE" \
  "$TORCH_HOME" \
  "$TIMM_CACHE_DIR" \
  "$XDG_CACHE_HOME" \
  "$XDG_CONFIG_HOME" \
  "$XDG_DATA_HOME" \
  "$MPLCONFIGDIR" \
  "$PYINSTALLER_CONFIG_DIR" \
  "$TMPDIR" \
  "$PYTHONPYCACHEPREFIX" \
  "$FACEHAND_OUTPUT_DIR"

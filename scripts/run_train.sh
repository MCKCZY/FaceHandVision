#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/env.sh"
TARGET_MINUTES="${1:-86}"
shift || true
"$VENV_DIR/bin/python" -m src.training.train_multitask --target-minutes "$TARGET_MINUTES" "$@"
"$VENV_DIR/bin/python" -m src.training.evaluate
"$VENV_DIR/bin/python" -m src.training.export_onnx

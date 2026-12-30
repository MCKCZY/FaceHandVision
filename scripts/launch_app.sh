#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/env.sh"
export FACEHAND_OUTPUT_DIR="$PROJECT_ROOT/outputs"
export XDG_CACHE_HOME="$PROJECT_ROOT/outputs/runtime_cache/xdg"
export XDG_CONFIG_HOME="$PROJECT_ROOT/outputs/runtime_cache/config"
export TMPDIR="$PROJECT_ROOT/outputs/runtime_cache/tmp"
mkdir -p "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$TMPDIR"
exec "$PROJECT_ROOT/packaging/dist/FaceHandVision/FaceHandVision" "$@"

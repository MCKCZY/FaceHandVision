#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/env.sh"
cd "$PROJECT_ROOT"
"$VENV_DIR/bin/python" -m PyInstaller \
    --noconfirm \
    --clean \
    --workpath "$PROJECT_ROOT/packaging/build" \
    --distpath "$PROJECT_ROOT/packaging/dist" \
    "$PROJECT_ROOT/packaging/FaceHandVision.spec"
echo "=== DONE: Packaged app at $PROJECT_ROOT/packaging/dist/FaceHandVision/FaceHandVision ==="

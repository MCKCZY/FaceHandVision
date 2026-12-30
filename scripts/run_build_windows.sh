#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/env.sh"
"$VENV_DIR/bin/python" -m scripts.build_windows_portable
"$VENV_DIR/bin/python" -m scripts.verify_windows_bundle

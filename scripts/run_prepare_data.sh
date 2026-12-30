#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/env.sh"
"$VENV_DIR/bin/python" -m src.data.download_assets
"$VENV_DIR/bin/python" -m src.data.prepare_datasets

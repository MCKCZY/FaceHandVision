#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/env.sh"
"$VENV_DIR/bin/python" -m src.research.collect_literature
"$VENV_DIR/bin/python" -m src.research.analyze_literature

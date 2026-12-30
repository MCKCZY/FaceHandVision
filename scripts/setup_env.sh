#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/env.sh"

echo "[1/4] Creating Python virtual environment at $VENV_DIR"
if [ ! -x "$VENV_DIR/bin/python" ]; then
    python3 -m venv "$VENV_DIR"
fi

PY="$VENV_DIR/bin/python"
PIP="$VENV_DIR/bin/pip"

echo "[2/4] Upgrading pip/setuptools/wheel inside venv (cache: $PIP_CACHE_DIR)"
"$PIP" install --upgrade pip setuptools wheel

echo "[3/4] Installing CPU-only PyTorch & torchvision"
"$PIP" install --index-url https://download.pytorch.org/whl/cpu torch torchvision

echo "[4/4] Installing remaining dependencies (using opencv-python-headless to avoid Qt conflicts)"
"$PIP" install \
    timm \
    onnx \
    onnxscript \
    onnxruntime \
    opencv-python-headless \
    mediapipe \
    PySide6 \
    pyinstaller \
    datasets \
    pyarrow \
    huggingface-hub \
    scikit-learn \
    matplotlib \
    seaborn \
    Pillow \
    tqdm \
    requests \
    scipy \
    numpy \
    pandas

echo "=== VERIFYING INSTALLED STACK ==="
"$PY" - <<'PY'
import sys
import torch, torchvision, timm, cv2, mediapipe
from mediapipe.tasks.python import vision as mp_vision
import onnx, onnxruntime, PySide6, PyInstaller, datasets, sklearn, matplotlib, seaborn, PIL, scipy, pandas
print("Python:", sys.version.split()[0])
print("torch:", torch.__version__, "cuda:", torch.cuda.is_available())
print("torchvision:", torchvision.__version__)
print("timm:", timm.__version__)
print("cv2:", cv2.__version__)
print("mediapipe:", mediapipe.__version__, "tasks_vision:", hasattr(mp_vision, "HandLandmarker"))
print("onnx:", onnx.__version__)
print("onnxruntime:", onnxruntime.__version__)
print("PySide6:", PySide6.__version__)
print("PyInstaller:", PyInstaller.__version__)
print("datasets:", datasets.__version__)
PY
echo "=== DONE: setup_env.sh ==="

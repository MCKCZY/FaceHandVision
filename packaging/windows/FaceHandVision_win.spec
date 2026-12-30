# -*- mode: python ; coding: utf-8 -*-
"""Optional native-Windows PyInstaller spec to build a standalone FaceHandVision.exe on Windows."""

from pathlib import Path
from PyInstaller.utils.hooks import collect_all

project_root = Path(SPECPATH).resolve().parents[1]

datas = [
    (str(project_root / "models" / "exported"), "models/exported"),
    (str(project_root / "data" / "assets" / "models"), "data/assets/models"),
    (str(project_root / "data" / "assets" / "fonts"), "data/assets/fonts"),
]

training_runs = project_root / "models" / "training_runs"
for fname in ("metrics_summary.json", "training_curves.png", "confusion_matrices.png", "gradcam_gallery.png", "timing_report.json"):
    fpath = training_runs / fname
    if fpath.exists():
        datas.append((str(fpath), "models/training_runs"))

binaries = []
hiddenimports = [
    "cv2",
    "PIL",
    "PIL.Image",
    "PIL.ImageDraw",
    "PIL.ImageFont",
    "numpy",
    "onnxruntime",
    "mediapipe",
    "mediapipe.tasks.python.vision",
    "src.common.env_setup",
    "src.common.io_utils",
    "src.common.config",
    "src.common.labels",
    "src.inference.landmarks",
    "src.inference.detector",
    "src.inference.engine",
    "src.app.theme",
    "src.app.charts",
    "src.app.ui_window",
]

for pkg in ("mediapipe", "onnxruntime"):
    p_datas, p_bins, p_hidden = collect_all(pkg)
    datas += p_datas
    binaries += p_bins
    hiddenimports += p_hidden

excludes = [
    "torch",
    "torchvision",
    "torchaudio",
    "timm",
    "datasets",
    "pyarrow",
    "huggingface_hub",
    "seaborn",
    "scipy",
    "sklearn",
    "pandas",
    "pytest",
    "tkinter",
]

a = Analysis(
    [str(project_root / "src" / "app" / "main.py")],
    pathex=[str(project_root)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="FaceHandVision",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="FaceHandVision",
)

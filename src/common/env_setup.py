"""Strictly isolated environment setup and path resolution for FaceHandVision.

Import this module BEFORE importing torch, timm, datasets, huggingface_hub,
matplotlib, mediapipe, or PySide6 so all caches and temp files stay inside
the project directory (or the packaged app directory).
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

IS_FROZEN: bool = bool(getattr(sys, "frozen", False))
IS_PORTABLE: bool = os.environ.get("FACEHAND_PORTABLE_MODE", "") == "1"
_DLL_DIR_HANDLES: list[object] = []


def _resolve_roots() -> tuple[Path, Path, Path]:
    if IS_FROZEN:
        bundle_dir = Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent)).resolve()
        app_root = Path(sys.executable).resolve().parent
        env_out = os.environ.get("FACEHAND_OUTPUT_DIR")
        output_root = Path(env_out).resolve() if env_out else (app_root / "outputs")
        return app_root, bundle_dir, output_root
    env_portable = os.environ.get("FACEHAND_PORTABLE_ROOT")
    project_root = Path(env_portable).resolve() if env_portable else Path(__file__).resolve().parents[2]
    env_out = os.environ.get("FACEHAND_OUTPUT_DIR")
    output_root = Path(env_out).resolve() if env_out else (project_root / "outputs")
    return project_root, project_root, output_root


PROJECT_ROOT, BUNDLE_ROOT, OUTPUT_ROOT = _resolve_roots()
CACHE_ROOT = (OUTPUT_ROOT / "runtime_cache") if (IS_FROZEN or IS_PORTABLE) else (PROJECT_ROOT / "cache")


def _register_windows_dll_dirs() -> None:
    if sys.platform != "win32" or not hasattr(os, "add_dll_directory"):
        return
    runtime_dir = PROJECT_ROOT / "runtime"
    candidates = [
        runtime_dir,
        runtime_dir / "Lib" / "site-packages" / "shiboken6",
        runtime_dir / "Lib" / "site-packages" / "PySide6",
        runtime_dir / "Lib" / "site-packages" / "onnxruntime" / "capi",
        runtime_dir / "Lib" / "site-packages" / "cv2",
    ]
    for d in candidates:
        if d.is_dir():
            try:
                _DLL_DIR_HANDLES.append(os.add_dll_directory(str(d)))
            except OSError:
                pass


def configure_environment() -> dict[str, str]:
    """Pin every cache, config, and temp directory inside the project/app root."""
    _register_windows_dll_dirs()
    mapping = {
        "PIP_CACHE_DIR": CACHE_ROOT / "pip",
        "HF_HOME": CACHE_ROOT / "huggingface",
        "HF_DATASETS_CACHE": CACHE_ROOT / "huggingface" / "datasets",
        "HUGGINGFACE_HUB_CACHE": CACHE_ROOT / "huggingface" / "hub",
        "TORCH_HOME": CACHE_ROOT / "torch",
        "TIMM_CACHE_DIR": CACHE_ROOT / "timm",
        "XDG_CACHE_HOME": CACHE_ROOT / "xdg",
        "XDG_CONFIG_HOME": CACHE_ROOT / "xdg" / "config",
        "XDG_DATA_HOME": CACHE_ROOT / "xdg" / "data",
        "MPLCONFIGDIR": CACHE_ROOT / "matplotlib",
        "PYINSTALLER_CONFIG_DIR": CACHE_ROOT / "pyinstaller",
        "TMPDIR": CACHE_ROOT / "tmp",
        "TEMP": CACHE_ROOT / "tmp",
        "TMP": CACHE_ROOT / "tmp",
    }
    resolved: dict[str, str] = {}
    for key, path in mapping.items():
        if key in os.environ and str(PROJECT_ROOT) in os.environ[key]:
            p = Path(os.environ[key])
        else:
            p = path
            os.environ[key] = str(p)
        p.mkdir(parents=True, exist_ok=True)
        resolved[key] = str(p)

    # Also redirect Python's tempfile module
    tempfile.tempdir = str(Path(os.environ["TMPDIR"]))

    # Ensure output subdirs exist
    for sub in ("snapshots", "reports", "runtime_cache", "verification"):
        (OUTPUT_ROOT / sub).mkdir(parents=True, exist_ok=True)

    # Quiet telemetry
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("PYTHONUTF8", "1")
    return resolved


def get_asset_path(*parts: str) -> Path:
    """Resolve a bundled or project-local asset path."""
    return BUNDLE_ROOT.joinpath(*parts)


ENV_PATHS = configure_environment()

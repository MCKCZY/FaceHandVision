"""Cross-platform Unicode-safe image I/O and high-FPS camera helpers (Linux & Windows)."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np


def imread_unicode(path: str | Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray | None:
    """Read an image safely even when `path` contains non-ASCII/Chinese characters on Windows."""
    p = Path(path)
    if not p.exists():
        return None
    try:
        buf = np.fromfile(str(p), dtype=np.uint8)
        if buf.size == 0:
            return None
        return cv2.imdecode(buf, flags)
    except Exception:
        return None


def imwrite_unicode(path: str | Path, img_bgr: np.ndarray, params: list[int] | None = None) -> bool:
    """Write an image safely even when `path` contains non-ASCII/Chinese characters on Windows."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    ext = p.suffix.lower() or ".png"
    try:
        ok, encoded = cv2.imencode(ext, img_bgr, params or [])
        if not ok:
            return False
        encoded.tofile(str(p))
        return True
    except Exception:
        return False


def open_camera_capture(
    cam_idx: int,
    width: int = 1280,
    height: int = 720,
    fps: int = 30,
) -> cv2.VideoCapture:
    """Open a webcam with low-latency buffering and optimal codec for the current OS.

    On Linux V4L2, setting FOURCC=MJPG *before* width/height/fps unlocks native
    1280x720 @ 30 FPS instead of falling back to 640x480 YUYV @ 20 FPS.
    """
    if sys.platform == "win32":
        for backend in (cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY):
            cap = cv2.VideoCapture(cam_idx, backend)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))
                cap.set(cv2.CAP_PROP_FPS, int(fps))
                return cap
            cap.release()
        return cv2.VideoCapture(cam_idx)

    # Linux / POSIX: prefer V4L2 with MJPG and single-frame ring buffer
    cap = cv2.VideoCapture(cam_idx, cv2.CAP_V4L2)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(cam_idx)
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))
        cap.set(cv2.CAP_PROP_FPS, int(fps))
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def get_camera_stream_info(cap: cv2.VideoCapture) -> dict[str, object]:
    """Read negotiated camera resolution, FOURCC codec string, and target FPS."""
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    fc = int(cap.get(cv2.CAP_PROP_FOURCC) or 0)
    fc_str = "".join(chr((fc >> (8 * i)) & 0xFF) for i in range(4)).strip() or "AUTO"
    return {"width": w, "height": h, "fps": round(fps, 1), "fourcc": fc_str}


def list_camera_choices() -> list[tuple[int, str]]:
    """Return user-facing camera options without slow blocking startup probes on Windows."""
    if sys.platform == "win32":
        return [
            (0, "默认摄像头 0"),
            (1, "摄像头 1"),
            (2, "摄像头 2"),
            (3, "摄像头 3"),
        ]

    found: list[tuple[int, str]] = []
    for idx in range(4):
        if Path(f"/dev/video{idx}").exists():
            found.append((idx, f"摄像头 /dev/video{idx}"))
    return found or [(0, "默认摄像头 0")]


def format_camera_label(cam_idx: int) -> str:
    return f"摄像头 {cam_idx}" if sys.platform == "win32" else f"/dev/video{cam_idx}"

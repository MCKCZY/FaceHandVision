"""Download official MediaPipe Tasks models and copy local CJK font into data/assets/."""

from __future__ import annotations

import src.common.env_setup  # noqa: F401 - pin caches inside project

import shutil
import urllib.request
from pathlib import Path

from src.common.config import CJK_FONT_PATH, FACE_TASK_PATH, HAND_TASK_PATH

ASSETS_URLS = {
    FACE_TASK_PATH: "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task",
    HAND_TASK_PATH: "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
}

FONT_CANDIDATES = [
    Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc"),
    Path("/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc"),
    Path("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"),
    Path.home() / ".local/share/fonts/opensource-academic/wqy-zenhei.ttc",
    Path("C:/Windows/Fonts/msyh.ttc"),
]


def download_file(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 100_000:
        print(f"Already exists: {dst} ({dst.stat().st_size / 1e6:.2f} MB)")
        return
    print(f"Downloading {url} -> {dst}")
    req = urllib.request.Request(url, headers={"User-Agent": "FaceHandVision/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp, dst.open("wb") as f:
        shutil.copyfileobj(resp, f)
    print(f"Saved {dst} ({dst.stat().st_size / 1e6:.2f} MB)")


def main() -> None:
    for dst, url in ASSETS_URLS.items():
        download_file(url, dst)

    CJK_FONT_PATH.parent.mkdir(parents=True, exist_ok=True)
    if CJK_FONT_PATH.exists() and CJK_FONT_PATH.stat().st_size > 1_000_000:
        print(f"Font already exists: {CJK_FONT_PATH}")
    else:
        for cand in FONT_CANDIDATES:
            if cand.exists():
                shutil.copy2(cand, CJK_FONT_PATH)
                print(f"Copied font {cand} -> {CJK_FONT_PATH} ({CJK_FONT_PATH.stat().st_size / 1e6:.2f} MB)")
                break
        else:
            raise FileNotFoundError("No CJK font found on system")
    print("=== DONE: download_assets.py ===")


if __name__ == "__main__":
    main()

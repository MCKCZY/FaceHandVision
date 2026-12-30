"""Build a genuine Windows 10/11 (x64) Portable Edition of FaceHandVision Studio.

Downloads official signed Python 3.12.10 Windows embeddable binaries and official
PyPI `win_amd64` / `none-any` binary wheels into `cache/windows_build/`, assembles
a self-contained portable folder at `packaging/windows/dist/FaceHandVision-Windows/`,
and packages it into `packaging/windows/FaceHandVision-Windows-x64-Portable.zip`.

Zero Wine, zero Python installation, and zero internet required on the target Windows PC.
"""

from __future__ import annotations

import src.common.env_setup  # noqa: F401 - pin caches inside project

import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

import cv2
import numpy as np

from src.common.config import (
    CJK_FONT_PATH,
    DATA_DIR,
    EXPORTED_DIR,
    FACE_TASK_PATH,
    HAND_TASK_PATH,
    PROJECT_ROOT,
    TRAINING_RUNS_DIR,
)

PY_EMBED_VERSION = "3.12.10"
PY_EMBED_FILENAME = f"python-{PY_EMBED_VERSION}-embed-amd64.zip"
PY_EMBED_URL = f"https://www.python.org/ftp/python/{PY_EMBED_VERSION}/{PY_EMBED_FILENAME}"

WIN_CACHE_DIR = PROJECT_ROOT / "cache" / "windows_build"
WIN_WHEELS_DIR = WIN_CACHE_DIR / "wheels_py312_win64"
WIN_PKG_DIR = PROJECT_ROOT / "packaging" / "windows"
WIN_DIST_DIR = WIN_PKG_DIR / "dist" / "FaceHandVision-Windows"
WIN_ZIP_PATH = WIN_PKG_DIR / "FaceHandVision-Windows-x64-Portable.zip"

# Dependencies needed for runtime inference + GUI (mediapipe brings opencv-contrib-python & matplotlib)
WIN_PACKAGES = [
    "PySide6-Essentials",
    "onnxruntime",
    "mediapipe",
    "numpy",
    "Pillow",
    "matplotlib",
]


def _download_file(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 1_000_000:
        print(f"Using cached {dst.name} ({dst.stat().st_size / 1e6:.2f} MB)")
        return
    print(f"Downloading {url} -> {dst}")
    req = urllib.request.Request(url, headers={"User-Agent": "FaceHandVision-WinBuilder/1.0"})
    tmp = dst.with_suffix(".part")
    with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as f:
        shutil.copyfileobj(resp, f)
    tmp.replace(dst)
    print(f"Saved {dst} ({dst.stat().st_size / 1e6:.2f} MB)")


def _download_win_wheels() -> list[Path]:
    WIN_WHEELS_DIR.mkdir(parents=True, exist_ok=True)
    # Remove any non-win64/non-any stale files
    cmd = [
        sys.executable,
        "-m",
        "pip",
        "download",
        "--dest",
        str(WIN_WHEELS_DIR),
        "--platform",
        "win_amd64",
        "--python-version",
        "3.12",
        "--implementation",
        "cp",
        "--only-binary=:all:",
        *WIN_PACKAGES,
    ]
    print("Downloading Windows amd64 binary wheels...")
    subprocess.run(cmd, check=True)
    wheels = sorted(WIN_WHEELS_DIR.glob("*.whl"))
    print(f"Ready: {len(wheels)} Windows wheels ({sum(w.stat().st_size for w in wheels) / 1e6:.1f} MB)")
    return wheels


def _unpack_wheel_to_site_packages(whl_path: Path, site_packages: Path) -> None:
    """Extract a wheel cleanly into site-packages, respecting .data/{purelib,platlib}."""
    with zipfile.ZipFile(whl_path, "r") as zf:
        for info in zf.infolist():
            name = info.filename.replace("\\", "/")
            if name.endswith("/"):
                continue
            # Skip unnecessary OpenCV Qt plugins/fonts if any
            if name.startswith("cv2/qt/"):
                continue
            parts = name.split("/")
            target_rel: str | None = name
            if parts[0].endswith(".data") and len(parts) >= 3:
                subdir = parts[1]
                if subdir in ("purelib", "platlib"):
                    target_rel = "/".join(parts[2:])
                else:
                    # Skip console scripts/headers/docs not needed by portable launcher
                    continue
            if not target_rel:
                continue
            out_path = site_packages / target_rel
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, out_path.open("wb") as dst:
                shutil.copyfileobj(src, dst)


def _copy_runtime_src(dst_root: Path) -> None:
    src_root = PROJECT_ROOT / "src"
    dst_src = dst_root / "src"
    dst_src.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_root / "__init__.py", dst_src / "__init__.py")
    for sub in ("common", "inference", "app"):
        src_sub = src_root / sub
        dst_sub = dst_src / sub
        shutil.copytree(
            src_sub,
            dst_sub,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
            dirs_exist_ok=True,
        )


def _build_demo_samples(dst_root: Path) -> None:
    samples_dir = dst_root / "data" / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    face_src = PROJECT_ROOT / "data" / "processed" / "expressions" / "images" / "raf_te_00008.jpg"
    hand_src = PROJECT_ROOT / "data" / "processed" / "gestures" / "images" / "hag_02_39e0cb06-0a09-45be-8466-1a495ca2481a_0.jpg"

    if face_src.exists():
        shutil.copy2(face_src, samples_dir / "sample_face.jpg")
    if hand_src.exists():
        shutil.copy2(hand_src, samples_dir / "sample_hand.jpg")

    if face_src.exists() and hand_src.exists():
        canvas = np.full((540, 960, 3), (20, 26, 40), dtype=np.uint8)
        f_img = cv2.imdecode(np.fromfile(str(face_src), dtype=np.uint8), cv2.IMREAD_COLOR)
        h_img = cv2.imdecode(np.fromfile(str(hand_src), dtype=np.uint8), cv2.IMREAD_COLOR)
        if f_img is not None:
            canvas[70:470, 45:445] = cv2.resize(f_img, (400, 400), interpolation=cv2.INTER_CUBIC)
        if h_img is not None:
            canvas[70:470, 515:915] = cv2.resize(h_img, (400, 400), interpolation=cv2.INTER_CUBIC)
        ok, enc = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        if ok:
            enc.tofile(str(samples_dir / "demo_face_hand.jpg"))


def _write_crlf_text(path: Path, text: str, encoding: str = "utf-8") -> None:
    normalized = text.replace("\r\n", "\n").replace("\r", "\n").replace("\n", "\r\n")
    path.write_bytes(normalized.encode(encoding))


def _write_launchers(dst_root: Path) -> None:
    # 1. Silent launcher (pure ASCII VBScript so it works on all Windows locales & Chinese paths)
    vbs = """Option Explicit
Dim fso, shell, appRoot, env, pyw, cacheRoot
Set fso = CreateObject("Scripting.FileSystemObject")
Set shell = CreateObject("WScript.Shell")
appRoot = fso.GetParentFolderName(WScript.ScriptFullName)
cacheRoot = appRoot & "\\outputs\\runtime_cache"

Sub EnsureDir(p)
    If Not fso.FolderExists(p) Then
        fso.CreateFolder(p)
    End If
End Sub

EnsureDir appRoot & "\\outputs"
EnsureDir cacheRoot
EnsureDir cacheRoot & "\\xdg"
EnsureDir cacheRoot & "\\config"
EnsureDir cacheRoot & "\\data"
EnsureDir cacheRoot & "\\matplotlib"
EnsureDir cacheRoot & "\\tmp"

Set env = shell.Environment("PROCESS")
env("FACEHAND_PORTABLE_MODE") = "1"
env("FACEHAND_PORTABLE_ROOT") = appRoot
env("FACEHAND_OUTPUT_DIR") = appRoot & "\\outputs"
env("PYTHONUTF8") = "1"
env("PYTHONUNBUFFERED") = "1"
env("XDG_CACHE_HOME") = cacheRoot & "\\xdg"
env("XDG_CONFIG_HOME") = cacheRoot & "\\config"
env("XDG_DATA_HOME") = cacheRoot & "\\data"
env("MPLCONFIGDIR") = cacheRoot & "\\matplotlib"
env("TMPDIR") = cacheRoot & "\\tmp"
env("TEMP") = cacheRoot & "\\tmp"
env("TMP") = cacheRoot & "\\tmp"
env("QT_ENABLE_HIGHDPI_SCALING") = "1"

shell.CurrentDirectory = appRoot
pyw = Chr(34) & appRoot & "\\runtime\\pythonw.exe" & Chr(34)
shell.Run pyw & " -m src.app.main", 0, False
"""
    _write_crlf_text(dst_root / "启动FaceHandVision.vbs", vbs, encoding="ascii")

    # 2. Console log launcher (.bat)
    bat_log = """@echo off
chcp 65001 >nul
setlocal
set "APP_ROOT=%~dp0"
if "%APP_ROOT:~-1%"=="\\" set "APP_ROOT=%APP_ROOT:~0,-1%"
set "CACHE_ROOT=%APP_ROOT%\\outputs\\runtime_cache"
mkdir "%CACHE_ROOT%\\xdg" "%CACHE_ROOT%\\config" "%CACHE_ROOT%\\data" "%CACHE_ROOT%\\matplotlib" "%CACHE_ROOT%\\tmp" 2>nul

set "FACEHAND_PORTABLE_MODE=1"
set "FACEHAND_PORTABLE_ROOT=%APP_ROOT%"
set "FACEHAND_OUTPUT_DIR=%APP_ROOT%\\outputs"
set "PYTHONUTF8=1"
set "PYTHONUNBUFFERED=1"
set "XDG_CACHE_HOME=%CACHE_ROOT%\\xdg"
set "XDG_CONFIG_HOME=%CACHE_ROOT%\\config"
set "XDG_DATA_HOME=%CACHE_ROOT%\\data"
set "MPLCONFIGDIR=%CACHE_ROOT%\\matplotlib"
set "TMPDIR=%CACHE_ROOT%\\tmp"
set "TEMP=%CACHE_ROOT%\\tmp"
set "TMP=%CACHE_ROOT%\\tmp"
set "QT_ENABLE_HIGHDPI_SCALING=1"

cd /d "%APP_ROOT%"
echo [FaceHandVision Studio] 正在启动（日志模式）...
"%APP_ROOT%\\runtime\\python.exe" -m src.app.main %*
if errorlevel 1 (
    echo.
    echo [错误] 程序异常退出，错误码: %errorlevel%
    echo 请查看上方报错信息，或确认系统已安装 Microsoft Visual C++ 2015-2022 Redistributable (x64)。
    pause
)
"""
    _write_crlf_text(dst_root / "启动FaceHandVision_日志模式.bat", bat_log, encoding="utf-8")

    # 3. Offline demo launcher (loads bundled RAF-DB + HaGRID composite sample!)
    bat_demo = """@echo off
chcp 65001 >nul
setlocal
set "APP_ROOT=%~dp0"
if "%APP_ROOT:~-1%"=="\\" set "APP_ROOT=%APP_ROOT:~0,-1%"
call "%APP_ROOT%\\启动FaceHandVision_日志模式.bat" --image "%APP_ROOT%\\data\\samples\\demo_face_hand.jpg"
"""
    _write_crlf_text(dst_root / "离线演示模式.bat", bat_demo, encoding="utf-8")

    # 4. Camera self-check launcher
    bat_cam = """@echo off
chcp 65001 >nul
setlocal
set "APP_ROOT=%~dp0"
if "%APP_ROOT:~-1%"=="\\" set "APP_ROOT=%APP_ROOT:~0,-1%"
set "CACHE_ROOT=%APP_ROOT%\\outputs\\runtime_cache"
mkdir "%CACHE_ROOT%\\xdg" "%CACHE_ROOT%\\config" "%CACHE_ROOT%\\data" "%CACHE_ROOT%\\matplotlib" "%CACHE_ROOT%\\tmp" 2>nul

set "FACEHAND_PORTABLE_MODE=1"
set "FACEHAND_PORTABLE_ROOT=%APP_ROOT%"
set "FACEHAND_OUTPUT_DIR=%APP_ROOT%\\outputs"
set "PYTHONUTF8=1"
set "PYTHONUNBUFFERED=1"
set "TMP=%CACHE_ROOT%\\tmp"
set "TEMP=%CACHE_ROOT%\\tmp"
set "MPLCONFIGDIR=%CACHE_ROOT%\\matplotlib"

cd /d "%APP_ROOT%"
echo [FaceHandVision Studio] 正在检测默认摄像头 (index 0) 与推理帧率...
"%APP_ROOT%\\runtime\\python.exe" -m src.app.main --camera-check 0
echo.
pause
"""
    _write_crlf_text(dst_root / "摄像头自检.bat", bat_cam, encoding="utf-8")

    # 5. Windows user manual (UTF-8 with BOM for Notepad compatibility)
    readme_win = """FaceHandVision Studio — Windows 10/11 (x64) 绿色便携版使用说明
================================================================

一、快速启动（免安装 Python / 免联网）
1. 请先将压缩包完整解压到任意目录（例如 D:\\FaceHandVision-Windows\\，支持中文路径）。
   ※ 注意：请勿直接在压缩包预览窗口中双击运行！
2. 推荐启动方式：
   - 双击「启动FaceHandVision.vbs」：静默无黑框启动图形界面。
   - 双击「启动FaceHandVision_日志模式.bat」：带控制台日志启动（排查问题推荐）。
   - 双击「离线演示模式.bat」：无需摄像头，直接加载内置真人人脸+手势演示图体验热力图与概率分析。
   - 双击「摄像头自检.bat」：检测默认摄像头采集与推理帧率（FPS）。

二、功能与交互快捷指令
- 顶部工具栏支持：切换摄像头（默认 0~3）、镜像开关、导入本地图片/视频、暂停/恢复、抓拍截图。
- 右侧 4 个分析面板：
  1. 实时分析：表情/手势双主卡片、ROI Grad-CAM 热力图预览、CNN+MLP 融合诊断、实时概率分布条。
  2. 趋势统计：20 秒置信度曲线、主导情绪/手势统计、一键导出 JSON/CSV 报告（保存至 outputs\\reports\\）。
  3. 交互控制：开关人脸 478 点网格、手部 21 点骨架、主画面 Grad-CAM 热力图、融合模式与阈值/EMA 滑块。
  4. 模型看板：查看本机实际训练收敛曲线、混淆矩阵与测试集指标（RAF-DB 81.78%，HaGRID 融合 98.83%）。
- 手势长按指令（保持 1.2 秒触发）：
  * 比耶 (Peace)  → 自动抓拍截图（保存至 outputs\\snapshots\\）
  * OK 手势       → 切换主画面 Grad-CAM 热力图
  * 张掌 (Palm)   → 暂停 / 恢复实时分析
  * 点赞 (Like)   → 记录精彩时刻到会话日志

三、数据隔离说明
- 本软件完全离线运行，所有抓拍截图、导出报告和临时缓存均保存在软件目录的 outputs\\ 下，不写入系统盘注册表或用户目录。

四、常见问题排查
1. 若启动提示缺少 VCRUNTIME140.dll / MSVCP140.dll 或 DLL load failed：
   请安装微软官方「Visual C++ 2015-2022 Redistributable (x64)」运行库（vc_redist.x64.exe）。
2. 若杀毒软件或 Windows SmartScreen 提示未知发布者：
   这是开源绿色便携包的正常提示，点击「更多信息 → 仍要运行」即可。
3. 若摄像头无法打开：
   请确认 Windows「设置 → 隐私和安全性 → 摄像头」已允许桌面应用访问摄像头，且未被微信/腾讯会议/浏览器占用。

五、可选：在 Windows 本机打包为单个 PyInstaller .exe
本项目在源代码仓库的 packaging\\windows\\ 目录下附带了 build_windows_exe.bat 和 FaceHandVision_win.spec，
如需进一步封装为独立 EXE，可在 Windows 电脑上直接双击运行 build_windows_exe.bat。
"""
    _write_crlf_text(dst_root / "Windows使用说明.txt", readme_win, encoding="utf-8-sig")


def _create_release_zip(src_folder: Path, zip_path: Path) -> None:
    if zip_path.exists():
        zip_path.unlink()
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    parent = src_folder.parent
    print(f"Creating portable release ZIP: {zip_path}")
    file_count = 0
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in sorted(src_folder.rglob("*")):
            rel = p.relative_to(parent).as_posix()
            if p.is_dir():
                if not any(p.iterdir()):
                    zf.writestr(rel + "/", b"")
                continue
            zf.write(p, arcname=rel)
            file_count += 1
    size_mb = zip_path.stat().st_size / (1024 * 1024)
    print(f"ZIP created: {zip_path} ({file_count} files, {size_mb:.1f} MB)")


def main() -> None:
    print("=== Building FaceHandVision Windows x64 Portable Edition ===")
    embed_zip = WIN_CACHE_DIR / PY_EMBED_FILENAME
    _download_file(PY_EMBED_URL, embed_zip)
    wheels = _download_win_wheels()

    if WIN_DIST_DIR.exists():
        shutil.rmtree(WIN_DIST_DIR)
    runtime_dir = WIN_DIST_DIR / "runtime"
    site_packages = runtime_dir / "Lib" / "site-packages"
    site_packages.mkdir(parents=True, exist_ok=True)

    print(f"Extracting {embed_zip.name} -> {runtime_dir}")
    with zipfile.ZipFile(embed_zip, "r") as zf:
        zf.extractall(runtime_dir)

    print(f"Unpacking {len(wheels)} Windows wheels into runtime/Lib/site-packages ...")
    for whl in wheels:
        _unpack_wheel_to_site_packages(whl, site_packages)

    # Configure embeddable Python path isolation (CR/LF for Windows)
    pth_content = "python312.zip\n.\nLib\\site-packages\n..\nimport site\n"
    _write_crlf_text(runtime_dir / "python312._pth", pth_content, encoding="ascii")

    # Copy clean application source
    _copy_runtime_src(WIN_DIST_DIR)

    # Copy trained ONNX models & CAM weights
    dst_exp = WIN_DIST_DIR / "models" / "exported"
    dst_exp.mkdir(parents=True, exist_ok=True)
    for fname in ("facehand_multitask.onnx", "gesture_landmark_mlp.onnx", "expr_fc_weight.npy", "gesture_fc_weight.npy", "metadata.json"):
        src_f = EXPORTED_DIR / fname
        if src_f.exists():
            shutil.copy2(src_f, dst_exp / fname)

    # Copy model insights charts & summaries
    dst_runs = WIN_DIST_DIR / "models" / "training_runs"
    dst_runs.mkdir(parents=True, exist_ok=True)
    for fname in ("metrics_summary.json", "timing_report.json", "training_curves.png", "confusion_matrices.png", "gradcam_gallery.png"):
        src_f = TRAINING_RUNS_DIR / fname
        if src_f.exists():
            shutil.copy2(src_f, dst_runs / fname)

    # Copy MediaPipe tasks & CJK font
    dst_mp = WIN_DIST_DIR / "data" / "assets" / "models"
    dst_mp.mkdir(parents=True, exist_ok=True)
    shutil.copy2(FACE_TASK_PATH, dst_mp / FACE_TASK_PATH.name)
    shutil.copy2(HAND_TASK_PATH, dst_mp / HAND_TASK_PATH.name)

    dst_font = WIN_DIST_DIR / "data" / "assets" / "fonts"
    dst_font.mkdir(parents=True, exist_ok=True)
    shutil.copy2(CJK_FONT_PATH, dst_font / CJK_FONT_PATH.name)

    # Build demo sample images
    _build_demo_samples(WIN_DIST_DIR)

    # Create clean empty outputs tree
    for sub in ("snapshots", "reports", "runtime_cache", "verification"):
        (WIN_DIST_DIR / "outputs" / sub).mkdir(parents=True, exist_ok=True)

    # Write Windows launchers & guide
    _write_launchers(WIN_DIST_DIR)

    # Pack ZIP archive
    _create_release_zip(WIN_DIST_DIR, WIN_ZIP_PATH)
    print("=== DONE: build_windows_portable.py ===")


if __name__ == "__main__":
    main()

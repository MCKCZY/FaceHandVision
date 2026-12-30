"""Static PE, stdlib/import graph, asset, launcher, and ZIP CRC auditor for Windows portable bundle."""

from __future__ import annotations

import src.common.env_setup  # noqa: F401

import ast
import json
import struct
import sys
import zipfile
from pathlib import Path

from src.common.config import PROJECT_ROOT, VERIFICATION_DIR

WIN_DIST_DIR = PROJECT_ROOT / "packaging" / "windows" / "dist" / "FaceHandVision-Windows"
WIN_ZIP_PATH = PROJECT_ROOT / "packaging" / "windows" / "FaceHandVision-Windows-x64-Portable.zip"


def _check_pe_amd64(path: Path) -> tuple[bool, str]:
    try:
        with path.open("rb") as f:
            data = f.read(4096)
        if len(data) < 64 or data[:2] != b"MZ":
            return False, "missing MZ header"
        pe_off = struct.unpack_from("<I", data, 0x3C)[0]
        if pe_off + 6 > len(data):
            with path.open("rb") as f:
                f.seek(pe_off)
                sig_hdr = f.read(6)
        else:
            sig_hdr = data[pe_off : pe_off + 6]
        if sig_hdr[:4] != b"PE\x00\x00":
            return False, "missing PE signature"
        machine = struct.unpack_from("<H", sig_hdr, 4)[0]
        if machine != 0x8664:
            return False, f"unexpected machine 0x{machine:04x} (expected 0x8664 AMD64)"
        return True, "PE32+ AMD64"
    except Exception as exc:
        return False, str(exc)


def _collect_available_modules(bundle: Path) -> set[str]:
    mods: set[str] = set(sys.stdlib_module_names)
    # Windows-only stdlib modules guaranteed in Python 3.12 on Windows
    mods.update({"winreg", "msvcrt", "_winapi", "winsound", "nt", "ntpath", "ctypes"})
    py_zip = bundle / "runtime" / "python312.zip"
    if py_zip.exists():
        with zipfile.ZipFile(py_zip, "r") as zf:
            for name in zf.namelist():
                top = name.split("/")[0]
                if top.endswith(".pyc") or top.endswith(".py"):
                    mods.add(top.rsplit(".", 1)[0])
                elif top:
                    mods.add(top)
    sp = bundle / "runtime" / "Lib" / "site-packages"
    if sp.exists():
        for entry in sp.iterdir():
            n = entry.name
            if n.endswith(".dist-info") or n.endswith(".egg-info") or n == "__pycache__":
                continue
            if entry.is_dir():
                mods.add(n)
            elif entry.suffix == ".py":
                mods.add(entry.stem)
            elif entry.suffix == ".pyd":
                mods.add(n.split(".")[0])
    # Project local package
    mods.add("src")
    return mods


def main() -> int:
    print("=== Auditing Windows x64 Portable Bundle ===")
    errors: list[str] = []
    warnings: list[str] = []

    if not WIN_DIST_DIR.is_dir():
        print(f"FATAL: Missing directory {WIN_DIST_DIR}")
        return 1

    runtime = WIN_DIST_DIR / "runtime"
    sp = runtime / "Lib" / "site-packages"

    # 1. Check zero Linux ELF .so files leaked
    so_files = list(WIN_DIST_DIR.rglob("*.so")) + list(WIN_DIST_DIR.rglob("*.so.*"))
    if so_files:
        errors.append(f"Found {len(so_files)} Linux .so files inside Windows bundle: {[str(p.name) for p in so_files[:5]]}")

    # 2. Verify every .exe/.dll/.pyd is valid Windows PE binary
    #    (allow sounddevice's legitimate x86/ARM64 sidecar DLLs while requiring AMD64 for everything else)
    pe_files = list(runtime.rglob("*.exe")) + list(runtime.rglob("*.dll")) + list(runtime.rglob("*.pyd"))
    pe_ok = 0
    pe_multiarch_ok = 0
    pe_bad: list[str] = []
    for p in pe_files:
        rel_str = p.relative_to(WIN_DIST_DIR).as_posix()
        ok, msg = _check_pe_amd64(p)
        if ok:
            pe_ok += 1
        elif "_sounddevice_data/portaudio-binaries/" in rel_str and (
            ("32bit" in p.name and "0x014c" in msg) or ("arm64" in p.name and "0xaa64" in msg)
        ):
            pe_multiarch_ok += 1
        else:
            pe_bad.append(f"{rel_str}: {msg}")
    if pe_bad:
        errors.append(f"Invalid PE binaries ({len(pe_bad)}): {pe_bad[:5]}")

    # 3. Verify critical Windows runtime binaries
    required_paths = [
        "runtime/python.exe",
        "runtime/pythonw.exe",
        "runtime/python312.dll",
        "runtime/python312.zip",
        "runtime/python312._pth",
        "runtime/vcruntime140.dll",
        "runtime/vcruntime140_1.dll",
        "runtime/Lib/site-packages/PySide6/Qt6Core.dll",
        "runtime/Lib/site-packages/PySide6/Qt6Gui.dll",
        "runtime/Lib/site-packages/PySide6/Qt6Widgets.dll",
        "runtime/Lib/site-packages/PySide6/plugins/platforms/qwindows.dll",
        "runtime/Lib/site-packages/shiboken6/__init__.py",
        "runtime/Lib/site-packages/onnxruntime/capi/onnxruntime.dll",
        "runtime/Lib/site-packages/mediapipe/__init__.py",
        "runtime/Lib/site-packages/cv2/__init__.py",
        "runtime/Lib/site-packages/numpy/__init__.py",
        "runtime/Lib/site-packages/PIL/__init__.py",
        "runtime/Lib/site-packages/matplotlib/__init__.py",
        "models/exported/facehand_multitask.onnx",
        "models/exported/gesture_landmark_mlp.onnx",
        "models/exported/expr_fc_weight.npy",
        "models/exported/gesture_fc_weight.npy",
        "models/exported/metadata.json",
        "models/training_runs/metrics_summary.json",
        "models/training_runs/training_curves.png",
        "models/training_runs/confusion_matrices.png",
        "data/assets/models/face_landmarker.task",
        "data/assets/models/hand_landmarker.task",
        "data/assets/fonts/NotoSansCJKSC-Medium.otf",
        "data/samples/demo_face_hand.jpg",
        "启动FaceHandVision.vbs",
        "启动FaceHandVision_日志模式.bat",
        "离线演示模式.bat",
        "摄像头自检.bat",
        "Windows使用说明.txt",
    ]
    missing = [rp for rp in required_paths if not (WIN_DIST_DIR / rp).exists() or (WIN_DIST_DIR / rp).stat().st_size == 0]
    if missing:
        errors.append(f"Missing/empty required files: {missing}")

    # 4. Check python312._pth
    pth_path = runtime / "python312._pth"
    pth_lines: list[str] = []
    if pth_path.exists():
        raw_pth = pth_path.read_bytes()
        if b"\r\n" not in raw_pth:
            warnings.append("python312._pth does not use CRLF")
        pth_lines = [ln.strip() for ln in raw_pth.decode("ascii").splitlines() if ln.strip()]
        for needed in ("python312.zip", "Lib\\site-packages", "..", "import site"):
            if needed not in pth_lines:
                errors.append(f"python312._pth missing line: {needed}")

    # 5. Check launcher encodings & CRLF
    vbs_path = WIN_DIST_DIR / "启动FaceHandVision.vbs"
    if vbs_path.exists():
        vbs_bytes = vbs_path.read_bytes()
        try:
            vbs_bytes.decode("ascii")
        except UnicodeDecodeError:
            errors.append("启动FaceHandVision.vbs must be pure ASCII")
        if b"\r\n" not in vbs_bytes or b"\n" in vbs_bytes.replace(b"\r\n", b""):
            errors.append("启动FaceHandVision.vbs must use CRLF line endings")

    for bat_name in ("启动FaceHandVision_日志模式.bat", "离线演示模式.bat", "摄像头自检.bat"):
        bp = WIN_DIST_DIR / bat_name
        if bp.exists():
            bb = bp.read_bytes()
            if b"\r\n" not in bb or b"\n" in bb.replace(b"\r\n", b""):
                errors.append(f"{bat_name} must use CRLF line endings")

    # 6. AST import resolution across bundled src/
    available_mods = _collect_available_modules(WIN_DIST_DIR)
    unresolved: list[str] = []
    checked_py = 0
    for py_file in sorted((WIN_DIST_DIR / "src").rglob("*.py")):
        checked_py += 1
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top not in available_mods:
                        unresolved.append(f"{py_file.name}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                if node.level == 0 and node.module:
                    top = node.module.split(".")[0]
                    if top not in available_mods:
                        unresolved.append(f"{py_file.name}: from {node.module} import ...")
    if unresolved:
        errors.append(f"Unresolved imports: {sorted(set(unresolved))}")

    # 7. Check ZIP archive CRC & UTF-8 filename flags
    zip_ok = False
    zip_size_mb = 0.0
    zip_files_count = 0
    if not WIN_ZIP_PATH.exists():
        errors.append(f"Missing release ZIP: {WIN_ZIP_PATH}")
    else:
        zip_size_mb = round(WIN_ZIP_PATH.stat().st_size / (1024 * 1024), 2)
        with zipfile.ZipFile(WIN_ZIP_PATH, "r") as zf:
            bad_member = zf.testzip()
            zip_files_count = len(zf.namelist())
            non_ascii_no_utf8 = [
                info.filename for info in zf.infolist()
                if any(ord(c) > 127 for c in info.filename) and not (info.flag_bits & 0x800)
            ]
            if bad_member is not None:
                errors.append(f"ZIP CRC error on member: {bad_member}")
            elif non_ascii_no_utf8:
                warnings.append(f"Non-ASCII ZIP members without UTF-8 flag: {non_ascii_no_utf8[:5]}")
            else:
                zip_ok = True

    folder_size_mb = round(sum(p.stat().st_size for p in WIN_DIST_DIR.rglob("*") if p.is_file()) / (1024 * 1024), 2)

    report = {
        "status": "PASS" if not errors else "FAIL",
        "bundle_dir": str(WIN_DIST_DIR),
        "bundle_size_mb": folder_size_mb,
        "zip_path": str(WIN_ZIP_PATH),
        "zip_size_mb": zip_size_mb,
        "zip_entries": zip_files_count,
        "zip_crc_ok": zip_ok,
        "linux_so_files_found": len(so_files),
        "pe_amd64_binaries_verified": pe_ok,
        "pe_vendor_multiarch_sidecars": pe_multiarch_ok,
        "pe_invalid_count": len(pe_bad),
        "python_files_ast_checked": checked_py,
        "unresolved_imports": sorted(set(unresolved)),
        "pth_lines": pth_lines,
        "missing_required_paths": missing,
        "warnings": warnings,
        "errors": errors,
    }
    VERIFICATION_DIR.mkdir(parents=True, exist_ok=True)
    out_json = VERIFICATION_DIR / "windows_bundle_audit.json"
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Saved audit report -> {out_json}")
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())

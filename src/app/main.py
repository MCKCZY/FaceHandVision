"""Entrypoint for FaceHandVision Studio (interactive GUI + multi-frame tracking smoke test + 720p camera benchmark)."""

from __future__ import annotations

import src.common.env_setup  # noqa: F401 - pin caches/tmp before Qt/ORT/MP

import argparse
import ctypes
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtGui import QFont, QFontDatabase
from PySide6.QtWidgets import QApplication

from src.common.config import CJK_FONT_PATH, VERIFICATION_DIR
from src.common.io_utils import format_camera_label, get_camera_stream_info, imread_unicode, open_camera_capture
from src.common.labels import EXPRESSION_CLASSES, GESTURE_CLASSES


def _configure_windows_app_id() -> None:
    if sys.platform == "win32":
        try:
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("FaceHandVision.Studio.1.0")
        except Exception:
            pass


def _load_app_font(app: QApplication) -> None:
    if CJK_FONT_PATH.exists():
        fid = QFontDatabase.addApplicationFont(str(CJK_FONT_PATH))
        if fid >= 0:
            fams = QFontDatabase.applicationFontFamilies(fid)
            if fams:
                app.setFont(QFont(fams[0], 10))


def _make_frame_at(face_img: np.ndarray | None, hand_img: np.ndarray | None, fx: int, fy: int, include_face: bool = True) -> np.ndarray:
    canvas = np.full((720, 1280, 3), (18, 24, 38), dtype=np.uint8)
    # Subtle studio grid background so Auto-Follow crop looks crisp
    for gx in range(0, 1280, 80):
        cv2.line(canvas, (gx, 0), (gx, 720), (26, 35, 54), 1)
    for gy in range(0, 720, 80):
        cv2.line(canvas, (0, gy), (1280, gy), (26, 35, 54), 1)
    if include_face and face_img is not None:
        sz = 340
        fr = cv2.resize(face_img, (sz, sz), interpolation=cv2.INTER_CUBIC)
        x1, y1 = max(0, min(1280 - sz, fx)), max(0, min(720 - sz, fy))
        canvas[y1 : y1 + sz, x1 : x1 + sz] = fr
    if hand_img is not None:
        hs = 360
        hr = cv2.resize(hand_img, (hs, hs), interpolation=cv2.INTER_CUBIC)
        canvas[190 : 190 + hs, 760 : 760 + hs] = hr
    return canvas


def run_smoke_test(args: argparse.Namespace) -> int:
    from src.app.ui_window import MainWindow

    app = QApplication(sys.argv[:1])
    _load_app_font(app)
    win = MainWindow(auto_start_camera=False)
    win.chk_gradcam.setChecked(True)
    win.chk_tracking.setChecked(True)
    win.chk_trajectory.setChecked(True)
    win.chk_head_pose.setChecked(True)
    win.btn_follow.setChecked(True)
    win.show()
    app.processEvents()

    face_img = imread_unicode(args.smoke_test[0])
    hand_img = imread_unicode(args.smoke_test[1])

    # Simulate 14-frame tracking sequence: diagonal motion (1-9), 3-frame occlusion (10-12), re-acquisition (13-14)
    first_tid = None
    locked = False
    occluded_seen = False
    last_analysis = None
    last_frame = None
    for step in range(14):
        fx = 120 + step * 24
        fy = 110 + step * 11
        include_face = step not in (9, 10, 11)
        frame = _make_frame_at(face_img, hand_img, fx, fy, include_face=include_face)
        analysis = win.process_and_display_frame(frame, update_stats=True, use_video_mode=True)
        if step == 0 and analysis.faces:
            first_tid = analysis.faces[0].track_id
            win.engine.tracker.lock_track(first_tid)
            locked = True
        if step in (9, 10, 11) and analysis.faces and analysis.faces[0].track.is_predicted:
            occluded_seen = True
        last_analysis = analysis
        last_frame = frame
        app.processEvents()
        time.sleep(0.035)

    win.source_mode = "image"
    win.static_frame_bgr = last_frame
    app.processEvents()

    out_png = Path(args.save_screenshot) if args.save_screenshot else (VERIFICATION_DIR / "smoke_test_gui.png")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    win.grab().save(str(out_png))

    pf = last_analysis.get_primary_face() if last_analysis else None
    final_tid = pf.track_id if pf else None
    summary = {
        "screenshot": str(out_png),
        "frames_simulated": 14,
        "faces_detected": len(last_analysis.faces) if last_analysis else 0,
        "hands_detected": len(last_analysis.hands) if last_analysis else 0,
        "first_track_id": first_tid,
        "final_track_id": final_tid,
        "locked": locked,
        "occlusion_coasting_verified": occluded_seen,
        "track_id_preserved_across_occlusion": (first_tid is not None and first_tid == final_tid and occluded_seen),
        "trajectory_len": len(pf.track.trajectory) if pf else 0,
        "head_pose": {"yaw": round(pf.track.yaw, 1), "pitch": round(pf.track.pitch, 1), "roll": round(pf.track.roll, 1)} if pf else None,
        "follow_viewport": list(last_analysis.follow_viewport) if last_analysis else None,
        "detect_ms": round(last_analysis.detect_ms, 2) if last_analysis else 0.0,
        "track_ms": round(last_analysis.track_ms, 2) if last_analysis else 0.0,
        "onnx_ms": round(last_analysis.onnx_ms, 2) if last_analysis else 0.0,
        "total_ms": round(last_analysis.total_ms, 2) if last_analysis else 0.0,
        "face_preds": [
            {"track_id": f.track_id, "label": EXPRESSION_CLASSES[f.top_idx].key, "zh": EXPRESSION_CLASSES[f.top_idx].zh, "conf": round(f.confidence, 4)}
            for f in (last_analysis.faces if last_analysis else [])
        ],
        "hand_preds": [
            {"label": GESTURE_CLASSES[h.top_idx].key, "zh": GESTURE_CLASSES[h.top_idx].zh, "conf": round(h.confidence, 4)}
            for h in (last_analysis.hands if last_analysis else [])
        ],
    }
    out_json = out_png.with_suffix(".json")
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    win.close()
    return 0


def run_camera_check(cam_idx: int, n_frames: int = 30) -> int:
    from src.inference.engine import VisionEngine

    cap = open_camera_capture(cam_idx, width=1280, height=720, fps=30)
    if not cap.isOpened():
        print(f"ERROR: Could not open camera {format_camera_label(cam_idx)}")
        return 1

    info = get_camera_stream_info(cap)
    # Warmup 5 frames
    for _ in range(5):
        cap.read()

    engine = VisionEngine(max_faces=4)
    det_ms, trk_ms, onnx_ms, tot_ms = [], [], [], []
    frames_ok = 0
    t_wall0 = time.perf_counter()
    for _ in range(n_frames):
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        frames_ok += 1
        res = engine.analyze(frame, update_stats=True, use_video_mode=True)
        det_ms.append(res.detect_ms)
        trk_ms.append(res.track_ms)
        onnx_ms.append(res.onnx_ms)
        tot_ms.append(res.total_ms)
    wall_dt = time.perf_counter() - t_wall0
    cap.release()
    engine.close()

    if frames_ok == 0:
        print("ERROR: Camera opened but returned 0 frames")
        return 2
    avg_tot = float(np.mean(tot_ms))
    result = {
        "camera_index": cam_idx,
        "resolution": f"{info['width']}x{info['height']}",
        "fourcc": info["fourcc"],
        "frames_captured": frames_ok,
        "avg_detect_ms": round(float(np.mean(det_ms)), 2),
        "avg_track_ms": round(float(np.mean(trk_ms)), 2),
        "avg_onnx_ms": round(float(np.mean(onnx_ms)), 2),
        "avg_total_ms": round(avg_tot, 2),
        "est_pipeline_fps": round(1000.0 / max(1.0, avg_tot), 1),
        "wall_end_to_end_fps": round(frames_ok / max(1e-4, wall_dt), 1),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="FaceHandVision Studio")
    parser.add_argument("--smoke-test", nargs=2, metavar=("FACE_IMG", "HAND_IMG"), help="Run multi-frame tracking UI smoke test")
    parser.add_argument("--save-screenshot", type=str, default="", help="Path to save smoke test screenshot")
    parser.add_argument("--camera-check", type=int, default=-1, help="Verify real 720p MJPG webcam capture & tracking FPS")
    parser.add_argument("--auto-camera", action="store_true", help="Auto-start camera on launch")
    parser.add_argument("--image", type=str, default="", help="Open an image immediately on launch")
    args = parser.parse_args()

    if args.camera_check >= 0:
        return run_camera_check(args.camera_check)
    if args.smoke_test:
        return run_smoke_test(args)

    from src.app.ui_window import MainWindow

    _configure_windows_app_id()
    app = QApplication(sys.argv)
    _load_app_font(app)
    win = MainWindow(auto_start_camera=args.auto_camera)
    win.show()
    if args.image and Path(args.image).exists():
        img = imread_unicode(args.image)
        if img is not None:
            win.source_mode = "image"
            win.static_frame_bgr = img
            win.process_and_display_frame(img, update_stats=True)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())

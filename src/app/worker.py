"""Decoupled CameraCaptureThread + InferenceWorkerThread for buttery 60 FPS GUI."""

from __future__ import annotations

import threading
import time
from collections import deque

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal

from src.common.io_utils import get_camera_stream_info, open_camera_capture
from src.inference.engine import FrameAnalysis, VisionEngine


class CameraCaptureThread(QThread):
    """Background grabber keeping only the latest frame (zero stale queue latency)."""

    streamInfoReady = Signal(dict)
    captureError = Signal(str)

    def __init__(
        self,
        cam_idx: int = 0,
        video_path: str = "",
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
        mirror: bool = True,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.cam_idx = int(cam_idx)
        self.video_path = video_path
        self.req_width = int(width)
        self.req_height = int(height)
        self.req_fps = int(fps)
        self.mirror = bool(mirror)
        self.is_video_file = bool(video_path)

        self._running = False
        self._paused = False
        self._lock = threading.Lock()
        self._latest_frame: np.ndarray | None = None
        self._latest_mirrored: bool = False
        self._seq: int = 0
        self._capture_fps: float = 0.0
        self._new_frame_event = threading.Event()

    def set_mirror(self, enabled: bool) -> None:
        self.mirror = bool(enabled)

    def set_paused(self, paused: bool) -> None:
        self._paused = bool(paused)

    def wait_next_frame(self, last_seq: int, timeout: float = 0.15) -> tuple[int, np.ndarray | None, float, bool]:
        """Block briefly until a frame newer than `last_seq` arrives."""
        deadline = time.monotonic() + timeout
        while self._running:
            with self._lock:
                if self._seq > last_seq and self._latest_frame is not None:
                    return self._seq, self._latest_frame.copy(), self._capture_fps, self._latest_mirrored
            rem = deadline - time.monotonic()
            if rem <= 0:
                break
            self._new_frame_event.wait(timeout=min(0.05, rem))
            self._new_frame_event.clear()
        with self._lock:
            return self._seq, None, self._capture_fps, self._latest_mirrored

    def stop(self) -> None:
        self._running = False
        self._new_frame_event.set()
        self.wait(2000)

    def run(self) -> None:
        self._running = True
        if self.is_video_file:
            cap = cv2.VideoCapture(self.video_path)
            if not cap.isOpened():
                self.captureError.emit(f"无法打开视频文件：{self.video_path}")
                self._running = False
                return
            vid_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            frame_interval = 1.0 / max(10.0, min(60.0, vid_fps))
        else:
            cap = open_camera_capture(self.cam_idx, self.req_width, self.req_height, self.req_fps)
            if not cap.isOpened():
                self.captureError.emit(f"无法打开摄像头 /dev/video{self.cam_idx}，请检查设备权限/占用状态。")
                self._running = False
                return
            frame_interval = 0.0

        info = get_camera_stream_info(cap)
        self.streamInfoReady.emit(info)

        times: deque[float] = deque(maxlen=30)
        try:
            while self._running:
                if self._paused:
                    time.sleep(0.03)
                    continue
                t0 = time.monotonic()
                ok, frame = cap.read()
                if not ok or frame is None:
                    if self.is_video_file:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        time.sleep(0.01)
                        continue
                    time.sleep(0.01)
                    continue
                is_mirrored = not self.is_video_file and self.mirror
                if is_mirrored:
                    frame = cv2.flip(frame, 1)

                now = time.monotonic()
                times.append(now)
                cap_fps = 0.0
                if len(times) >= 2:
                    dt = times[-1] - times[0]
                    if dt > 1e-4:
                        cap_fps = (len(times) - 1) / dt

                with self._lock:
                    self._latest_frame = frame
                    self._latest_mirrored = is_mirrored
                    self._seq += 1
                    self._capture_fps = cap_fps
                self._new_frame_event.set()

                if frame_interval > 0.0:
                    spent = time.monotonic() - t0
                    if spent < frame_interval:
                        time.sleep(frame_interval - spent)
        finally:
            cap.release()


class InferenceWorkerThread(QThread):
    """Background inference thread running parallel MediaPipe VIDEO mode + Kalman tracker + batched ONNX."""

    frameReady = Signal(object, object, float, float)  # (frame_bgr, FrameAnalysis, cap_fps, infer_fps)

    def __init__(self, capture_thread: CameraCaptureThread, engine: VisionEngine, parent=None) -> None:
        super().__init__(parent)
        self.capture_thread = capture_thread
        self.engine = engine
        self._running = False
        self._paused = False

    def set_paused(self, paused: bool) -> None:
        self._paused = bool(paused)

    def stop(self) -> None:
        self._running = False
        self.wait(2500)

    def run(self) -> None:
        self._running = True
        last_seq = 0
        last_mirrored: bool | None = None
        times: deque[float] = deque(maxlen=24)
        while self._running:
            if self._paused:
                time.sleep(0.03)
                continue
            seq, frame, cap_fps, is_mirrored = self.capture_thread.wait_next_frame(last_seq, timeout=0.12)
            if frame is None or seq == last_seq:
                continue
            last_seq = seq
            if last_mirrored is not None and is_mirrored != last_mirrored:
                self.engine.reset_temporal(reset_tracker=True)
            last_mirrored = is_mirrored
            analysis: FrameAnalysis = self.engine.analyze(
                frame,
                update_stats=True,
                use_video_mode=True,
                is_mirrored=is_mirrored,
            )
            now = time.monotonic()
            times.append(now)
            infer_fps = 0.0
            if len(times) >= 2:
                dt = times[-1] - times[0]
                if dt > 1e-4:
                    infer_fps = (len(times) - 1) / dt
            self.frameReady.emit(frame, analysis, float(cap_fps), float(infer_fps))

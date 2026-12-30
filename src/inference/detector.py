"""Parallel MediaPipe Tasks API detector supporting IMAGE and VIDEO tracking modes."""

from __future__ import annotations

import src.common.env_setup  # noqa: F401

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision as mp_vision

from src.common.config import FACE_CROP_MARGIN, FACE_TASK_PATH, HAND_CROP_MARGIN, HAND_TASK_PATH, IMG_SIZE
from src.inference.landmarks import extract_hand_features


# Key facial contour polylines (FaceMesh indices) for crisp lightweight overlay
FACE_OVAL_IDX = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109, 10]
LEFT_EYE_IDX = [33, 160, 158, 133, 153, 144, 33]
RIGHT_EYE_IDX = [362, 385, 387, 263, 373, 380, 362]
LEFT_BROW_IDX = [70, 63, 105, 66, 107]
RIGHT_BROW_IDX = [300, 293, 334, 296, 336]
LIPS_OUTER_IDX = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185, 61]
NOSE_IDX = [168, 6, 197, 195, 5, 4, 1]

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),         # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),         # Index
    (5, 9), (9, 10), (10, 11), (11, 12),    # Middle
    (9, 13), (13, 14), (14, 15), (15, 16),  # Ring
    (13, 17), (17, 18), (18, 19), (19, 20), # Pinky
    (0, 17),
]


@dataclass
class DetectedFace:
    bbox_xyxy: tuple[int, int, int, int]        # square crop box clamped in frame coords
    raw_bbox_xyxy: tuple[int, int, int, int]    # tight face bbox
    crop_bgr: np.ndarray                        # IMG_SIZE x IMG_SIZE BGR crop
    landmarks_px: np.ndarray                    # (N, 2) int32 pixel coords
    center_x: float


@dataclass
class DetectedHand:
    bbox_xyxy: tuple[int, int, int, int]
    raw_bbox_xyxy: tuple[int, int, int, int]
    crop_bgr: np.ndarray
    landmarks_px: np.ndarray                    # (21, 2) int32 pixel coords
    landmarks_norm: np.ndarray                  # (21, 3) float32 normalized
    features_91: np.ndarray                     # (91,) float32
    handedness: str
    center_x: float


def _square_crop_from_points(
    frame_bgr: np.ndarray,
    pts_px: np.ndarray,
    margin: float,
    out_size: int = IMG_SIZE,
) -> tuple[np.ndarray, tuple[int, int, int, int], tuple[int, int, int, int]]:
    h, w = frame_bgr.shape[:2]
    x_min = float(pts_px[:, 0].min())
    y_min = float(pts_px[:, 1].min())
    x_max = float(pts_px[:, 0].max())
    y_max = float(pts_px[:, 1].max())
    raw_box = (
        max(0, int(round(x_min))),
        max(0, int(round(y_min))),
        min(w - 1, int(round(x_max))),
        min(h - 1, int(round(y_max))),
    )
    cx = 0.5 * (x_min + x_max)
    cy = 0.5 * (y_min + y_max)
    side = max(x_max - x_min, y_max - y_min, 24.0) * (1.0 + 2.0 * margin)
    half = side * 0.5
    x1 = int(round(cx - half))
    y1 = int(round(cy - half))
    x2 = int(round(cx + half))
    y2 = int(round(cy + half))

    px1, py1 = max(0, x1), max(0, y1)
    px2, py2 = min(w, x2), min(h, y2)
    crop = frame_bgr[py1:py2, px1:px2]
    if crop.size == 0:
        crop = np.zeros((out_size, out_size, 3), dtype=np.uint8)
    else:
        pad_l, pad_t = px1 - x1, py1 - y1
        pad_r, pad_b = x2 - px2, y2 - py2
        if pad_l > 0 or pad_t > 0 or pad_r > 0 or pad_b > 0:
            crop = cv2.copyMakeBorder(crop, pad_t, pad_b, pad_l, pad_r, borderType=cv2.BORDER_REPLICATE)
        crop = cv2.resize(crop, (out_size, out_size), interpolation=cv2.INTER_AREA if crop.shape[0] > out_size else cv2.INTER_CUBIC)
    clamped_sq = (px1, py1, px2, py2)
    return crop, clamped_sq, raw_box


class FaceHandDetector:
    """High-throughput parallel MediaPipe detector (IMAGE mode + lazy VIDEO tracking mode)."""

    def __init__(
        self,
        face_task_path: Path = FACE_TASK_PATH,
        hand_task_path: Path = HAND_TASK_PATH,
        max_faces: int = 4,
        max_hands: int = 2,
        min_det_conf: float = 0.45,
        min_hand_det_conf: float = 0.35,
    ) -> None:
        if not Path(face_task_path).exists():
            raise FileNotFoundError(f"Missing face_landmarker.task: {face_task_path}")
        if not Path(hand_task_path).exists():
            raise FileNotFoundError(f"Missing hand_landmarker.task: {hand_task_path}")

        self._max_faces = int(max_faces)
        self._max_hands = int(max_hands)
        self._min_det_conf = float(min_det_conf)
        self._min_hand_det_conf = float(min_hand_det_conf)

        # Load via model_asset_buffer so non-ASCII/Chinese paths work reliably on Windows & Linux
        self._face_bytes = Path(face_task_path).read_bytes()
        self._hand_bytes = Path(hand_task_path).read_bytes()

        # IMAGE-mode instances (used for static photos & single-frame checks)
        self.face_landmarker = self._create_face(mp_vision.RunningMode.IMAGE)
        self.hand_landmarker = self._create_hand(mp_vision.RunningMode.IMAGE)

        # Lazy VIDEO-mode instances (temporal tracking for camera/video streams)
        self._face_video = None
        self._hand_video = None
        self._t0_ms = int(time.monotonic() * 1000)
        self._last_ts_ms = 0

        # Concurrent Face + Hand inference pool (cuts 720p detect latency nearly in half)
        self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="mp_det")

    def _create_face(self, mode):
        opts = mp_vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_buffer=self._face_bytes),
            running_mode=mode,
            num_faces=self._max_faces,
            min_face_detection_confidence=self._min_det_conf,
            min_face_presence_confidence=self._min_det_conf,
            min_tracking_confidence=self._min_det_conf,
        )
        return mp_vision.FaceLandmarker.create_from_options(opts)

    def _create_hand(self, mode):
        opts = mp_vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_buffer=self._hand_bytes),
            running_mode=mode,
            num_hands=self._max_hands,
            min_hand_detection_confidence=self._min_hand_det_conf,
            min_hand_presence_confidence=self._min_hand_det_conf,
            min_tracking_confidence=self._min_hand_det_conf,
        )
        return mp_vision.HandLandmarker.create_from_options(opts)

    def _ensure_video_models(self) -> None:
        if self._face_video is None:
            self._face_video = self._create_face(mp_vision.RunningMode.VIDEO)
        if self._hand_video is None:
            self._hand_video = self._create_hand(mp_vision.RunningMode.VIDEO)

    def reset_video_trackers(self) -> None:
        """Reset MediaPipe VIDEO temporal state when switching camera or video source."""
        for obj in (self._face_video, self._hand_video):
            if obj is not None:
                try:
                    obj.close()
                except Exception:
                    pass
        self._face_video = None
        self._hand_video = None
        self._t0_ms = int(time.monotonic() * 1000)
        self._last_ts_ms = 0

    def _next_timestamp_ms(self) -> int:
        now_ms = max(1, int(time.monotonic() * 1000) - self._t0_ms)
        if now_ms <= self._last_ts_ms:
            now_ms = self._last_ts_ms + 1
        self._last_ts_ms = now_ms
        return now_ms

    def detect(
        self,
        frame_bgr: np.ndarray,
        use_video_mode: bool = False,
        is_mirrored: bool = False,
    ) -> tuple[list[DetectedFace], list[DetectedHand]]:
        h, w = frame_bgr.shape[:2]
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

        if use_video_mode:
            self._ensure_video_models()
            ts_ms = self._next_timestamp_ms()
            fut_f = self._pool.submit(self._face_video.detect_for_video, mp_img, ts_ms)
            fut_h = self._pool.submit(self._hand_video.detect_for_video, mp_img, ts_ms)
        else:
            fut_f = self._pool.submit(self.face_landmarker.detect, mp_img)
            fut_h = self._pool.submit(self.hand_landmarker.detect, mp_img)

        f_res = fut_f.result()
        h_res = fut_h.result()

        faces: list[DetectedFace] = []
        if f_res.face_landmarks:
            for lm_list in f_res.face_landmarks:
                pts_px = np.array([[p.x * w, p.y * h] for p in lm_list], dtype=np.float32)
                crop_bgr, sq_box, raw_box = _square_crop_from_points(frame_bgr, pts_px, FACE_CROP_MARGIN)
                faces.append(
                    DetectedFace(
                        bbox_xyxy=sq_box,
                        raw_bbox_xyxy=raw_box,
                        crop_bgr=crop_bgr,
                        landmarks_px=pts_px.astype(np.int32),
                        center_x=float(pts_px[:, 0].mean()),
                    )
                )
        faces.sort(key=lambda f: f.center_x)

        hands: list[DetectedHand] = []
        if h_res.hand_landmarks:
            for idx, lm_list in enumerate(h_res.hand_landmarks):
                pts_norm = np.array([[p.x, p.y, p.z] for p in lm_list], dtype=np.float32)
                pts_px = np.column_stack([pts_norm[:, 0] * w, pts_norm[:, 1] * h])
                mp_handedness = "Right"
                if h_res.handedness and idx < len(h_res.handedness) and h_res.handedness[idx]:
                    mp_handedness = h_res.handedness[idx][0].category_name or "Right"
                crop_bgr, sq_box, raw_box = _square_crop_from_points(frame_bgr, pts_px, HAND_CROP_MARGIN)
                # Keep raw image-space handedness for 91-D MLP canonicalization so feature
                # alignment matches HaGRID training crops even on horizontally mirrored frames.
                feat_91 = extract_hand_features(pts_norm, mp_handedness)
                if is_mirrored:
                    display_handedness = "Right" if mp_handedness.strip().lower().startswith("l") else "Left"
                else:
                    display_handedness = mp_handedness
                hands.append(
                    DetectedHand(
                        bbox_xyxy=sq_box,
                        raw_bbox_xyxy=raw_box,
                        crop_bgr=crop_bgr,
                        landmarks_px=pts_px.astype(np.int32),
                        landmarks_norm=pts_norm,
                        features_91=feat_91,
                        handedness=display_handedness,
                        center_x=float(pts_px[:, 0].mean()),
                    )
                )
        hands.sort(key=lambda hd: hd.center_x)
        return faces, hands

    def close(self) -> None:
        self._pool.shutdown(wait=True)
        for obj in (self.face_landmarker, self.hand_landmarker, self._face_video, self._hand_video):
            if obj is not None:
                try:
                    obj.close()
                except Exception:
                    pass

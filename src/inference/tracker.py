"""Real-time Multi-Face Kalman Tracker, 3D Head Pose Estimator & Smart Auto-Follow Camera.

Pure NumPy + OpenCV implementation (zero extra dependencies):
  - 8-D constant-velocity Kalman filter per face track for smooth boxes & occlusion coasting
  - Combined IoU + normalized center distance + compact 48-D HSV appearance assignment
  - 6-landmark PnP 3D Head Pose estimation (Yaw / Pitch / Roll + projected gaze arrow)
  - Persistent track IDs, click-to-lock targeting, trajectory trails, and dwell/speed telemetry
  - Smoothly damped digital PTZ Auto-Follow (Center-Stage) camera framing
"""

from __future__ import annotations

import itertools
import math
import time
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np

# Canonical 3D face model points in OpenCV camera frame (+X right, +Y down, +Z forward/outward).
# Indices match MediaPipe FaceMesh: nose tip 1, chin 152, left eye outer 33, right eye outer 263,
# left mouth 61, right mouth 291.
_POSE_LM_IDX = (1, 152, 33, 263, 61, 291)
_MODEL_POINTS_3D = np.array(
    [
        [0.0, 0.0, 0.0],           # Nose tip
        [0.0, 330.0, 65.0],        # Chin
        [-225.0, -170.0, 135.0],   # Left eye outer corner (viewer's left)
        [225.0, -170.0, 135.0],    # Right eye outer corner (viewer's right)
        [-150.0, 150.0, 125.0],    # Left mouth corner
        [150.0, 150.0, 125.0],     # Right mouth corner
    ],
    dtype=np.float64,
)
_NOSE_AXIS_3D = np.array([[0.0, 0.0, -260.0]], dtype=np.float64)


def _clamp_box(box: tuple[float, float, float, float], w: int, h: int) -> tuple[int, int, int, int]:
    x1 = max(0, min(w - 1, int(round(box[0]))))
    y1 = max(0, min(h - 1, int(round(box[1]))))
    x2 = max(x1 + 1, min(w, int(round(box[2]))))
    y2 = max(y1 + 1, min(h, int(round(box[3]))))
    return (x1, y1, x2, y2)


def _box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(1.0, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1.0, (bx2 - bx1) * (by2 - by1))
    return inter / (area_a + area_b - inter)


def extract_face_signature(crop_bgr: np.ndarray) -> np.ndarray:
    """Compact 48-D L2-normalized HSV histogram signature (<0.05 ms) for appearance matching."""
    if crop_bgr is None or crop_bgr.size == 0:
        return np.zeros(48, dtype=np.float32)
    small = cv2.resize(crop_bgr, (32, 32), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    # Use inner 75% region to reduce background bleed
    inner = hsv[4:28, 4:28]
    h_hist = cv2.calcHist([inner], [0], None, [16], [0, 180]).ravel()
    s_hist = cv2.calcHist([inner], [1], None, [16], [0, 256]).ravel()
    v_hist = cv2.calcHist([inner], [2], None, [16], [0, 256]).ravel()
    vec = np.concatenate([h_hist, s_hist, v_hist]).astype(np.float32)
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-6 else vec


def estimate_head_pose(
    landmarks_px: np.ndarray,
    frame_w: int,
    frame_h: int,
) -> tuple[float, float, float, tuple[int, int] | None, tuple[int, int] | None]:
    """Estimate (yaw, pitch, roll) in degrees and nose gaze arrow from FaceMesh landmarks."""
    if landmarks_px is None or len(landmarks_px) <= max(_POSE_LM_IDX):
        return 0.0, 0.0, 0.0, None, None

    image_pts = np.array([landmarks_px[i] for i in _POSE_LM_IDX], dtype=np.float64)
    focal = float(max(frame_w, frame_h))
    center = (frame_w * 0.5, frame_h * 0.5)
    cam_matrix = np.array(
        [[focal, 0.0, center[0]], [0.0, focal, center[1]], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)

    ok, rvec, tvec = cv2.solvePnP(
        _MODEL_POINTS_3D,
        image_pts,
        cam_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok:
        return 0.0, 0.0, 0.0, None, None

    rmat, _ = cv2.Rodrigues(rvec)
    angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)
    # Normalize angle wraparound to [-180, 180] and then clamp to physically sensible [-85, 85]
    def _norm_deg(a: float) -> float:
        a = float(a)
        while a > 180.0:
            a -= 360.0
        while a < -180.0:
            a += 360.0
        return float(np.clip(a, -85.0, 85.0))

    # OpenCV image-aligned frame: pitch (+) up/down, yaw (+) left/right, roll (+) tilt
    pitch = _norm_deg(-angles[0])
    yaw = _norm_deg(angles[1])
    roll = _norm_deg(angles[2])

    nose_end_2d, _ = cv2.projectPoints(_NOSE_AXIS_3D, rvec, tvec, cam_matrix, dist_coeffs)
    start_xy = (int(round(image_pts[0, 0])), int(round(image_pts[0, 1])))
    ex = int(round(nose_end_2d[0, 0, 0]))
    ey = int(round(nose_end_2d[0, 0, 1]))
    # Clamp arrow length visually so extreme poses don't fly off-screen
    dx, dy = ex - start_xy[0], ey - start_xy[1]
    length = math.hypot(dx, dy)
    max_len = max(48.0, min(frame_w, frame_h) * 0.14)
    if length > max_len and length > 1e-3:
        scale = max_len / length
        ex = int(round(start_xy[0] + dx * scale))
        ey = int(round(start_xy[1] + dy * scale))
    end_xy = (ex, ey)
    return yaw, pitch, roll, start_xy, end_xy


class FaceKalmanBox:
    """8-D constant-velocity Kalman filter for bounding boxes [cx, cy, w, h, vx, vy, vw, vh]."""

    def __init__(self, bbox_xyxy: tuple[float, float, float, float]) -> None:
        self.kf = cv2.KalmanFilter(8, 4)
        self.kf.transitionMatrix = np.eye(8, dtype=np.float32)
        for i in range(4):
            self.kf.transitionMatrix[i, i + 4] = 1.0
        self.kf.measurementMatrix = np.zeros((4, 8), dtype=np.float32)
        for i in range(4):
            self.kf.measurementMatrix[i, i] = 1.0

        self.kf.processNoiseCov = np.eye(8, dtype=np.float32) * 1.5e-2
        self.kf.processNoiseCov[4:, 4:] *= 0.35
        self.kf.measurementNoiseCov = np.eye(4, dtype=np.float32) * 4.0e-1
        self.kf.errorCovPost = np.eye(8, dtype=np.float32) * 10.0

        x1, y1, x2, y2 = bbox_xyxy
        w = max(8.0, x2 - x1)
        h = max(8.0, y2 - y1)
        cx = x1 + 0.5 * w
        cy = y1 + 0.5 * h
        self.kf.statePost = np.array([[cx], [cy], [w], [h], [0.0], [0.0], [0.0], [0.0]], dtype=np.float32)

    def predict(self, dt_scale: float = 1.0) -> tuple[float, float, float, float]:
        dt_s = float(np.clip(dt_scale, 0.25, 3.0))
        for i in range(4):
            self.kf.transitionMatrix[i, i + 4] = dt_s
        pred = self.kf.predict()
        cx, cy, w, h = float(pred[0, 0]), float(pred[1, 0]), max(12.0, float(pred[2, 0])), max(12.0, float(pred[3, 0]))
        return (cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h)

    def update(self, bbox_xyxy: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
        x1, y1, x2, y2 = bbox_xyxy
        w = max(8.0, x2 - x1)
        h = max(8.0, y2 - y1)
        cx = x1 + 0.5 * w
        cy = y1 + 0.5 * h
        meas = np.array([[cx], [cy], [w], [h]], dtype=np.float32)
        est = self.kf.correct(meas)
        ecx, ecy, ew, eh = float(est[0, 0]), float(est[1, 0]), max(12.0, float(est[2, 0])), max(12.0, float(est[3, 0]))
        return (ecx - 0.5 * ew, ecy - 0.5 * eh, ecx + 0.5 * ew, ecy + 0.5 * eh)

    def get_bbox_xyxy(self) -> tuple[float, float, float, float]:
        s = self.kf.statePost
        cx, cy, w, h = float(s[0, 0]), float(s[1, 0]), max(12.0, float(s[2, 0])), max(12.0, float(s[3, 0]))
        return (cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h)

    def get_velocity(self) -> tuple[float, float]:
        s = self.kf.statePost
        return float(s[4, 0]), float(s[5, 0])


@dataclass
class TrackedFace:
    track_id: int
    bbox_xyxy: tuple[int, int, int, int]        # square ROI box clamped to frame
    raw_bbox_xyxy: tuple[int, int, int, int]    # Kalman-smoothed tight face box
    center_xy: tuple[int, int]
    velocity_xy: tuple[float, float]
    speed_px_s: float
    trajectory: list[tuple[int, int]] = field(default_factory=list)
    age_frames: int = 1
    hits: int = 1
    missed_frames: int = 0
    is_predicted: bool = False
    is_locked: bool = False
    dwell_sec: float = 0.0
    yaw: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0
    gaze_start: tuple[int, int] | None = None
    gaze_end: tuple[int, int] | None = None
    last_landmarks_px: np.ndarray | None = None
    last_crop_bgr: np.ndarray | None = None


class _InternalTrack:
    def __init__(
        self,
        track_id: int,
        raw_box: tuple[float, float, float, float],
        sq_box: tuple[int, int, int, int],
        signature: np.ndarray,
        now: float,
        trajectory_len: int = 45,
    ) -> None:
        self.track_id = track_id
        self.kf = FaceKalmanBox(raw_box)
        self.last_raw_box = raw_box
        self.last_sq_box = sq_box
        self.signature = signature
        self.created_at = now
        self.last_seen_at = now
        self.age_frames = 1
        self.hits = 1
        self.missed_frames = 0
        self.yaw = 0.0
        self.pitch = 0.0
        self.roll = 0.0
        self.pose_init = False
        self.gaze_start: tuple[int, int] | None = None
        self.gaze_end: tuple[int, int] | None = None
        self.last_landmarks_px: np.ndarray | None = None
        self.last_crop_bgr: np.ndarray | None = None
        self.speed_px_s = 0.0
        cx = int(round(0.5 * (raw_box[0] + raw_box[2])))
        cy = int(round(0.5 * (raw_box[1] + raw_box[3])))
        self.trajectory: deque[tuple[int, int]] = deque([(cx, cy)], maxlen=trajectory_len)


class FaceTracker:
    """Multi-face Kalman tracker with occlusion coasting, appearance matching & target lock."""

    def __init__(
        self,
        max_missed: int = 12,
        match_cost_threshold: float = 0.72,
        trajectory_len: int = 45,
        pose_ema_alpha: float = 0.55,
    ) -> None:
        self.max_missed = int(max_missed)
        self.match_cost_threshold = float(match_cost_threshold)
        self.trajectory_len = int(trajectory_len)
        self.pose_ema_alpha = float(pose_ema_alpha)
        self._next_id = 1
        self._tracks: dict[int, _InternalTrack] = {}
        self.locked_id: int | None = None
        self.total_tracks_seen = 0
        self._last_update_ts: float | None = None
        self.expired_ids: list[int] = []

    def reset(self) -> None:
        self._tracks.clear()
        self._next_id = 1
        self.locked_id = None
        self.total_tracks_seen = 0
        self._last_update_ts = None
        self.expired_ids.clear()

    def lock_track(self, track_id: int | None) -> None:
        if track_id is None:
            self.locked_id = None
            return
        if track_id in self._tracks:
            self.locked_id = int(track_id)

    def unlock(self) -> None:
        self.locked_id = None

    def lock_at_point(self, x: float, y: float, pad: float = 18.0) -> int | None:
        """Select and lock the tracked face whose bounding box contains (x, y)."""
        best_id: int | None = None
        best_area = float("inf")
        for tid, tr in self._tracks.items():
            x1, y1, x2, y2 = tr.last_raw_box
            if (x1 - pad) <= x <= (x2 + pad) and (y1 - pad) <= y <= (y2 + pad):
                area = max(1.0, (x2 - x1) * (y2 - y1))
                if area < best_area:
                    best_area = area
                    best_id = tid
        if best_id is not None:
            self.locked_id = best_id
        return best_id

    def get_primary_track_id(self, tracks: list[TrackedFace]) -> int | None:
        if not tracks:
            return None
        if self.locked_id is not None:
            for t in tracks:
                if t.track_id == self.locked_id:
                    return t.track_id
        # Prefer largest visible (non-predicted) track, fallback to largest predicted
        visible = [t for t in tracks if not t.is_predicted]
        pool = visible if visible else tracks
        best = max(pool, key=lambda t: (t.raw_bbox_xyxy[2] - t.raw_bbox_xyxy[0]) * (t.raw_bbox_xyxy[3] - t.raw_bbox_xyxy[1]))
        return best.track_id

    def _compute_cost_matrix(
        self,
        track_ids: list[int],
        pred_boxes: dict[int, tuple[float, float, float, float]],
        det_boxes: list[tuple[float, float, float, float]],
        det_sigs: list[np.ndarray],
        diag: float,
    ) -> np.ndarray:
        n_t, n_d = len(track_ids), len(det_boxes)
        cost = np.full((n_t, n_d), 1.0, dtype=np.float32)
        for ti, tid in enumerate(track_ids):
            pb = pred_boxes[tid]
            pcx, pcy = 0.5 * (pb[0] + pb[2]), 0.5 * (pb[1] + pb[3])
            tsig = self._tracks[tid].signature
            for di in range(n_d):
                db = det_boxes[di]
                iou = _box_iou(pb, db)
                dcx, dcy = 0.5 * (db[0] + db[2]), 0.5 * (db[1] + db[3])
                dist_norm = min(1.0, math.hypot(dcx - pcx, dcy - pcy) / max(1.0, diag * 0.45))
                sim = float(np.clip(np.dot(tsig, det_sigs[di]), 0.0, 1.0)) if (np.linalg.norm(tsig) > 0 and np.linalg.norm(det_sigs[di]) > 0) else 0.5
                cost[ti, di] = 0.45 * (1.0 - iou) + 0.35 * dist_norm + 0.20 * (1.0 - sim)
        return cost

    def _assign(self, cost: np.ndarray) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        n_t, n_d = cost.shape
        if n_t == 0 or n_d == 0:
            return [], list(range(n_t)), list(range(n_d))

        # Exact min-cost matching for small multi-face scenes (<= 6 tracks/dets)
        if n_t <= 6 and n_d <= 6:
            best_score = float("inf")
            best_pairs: list[tuple[int, int]] = []
            k = min(n_t, n_d)
            if n_t <= n_d:
                for perm in itertools.permutations(range(n_d), k):
                    pairs = [(ti, di) for ti, di in enumerate(perm) if cost[ti, di] < self.match_cost_threshold]
                    # Reward more valid matches, break ties by lower cost
                    score = -len(pairs) * 10.0 + sum(float(cost[ti, di]) for ti, di in pairs)
                    if score < best_score:
                        best_score = score
                        best_pairs = pairs
            else:
                for perm in itertools.permutations(range(n_t), k):
                    pairs = [(ti, di) for di, ti in enumerate(perm) if cost[ti, di] < self.match_cost_threshold]
                    score = -len(pairs) * 10.0 + sum(float(cost[ti, di]) for ti, di in pairs)
                    if score < best_score:
                        best_score = score
                        best_pairs = pairs
            matched_t = {t for t, _ in best_pairs}
            matched_d = {d for _, d in best_pairs}
            return best_pairs, [t for t in range(n_t) if t not in matched_t], [d for d in range(n_d) if d not in matched_d]

        # Greedy fallback for unusually crowded frames
        flat = sorted(
            ((float(cost[ti, di]), ti, di) for ti in range(n_t) for di in range(n_d) if cost[ti, di] < self.match_cost_threshold),
            key=lambda x: x[0],
        )
        used_t, used_d, pairs = set(), set(), []
        for _, ti, di in flat:
            if ti not in used_t and di not in used_d:
                used_t.add(ti)
                used_d.add(di)
                pairs.append((ti, di))
        return pairs, [t for t in range(n_t) if t not in used_t], [d for d in range(n_d) if d not in used_d]

    def update(
        self,
        detections: list[dict],
        frame_w: int,
        frame_h: int,
        now: float | None = None,
    ) -> tuple[list[TrackedFace], dict[int, int]]:
        """Update tracker with face detections.

        Each item in `detections` must contain:
          raw_bbox_xyxy, bbox_xyxy (square crop), crop_bgr, landmarks_px
        Returns:
          (active_tracks, det_idx_to_track_id)
        """
        ts = float(time.monotonic() if now is None else now)
        dt_sec = 0.033 if self._last_update_ts is None else float(np.clip(ts - self._last_update_ts, 0.005, 0.5))
        self._last_update_ts = ts
        dt_scale = dt_sec / 0.033
        self.expired_ids.clear()

        track_ids = list(self._tracks.keys())
        pred_boxes: dict[int, tuple[float, float, float, float]] = {}
        for tid in track_ids:
            pred_boxes[tid] = self._tracks[tid].kf.predict(dt_scale=dt_scale)

        det_boxes = [tuple(float(v) for v in d["raw_bbox_xyxy"]) for d in detections]
        det_sigs = [extract_face_signature(d.get("crop_bgr")) for d in detections]
        diag = math.hypot(frame_w, frame_h)

        cost = self._compute_cost_matrix(track_ids, pred_boxes, det_boxes, det_sigs, diag)
        matches, unm_t_idx, unm_d_idx = self._assign(cost)

        det_to_tid: dict[int, int] = {}

        # 1. Update matched tracks
        for ti, di in matches:
            tid = track_ids[ti]
            tr = self._tracks[tid]
            det = detections[di]
            det_to_tid[di] = tid

            est_box = tr.kf.update(det_boxes[di])
            old_cx = 0.5 * (tr.last_raw_box[0] + tr.last_raw_box[2])
            old_cy = 0.5 * (tr.last_raw_box[1] + tr.last_raw_box[3])
            new_cx = 0.5 * (est_box[0] + est_box[2])
            new_cy = 0.5 * (est_box[1] + est_box[3])

            inst_speed = math.hypot(new_cx - old_cx, new_cy - old_cy) / max(1e-3, dt_sec)
            tr.speed_px_s = 0.65 * tr.speed_px_s + 0.35 * inst_speed
            tr.last_raw_box = est_box
            tr.last_sq_box = tuple(int(v) for v in det["bbox_xyxy"])
            tr.last_seen_at = ts
            tr.age_frames += 1
            tr.hits += 1
            tr.missed_frames = 0
            tr.signature = 0.80 * tr.signature + 0.20 * det_sigs[di]
            snorm = float(np.linalg.norm(tr.signature))
            if snorm > 1e-6:
                tr.signature /= snorm
            tr.last_landmarks_px = det.get("landmarks_px")
            tr.last_crop_bgr = det.get("crop_bgr")
            tr.trajectory.append((int(round(new_cx)), int(round(new_cy))))

            yaw, pitch, roll, g0, g1 = estimate_head_pose(tr.last_landmarks_px, frame_w, frame_h)
            if not tr.pose_init:
                tr.yaw, tr.pitch, tr.roll = yaw, pitch, roll
                tr.pose_init = True
            else:
                a = self.pose_ema_alpha
                tr.yaw = a * tr.yaw + (1.0 - a) * yaw
                tr.pitch = a * tr.pitch + (1.0 - a) * pitch
                tr.roll = a * tr.roll + (1.0 - a) * roll
            tr.gaze_start, tr.gaze_end = g0, g1

        # 2. Coast unmatched tracks via Kalman prediction
        to_delete: list[int] = []
        for ti in unm_t_idx:
            tid = track_ids[ti]
            tr = self._tracks[tid]
            tr.missed_frames += 1
            tr.age_frames += 1
            if tr.missed_frames > self.max_missed:
                to_delete.append(tid)
                continue
            pbox = pred_boxes[tid]
            old_cx = 0.5 * (tr.last_raw_box[0] + tr.last_raw_box[2])
            old_cy = 0.5 * (tr.last_raw_box[1] + tr.last_raw_box[3])
            ncx = 0.5 * (pbox[0] + pbox[2])
            ncy = 0.5 * (pbox[1] + pbox[3])
            dx, dy = ncx - old_cx, ncy - old_cy
            tr.last_raw_box = pbox
            sx1, sy1, sx2, sy2 = tr.last_sq_box
            tr.last_sq_box = _clamp_box((sx1 + dx, sy1 + dy, sx2 + dx, sy2 + dy), frame_w, frame_h)
            tr.speed_px_s *= 0.85
            tr.trajectory.append((int(round(ncx)), int(round(ncy))))
            if tr.gaze_start is not None and tr.gaze_end is not None:
                tr.gaze_start = (int(round(tr.gaze_start[0] + dx)), int(round(tr.gaze_start[1] + dy)))
                tr.gaze_end = (int(round(tr.gaze_end[0] + dx)), int(round(tr.gaze_end[1] + dy)))

        for tid in to_delete:
            del self._tracks[tid]
            self.expired_ids.append(tid)
            if self.locked_id == tid:
                self.locked_id = None

        # 3. Create new tracks for unmatched detections
        for di in unm_d_idx:
            det = detections[di]
            tid = self._next_id
            self._next_id += 1
            self.total_tracks_seen += 1
            raw_b = det_boxes[di]
            sq_b = tuple(int(v) for v in det["bbox_xyxy"])
            tr = _InternalTrack(tid, raw_b, sq_b, det_sigs[di], ts, trajectory_len=self.trajectory_len)
            tr.last_landmarks_px = det.get("landmarks_px")
            tr.last_crop_bgr = det.get("crop_bgr")
            yaw, pitch, roll, g0, g1 = estimate_head_pose(tr.last_landmarks_px, frame_w, frame_h)
            tr.yaw, tr.pitch, tr.roll = yaw, pitch, roll
            tr.pose_init = True
            tr.gaze_start, tr.gaze_end = g0, g1
            self._tracks[tid] = tr
            det_to_tid[di] = tid

        # 4. Build sorted public TrackedFace list (locked first, then by ID)
        out: list[TrackedFace] = []
        for tid in sorted(self._tracks.keys(), key=lambda x: (0 if x == self.locked_id else 1, x)):
            tr = self._tracks[tid]
            rb = _clamp_box(tr.last_raw_box, frame_w, frame_h)
            cx = int(round(0.5 * (rb[0] + rb[2])))
            cy = int(round(0.5 * (rb[1] + rb[3])))
            vx, vy = tr.kf.get_velocity()
            out.append(
                TrackedFace(
                    track_id=tid,
                    bbox_xyxy=_clamp_box(tr.last_sq_box, frame_w, frame_h),
                    raw_bbox_xyxy=rb,
                    center_xy=(cx, cy),
                    velocity_xy=(vx, vy),
                    speed_px_s=tr.speed_px_s,
                    trajectory=list(tr.trajectory),
                    age_frames=tr.age_frames,
                    hits=tr.hits,
                    missed_frames=tr.missed_frames,
                    is_predicted=tr.missed_frames > 0,
                    is_locked=(tid == self.locked_id),
                    dwell_sec=max(0.0, ts - tr.created_at),
                    yaw=tr.yaw,
                    pitch=tr.pitch,
                    roll=tr.roll,
                    gaze_start=tr.gaze_start,
                    gaze_end=tr.gaze_end,
                    last_landmarks_px=tr.last_landmarks_px,
                    last_crop_bgr=tr.last_crop_bgr,
                )
            )
        return out, det_to_tid


class AutoFollowCamera:
    """Smooth digital PTZ (Center-Stage) crop viewport that tracks the target face."""

    def __init__(
        self,
        enabled: bool = False,
        zoom_level: float = 1.65,
        smoothness: float = 0.85,
        deadzone: float = 0.04,
    ) -> None:
        self.enabled = bool(enabled)
        self.zoom_level = float(zoom_level)
        self.smoothness = float(smoothness)
        self.deadzone = float(deadzone)
        self._cur_cx: float | None = None
        self._cur_cy: float | None = None
        self._cur_w: float | None = None
        self._cur_h: float | None = None
        self._last_target_ts: float | None = None
        self._viewport: tuple[int, int, int, int] = (0, 0, 1280, 720)

    def reset(self) -> None:
        self._cur_cx = None
        self._cur_cy = None
        self._cur_w = None
        self._cur_h = None
        self._last_target_ts = None

    def update(
        self,
        frame_w: int,
        frame_h: int,
        target: TrackedFace | None,
        now: float | None = None,
    ) -> tuple[int, int, int, int]:
        ts = float(time.monotonic() if now is None else now)
        if not self.enabled or frame_w <= 0 or frame_h <= 0:
            self._viewport = (0, 0, frame_w, frame_h)
            self._cur_cx = frame_w * 0.5
            self._cur_cy = frame_h * 0.5
            self._cur_w = float(frame_w)
            self._cur_h = float(frame_h)
            return self._viewport

        if self._cur_cx is None or self._cur_w is None:
            self._cur_cx = frame_w * 0.5
            self._cur_cy = frame_h * 0.5
            self._cur_w = float(frame_w)
            self._cur_h = float(frame_h)

        if target is not None:
            self._last_target_ts = ts
            zoom = float(np.clip(self.zoom_level, 1.15, 2.6))
            tgt_w = float(frame_w) / zoom
            tgt_h = float(frame_h) / zoom
            # Frame slightly lower than face center so shoulders & foreground hands remain visible
            face_h = target.raw_bbox_xyxy[3] - target.raw_bbox_xyxy[1]
            tgt_cx = float(target.center_xy[0])
            tgt_cy = float(target.center_xy[1]) + face_h * 0.14

            # Deadzone avoids micro-jitter when user sits still
            if abs(tgt_cx - self._cur_cx) < self.deadzone * frame_w:
                tgt_cx = self._cur_cx
            if abs(tgt_cy - self._cur_cy) < self.deadzone * frame_h:
                tgt_cy = self._cur_cy
        elif self._last_target_ts is not None and (ts - self._last_target_ts) <= 1.5:
            # Hold current framing briefly during transient loss
            tgt_cx, tgt_cy, tgt_w, tgt_h = self._cur_cx, self._cur_cy, self._cur_w, self._cur_h
        else:
            # Ease smoothly back to full frame
            tgt_cx, tgt_cy, tgt_w, tgt_h = frame_w * 0.5, frame_h * 0.5, float(frame_w), float(frame_h)

        alpha = float(np.clip(self.smoothness, 0.0, 0.96))
        self._cur_cx = alpha * self._cur_cx + (1.0 - alpha) * tgt_cx
        self._cur_cy = alpha * self._cur_cy + (1.0 - alpha) * tgt_cy
        self._cur_w = alpha * self._cur_w + (1.0 - alpha) * tgt_w
        self._cur_h = alpha * self._cur_h + (1.0 - alpha) * tgt_h

        vw = max(160.0, min(float(frame_w), self._cur_w))
        vh = max(120.0, min(float(frame_h), self._cur_h))
        x1 = max(0.0, min(float(frame_w) - vw, self._cur_cx - 0.5 * vw))
        y1 = max(0.0, min(float(frame_h) - vh, self._cur_cy - 0.5 * vh))
        self._viewport = (int(round(x1)), int(round(y1)), int(round(x1 + vw)), int(round(y1 + vh)))
        return self._viewport

    def frame_to_view(self, x: float, y: float) -> tuple[float, float]:
        x1, y1, _, _ = self._viewport
        return (x - x1, y - y1)

    def view_to_frame(self, vx: float, vy: float) -> tuple[float, float]:
        x1, y1, _, _ = self._viewport
        return (vx + x1, vy + y1)

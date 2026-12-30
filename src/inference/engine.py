"""Batched ONNXRuntime inference engine with Kalman Multi-Face Tracking, Head Pose, Grad-CAM & Auto-Follow."""

from __future__ import annotations

import src.common.env_setup  # noqa: F401

import csv
import json
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort

from src.common.config import (
    DEFAULT_CNN_WEIGHT,
    DEFAULT_CONF_THRESHOLD,
    DEFAULT_EMA_ALPHA,
    DEFAULT_LANDMARK_WEIGHT,
    EXPR_FC_WEIGHT_PATH,
    GESTURE_FC_WEIGHT_PATH,
    HOLD_COMMAND_SECONDS,
    IMAGENET_MEAN,
    IMAGENET_STD,
    IMG_SIZE,
    METADATA_PATH,
    ONNX_FACEHAND_PATH,
    ONNX_LANDMARK_PATH,
    REPORTS_DIR,
)
from src.common.labels import EXPRESSION_CLASSES, GESTURE_CLASSES, GESTURE_HOLD_COMMANDS
from src.inference.detector import DetectedFace, DetectedHand, FaceHandDetector
from src.inference.tracker import AutoFollowCamera, FaceTracker, TrackedFace


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits)
    e = np.exp(z)
    return (e / np.sum(e)).astype(np.float32)


def _compute_cam_overlay(crop_bgr: np.ndarray, spatial_chw: np.ndarray, fc_weight: np.ndarray, cls_idx: int) -> np.ndarray:
    """Compute exact CAM heatmap in <0.1 ms and blend over the BGR crop."""
    cam = np.tensordot(fc_weight[cls_idx], spatial_chw, axes=([0], [0]))  # [H, W]
    cam = np.maximum(cam, 0.0)
    mx = float(cam.max())
    if mx > 1e-6:
        cam = cam / mx
    heat = cv2.resize(cam.astype(np.float32), (crop_bgr.shape[1], crop_bgr.shape[0]), interpolation=cv2.INTER_CUBIC)
    heat_u8 = np.uint8(np.clip(heat * 255.0, 0, 255))
    color_bgr = cv2.applyColorMap(heat_u8, cv2.COLORMAP_TURBO)
    return cv2.addWeighted(crop_bgr, 0.56, color_bgr, 0.44, 0.0)


@dataclass
class FaceResult:
    track_id: int
    track: TrackedFace
    detection: DetectedFace | None
    probs: np.ndarray
    top_idx: int
    confidence: float
    cam_overlay_bgr: np.ndarray


@dataclass
class HandResult:
    detection: DetectedHand
    probs: np.ndarray
    cnn_probs: np.ndarray
    landmark_probs: np.ndarray
    top_idx: int
    confidence: float
    cam_overlay_bgr: np.ndarray


@dataclass
class HoldCommandState:
    gesture_key: str | None = None
    action: str | None = None
    description: str = ""
    progress: float = 0.0
    triggered_action: str | None = None
    triggered_label: str = ""


@dataclass
class FrameAnalysis:
    faces: list[FaceResult] = field(default_factory=list)
    hands: list[HandResult] = field(default_factory=list)
    detect_ms: float = 0.0
    track_ms: float = 0.0
    onnx_ms: float = 0.0
    total_ms: float = 0.0
    primary_track_id: int | None = None
    locked_track_id: int | None = None
    follow_viewport: tuple[int, int, int, int] = (0, 0, 1280, 720)
    total_tracks_seen: int = 0
    frame_shape: tuple[int, int] = (720, 1280)
    hold_state: HoldCommandState = field(default_factory=HoldCommandState)

    def get_primary_face(self) -> FaceResult | None:
        if not self.faces:
            return None
        if self.primary_track_id is not None:
            for fr in self.faces:
                if fr.track_id == self.primary_track_id:
                    return fr
        return self.faces[0]


class VisionEngine:
    """High-throughput batched ONNX + Kalman Multi-Face Tracking engine."""

    def __init__(self, max_faces: int = 4) -> None:
        self.metadata: dict[str, Any] = {}
        if METADATA_PATH.exists():
            self.metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))

        self.detector = FaceHandDetector(max_faces=max_faces)
        self.tracker = FaceTracker(max_missed=12)
        self.auto_follow = AutoFollowCamera(enabled=False, zoom_level=1.65, smoothness=0.85)

        so = ort.SessionOptions()
        so.intra_op_num_threads = 4
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        # Load via bytes buffer so non-ASCII/Chinese paths work reliably on Windows & Linux
        self.fh_sess = ort.InferenceSession(Path(ONNX_FACEHAND_PATH).read_bytes(), sess_options=so, providers=["CPUExecutionProvider"])
        self.lm_sess = ort.InferenceSession(Path(ONNX_LANDMARK_PATH).read_bytes(), sess_options=so, providers=["CPUExecutionProvider"])
        self.expr_fc_w = np.load(EXPR_FC_WEIGHT_PATH).astype(np.float32)
        self.gest_fc_w = np.load(GESTURE_FC_WEIGHT_PATH).astype(np.float32)

        self.mean = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(1, 1, 3)
        self.std = np.array(IMAGENET_STD, dtype=np.float32).reshape(1, 1, 3)

        # Runtime interactive knobs
        self.fusion_mode: str = "fused"  # "fused" | "cnn" | "landmark"
        self.cnn_weight: float = DEFAULT_CNN_WEIGHT
        self.landmark_weight: float = DEFAULT_LANDMARK_WEIGHT
        self.ema_alpha: float = DEFAULT_EMA_ALPHA
        self.conf_threshold: float = DEFAULT_CONF_THRESHOLD
        self.commands_enabled: bool = True

        # Track-bound temporal state (survives occlusion!)
        self._face_ema: dict[int, np.ndarray] = {}
        self._face_cam_cache: dict[int, np.ndarray] = {}
        self._hand_ema: dict[int, np.ndarray] = {}
        self._hold_key: str | None = None
        self._hold_start: float = 0.0
        self._last_trigger: float = 0.0

        # Session analytics
        self.session_start = time.time()
        self.total_frames = 0
        self.expr_counts: Counter[str] = Counter()
        self.gesture_counts: Counter[str] = Counter()
        self.events: list[dict[str, Any]] = []
        self.timeline: deque[dict[str, Any]] = deque(maxlen=400)

    def _preprocess_crop(self, crop_bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        if rgb.shape[0] != IMG_SIZE or rgb.shape[1] != IMG_SIZE:
            rgb = cv2.resize(rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
        x = (rgb.astype(np.float32) / 255.0 - self.mean) / self.std
        return np.transpose(x, (2, 0, 1)).astype(np.float32)

    def _smooth(self, cache: dict[int, np.ndarray], key: int, probs: np.ndarray) -> np.ndarray:
        alpha = float(np.clip(self.ema_alpha, 0.0, 0.90))
        if key not in cache or alpha <= 0.01:
            cache[key] = probs.copy()
        else:
            cache[key] = alpha * cache[key] + (1.0 - alpha) * probs
        return cache[key]

    def reset_temporal(self, reset_tracker: bool = True) -> None:
        self._face_ema.clear()
        self._face_cam_cache.clear()
        self._hand_ema.clear()
        self._hold_key = None
        self._hold_start = 0.0
        if reset_tracker:
            self.tracker.reset()
            self.auto_follow.reset()
            self.detector.reset_video_trackers()

    def analyze(
        self,
        frame_bgr: np.ndarray,
        update_stats: bool = True,
        use_video_mode: bool = False,
        is_mirrored: bool = False,
    ) -> FrameAnalysis:
        fh, fw = frame_bgr.shape[:2]
        t0 = time.perf_counter()
        det_faces, det_hands = self.detector.detect(
            frame_bgr,
            use_video_mode=use_video_mode,
            is_mirrored=is_mirrored,
        )
        t1 = time.perf_counter()

        # Multi-face Kalman tracking (handles occlusion coasting & persistent IDs)
        det_dicts = [
            {
                "raw_bbox_xyxy": f.raw_bbox_xyxy,
                "bbox_xyxy": f.bbox_xyxy,
                "crop_bgr": f.crop_bgr,
                "landmarks_px": f.landmarks_px,
            }
            for f in det_faces
        ]
        tracked_faces, det_to_tid = self.tracker.update(det_dicts, fw, fh)
        tid_to_det: dict[int, DetectedFace] = {tid: det_faces[di] for di, tid in det_to_tid.items()}

        # Drop EMA/CAM cache only for truly expired tracks
        for exp_id in self.tracker.expired_ids:
            self._face_ema.pop(exp_id, None)
            self._face_cam_cache.pop(exp_id, None)

        primary_tid = self.tracker.get_primary_track_id(tracked_faces)
        primary_track = next((tr for tr in tracked_faces if tr.track_id == primary_tid), None)
        follow_vp = self.auto_follow.update(fw, fh, primary_track)
        t2 = time.perf_counter()

        # Batched ONNX forward pass: ONE call for all visible faces + hands!
        n_faces = len(det_faces)
        n_hands = len(det_hands)
        expr_logits_all = expr_spatial_all = None
        gest_logits_all = gest_spatial_all = None
        lm_logits_all = None

        if n_faces + n_hands > 0:
            batch_list = [self._preprocess_crop(f.crop_bgr) for f in det_faces]
            batch_list.extend(self._preprocess_crop(hd.crop_bgr) for hd in det_hands)
            batch_arr = np.stack(batch_list, axis=0)
            expr_logits_all, gest_logits_all, expr_spatial_all, gest_spatial_all = self.fh_sess.run(None, {"image": batch_arr})

        if n_hands > 0:
            lm_batch = np.stack([hd.features_91 for hd in det_hands], axis=0).astype(np.float32)
            lm_logits_all = self.lm_sess.run(None, {"landmarks": lm_batch})[0]

        # Build FaceResults keyed strictly by track_id (coast cleanly during occlusion!)
        det_idx_by_tid = {tid: di for di, tid in det_to_tid.items()}
        face_results: list[FaceResult] = []
        for tr in tracked_faces:
            tid = tr.track_id
            if not tr.is_predicted and tid in det_idx_by_tid and expr_logits_all is not None:
                di = det_idx_by_tid[tid]
                raw_probs = _softmax(expr_logits_all[di])
                probs = self._smooth(self._face_ema, tid, raw_probs)
                top_idx = int(np.argmax(probs))
                cam_vis = _compute_cam_overlay(det_faces[di].crop_bgr, expr_spatial_all[di], self.expr_fc_w, top_idx)
                self._face_cam_cache[tid] = cam_vis
                det_obj: DetectedFace | None = tid_to_det.get(tid)
            else:
                # Occluded track: preserve previous smoothed probabilities & CAM preview!
                probs = self._face_ema.get(tid)
                if probs is None:
                    probs = np.full(len(EXPRESSION_CLASSES), 1.0 / len(EXPRESSION_CLASSES), dtype=np.float32)
                top_idx = int(np.argmax(probs))
                cam_vis = self._face_cam_cache.get(tid)
                if cam_vis is None:
                    cam_vis = tr.last_crop_bgr if tr.last_crop_bgr is not None else np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
                det_obj = None

            face_results.append(
                FaceResult(
                    track_id=tid,
                    track=tr,
                    detection=det_obj,
                    probs=probs,
                    top_idx=top_idx,
                    confidence=float(probs[top_idx]),
                    cam_overlay_bgr=cam_vis,
                )
            )

        # Build HandResults
        hand_results: list[HandResult] = []
        for slot, hand in enumerate(det_hands):
            cnn_probs = _softmax(gest_logits_all[n_faces + slot])
            lm_probs = _softmax(lm_logits_all[slot])

            if self.fusion_mode == "cnn":
                raw_probs = cnn_probs
            elif self.fusion_mode == "landmark":
                raw_probs = lm_probs
            else:
                w_sum = max(1e-6, self.cnn_weight + self.landmark_weight)
                raw_probs = (self.cnn_weight * cnn_probs + self.landmark_weight * lm_probs) / w_sum

            probs = self._smooth(self._hand_ema, slot, raw_probs)
            top_idx = int(np.argmax(probs))
            cam_vis = _compute_cam_overlay(hand.crop_bgr, gest_spatial_all[n_faces + slot], self.gest_fc_w, top_idx)
            hand_results.append(
                HandResult(
                    detection=hand,
                    probs=probs,
                    cnn_probs=cnn_probs,
                    landmark_probs=lm_probs,
                    top_idx=top_idx,
                    confidence=float(probs[top_idx]),
                    cam_overlay_bgr=cam_vis,
                )
            )
        for k in list(self._hand_ema.keys()):
            if k >= n_hands:
                del self._hand_ema[k]

        t3 = time.perf_counter()

        # Gesture hold-command state machine (tracks primary hand)
        hold = HoldCommandState()
        now = time.time()
        if self.commands_enabled and hand_results:
            h0 = hand_results[0]
            gkey = GESTURE_CLASSES[h0.top_idx].key
            if gkey in GESTURE_HOLD_COMMANDS and h0.confidence >= max(0.55, self.conf_threshold):
                action, desc = GESTURE_HOLD_COMMANDS[gkey]
                if self._hold_key != gkey:
                    self._hold_key = gkey
                    self._hold_start = now
                elapsed = now - self._hold_start
                hold.gesture_key = gkey
                hold.action = action
                hold.description = desc
                hold.progress = float(np.clip(elapsed / HOLD_COMMAND_SECONDS, 0.0, 1.0))
                if elapsed >= HOLD_COMMAND_SECONDS and (now - self._last_trigger) >= 2.2:
                    self._last_trigger = now
                    self._hold_start = now
                    hold.triggered_action = action
                    hold.triggered_label = desc
                    self.events.append(
                        {
                            "timestamp": datetime.now().isoformat(timespec="seconds"),
                            "type": "gesture_command",
                            "gesture": gkey,
                            "action": action,
                            "confidence": round(h0.confidence, 3),
                        }
                    )
            else:
                self._hold_key = None
        else:
            self._hold_key = None

        analysis = FrameAnalysis(
            faces=face_results,
            hands=hand_results,
            detect_ms=(t1 - t0) * 1000.0,
            track_ms=(t2 - t1) * 1000.0,
            onnx_ms=(t3 - t2) * 1000.0,
            total_ms=(t3 - t0) * 1000.0,
            primary_track_id=primary_tid,
            locked_track_id=self.tracker.locked_id,
            follow_viewport=follow_vp,
            total_tracks_seen=self.tracker.total_tracks_seen,
            frame_shape=(fh, fw),
            hold_state=hold,
        )

        if update_stats:
            self.total_frames += 1
            entry: dict[str, Any] = {
                "t": now - self.session_start,
                "expr_idx": -1,
                "expr_conf": 0.0,
                "gest_idx": -1,
                "gest_conf": 0.0,
                "track_id": primary_tid if primary_tid is not None else -1,
                "yaw": 0.0,
                "pitch": 0.0,
                "roll": 0.0,
            }
            pf = analysis.get_primary_face()
            if pf is not None and pf.confidence >= self.conf_threshold:
                ek = EXPRESSION_CLASSES[pf.top_idx].key
                self.expr_counts[ek] += 1
                entry["expr_idx"] = pf.top_idx
                entry["expr_conf"] = pf.confidence
                entry["yaw"] = round(pf.track.yaw, 1)
                entry["pitch"] = round(pf.track.pitch, 1)
                entry["roll"] = round(pf.track.roll, 1)
            if hand_results and hand_results[0].confidence >= self.conf_threshold:
                h0 = hand_results[0]
                gk = GESTURE_CLASSES[h0.top_idx].key
                self.gesture_counts[gk] += 1
                entry["gest_idx"] = h0.top_idx
                entry["gest_conf"] = h0.confidence
            self.timeline.append(entry)

        return analysis

    def export_session_report(self) -> tuple[Path, Path]:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        json_path = REPORTS_DIR / f"session_report_{ts}.json"
        csv_path = REPORTS_DIR / f"session_timeline_{ts}.csv"

        dom_expr = self.expr_counts.most_common(1)[0][0] if self.expr_counts else None
        dom_gest = self.gesture_counts.most_common(1)[0][0] if self.gesture_counts else None
        report = {
            "exported_at": datetime.now().isoformat(timespec="seconds"),
            "duration_sec": round(time.time() - self.session_start, 1),
            "total_frames_analyzed": self.total_frames,
            "total_unique_face_tracks": self.tracker.total_tracks_seen,
            "locked_track_id": self.tracker.locked_id,
            "dominant_expression": dom_expr,
            "dominant_gesture": dom_gest,
            "expression_frame_counts": dict(self.expr_counts),
            "gesture_frame_counts": dict(self.gesture_counts),
            "triggered_events": self.events,
            "settings": {
                "fusion_mode": self.fusion_mode,
                "cnn_weight": self.cnn_weight,
                "landmark_weight": self.landmark_weight,
                "ema_alpha": self.ema_alpha,
                "conf_threshold": self.conf_threshold,
                "auto_follow": self.auto_follow.enabled,
                "auto_follow_zoom": self.auto_follow.zoom_level,
            },
        }
        json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

        with csv_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["t", "track_id", "expr_idx", "expr_conf", "gest_idx", "gest_conf", "yaw", "pitch", "roll"])
            w.writeheader()
            for item in self.timeline:
                w.writerow(item)
        return json_path, csv_path

    def close(self) -> None:
        self.detector.close()

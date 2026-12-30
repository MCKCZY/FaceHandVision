"""Deterministic 91-D normalized hand landmark feature extractor.

Shared verbatim between offline dataset preparation (`prepare_datasets.py`)
and real-time camera inference (`engine.py`) to guarantee zero train/serve skew.

Feature layout (91 floats):
  - [0:63]  : 21 landmarks (x, y, z) translated to wrist (lm[0]), scaled by palm
              size ||lm[9] - lm[0]||, mirrored on X if Left hand so both hands share
              a canonical Right-hand coordinate frame.
  - [63:78] : 15 pairwise normalized distances:
                * 5 fingertip-to-wrist distances (tips 4, 8, 12, 16, 20 to 0)
                * 5 fingertip-to-middle-MCP distances (tips to 9)
                * 5 adjacent/thumb-index fingertip distances ((4,8),(8,12),(12,16),(16,20),(4,20))
  - [78:90] : 12 joint curl / abduction cosines:
                * 10 finger joint bend cosines (2 per finger)
                * 2 thumb spread cosines relative to index/palm vectors
  - [90]    : Handedness indicator (+1.0 Right, -1.0 Left)
"""

from __future__ import annotations

import numpy as np

FINGERTIPS = (4, 8, 12, 16, 20)
ADJ_TIP_PAIRS = ((4, 8), (8, 12), (12, 16), (16, 20), (4, 20))
CURL_TRIPLETS = (
    (1, 2, 3),
    (2, 3, 4),      # thumb
    (5, 6, 7),
    (6, 7, 8),      # index
    (9, 10, 11),
    (10, 11, 12),   # middle
    (13, 14, 15),
    (14, 15, 16),   # ring
    (17, 18, 19),
    (18, 19, 20),   # pinky
)


def _cosine(v1: np.ndarray, v2: np.ndarray, eps: float = 1e-6) -> float:
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < eps or n2 < eps:
        return 0.0
    return float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))


def extract_hand_features(landmarks_xyz: np.ndarray, handedness: str | float = "Right") -> np.ndarray:
    """Convert (21, 3) hand landmarks to a normalized 91-D float32 feature vector."""
    pts = np.asarray(landmarks_xyz, dtype=np.float32)
    if pts.shape != (21, 3):
        raise ValueError(f"Expected landmarks shape (21, 3), got {pts.shape}")

    if isinstance(handedness, str):
        is_left = handedness.strip().lower().startswith("l")
        hand_sign = -1.0 if is_left else 1.0
    else:
        hand_sign = float(-1.0 if handedness < 0 else 1.0)
        is_left = hand_sign < 0

    # Translate origin to wrist (0)
    wrist = pts[0].copy()
    rel = pts - wrist

    # Scale by palm size (wrist to middle MCP, fallback to max norm)
    scale = float(np.linalg.norm(rel[9]))
    if scale < 1e-5:
        scale = float(np.max(np.linalg.norm(rel, axis=1)))
    if scale < 1e-5:
        scale = 1.0
    norm = rel / scale

    # Canonicalize Left hand onto Right hand frame by flipping X
    if is_left:
        norm = norm.copy()
        norm[:, 0] = -norm[:, 0]

    coords_63 = norm.reshape(-1)  # (63,)

    # 15 pairwise distances
    dists = []
    for tip in FINGERTIPS:
        dists.append(float(np.linalg.norm(norm[tip] - norm[0])))
    for tip in FINGERTIPS:
        dists.append(float(np.linalg.norm(norm[tip] - norm[9])))
    for a, b in ADJ_TIP_PAIRS:
        dists.append(float(np.linalg.norm(norm[a] - norm[b])))
    dists_15 = np.asarray(dists, dtype=np.float32)

    # 12 joint curl & spread cosines
    curls = []
    for a, b, c in CURL_TRIPLETS:
        curls.append(_cosine(norm[a] - norm[b], norm[c] - norm[b]))
    # Thumb abduction relative to palm axis and index MCP
    curls.append(_cosine(norm[4] - norm[1], norm[5] - norm[0]))
    curls.append(_cosine(norm[4] - norm[2], norm[8] - norm[5]))
    curls_12 = np.asarray(curls, dtype=np.float32)

    feat = np.concatenate([coords_63, dists_15, curls_12, np.array([hand_sign], dtype=np.float32)], axis=0)
    assert feat.shape == (91,), f"Unexpected feature dim {feat.shape}"
    return feat.astype(np.float32)


def mirror_hand_landmarks(landmarks_xyz: np.ndarray, handedness: str | float) -> tuple[np.ndarray, float]:
    """Horizontally flip raw normalized [0,1] image-space landmarks and swap handedness."""
    pts = np.asarray(landmarks_xyz, dtype=np.float32).copy()
    pts[:, 0] = 1.0 - pts[:, 0]
    if isinstance(handedness, str):
        new_sign = 1.0 if handedness.strip().lower().startswith("l") else -1.0
    else:
        new_sign = 1.0 if handedness < 0 else -1.0
    return pts, new_sign

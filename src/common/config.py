"""Central path and hyperparameter configuration for FaceHandVision."""

from __future__ import annotations

from src.common.env_setup import BUNDLE_ROOT, IS_FROZEN, OUTPUT_ROOT, PROJECT_ROOT

# Input & model geometry
IMG_SIZE = 160
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
LANDMARK_DIM = 91

# Training defaults (calibrated automatically at runtime to ~1.5h total)
DEFAULT_TARGET_TRAIN_MINUTES = 85.0
DEFAULT_BATCH_SIZE = 64
BACKBONE_NAME = "efficientnet_b0"
SPATIAL_PROJ_DIM = 384
LABEL_SMOOTHING = 0.08
MIXUP_ALPHA = 0.20
EMA_DECAY = 0.995
SEED = 42

# Dataset caps
FER2013_MAX_PER_CLASS = 1500
HAGRID_MAX_PER_CANONICAL_CLASS = 2200
HAND_CROP_MARGIN = 0.25
FACE_CROP_MARGIN = 0.15

# Inference fusion & smoothing defaults
DEFAULT_CNN_WEIGHT = 0.55
DEFAULT_LANDMARK_WEIGHT = 0.45
DEFAULT_EMA_ALPHA = 0.45
DEFAULT_CONF_THRESHOLD = 0.35
HOLD_COMMAND_SECONDS = 1.2

# Paths (dev vs frozen bundle aware)
DOCS_DIR = PROJECT_ROOT / "docs"
LITERATURE_DIR = DOCS_DIR / "literature"
DOC_FIGURES_DIR = DOCS_DIR / "figures"

DATA_DIR = BUNDLE_ROOT / "data"
ASSETS_DIR = DATA_DIR / "assets"
MEDIAPIPE_MODELS_DIR = ASSETS_DIR / "models"
FACE_TASK_PATH = MEDIAPIPE_MODELS_DIR / "face_landmarker.task"
HAND_TASK_PATH = MEDIAPIPE_MODELS_DIR / "hand_landmarker.task"
CJK_FONT_PATH = ASSETS_DIR / "fonts" / "NotoSansCJKSC-Medium.otf"

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
EXPR_PROCESSED_DIR = PROCESSED_DATA_DIR / "expressions"
GESTURE_PROCESSED_DIR = PROCESSED_DATA_DIR / "gestures"

MODELS_DIR = BUNDLE_ROOT / "models"
CHECKPOINTS_DIR = PROJECT_ROOT / "models" / "checkpoints"
EXPORTED_DIR = MODELS_DIR / "exported"
TRAINING_RUNS_DIR = MODELS_DIR / "training_runs"

ONNX_FACEHAND_PATH = EXPORTED_DIR / "facehand_multitask.onnx"
ONNX_LANDMARK_PATH = EXPORTED_DIR / "gesture_landmark_mlp.onnx"
EXPR_FC_WEIGHT_PATH = EXPORTED_DIR / "expr_fc_weight.npy"
GESTURE_FC_WEIGHT_PATH = EXPORTED_DIR / "gesture_fc_weight.npy"
METADATA_PATH = EXPORTED_DIR / "metadata.json"

SNAPSHOTS_DIR = OUTPUT_ROOT / "snapshots"
REPORTS_DIR = OUTPUT_ROOT / "reports"
VERIFICATION_DIR = OUTPUT_ROOT / "verification"

# Ensure mutable output dirs exist in dev mode
if not IS_FROZEN:
    for d in (
        LITERATURE_DIR,
        DOC_FIGURES_DIR,
        MEDIAPIPE_MODELS_DIR,
        CJK_FONT_PATH.parent,
        RAW_DATA_DIR,
        EXPR_PROCESSED_DIR / "images",
        GESTURE_PROCESSED_DIR / "images",
        CHECKPOINTS_DIR,
        EXPORTED_DIR,
        TRAINING_RUNS_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)

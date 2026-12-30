"""Canonical class definitions for Facial Expressions (7) and Hand Gestures (13)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ClassSpec:
    idx: int
    key: str
    zh: str
    en: str
    emoji: str
    color_hex: str
    valence: str = ""  # used for expressions (positive/negative/neutral)


EXPRESSION_CLASSES: tuple[ClassSpec, ...] = (
    ClassSpec(0, "angry", "愤怒", "Angry", "😠", "#ef4444", "消极情绪"),
    ClassSpec(1, "disgust", "厌恶", "Disgust", "🤢", "#84cc16", "消极情绪"),
    ClassSpec(2, "fear", "恐惧", "Fear", "😨", "#a855f7", "消极情绪"),
    ClassSpec(3, "happy", "开心", "Happy", "😊", "#22c55e", "积极情绪"),
    ClassSpec(4, "sad", "悲伤", "Sad", "😢", "#3b82f6", "消极情绪"),
    ClassSpec(5, "surprise", "惊讶", "Surprise", "😲", "#f59e0b", "唤醒/中性"),
    ClassSpec(6, "neutral", "平静", "Neutral", "😐", "#94a3b8", "中性情绪"),
)

GESTURE_CLASSES: tuple[ClassSpec, ...] = (
    ClassSpec(0, "fist", "握拳", "Fist", "✊", "#ef4444"),
    ClassSpec(1, "palm", "张掌/停止", "Palm / Stop", "🖐️", "#06b6d4"),
    ClassSpec(2, "peace", "比耶/剪刀手", "Peace / Victory", "✌️", "#22c55e"),
    ClassSpec(3, "like", "点赞", "Thumbs Up", "👍", "#10b981"),
    ClassSpec(4, "dislike", "倒赞", "Thumbs Down", "👎", "#f97316"),
    ClassSpec(5, "ok", "OK手势", "OK Sign", "👌", "#eab308"),
    ClassSpec(6, "one", "数字一", "One", "☝️", "#38bdf8"),
    ClassSpec(7, "three", "数字三", "Three", "🤟", "#a855f7"),
    ClassSpec(8, "four", "数字四", "Four", "🖖", "#ec4899"),
    ClassSpec(9, "rock", "摇滚", "Rock", "🤘", "#f43f5e"),
    ClassSpec(10, "call", "打电话", "Call Me", "🤙", "#14b8a6"),
    ClassSpec(11, "mute", "嘘/静音", "Mute", "🤫", "#8b5cf6"),
    ClassSpec(12, "no_gesture", "自然手/无手势", "No Gesture", "🤚", "#64748b"),
)

NUM_EXPRESSION_CLASSES = len(EXPRESSION_CLASSES)
NUM_GESTURE_CLASSES = len(GESTURE_CLASSES)

EXPR_KEYS = [c.key for c in EXPRESSION_CLASSES]
EXPR_ZH = [c.zh for c in EXPRESSION_CLASSES]
GESTURE_KEYS = [c.key for c in GESTURE_CLASSES]
GESTURE_ZH = [c.zh for c in GESTURE_CLASSES]

# Official RAF-DB 1..7 label IDs -> canonical 0..6
# RAF-DB: 1=Surprise, 2=Fear, 3=Disgust, 4=Happiness, 5=Sadness, 6=Anger, 7=Neutral
RAFDB_TO_CANONICAL: dict[int, int] = {
    1: 5,  # surprise
    2: 2,  # fear
    3: 1,  # disgust
    4: 3,  # happy
    5: 4,  # sad
    6: 0,  # angry
    7: 6,  # neutral
}

# FER2013 ClassLabel: ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
FER2013_NAME_TO_CANONICAL: dict[str, int] = {
    "angry": 0,
    "disgust": 1,
    "fear": 2,
    "happy": 3,
    "sad": 4,
    "surprise": 5,
    "neutral": 6,
}

# HaGRID 18+1 class names -> 13 canonical classes
HAGRID_TO_CANONICAL: dict[str, int] = {
    "fist": 0,
    "palm": 1,
    "stop": 1,
    "stop_inverted": 1,
    "peace": 2,
    "peace_inverted": 2,
    "two_up": 2,
    "two_up_inverted": 2,
    "like": 3,
    "dislike": 4,
    "ok": 5,
    "one": 6,
    "three": 7,
    "three2": 7,
    "four": 8,
    "rock": 9,
    "call": 10,
    "mute": 11,
    "no_gesture": 12,
}

# Interactive hold-command mappings (key -> action description)
GESTURE_HOLD_COMMANDS: dict[str, tuple[str, str]] = {
    "peace": ("snapshot", "比耶 1.2s → 自动抓拍截图"),
    "ok": ("toggle_gradcam", "OK 1.2s → 切换 Grad-CAM 热力图"),
    "palm": ("toggle_pause", "张掌 1.2s → 暂停 / 恢复分析"),
    "like": ("cheer", "点赞 1.2s → 记录精彩时刻标记"),
}


def hex_to_bgr(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return (b, g, r)

"""Comprehensive held-out evaluation, fusion analysis, plots, and Grad-CAM gallery."""

from __future__ import annotations

import src.common.env_setup  # noqa: F401

import csv
import json
from pathlib import Path
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader

from src.common.config import (
    BACKBONE_NAME,
    CHECKPOINTS_DIR,
    CJK_FONT_PATH,
    DEFAULT_CNN_WEIGHT,
    DEFAULT_LANDMARK_WEIGHT,
    EXPR_PROCESSED_DIR,
    GESTURE_PROCESSED_DIR,
    IMG_SIZE,
    LANDMARK_DIM,
    TRAINING_RUNS_DIR,
)
from src.common.labels import EXPRESSION_CLASSES, GESTURE_CLASSES, NUM_EXPRESSION_CLASSES, NUM_GESTURE_CLASSES
from src.training.dataset import CSVVisionDataset, build_transforms
from src.training.model import FaceHandNet, GestureLandmarkMLP, compute_exact_cam, count_parameters


def _setup_cjk_font() -> font_manager.FontProperties:
    for path in (CJK_FONT_PATH, Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc")):
        if Path(path).exists():
            font_manager.fontManager.addfont(str(path))
            fp = font_manager.FontProperties(fname=str(path))
            plt.rcParams["font.family"] = fp.get_name()
            plt.rcParams["axes.unicode_minus"] = False
            return fp
    return font_manager.FontProperties()


@torch.no_grad()
def predict_probs_cnn(model: FaceHandNet, loader: DataLoader, task: str) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs_list, y_list = [], []
    for x, y, _ in loader:
        logits = model.forward_expr(x) if task == "expr" else model.forward_gesture(x)
        probs_list.append(F.softmax(logits, dim=1).numpy())
        y_list.append(y.numpy())
    return np.concatenate(probs_list, axis=0), np.concatenate(y_list, axis=0)


def plot_training_curves(fp: font_manager.FontProperties) -> None:
    log_path = TRAINING_RUNS_DIR / "training_log.csv"
    if not log_path.exists():
        return
    rows = list(csv.DictReader(log_path.open("r", encoding="utf-8")))
    ep = [int(r["epoch"]) for r in rows]
    tr_e = [float(r["train_expr_loss"]) for r in rows]
    va_e = [float(r["val_expr_loss"]) for r in rows]
    tr_g = [float(r["train_gest_loss"]) for r in rows]
    va_g = [float(r["val_gest_loss"]) for r in rows]
    acc_e = [float(r["val_expr_acc"]) * 100 for r in rows]
    f1_e = [float(r["val_expr_f1"]) * 100 for r in rows]
    acc_g = [float(r["val_gest_acc"]) * 100 for r in rows]
    f1_g = [float(r["val_gest_f1"]) * 100 for r in rows]
    lrs = [float(r["lr"]) for r in rows]
    mins = [float(r["elapsed_min"]) for r in rows]

    plt.style.use("dark_background")
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), dpi=160)
    fig.patch.set_facecolor("#0f172a")
    for ax in axes.flat:
        ax.set_facecolor("#1e293b")
        ax.grid(True, linestyle="--", alpha=0.25, color="#94a3b8")

    fig.suptitle(f"FaceHandNet 多任务训练收敛曲线 (总耗时 {mins[-1]:.1f} 分钟, 共 {ep[-1]} Epochs)", fontproperties=fp, fontsize=16, fontweight="bold", color="#f8fafc", y=0.97)

    axes[0, 0].plot(ep, tr_e, label="表情 Train Loss", color="#38bdf8", lw=2)
    axes[0, 0].plot(ep, va_e, label="表情 Val Loss", color="#0ea5e9", ls="--", lw=2)
    axes[0, 0].plot(ep, tr_g, label="手势 Train Loss", color="#f59e0b", lw=2)
    axes[0, 0].plot(ep, va_g, label="手势 Val Loss", color="#fbbf24", ls="--", lw=2)
    axes[0, 0].set_title("训练与验证损失 (Loss)", fontproperties=fp, fontsize=12)
    axes[0, 0].set_xlabel("Epoch", fontproperties=fp)
    axes[0, 0].legend(prop=fp, fontsize=9)

    axes[0, 1].plot(ep, acc_e, label="Accuracy", color="#22c55e", lw=2.2, marker="o", ms=3)
    axes[0, 1].plot(ep, f1_e, label="Macro-F1", color="#a855f7", lw=2.2, marker="s", ms=3)
    axes[0, 1].set_title("RAF-DB 人脸表情验证集指标 (%)", fontproperties=fp, fontsize=12)
    axes[0, 1].set_xlabel("Epoch", fontproperties=fp)
    axes[0, 1].set_ylabel("%")
    axes[0, 1].legend(prop=fp, fontsize=9)

    axes[1, 0].plot(ep, acc_g, label="Accuracy", color="#06b6d4", lw=2.2, marker="o", ms=3)
    axes[1, 0].plot(ep, f1_g, label="Macro-F1", color="#ec4899", lw=2.2, marker="s", ms=3)
    axes[1, 0].set_title("HaGRID-30k 手势验证集指标 (%)", fontproperties=fp, fontsize=12)
    axes[1, 0].set_xlabel("Epoch", fontproperties=fp)
    axes[1, 0].set_ylabel("%")
    axes[1, 0].legend(prop=fp, fontsize=9)

    ax_lr = axes[1, 1]
    ax_lr.plot(mins, lrs, color="#f97316", lw=2.2)
    ax_lr.set_title("学习率调度 (vs 实际训练时间)", fontproperties=fp, fontsize=12)
    ax_lr.set_xlabel("累计耗时 (分钟)", fontproperties=fp)
    ax_lr.set_ylabel("Learning Rate", fontproperties=fp)
    ax_lr.set_yscale("log")

    plt.tight_layout(rect=[0, 0.01, 1, 0.94])
    out = TRAINING_RUNS_DIR / "training_curves.png"
    fig.savefig(out, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved {out}")


def plot_confusion_matrices(y_expr_true, y_expr_pred, y_gest_true, y_gest_pred, fp: font_manager.FontProperties) -> None:
    plt.style.use("dark_background")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 7.6), dpi=160, gridspec_kw={"width_ratios": [1.0, 1.38]})
    fig.patch.set_facecolor("#0f172a")

    def draw_cm(ax, yt, yp, labels_zh, title, cmap):
        cm = confusion_matrix(yt, yp, normalize="true")
        im = ax.imshow(cm, cmap=cmap, vmin=0.0, vmax=1.0)
        n = len(labels_zh)
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels(labels_zh, rotation=38, ha="right", fontproperties=fp, fontsize=9, color="#e2e8f0")
        ax.set_yticklabels(labels_zh, fontproperties=fp, fontsize=9, color="#e2e8f0")
        for i in range(n):
            for j in range(n):
                val = cm[i, j]
                if val >= 0.01:
                    color = "#f8fafc" if val > 0.45 else "#1e293b"
                    ax.text(j, i, f"{val*100:.0f}", ha="center", va="center", color=color, fontsize=8.0 if n > 10 else 9.5, fontweight="bold" if i == j else "normal")
        ax.set_title(title, fontproperties=fp, fontsize=13, color="#f8fafc", pad=12)
        ax.set_xlabel("预测类别", fontproperties=fp, color="#cbd5e1")
        ax.set_ylabel("真实类别", fontproperties=fp, color="#cbd5e1")
        fig.colorbar(im, ax=ax, fraction=0.042, pad=0.03)

    e_acc = (y_expr_true == y_expr_pred).mean() * 100
    g_acc = (y_gest_true == y_gest_pred).mean() * 100
    draw_cm(ax1, y_expr_true, y_expr_pred, [c.zh for c in EXPRESSION_CLASSES], f"RAF-DB 表情测试集混淆矩阵 (Acc={e_acc:.2f}%)", "Blues")
    draw_cm(ax2, y_gest_true, y_gest_pred, [c.zh for c in GESTURE_CLASSES], f"HaGRID 手势测试集混淆矩阵 (Acc={g_acc:.2f}%)", "Purples")

    plt.tight_layout()
    out = TRAINING_RUNS_DIR / "confusion_matrices.png"
    fig.savefig(out, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved {out}")


@torch.no_grad()
def plot_gradcam_gallery(model: FaceHandNet, expr_ds: CSVVisionDataset, gest_ds: CSVVisionDataset, fp: font_manager.FontProperties) -> None:
    model.eval()
    plt.style.use("dark_background")
    fig, axes = plt.subplots(4, 4, figsize=(13, 13.5), dpi=150)
    fig.patch.set_facecolor("#0f172a")
    fig.suptitle("测试集实时 Grad-CAM (精确空间激活图) 可视化样例", fontproperties=fp, fontsize=16, fontweight="bold", color="#f8fafc", y=0.975)

    tf = build_transforms("val")

    def overlay_cam(rgb_np: np.ndarray, cam_hw: np.ndarray) -> np.ndarray:
        heat = cv2.resize(cam_hw, (rgb_np.shape[1], rgb_np.shape[0]), interpolation=cv2.INTER_CUBIC)
        heat_u8 = np.uint8(np.clip(heat * 255.0, 0, 255))
        color_bgr = cv2.applyColorMap(heat_u8, cv2.COLORMAP_TURBO)
        color_rgb = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB)
        return np.uint8(np.clip(0.58 * rgb_np + 0.42 * color_rgb, 0, 255))

    rng = np.random.default_rng(42)
    expr_idxs = rng.choice(len(expr_ds), size=8, replace=False)
    gest_idxs = rng.choice(len(gest_ds), size=8, replace=False)

    for k, idx in enumerate(expr_idxs):
        rel, lbl, _ = expr_ds.items[int(idx)]
        pil = Image.open(EXPR_PROCESSED_DIR / rel).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
        rgb = np.array(pil)
        x = tf(pil).unsqueeze(0)
        logits, spatial = model.forward_expr(x, return_spatial=True)
        probs = F.softmax(logits, dim=1)[0]
        pred = int(probs.argmax().item())
        cam = compute_exact_cam(spatial, model.expr_fc.weight, torch.tensor([pred]))[0].numpy()
        vis = overlay_cam(rgb, cam)
        ax = axes[k // 4, k % 4]
        ax.imshow(vis)
        ax.axis("off")
        ok = "√" if pred == lbl else "×"
        ax.set_title(
            f"{ok} 预测:{EXPRESSION_CLASSES[pred].zh} ({probs[pred]*100:.0f}%)\n真实:{EXPRESSION_CLASSES[lbl].zh}",
            fontproperties=fp, fontsize=9.5, color="#86efac" if pred == lbl else "#fca5a5",
        )

    for k, idx in enumerate(gest_idxs):
        rel, lbl, _ = gest_ds.items[int(idx)]
        pil = Image.open(GESTURE_PROCESSED_DIR / rel).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
        rgb = np.array(pil)
        x = tf(pil).unsqueeze(0)
        logits, spatial = model.forward_gesture(x, return_spatial=True)
        probs = F.softmax(logits, dim=1)[0]
        pred = int(probs.argmax().item())
        cam = compute_exact_cam(spatial, model.gesture_fc.weight, torch.tensor([pred]))[0].numpy()
        vis = overlay_cam(rgb, cam)
        ax = axes[2 + k // 4, k % 4]
        ax.imshow(vis)
        ax.axis("off")
        ok = "√" if pred == lbl else "×"
        ax.set_title(
            f"{ok} 预测:{GESTURE_CLASSES[pred].zh} ({probs[pred]*100:.0f}%)\n真实:{GESTURE_CLASSES[lbl].zh}",
            fontproperties=fp, fontsize=9.5, color="#86efac" if pred == lbl else "#fca5a5",
        )

    plt.tight_layout(rect=[0, 0.01, 1, 0.945])
    out = TRAINING_RUNS_DIR / "gradcam_gallery.png"
    fig.savefig(out, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved {out}")


def main() -> None:
    torch.set_num_threads(8)
    fp = _setup_cjk_font()

    # Load FaceHandNet
    fh_ckpt = torch.load(CHECKPOINTS_DIR / "best_facehand.pt", map_location="cpu", weights_only=False)
    model = FaceHandNet(backbone_name=BACKBONE_NAME, pretrained=False)
    model.load_state_dict(fh_ckpt["state_dict"])
    model.eval()

    # Load Landmark MLP
    mlp_ckpt = torch.load(CHECKPOINTS_DIR / "best_landmark_mlp.pt", map_location="cpu", weights_only=False)
    mlp = GestureLandmarkMLP(in_dim=LANDMARK_DIM, hidden_dim=256, num_classes=NUM_GESTURE_CLASSES)
    mlp.load_state_dict(mlp_ckpt["state_dict"])
    mlp.eval()

    expr_test_ds = CSVVisionDataset(EXPR_PROCESSED_DIR, EXPR_PROCESSED_DIR / "test.csv", build_transforms("test"))
    gest_test_ds = CSVVisionDataset(GESTURE_PROCESSED_DIR, GESTURE_PROCESSED_DIR / "test.csv", build_transforms("test"))
    expr_loader = DataLoader(expr_test_ds, batch_size=128, shuffle=False, num_workers=0)
    gest_loader = DataLoader(gest_test_ds, batch_size=128, shuffle=False, num_workers=0)

    print("=== Evaluating FaceHandNet on held-out test sets ===")
    expr_probs, expr_y = predict_probs_cnn(model, expr_loader, "expr")
    expr_pred = expr_probs.argmax(axis=1)
    expr_acc = float((expr_pred == expr_y).mean())
    expr_f1 = float(f1_score(expr_y, expr_pred, average="macro", zero_division=0))
    print(f"RAF-DB Test (n={len(expr_y)}): Acc={expr_acc*100:.2f}%, Macro-F1={expr_f1*100:.2f}%")

    gest_probs_cnn, gest_y = predict_probs_cnn(model, gest_loader, "gesture")
    gest_pred_cnn = gest_probs_cnn.argmax(axis=1)
    gest_acc_cnn = float((gest_pred_cnn == gest_y).mean())
    gest_f1_cnn = float(f1_score(gest_y, gest_pred_cnn, average="macro", zero_division=0))
    print(f"HaGRID Test CNN-only (n={len(gest_y)}): Acc={gest_acc_cnn*100:.2f}%, Macro-F1={gest_f1_cnn*100:.2f}%")

    # Landmark-only & CNN+Landmark fusion evaluation on matched test indices
    lm_data = np.load(GESTURE_PROCESSED_DIR / "landmarks_test.npz")
    lm_indices = lm_data["indices"]
    lm_feats = torch.from_numpy(lm_data["features"].astype(np.float32))
    lm_y = lm_data["labels"]
    with torch.no_grad():
        lm_probs = F.softmax(mlp(lm_feats), dim=1).numpy()
    lm_pred = lm_probs.argmax(axis=1)
    lm_acc = float((lm_pred == lm_y).mean())
    lm_f1 = float(f1_score(lm_y, lm_pred, average="macro", zero_division=0))
    print(f"HaGRID Test Landmark-MLP (detected n={len(lm_y)}/{len(gest_y)}): Acc={lm_acc*100:.2f}%, Macro-F1={lm_f1*100:.2f}%")

    # Fuse on the full test set (fallback to CNN-only when no landmark detected)
    fused_probs = gest_probs_cnn.copy()
    fused_probs[lm_indices] = (
        DEFAULT_CNN_WEIGHT * gest_probs_cnn[lm_indices] + DEFAULT_LANDMARK_WEIGHT * lm_probs
    )
    fused_pred = fused_probs.argmax(axis=1)
    fused_acc = float((fused_pred == gest_y).mean())
    fused_f1 = float(f1_score(gest_y, fused_pred, average="macro", zero_division=0))
    print(f"HaGRID Test FUSED ({DEFAULT_CNN_WEIGHT:.2f} CNN + {DEFAULT_LANDMARK_WEIGHT:.2f} MLP): Acc={fused_acc*100:.2f}%, Macro-F1={fused_f1*100:.2f}%")

    # Per-class reports
    expr_report = classification_report(
        expr_y, expr_pred, target_names=[c.key for c in EXPRESSION_CLASSES], output_dict=True, zero_division=0
    )
    gest_report = classification_report(
        gest_y, fused_pred, target_names=[c.key for c in GESTURE_CLASSES], output_dict=True, zero_division=0
    )

    timing_path = TRAINING_RUNS_DIR / "timing_report.json"
    timing = json.loads(timing_path.read_text(encoding="utf-8")) if timing_path.exists() else {}

    summary = {
        "backbone": BACKBONE_NAME,
        "facehand_params": count_parameters(model),
        "landmark_mlp_params": count_parameters(mlp),
        "best_epoch": int(fh_ckpt.get("epoch", 0)),
        "training_duration_min": timing.get("total_duration_min"),
        "expression_test": {
            "dataset": "RAF-DB official test",
            "n_samples": int(len(expr_y)),
            "accuracy": round(expr_acc, 4),
            "macro_f1": round(expr_f1, 4),
            "per_class_f1": {c.key: round(expr_report[c.key]["f1-score"], 4) for c in EXPRESSION_CLASSES},
        },
        "gesture_test": {
            "dataset": "HaGRID-30k user-disjoint test",
            "n_samples": int(len(gest_y)),
            "cnn_only_accuracy": round(gest_acc_cnn, 4),
            "cnn_only_macro_f1": round(gest_f1_cnn, 4),
            "landmark_detected_samples": int(len(lm_y)),
            "landmark_only_accuracy": round(lm_acc, 4),
            "landmark_only_macro_f1": round(lm_f1, 4),
            "fusion_weights": {"cnn": DEFAULT_CNN_WEIGHT, "landmark": DEFAULT_LANDMARK_WEIGHT},
            "fused_accuracy": round(fused_acc, 4),
            "fused_macro_f1": round(fused_f1, 4),
            "fusion_gain_pp": round((fused_acc - gest_acc_cnn) * 100.0, 2),
            "per_class_f1": {c.key: round(gest_report[c.key]["f1-score"], 4) for c in GESTURE_CLASSES},
        },
    }
    out_json = TRAINING_RUNS_DIR / "metrics_summary.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved metrics summary -> {out_json}")

    # Plots
    plot_training_curves(fp)
    plot_confusion_matrices(expr_y, expr_pred, gest_y, fused_pred, fp)
    plot_gradcam_gallery(model, expr_test_ds, gest_test_ds, fp)
    print("=== DONE: evaluate.py ===")


if __name__ == "__main__":
    main()

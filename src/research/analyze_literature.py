"""Generate literature overview charts and system architecture diagram."""

from __future__ import annotations

import src.common.env_setup  # noqa: F401 - pin caches inside project

import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager, patches
import numpy as np

from src.common.config import CJK_FONT_PATH, DOC_FIGURES_DIR, LITERATURE_DIR


def _setup_cjk_font() -> font_manager.FontProperties:
    candidates = [
        CJK_FONT_PATH,
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc",
        "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
    ]
    for path in candidates:
        from pathlib import Path
        p = Path(path)
        if p.exists():
            font_manager.fontManager.addfont(str(p))
            fp = font_manager.FontProperties(fname=str(p))
            plt.rcParams["font.family"] = fp.get_name()
            plt.rcParams["axes.unicode_minus"] = False
            return fp
    return font_manager.FontProperties()


def plot_literature_overview(stats: dict, fp: font_manager.FontProperties) -> None:
    plt.style.use("dark_background")
    fig, axes = plt.subplots(2, 2, figsize=(16, 11), dpi=160)
    fig.patch.set_facecolor("#0f172a")
    for ax in axes.flat:
        ax.set_facecolor("#1e293b")
        for spine in ax.spines.values():
            spine.set_color("#334155")

    fig.suptitle(
        f"FaceHandVision 文献与开源生态全景分析 (去重有效资料共 {stats['total_unique']} 项)",
        fontproperties=fp,
        fontsize=18,
        fontweight="bold",
        color="#f8fafc",
        y=0.97,
    )

    # Panel 1: Source breakdown donut
    ax1 = axes[0, 0]
    src_items = sorted(stats["source_counts"].items(), key=lambda x: -x[1])
    src_labels = [f"{k}\n({v})" for k, v in src_items]
    src_vals = [v for _, v in src_items]
    colors_src = ["#38bdf8", "#a855f7", "#22c55e", "#f59e0b"]
    wedges, texts, autotexts = ax1.pie(
        src_vals,
        labels=src_labels,
        autopct="%1.1f%%",
        startangle=135,
        colors=colors_src[: len(src_vals)],
        pctdistance=0.76,
        wedgeprops={"width": 0.44, "edgecolor": "#0f172a", "linewidth": 2},
        textprops={"color": "#e2e8f0", "fontproperties": fp, "fontsize": 10},
    )
    for t in autotexts:
        t.set_color("#0f172a")
        t.set_fontweight("bold")
    ax1.text(0, 0, f"{stats['total_unique']}\n总计", ha="center", va="center", color="#f8fafc", fontproperties=fp, fontsize=14, fontweight="bold")
    ax1.set_title("1. 资料来源构成分布", fontproperties=fp, fontsize=13, color="#f1f5f9", pad=12)

    # Panel 2: Theme counts horizontal bar
    ax2 = axes[0, 1]
    theme_labels_zh = stats["theme_labels_zh"]
    theme_items = sorted(stats["theme_counts"].items(), key=lambda x: x[1])
    t_names = [theme_labels_zh.get(k, k) for k, _ in theme_items]
    t_vals = [v for _, v in theme_items]
    bar_colors = ["#64748b", "#f59e0b", "#ec4899", "#22c55e", "#a855f7", "#38bdf8"]
    bars = ax2.barh(t_names, t_vals, color=bar_colors[: len(t_vals)], height=0.62, edgecolor="#0f172a")
    for b, v in zip(bars, t_vals):
        ax2.text(v + max(t_vals) * 0.02, b.get_y() + b.get_height() / 2, str(v), va="center", color="#f8fafc", fontsize=10, fontweight="bold")
    ax2.set_xlim(0, max(t_vals) * 1.18)
    ax2.set_yticks(range(len(t_names)))
    ax2.set_yticklabels(t_names, fontproperties=fp, fontsize=10, color="#e2e8f0")
    ax2.grid(axis="x", linestyle="--", alpha=0.25, color="#94a3b8")
    ax2.set_title("2. 六大研究主题覆盖分布", fontproperties=fp, fontsize=13, color="#f1f5f9", pad=12)

    # Panel 3: Year trend
    ax3 = axes[1, 0]
    years = sorted(int(y) for y in stats["year_counts"].keys())
    y_vals = [stats["year_counts"][str(y)] for y in years]
    ax3.fill_between(years, y_vals, color="#38bdf8", alpha=0.22)
    ax3.plot(years, y_vals, color="#38bdf8", marker="o", linewidth=2.5, markersize=6)
    for y, v in zip(years, y_vals):
        if v >= max(y_vals) * 0.08:
            ax3.text(y, v + max(y_vals) * 0.035, str(v), ha="center", color="#e2e8f0", fontsize=9)
    ax3.set_xticks(years)
    ax3.set_xticklabels([str(y) for y in years], rotation=35, fontsize=9, color="#cbd5e1")
    ax3.set_ylim(0, max(y_vals) * 1.22)
    ax3.grid(True, linestyle="--", alpha=0.25, color="#94a3b8")
    ax3.set_title("3. 资料发表/活跃年份分布", fontproperties=fp, fontsize=13, color="#f1f5f9", pad=12)
    ax3.set_ylabel("资料数量", fontproperties=fp, color="#cbd5e1")

    # Panel 4: Top 12 GitHub repos by stars
    ax4 = axes[1, 1]
    top_gh = stats["top_github"][:12][::-1]
    gh_names = [x["title"] if len(x["title"]) <= 28 else x["title"][:25] + "..." for x in top_gh]
    gh_stars = [x["stars"] for x in top_gh]
    bars4 = ax4.barh(gh_names, gh_stars, color="#a855f7", height=0.68, alpha=0.9)
    for b, v in zip(bars4, gh_stars):
        ax4.text(v + max(gh_stars) * 0.015, b.get_y() + b.get_height() / 2, f"{v:,}", va="center", color="#f8fafc", fontsize=8.5)
    ax4.set_xlim(0, max(gh_stars) * 1.22)
    ax4.tick_params(axis="y", labelsize=8.5, colors="#e2e8f0")
    ax4.grid(axis="x", linestyle="--", alpha=0.25, color="#94a3b8")
    ax4.set_title("4. 高星标 GitHub 代表开源项目 (Top 12)", fontproperties=fp, fontsize=13, color="#f1f5f9", pad=12)
    ax4.set_xlabel("GitHub Stars", fontproperties=fp, color="#cbd5e1")

    plt.tight_layout(rect=[0, 0.01, 1, 0.93])
    out = DOC_FIGURES_DIR / "literature_overview.png"
    fig.savefig(out, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved {out}")


def plot_system_architecture(fp: font_manager.FontProperties) -> None:
    fig, ax = plt.subplots(figsize=(16, 7.8), dpi=160)
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#0f172a")
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 7.8)
    ax.axis("off")

    ax.text(8.0, 7.3, "FaceHandVision 实时人脸表情与手势多任务视觉系统架构", ha="center", va="center",
            fontproperties=fp, fontsize=17, fontweight="bold", color="#f8fafc")
    ax.text(8.0, 6.85, "MediaPipe 检测对齐  +  共享 EfficientNet-B0 双头 CNN  +  91-D 几何关键点融合 MLP  +  零反传实时 Grad-CAM  +  ONNX / PySide6 封装",
            ha="center", va="center", fontproperties=fp, fontsize=10.5, color="#94a3b8")

    def box(x, y, w, h, title, body, edge="#38bdf8", fill="#1e293b"):
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.18",
            linewidth=2.0, edgecolor=edge, facecolor=fill,
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.32, title, ha="center", va="center",
                fontproperties=fp, fontsize=11, fontweight="bold", color="#f8fafc")
        ax.text(x + w / 2, y + (h - 0.45) / 2, body, ha="center", va="center",
                fontproperties=fp, fontsize=8.8, color="#cbd5e1", linespacing=1.45)

    def arrow(x1, y1, x2, y2, color="#64748b", label="", lx=None, ly=None):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.28,head_length=0.45", lw=2.0, color=color))
        if label:
            tx = (x1 + x2) / 2 if lx is None else lx
            ty = (y1 + y2) / 2 + 0.18 if ly is None else ly
            ax.text(tx, ty, label, ha="center", va="bottom",
                    fontproperties=fp, fontsize=8, color=color,
                    bbox=dict(boxstyle="round,pad=0.12", facecolor="#0f172a", edgecolor="none", alpha=0.85))

    # Column 1: Input
    box(0.4, 2.55, 2.0, 2.3, "实时输入源", "USB/内置摄像头\n/dev/video0\n\n或本地图片 / 视频\n自适应镜像与帧率", edge="#38bdf8")

    # Column 2: MediaPipe Detectors
    box(3.0, 4.15, 2.6, 1.9, "FaceLandmarker", "MediaPipe Tasks API\n478 人脸关键点网格\n方形 ROI 裁剪 (+15%)", edge="#22c55e")
    box(3.0, 1.25, 2.6, 2.05, "HandLandmarker", "MediaPipe Tasks API\n21 3D 手部关键点\n方形 ROI 裁剪 (+25%)\n91-D 归一化几何特征", edge="#f59e0b")

    # Column 3: Models
    box(6.25, 2.95, 3.15, 3.1, "FaceHandNet (ONNX)", "共享骨干: EfficientNet-B0\n输入: 160×160×3 RGB\n↓ 特征图 [B, 1280, 5, 5]\n\n表情头: 1×1 Conv(384)→GAP→FC(7)\n手势头: 1×1 Conv(384)→GAP→FC(13)\n输出 Logits + Spatial CAM 特征", edge="#a855f7", fill="#1e1b4b")
    box(6.25, 0.95, 3.15, 1.5, "GestureLandmarkMLP", "输入: 91-D 几何/角度/距离\n3× Residual MLP (256→128)\n输出: 13 类手势概率 (<0.3 ms)", edge="#ec4899", fill="#3b0764")

    # Column 4: Post-processing & XAI
    box(10.05, 4.15, 2.55, 1.9, "实时 Grad-CAM", "线性 FC 权重直接加权\n5×5 空间特征图 + ReLU\n双三次上采样热力图\n耗时 < 0.1 ms (免反传)", edge="#f97316")
    box(10.05, 1.25, 2.55, 2.25, "多模态融合与滤波", "CNN + Landmark 加权融合\n(0.55 / 0.45 可调)\nEMA 时序平滑消抖\n手势长按状态机 (1.2s)", edge="#14b8a6")

    # Column 5: GUI & Packaging
    box(13.2, 1.75, 2.4, 3.8, "PySide6 桌面应用", "深色工作台 UI\n\n• 实时视频与骨架叠加\n• 7表情+13手势概率条\n• ROI 热力图对比预览\n• 20s 趋势曲线与统计\n• 交互手势指令触发\n• 报告导出 & 模型看板\n\nPyInstaller 独立封装", edge="#38bdf8", fill="#0c4a6e")

    # Bottom bar: Training & datasets
    box(0.4, 0.18, 15.2, 0.52, "", "数据与训练底座:  RAF-DB (实拍表情, 官方测试集独立留出)  +  FER2013 (训练集均衡增强)  +  HaGRID-30k (用户级互斥划分, 13类手势)  |  本机 CPU 校准训练 ≈ 1.5h", edge="#475569", fill="#0f172a")

    arrow(2.48, 4.05, 2.92, 4.9, "#22c55e")
    arrow(2.48, 3.25, 2.92, 2.3, "#f59e0b")
    arrow(5.68, 5.05, 6.17, 4.85, "#22c55e", "Face")
    arrow(5.68, 2.75, 6.17, 3.65, "#f59e0b", "Hand", lx=5.82, ly=3.32)
    arrow(5.68, 1.75, 6.17, 1.7, "#ec4899", "91-D")
    arrow(9.48, 4.95, 9.97, 5.05, "#f97316", "CAM")
    arrow(9.48, 3.65, 9.97, 2.75, "#a855f7", "Logits", lx=9.82, ly=3.32)
    arrow(9.48, 1.7, 9.97, 1.85, "#ec4899", "Logits")
    arrow(12.68, 4.95, 13.12, 4.35, "#f97316")
    arrow(12.68, 2.55, 13.12, 3.0, "#14b8a6")

    out = DOC_FIGURES_DIR / "system_architecture.png"
    fig.savefig(out, dpi=160, facecolor=fig.get_facecolor(), bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)
    print(f"Saved {out}")


def main() -> None:
    fp = _setup_cjk_font()
    stats_path = LITERATURE_DIR / "literature_stats.json"
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    DOC_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot_literature_overview(stats, fp)
    plot_system_architecture(fp)


if __name__ == "__main__":
    main()

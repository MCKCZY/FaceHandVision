"""Hardware-calibrated ~1.5-hour multi-task training pipeline for FaceHandVision.

Trains:
  1. FaceHandNet (shared EfficientNet-B0 + dual SE+CAM heads) on RAF-DB+FER2013
     expressions and HaGRID-30k user-disjoint hand gestures using an interleaved
     multi-task schedule with auto-calibrated epoch count targeting ~86 minutes.
  2. GestureLandmarkMLP (residual MLP on 91-D normalized MediaPipe hand landmarks),
     ~3-4 minutes.

All checkpoints, CSV logs, and timing reports are written under `models/`.
"""

from __future__ import annotations

import src.common.env_setup  # noqa: F401 - pin caches inside project

import argparse
import copy
import csv
import json
import math
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from src.common.config import (
    BACKBONE_NAME,
    CHECKPOINTS_DIR,
    DEFAULT_BATCH_SIZE,
    DEFAULT_TARGET_TRAIN_MINUTES,
    EMA_DECAY,
    EXPR_PROCESSED_DIR,
    GESTURE_PROCESSED_DIR,
    IMG_SIZE,
    LABEL_SMOOTHING,
    LANDMARK_DIM,
    MIXUP_ALPHA,
    SEED,
    TRAINING_RUNS_DIR,
)
from src.common.labels import NUM_EXPRESSION_CLASSES, NUM_GESTURE_CLASSES
from src.training.dataset import CSVVisionDataset, LandmarkDataset, build_transforms, compute_class_weights
from src.training.model import FaceHandNet, GestureLandmarkMLP, count_parameters


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = EMA_DECAY) -> None:
        self.ema = copy.deepcopy(model).eval()
        self.decay = decay
        for p in self.ema.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(self.decay).add_(msd[k].detach(), alpha=1.0 - self.decay)
            else:
                v.copy_(msd[k])


def apply_mixup(x: torch.Tensor, y: torch.Tensor, alpha: float = MIXUP_ALPHA):
    if alpha <= 0.0:
        return x, y, y, 1.0
    lam = float(np.random.beta(alpha, alpha))
    lam = max(lam, 1.0 - lam)
    perm = torch.randperm(x.size(0), device=x.device)
    mixed_x = lam * x + (1.0 - lam) * x[perm]
    return mixed_x, y, y[perm], lam


def weighted_ce_loss(
    logits: torch.Tensor,
    y_a: torch.Tensor,
    y_b: torch.Tensor,
    lam: float,
    sample_weights: torch.Tensor,
    class_weights: torch.Tensor,
    label_smoothing: float,
) -> torch.Tensor:
    loss_a = F.cross_entropy(logits, y_a, weight=class_weights, label_smoothing=label_smoothing, reduction="none")
    if lam >= 0.9999:
        loss_vec = loss_a
    else:
        loss_b = F.cross_entropy(logits, y_b, weight=class_weights, label_smoothing=label_smoothing, reduction="none")
        loss_vec = lam * loss_a + (1.0 - lam) * loss_b
    return (loss_vec * sample_weights).sum() / sample_weights.sum().clamp(min=1e-6)


@torch.no_grad()
def evaluate_task(
    model: nn.Module,
    loader: DataLoader,
    task: str,
    use_bf16: bool = False,
) -> dict[str, float]:
    model.eval()
    all_preds: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []
    total_loss = 0.0
    total_n = 0
    for imgs, targets, _weights in loader:
        with torch.amp.autocast("cpu", dtype=torch.bfloat16, enabled=use_bf16):
            logits = model.forward_expr(imgs) if task == "expr" else model.forward_gesture(imgs)
            loss = F.cross_entropy(logits.float(), targets, reduction="sum")
        total_loss += float(loss.item())
        total_n += int(targets.size(0))
        all_preds.append(logits.float().argmax(dim=1).numpy())
        all_targets.append(targets.numpy())
    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_targets)
    acc = float((y_pred == y_true).mean())
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    return {"loss": total_loss / max(1, total_n), "acc": acc, "macro_f1": macro_f1}


def benchmark_cpu_config(batch_size: int = DEFAULT_BATCH_SIZE) -> dict[str, Any]:
    """Benchmark thread counts and FP32 vs BF16 autocast on actual FaceHandNet steps."""
    print("\n=== Benchmarking CPU throughput for FaceHandNet ===")
    model = FaceHandNet(pretrained=False)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    x = torch.randn(batch_size, 3, IMG_SIZE, IMG_SIZE)
    y_e = torch.randint(0, NUM_EXPRESSION_CLASSES, (batch_size,))
    y_g = torch.randint(0, NUM_GESTURE_CLASSES, (batch_size,))

    candidates = [
        (8, False),
        (12, False),
        (16, False),
        (8, True),
        (16, True),
    ]
    best = None
    bench_results = []
    for threads, use_bf16 in candidates:
        torch.set_num_threads(threads)
        # Warmup 2 steps
        try:
            for _ in range(2):
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cpu", dtype=torch.bfloat16, enabled=use_bf16):
                    le = model.forward_expr(x)
                    lg = model.forward_gesture(x)
                    loss = F.cross_entropy(le.float(), y_e) + F.cross_entropy(lg.float(), y_g)
                if not math.isfinite(float(loss.item())):
                    raise ValueError("Non-finite loss")
                loss.backward()
                opt.step()
            t0 = time.perf_counter()
            n_iters = 6
            for _ in range(n_iters):
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cpu", dtype=torch.bfloat16, enabled=use_bf16):
                    le = model.forward_expr(x)
                    lg = model.forward_gesture(x)
                    loss = F.cross_entropy(le.float(), y_e) + F.cross_entropy(lg.float(), y_g)
                loss.backward()
                opt.step()
            sec_per_pair_step = (time.perf_counter() - t0) / n_iters
            # Guard: avoid picking bf16 if speedup < 10% over fp32
            rec = {"threads": threads, "use_bf16": use_bf16, "sec_per_pair_step": round(sec_per_pair_step, 4)}
            bench_results.append(rec)
            print(f"  threads={threads:2d} bf16={str(use_bf16):5s} -> {sec_per_pair_step:.3f} s/pair_step")
        except Exception as exc:
            print(f"  threads={threads:2d} bf16={str(use_bf16):5s} -> FAILED ({exc})")

    if not bench_results:
        return {"threads": 8, "use_bf16": False, "sec_per_pair_step": 1.5, "all": []}

    fastest_fp32 = min([r for r in bench_results if not r["use_bf16"]], key=lambda r: r["sec_per_pair_step"])
    fastest_any = min(bench_results, key=lambda r: r["sec_per_pair_step"])
    if fastest_any["use_bf16"] and fastest_any["sec_per_pair_step"] < fastest_fp32["sec_per_pair_step"] * 0.90:
        best = fastest_any
    else:
        best = fastest_fp32
    best["all"] = bench_results
    print(f"Selected CPU config: threads={best['threads']}, use_bf16={best['use_bf16']} ({best['sec_per_pair_step']:.3f} s/pair_step)")
    return best


def cosine_lr(step: int, total_steps: int, lr_start: float, lr_end: float) -> float:
    if total_steps <= 1:
        return lr_end
    progress = min(1.0, max(0.0, step / float(total_steps - 1)))
    return lr_end + 0.5 * (lr_start - lr_end) * (1.0 + math.cos(math.pi * progress))


def train_facehand(
    target_minutes: float,
    batch_size: int,
    *,
    resume: bool = False,
    prior_elapsed_min: float | None = None,
    threads_override: int | None = None,
    bf16_override: bool = False,
) -> dict[str, Any]:
    start_wall = time.time()
    start_iso = datetime.now(timezone.utc).isoformat()
    if threads_override is not None:
        bench = {
            "threads": int(threads_override),
            "use_bf16": bool(bf16_override),
            "sec_per_pair_step": 1.454,
            "skipped_benchmark": True,
        }
        print(f"\n=== Skipping CPU benchmark (override: threads={bench['threads']}, use_bf16={bench['use_bf16']}) ===")
    else:
        bench = benchmark_cpu_config(batch_size=batch_size)
    torch.set_num_threads(int(bench["threads"]))
    use_bf16 = bool(bench["use_bf16"])

    # Load datasets
    expr_train_ds = CSVVisionDataset(EXPR_PROCESSED_DIR, EXPR_PROCESSED_DIR / "train.csv", build_transforms("train", polish=False))
    expr_train_polish_ds = CSVVisionDataset(EXPR_PROCESSED_DIR, EXPR_PROCESSED_DIR / "train.csv", build_transforms("train", polish=True))
    expr_val_ds = CSVVisionDataset(EXPR_PROCESSED_DIR, EXPR_PROCESSED_DIR / "val.csv", build_transforms("val"))

    gest_train_ds = CSVVisionDataset(GESTURE_PROCESSED_DIR, GESTURE_PROCESSED_DIR / "train.csv", build_transforms("train", polish=False))
    gest_train_polish_ds = CSVVisionDataset(GESTURE_PROCESSED_DIR, GESTURE_PROCESSED_DIR / "train.csv", build_transforms("train", polish=True))
    gest_val_ds = CSVVisionDataset(GESTURE_PROCESSED_DIR, GESTURE_PROCESSED_DIR / "val.csv", build_transforms("val"))

    expr_cls_w = compute_class_weights(expr_train_ds.get_labels(), NUM_EXPRESSION_CLASSES, clamp_range=(0.65, 2.3))
    gest_cls_w = compute_class_weights(gest_train_ds.get_labels(), NUM_GESTURE_CLASSES, clamp_range=(0.75, 1.8))

    # Use num_workers=0 to avoid AF_UNIX socket path length limit on long UTF-8 project paths
    # (160x160 JPEG decode on NVMe is <2% of a CPU forward+backward step).
    dl_kwargs: dict[str, Any] = {"num_workers": 0}
    expr_train_loader = DataLoader(expr_train_ds, batch_size=batch_size, shuffle=True, drop_last=True, **dl_kwargs)
    expr_polish_loader = DataLoader(expr_train_polish_ds, batch_size=batch_size, shuffle=True, drop_last=True, **dl_kwargs)
    expr_val_loader = DataLoader(expr_val_ds, batch_size=batch_size * 2, shuffle=False, **dl_kwargs)

    gest_train_loader = DataLoader(gest_train_ds, batch_size=batch_size, shuffle=True, drop_last=True, **dl_kwargs)
    gest_polish_loader = DataLoader(gest_train_polish_ds, batch_size=batch_size, shuffle=True, drop_last=True, **dl_kwargs)
    gest_val_loader = DataLoader(gest_val_ds, batch_size=batch_size * 2, shuffle=False, **dl_kwargs)

    pair_steps_per_epoch = max(len(expr_train_loader), len(gest_train_loader))
    est_val_sec = max(12.0, (len(expr_val_ds) + len(gest_val_ds)) / 220.0)
    est_epoch_sec = pair_steps_per_epoch * float(bench["sec_per_pair_step"]) * 1.08 + est_val_sec
    target_sec = target_minutes * 60.0

    log_path = TRAINING_RUNS_DIR / "training_log.csv"
    log_fields = [
        "epoch", "stage", "lr", "train_expr_loss", "train_gest_loss",
        "val_expr_loss", "val_expr_acc", "val_expr_f1",
        "val_gest_loss", "val_gest_acc", "val_gest_f1",
        "combined_score", "used_ema", "epoch_sec", "elapsed_min",
    ]

    model = FaceHandNet(backbone_name=BACKBONE_NAME, pretrained=not resume)
    n_params = count_parameters(model)
    print(f"FaceHandNet total params: {n_params:,}")

    start_epoch = 0
    best_score = -1.0
    best_metrics: dict[str, Any] = {}
    prior_min = 0.0
    epoch_durations: list[float] = []

    last_ckpt_path = CHECKPOINTS_DIR / "last_facehand.pt"
    best_ckpt_path = CHECKPOINTS_DIR / "best_facehand.pt"
    if resume and last_ckpt_path.exists():
        last_ckpt = torch.load(last_ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(last_ckpt["state_dict"])
        start_epoch = int(last_ckpt.get("epoch", 0))
        if best_ckpt_path.exists():
            best_ckpt = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)
            best_score = float(best_ckpt.get("combined_score", -1.0))
            best_metrics = {
                "epoch": int(best_ckpt.get("epoch", start_epoch)),
                "combined_score": best_score,
                "val_expr": best_ckpt.get("val_expr", {}),
                "val_gest": best_ckpt.get("val_gest", {}),
                "used_ema": False,
            }
        if prior_elapsed_min is not None:
            prior_min = float(prior_elapsed_min)
        elif log_path.exists():
            prev_rows = list(csv.DictReader(log_path.open("r", encoding="utf-8")))
            if prev_rows:
                prior_min = float(prev_rows[-1].get("elapsed_min", 0.0))
                for pr in prev_rows:
                    if pr.get("epoch_sec"):
                        epoch_durations.append(float(pr["epoch_sec"]))
        # Target cumulative ~86 min => remaining budget after prior_min
        remaining_sec = max(600.0, target_sec - prior_min * 60.0)
        total_epochs = int(np.clip(start_epoch + round(remaining_sec / est_epoch_sec), start_epoch + 6, 65))
        # Ensure clean 3-stage split when resuming from Stage 1
        stage1_epochs = 2
        stage3_epochs = 2
        stage2_epochs = max(5, total_epochs - stage1_epochs - stage3_epochs)
        total_epochs = stage1_epochs + stage2_epochs + stage3_epochs
        print(
            f"=== RESUMING from epoch {start_epoch} (prior_elapsed={prior_min:.2f}m, best_score={best_score:.4f}) ==="
        )
    else:
        total_epochs = int(np.clip(round(target_sec / est_epoch_sec), 14, 65))
        stage1_epochs = max(2, int(round(0.12 * total_epochs)))
        stage2_epochs = max(6, int(round(0.68 * total_epochs)))
        stage3_epochs = max(2, total_epochs - stage1_epochs - stage2_epochs)
        total_epochs = stage1_epochs + stage2_epochs + stage3_epochs
        with log_path.open("w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=log_fields).writeheader()

    print(
        f"\n=== Training Plan (Target cumulative {target_minutes:.1f} min) ===\n"
        f"  Datasets: expr_train={len(expr_train_ds)}, expr_val={len(expr_val_ds)}, "
        f"gest_train={len(gest_train_ds)}, gest_val={len(gest_val_ds)}\n"
        f"  pair_steps/epoch={pair_steps_per_epoch}, est_epoch_sec={est_epoch_sec:.1f}s\n"
        f"  start_epoch={start_epoch}, total_epochs={total_epochs} (Stage1={stage1_epochs}, Stage2={stage2_epochs}, Stage3={stage3_epochs})\n"
        f"  use_bf16={use_bf16}, threads={bench['threads']}, batch_size={batch_size}"
    )

    model.set_backbone_trainable("stage1_warmup" if start_epoch < stage1_epochs else "full")
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=1.5e-3 if start_epoch < stage1_epochs else 4.2e-4,
        weight_decay=1e-2,
    )
    ema: ModelEMA | None = None
    if start_epoch >= stage1_epochs:
        ema = ModelEMA(model, decay=EMA_DECAY)

    guarded = False
    epoch = start_epoch

    stage2_end = stage1_epochs + stage2_epochs
    stage3_start_lr = 5.5e-5
    stage2_start_lr = 4.2e-4
    stage2_end_lr = 5.5e-5
    stage3_end_lr = 2.0e-6

    while epoch < total_epochs:
        epoch += 1
        ep_t0 = time.time()

        # Stage transitions
        if epoch <= stage1_epochs:
            stage = "stage1_warmup"
            lr = cosine_lr(epoch - 1, stage1_epochs, 1.5e-3, 6.0e-4)
            use_mixup = False
            e_loader, g_loader = expr_train_loader, gest_train_loader
        elif epoch <= stage2_end:
            stage = "stage2_full"
            if epoch == stage1_epochs + 1:
                print("\n--- Entering Stage 2: Full backbone fine-tuning + Mixup + EMA ---")
                model.set_backbone_trainable("full")
                ema = ModelEMA(model, decay=EMA_DECAY)
                optimizer = torch.optim.AdamW(
                    [
                        {"params": model.backbone.parameters(), "lr": stage2_start_lr},
                        {"params": model.expr_adapter.parameters(), "lr": stage2_start_lr * 1.6},
                        {"params": model.expr_fc.parameters(), "lr": stage2_start_lr * 1.6},
                        {"params": model.gesture_adapter.parameters(), "lr": stage2_start_lr * 1.6},
                        {"params": model.gesture_fc.parameters(), "lr": stage2_start_lr * 1.6},
                    ],
                    weight_decay=2e-2,
                )
            lr = cosine_lr(epoch - stage1_epochs - 1, max(1, stage2_end - stage1_epochs), stage2_start_lr, stage2_end_lr)
            use_mixup = True
            e_loader, g_loader = expr_train_loader, gest_train_loader
        else:
            stage = "stage3_polish"
            if epoch == stage2_end + 1:
                print("\n--- Entering Stage 3: Clean low-aug polish (no Mixup) ---")
                if ema is not None:
                    # Keep gentle EMA tracking
                    ema.decay = 0.992
            lr = cosine_lr(epoch - stage2_end - 1, max(1, total_epochs - stage2_end), stage3_start_lr, stage3_end_lr)
            use_mixup = False
            e_loader, g_loader = expr_polish_loader, gest_polish_loader

        for i, pg in enumerate(optimizer.param_groups):
            pg["lr"] = lr if i == 0 else lr * (1.6 if stage == "stage2_full" else 1.2)

        model.train()
        e_iter = iter(e_loader)
        g_iter = iter(g_loader)
        sum_e_loss = 0.0
        sum_g_loss = 0.0

        for step in range(pair_steps_per_epoch):
            try:
                ex, ey, ew = next(e_iter)
            except StopIteration:
                e_iter = iter(e_loader)
                ex, ey, ew = next(e_iter)
            try:
                gx, gy, gw = next(g_iter)
            except StopIteration:
                g_iter = iter(g_loader)
                gx, gy, gw = next(g_iter)

            if use_mixup:
                ex, ey_a, ey_b, e_lam = apply_mixup(ex, ey, MIXUP_ALPHA)
                gx, gy_a, gy_b, g_lam = apply_mixup(gx, gy, MIXUP_ALPHA)
            else:
                ey_a, ey_b, e_lam = ey, ey, 1.0
                gy_a, gy_b, g_lam = gy, gy, 1.0

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cpu", dtype=torch.bfloat16, enabled=use_bf16):
                e_logits = model.forward_expr(ex)
                e_loss = weighted_ce_loss(e_logits.float(), ey_a, ey_b, e_lam, ew, expr_cls_w, LABEL_SMOOTHING)
                g_logits = model.forward_gesture(gx)
                g_loss = weighted_ce_loss(g_logits.float(), gy_a, gy_b, g_lam, gw, gest_cls_w, LABEL_SMOOTHING)
                total_loss = 1.15 * e_loss + 1.00 * g_loss

            total_loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=3.0)
            optimizer.step()
            if ema is not None:
                ema.update(model)

            sum_e_loss += float(e_loss.item())
            sum_g_loss += float(g_loss.item())

        avg_e_loss = sum_e_loss / pair_steps_per_epoch
        avg_g_loss = sum_g_loss / pair_steps_per_epoch

        # Evaluate raw model and EMA (if active); pick better checkpoint candidate
        raw_ev = evaluate_task(model, expr_val_loader, "expr", use_bf16=use_bf16)
        raw_gv = evaluate_task(model, gest_val_loader, "gesture", use_bf16=use_bf16)
        raw_score = 0.50 * (0.5 * raw_ev["acc"] + 0.5 * raw_ev["macro_f1"]) + 0.50 * (0.5 * raw_gv["acc"] + 0.5 * raw_gv["macro_f1"])

        used_ema = False
        ev, gv, score = raw_ev, raw_gv, raw_score
        cand_state = model.state_dict()
        if ema is not None and epoch >= stage1_epochs + 2:
            ema_ev = evaluate_task(ema.ema, expr_val_loader, "expr", use_bf16=use_bf16)
            ema_gv = evaluate_task(ema.ema, gest_val_loader, "gesture", use_bf16=use_bf16)
            ema_score = 0.50 * (0.5 * ema_ev["acc"] + 0.5 * ema_ev["macro_f1"]) + 0.50 * (0.5 * ema_gv["acc"] + 0.5 * ema_gv["macro_f1"])
            if ema_score >= raw_score:
                ev, gv, score = ema_ev, ema_gv, ema_score
                cand_state = ema.ema.state_dict()
                used_ema = True

        ep_sec = time.time() - ep_t0
        epoch_durations.append(ep_sec)
        session_min = (time.time() - start_wall) / 60.0
        elapsed_min = prior_min + session_min

        row = {
            "epoch": epoch,
            "stage": stage,
            "lr": f"{lr:.6f}",
            "train_expr_loss": f"{avg_e_loss:.4f}",
            "train_gest_loss": f"{avg_g_loss:.4f}",
            "val_expr_loss": f"{ev['loss']:.4f}",
            "val_expr_acc": f"{ev['acc']:.4f}",
            "val_expr_f1": f"{ev['macro_f1']:.4f}",
            "val_gest_loss": f"{gv['loss']:.4f}",
            "val_gest_acc": f"{gv['acc']:.4f}",
            "val_gest_f1": f"{gv['macro_f1']:.4f}",
            "combined_score": f"{score:.4f}",
            "used_ema": int(used_ema),
            "epoch_sec": f"{ep_sec:.1f}",
            "elapsed_min": f"{elapsed_min:.2f}",
        }
        with log_path.open("a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=log_fields).writerow(row)

        print(
            f"[Ep {epoch:02d}/{total_epochs:02d} | {stage:13s}] "
            f"lr={lr:.2e} | loss=({avg_e_loss:.3f},{avg_g_loss:.3f}) | "
            f"EXPR acc={ev['acc']*100:.2f}% f1={ev['macro_f1']*100:.2f}% | "
            f"GEST acc={gv['acc']*100:.2f}% f1={gv['macro_f1']*100:.2f}% | "
            f"score={score:.4f}{' (EMA)' if used_ema else ''} | "
            f"{ep_sec:.1f}s (elapsed {elapsed_min:.1f}m)"
        )

        # Save checkpoints
        ckpt_payload = {
            "epoch": epoch,
            "backbone_name": BACKBONE_NAME,
            "state_dict": cand_state,
            "combined_score": score,
            "val_expr": ev,
            "val_gest": gv,
        }
        torch.save(ckpt_payload, last_ckpt_path)
        if score > best_score:
            best_score = score
            best_metrics = {"epoch": epoch, "combined_score": score, "val_expr": ev, "val_gest": gv, "used_ema": used_ema}
            torch.save(ckpt_payload, best_ckpt_path)
            print(f"  -> New BEST FaceHandNet checkpoint (score={best_score:.4f})")

        # One-time dynamic time-budget guard after Epoch 4 (or stage1+2) to hit ~target_minutes cumulative
        if not guarded and epoch >= max(4, stage1_epochs + 2):
            guarded = True
            measured_full_sec = float(np.mean(epoch_durations[-2:]))
            remaining_budget = max(600.0, target_sec - elapsed_min * 60.0)
            est_remaining_eps = int(round(remaining_budget / measured_full_sec))
            projected_total = epoch + est_remaining_eps
            if projected_total != total_epochs and abs(projected_total - total_epochs) >= 1:
                new_total = int(np.clip(projected_total, epoch + 3, 65))
                new_stage3 = 2
                new_stage2_end = max(epoch + 1, new_total - new_stage3)
                print(
                    f"[Time Guard] Measured {measured_full_sec:.1f}s/epoch (elapsed={elapsed_min:.1f}m). "
                    f"Adjusting total_epochs {total_epochs} -> {new_total} (stage2_end={new_stage2_end}) "
                    f"to stay right on ~{target_minutes:.0f} min cumulative target!"
                )
                total_epochs = new_total
                stage2_end = new_stage2_end

    end_wall = time.time()
    resumed_sec = end_wall - start_wall
    cum_sec = prior_min * 60.0 + resumed_sec
    return {
        "start_utc": start_iso,
        "end_utc": datetime.now(timezone.utc).isoformat(),
        "prior_elapsed_min": round(prior_min, 2),
        "resumed_session_min": round(resumed_sec / 60.0, 2),
        "duration_sec": round(cum_sec, 1),
        "duration_min": round(cum_sec / 60.0, 2),
        "total_epochs": epoch,
        "pair_steps_per_epoch": pair_steps_per_epoch,
        "avg_epoch_sec": round(float(np.mean(epoch_durations)), 1),
        "params": n_params,
        "cpu_config": bench,
        "best_val": best_metrics,
    }


def train_landmark_mlp(epochs: int = 120, batch_size: int = 256) -> dict[str, Any]:
    print("\n=== Training GestureLandmarkMLP (91-D MediaPipe features) ===")
    t0 = time.time()
    start_iso = datetime.now(timezone.utc).isoformat()
    torch.set_num_threads(8)

    tr_ds = LandmarkDataset(GESTURE_PROCESSED_DIR / "landmarks_train.npz", augment=True)
    va_ds = LandmarkDataset(GESTURE_PROCESSED_DIR / "landmarks_val.npz", augment=False)
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    va_loader = DataLoader(va_ds, batch_size=512, shuffle=False)

    cls_w = compute_class_weights(tr_ds.labels, NUM_GESTURE_CLASSES, clamp_range=(0.75, 1.8))
    model = GestureLandmarkMLP(in_dim=LANDMARK_DIM, hidden_dim=256, num_classes=NUM_GESTURE_CLASSES, dropout=0.25)
    n_params = count_parameters(model)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    log_path = TRAINING_RUNS_DIR / "landmark_log.csv"
    with log_path.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "val_loss", "val_acc", "val_f1", "lr"])

    best_score = -1.0
    best_info: dict[str, Any] = {}
    for ep in range(1, epochs + 1):
        model.train()
        sum_loss = 0.0
        n = 0
        for x, y in tr_loader:
            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = F.cross_entropy(logits, y, weight=cls_w, label_smoothing=0.06)
            loss.backward()
            opt.step()
            sum_loss += float(loss.item()) * x.size(0)
            n += x.size(0)
        sched.step()

        model.eval()
        preds, trues = [], []
        vloss = 0.0
        vn = 0
        with torch.no_grad():
            for x, y in va_loader:
                logits = model(x)
                vloss += float(F.cross_entropy(logits, y, reduction="sum").item())
                vn += x.size(0)
                preds.append(logits.argmax(dim=1).numpy())
                trues.append(y.numpy())
        yp = np.concatenate(preds)
        yt = np.concatenate(trues)
        acc = float((yp == yt).mean())
        f1 = float(f1_score(yt, yp, average="macro", zero_division=0))
        score = 0.5 * acc + 0.5 * f1

        with log_path.open("a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([ep, f"{sum_loss/max(1,n):.4f}", f"{vloss/max(1,vn):.4f}", f"{acc:.4f}", f"{f1:.4f}", f"{opt.param_groups[0]['lr']:.6f}"])

        if score > best_score:
            best_score = score
            best_info = {"epoch": ep, "val_acc": acc, "val_f1": f1, "score": score}
            torch.save({"epoch": ep, "state_dict": model.state_dict(), "val_acc": acc, "val_f1": f1}, CHECKPOINTS_DIR / "best_landmark_mlp.pt")

        if ep % 20 == 0 or ep == 1 or ep == epochs:
            print(f"[MLP {ep:03d}/{epochs}] train_loss={sum_loss/max(1,n):.4f} | val_acc={acc*100:.2f}% | val_f1={f1*100:.2f}%")

    dur = time.time() - t0
    print(f"GestureLandmarkMLP done in {dur:.1f}s | best: {best_info}")
    return {
        "start_utc": start_iso,
        "end_utc": datetime.now(timezone.utc).isoformat(),
        "duration_sec": round(dur, 1),
        "duration_min": round(dur / 60.0, 2),
        "epochs": epochs,
        "train_samples": len(tr_ds),
        "val_samples": len(va_ds),
        "params": n_params,
        "best_val": best_info,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train FaceHandVision models")
    parser.add_argument("--target-minutes", type=float, default=DEFAULT_TARGET_TRAIN_MINUTES)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--mlp-epochs", type=int, default=120)
    parser.add_argument("--resume", action="store_true", help="Resume FaceHandNet from last_facehand.pt")
    parser.add_argument("--prior-elapsed-min", type=float, default=None, help="Prior elapsed minutes before resume")
    parser.add_argument("--threads", type=int, default=None, help="Skip CPU benchmark and use given thread count")
    parser.add_argument("--bf16", action="store_true", help="Enable CPU bfloat16 autocast with --threads")
    args = parser.parse_args()

    seed_everything(SEED)
    total_t0 = time.time()

    cnn_report = train_facehand(
        target_minutes=args.target_minutes,
        batch_size=args.batch_size,
        resume=args.resume,
        prior_elapsed_min=args.prior_elapsed_min,
        threads_override=args.threads,
        bf16_override=args.bf16,
    )
    mlp_report = train_landmark_mlp(epochs=args.mlp_epochs)

    session_sec = time.time() - total_t0
    prior_sec = float(cnn_report.get("prior_elapsed_min", 0.0)) * 60.0
    total_sec = prior_sec + session_sec
    timing_report = {
        "target_facehand_minutes": args.target_minutes,
        "prior_elapsed_min": round(prior_sec / 60.0, 2),
        "resumed_session_min": round(session_sec / 60.0, 2),
        "total_duration_sec": round(total_sec, 1),
        "total_duration_min": round(total_sec / 60.0, 2),
        "total_duration_hours": round(total_sec / 3600.0, 3),
        "facehand_net": cnn_report,
        "landmark_mlp": mlp_report,
    }
    out = TRAINING_RUNS_DIR / "timing_report.json"
    out.write_text(json.dumps(timing_report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n=== ALL TRAINING COMPLETE (cumulative {total_sec/60.0:.2f} min) -> {out} ===")


if __name__ == "__main__":
    main()

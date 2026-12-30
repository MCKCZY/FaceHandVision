"""FaceHandNet (Shared EfficientNet-B0 + Dual Exact-CAM Heads) & GestureLandmarkMLP."""

from __future__ import annotations

import src.common.env_setup  # noqa: F401

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.common.config import BACKBONE_NAME, LANDMARK_DIM, SPATIAL_PROJ_DIM
from src.common.labels import NUM_EXPRESSION_CLASSES, NUM_GESTURE_CLASSES


class TaskSEAdapter(nn.Module):
    """Task-conditioned Squeeze-and-Excitation + 1x1 projection preserving exact CAM linearity."""

    def __init__(self, in_ch: int, proj_ch: int, reduction: int = 8) -> None:
        super().__init__()
        mid = max(32, in_ch // reduction)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_ch, mid, kernel_size=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, in_ch, kernel_size=1),
            nn.Sigmoid(),
        )
        self.proj = nn.Sequential(
            nn.Conv2d(in_ch, proj_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(proj_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.se(x)
        return self.proj(x * w)


class FaceHandNet(nn.Module):
    """Multi-task CNN for simultaneous 7-class Facial Expression & 13-class Hand Gesture recognition.

    Outputs spatial feature maps directly prior to GAP + linear classifier so exact
    Class Activation Maps (CAM / Grad-CAM) are computed in <0.1 ms in NumPy during
    ONNX runtime inference with zero backpropagation:
        CAM(c, h, w) = ReLU(sum_k fc.weight[c, k] * spatial[k, h, w])
    """

    def __init__(
        self,
        backbone_name: str = BACKBONE_NAME,
        pretrained: bool = True,
        proj_dim: int = SPATIAL_PROJ_DIM,
        num_expr: int = NUM_EXPRESSION_CLASSES,
        num_gesture: int = NUM_GESTURE_CLASSES,
        dropout: float = 0.30,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.num_expr = num_expr
        self.num_gesture = num_gesture
        self.proj_dim = proj_dim

        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            num_classes=0,
            global_pool="",
        )
        in_ch = int(self.backbone.num_features)

        self.expr_adapter = TaskSEAdapter(in_ch, proj_dim)
        self.expr_drop = nn.Dropout(p=dropout)
        self.expr_fc = nn.Linear(proj_dim, num_expr)

        self.gesture_adapter = TaskSEAdapter(in_ch, proj_dim)
        self.gesture_drop = nn.Dropout(p=dropout)
        self.gesture_fc = nn.Linear(proj_dim, num_gesture)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone.forward_features(x)

    def forward_expr(self, x: torch.Tensor, return_spatial: bool = False):
        feat = self.forward_features(x)
        spatial = self.expr_adapter(feat)
        vec = spatial.mean(dim=(2, 3))
        logits = self.expr_fc(self.expr_drop(vec))
        if return_spatial:
            return logits, spatial
        return logits

    def forward_gesture(self, x: torch.Tensor, return_spatial: bool = False):
        feat = self.forward_features(x)
        spatial = self.gesture_adapter(feat)
        vec = spatial.mean(dim=(2, 3))
        logits = self.gesture_fc(self.gesture_drop(vec))
        if return_spatial:
            return logits, spatial
        return logits

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Full dual-head forward used for ONNX export and joint inspection."""
        feat = self.forward_features(x)
        expr_spatial = self.expr_adapter(feat)
        expr_logits = self.expr_fc(self.expr_drop(expr_spatial.mean(dim=(2, 3))))
        gesture_spatial = self.gesture_adapter(feat)
        gesture_logits = self.gesture_fc(self.gesture_drop(gesture_spatial.mean(dim=(2, 3))))
        return expr_logits, gesture_logits, expr_spatial, gesture_spatial

    def set_backbone_trainable(self, mode: str) -> None:
        """mode: 'stage1_warmup' (freeze early backbone) or 'full' (unfreeze all)."""
        for p in self.backbone.parameters():
            p.requires_grad = mode == "full"
        if mode == "stage1_warmup":
            # Allow final conv head & last 2 MBConv stages to adapt gently
            for name, p in self.backbone.named_parameters():
                if any(k in name for k in ("conv_head", "bn2", "blocks.6", "blocks.5")):
                    p.requires_grad = True


class ResidualMLPBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.25) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.Dropout(dropout * 0.5),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class GestureLandmarkMLP(nn.Module):
    """Lightweight residual MLP classifying 91-D normalized hand landmark vectors."""

    def __init__(
        self,
        in_dim: int = LANDMARK_DIM,
        hidden_dim: int = 256,
        num_classes: int = NUM_GESTURE_CLASSES,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(inplace=True),
        )
        self.res1 = ResidualMLPBlock(hidden_dim, dropout)
        self.res2 = ResidualMLPBlock(hidden_dim, dropout)
        self.mid = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.res3 = ResidualMLPBlock(hidden_dim // 2, dropout * 0.8)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim // 2),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        h = self.res1(h)
        h = self.res2(h)
        h = self.mid(h)
        h = self.res3(h)
        return self.head(h)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def compute_exact_cam(spatial: torch.Tensor, fc_weight: torch.Tensor, class_indices: torch.Tensor) -> torch.Tensor:
    """Compute normalized exact CAM heatmaps [B, H, W] in [0, 1]."""
    weights = fc_weight[class_indices]  # [B, C]
    cam = torch.einsum("bc,bchw->bhw", weights, spatial)
    cam = F.relu(cam)
    b, h, w = cam.shape
    flat = cam.view(b, -1)
    mx = flat.max(dim=1, keepdim=True).values.clamp(min=1e-6)
    return (flat / mx).view(b, h, w)

"""Export trained FaceHandNet & GestureLandmarkMLP to ONNX with parity & latency checks."""

from __future__ import annotations

import src.common.env_setup  # noqa: F401

import json
import time
from dataclasses import asdict

import numpy as np
import onnx
import onnxruntime as ort
import torch

from src.common.config import (
    BACKBONE_NAME,
    CHECKPOINTS_DIR,
    DEFAULT_CNN_WEIGHT,
    DEFAULT_EMA_ALPHA,
    DEFAULT_LANDMARK_WEIGHT,
    EXPORTED_DIR,
    EXPR_FC_WEIGHT_PATH,
    GESTURE_FC_WEIGHT_PATH,
    IMAGENET_MEAN,
    IMAGENET_STD,
    IMG_SIZE,
    LANDMARK_DIM,
    METADATA_PATH,
    ONNX_FACEHAND_PATH,
    ONNX_LANDMARK_PATH,
    TRAINING_RUNS_DIR,
)
from src.common.labels import EXPRESSION_CLASSES, GESTURE_CLASSES, NUM_GESTURE_CLASSES
from src.training.model import FaceHandNet, GestureLandmarkMLP, count_parameters


def export_models() -> None:
    EXPORTED_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)

    # 1. Load & export FaceHandNet
    fh_ckpt = torch.load(CHECKPOINTS_DIR / "best_facehand.pt", map_location="cpu", weights_only=False)
    fh_model = FaceHandNet(backbone_name=BACKBONE_NAME, pretrained=False)
    fh_model.load_state_dict(fh_ckpt["state_dict"])
    fh_model.eval()

    dummy_img = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)
    print(f"Exporting FaceHandNet -> {ONNX_FACEHAND_PATH}")
    torch.onnx.export(
        fh_model,
        dummy_img,
        str(ONNX_FACEHAND_PATH),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["image"],
        output_names=["expr_logits", "gesture_logits", "expr_spatial", "gesture_spatial"],
        dynamic_axes={
            "image": {0: "batch"},
            "expr_logits": {0: "batch"},
            "gesture_logits": {0: "batch"},
            "expr_spatial": {0: "batch"},
            "gesture_spatial": {0: "batch"},
        },
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(str(ONNX_FACEHAND_PATH)))

    # Save exact CAM classifier weights
    np.save(EXPR_FC_WEIGHT_PATH, fh_model.expr_fc.weight.detach().cpu().numpy().astype(np.float32))
    np.save(GESTURE_FC_WEIGHT_PATH, fh_model.gesture_fc.weight.detach().cpu().numpy().astype(np.float32))

    # 2. Load & export GestureLandmarkMLP
    mlp_ckpt = torch.load(CHECKPOINTS_DIR / "best_landmark_mlp.pt", map_location="cpu", weights_only=False)
    mlp_model = GestureLandmarkMLP(in_dim=LANDMARK_DIM, hidden_dim=256, num_classes=NUM_GESTURE_CLASSES)
    mlp_model.load_state_dict(mlp_ckpt["state_dict"])
    mlp_model.eval()

    dummy_lm = torch.randn(1, LANDMARK_DIM)
    print(f"Exporting GestureLandmarkMLP -> {ONNX_LANDMARK_PATH}")
    torch.onnx.export(
        mlp_model,
        dummy_lm,
        str(ONNX_LANDMARK_PATH),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["landmarks"],
        output_names=["gesture_logits"],
        dynamic_axes={"landmarks": {0: "batch"}, "gesture_logits": {0: "batch"}},
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(str(ONNX_LANDMARK_PATH)))

    # 3. PyTorch vs ONNXRuntime numerical parity check
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    fh_sess = ort.InferenceSession(str(ONNX_FACEHAND_PATH), sess_options=so, providers=["CPUExecutionProvider"])
    mlp_sess = ort.InferenceSession(str(ONNX_LANDMARK_PATH), sess_options=so, providers=["CPUExecutionProvider"])

    test_img = torch.randn(2, 3, IMG_SIZE, IMG_SIZE)
    with torch.no_grad():
        pt_el, pt_gl, pt_es, pt_gs = fh_model(test_img)
    ort_el, ort_gl, ort_es, ort_gs = fh_sess.run(None, {"image": test_img.numpy()})
    fh_max_diff = max(
        float(np.max(np.abs(pt_el.numpy() - ort_el))),
        float(np.max(np.abs(pt_gl.numpy() - ort_gl))),
        float(np.max(np.abs(pt_es.numpy() - ort_es))),
        float(np.max(np.abs(pt_gs.numpy() - ort_gs))),
    )
    print(f"FaceHandNet ONNX max abs diff: {fh_max_diff:.2e}")
    assert fh_max_diff < 1e-3, f"ONNX parity check failed: {fh_max_diff}"

    test_lm = torch.randn(4, LANDMARK_DIM)
    with torch.no_grad():
        pt_ml = mlp_model(test_lm).numpy()
    ort_ml = mlp_sess.run(None, {"landmarks": test_lm.numpy()})[0]
    mlp_max_diff = float(np.max(np.abs(pt_ml - ort_ml)))
    print(f"GestureLandmarkMLP ONNX max abs diff: {mlp_max_diff:.2e}")
    assert mlp_max_diff < 1e-4, f"MLP ONNX parity check failed: {mlp_max_diff}"

    # 4. CPU single-frame latency benchmark
    inp_img = np.random.randn(1, 3, IMG_SIZE, IMG_SIZE).astype(np.float32)
    inp_lm = np.random.randn(1, LANDMARK_DIM).astype(np.float32)
    for _ in range(10):
        fh_sess.run(None, {"image": inp_img})
        mlp_sess.run(None, {"landmarks": inp_lm})
    t0 = time.perf_counter()
    n_runs = 60
    for _ in range(n_runs):
        fh_sess.run(None, {"image": inp_img})
    fh_ms = (time.perf_counter() - t0) * 1000.0 / n_runs
    t1 = time.perf_counter()
    for _ in range(200):
        mlp_sess.run(None, {"landmarks": inp_lm})
    mlp_ms = (time.perf_counter() - t1) * 1000.0 / 200
    print(f"ONNX CPU Latency: FaceHandNet={fh_ms:.2f} ms, LandmarkMLP={mlp_ms:.3f} ms")

    metrics_path = TRAINING_RUNS_DIR / "metrics_summary.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    metrics["onnx_latency_ms"] = {"facehand_net": round(fh_ms, 2), "landmark_mlp": round(mlp_ms, 3)}
    metrics["onnx_parity_max_diff"] = {"facehand_net": fh_max_diff, "landmark_mlp": mlp_max_diff}
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    metadata = {
        "app_name": "FaceHandVision Studio",
        "backbone": BACKBONE_NAME,
        "img_size": IMG_SIZE,
        "landmark_dim": LANDMARK_DIM,
        "mean": list(IMAGENET_MEAN),
        "std": list(IMAGENET_STD),
        "default_cnn_weight": DEFAULT_CNN_WEIGHT,
        "default_landmark_weight": DEFAULT_LANDMARK_WEIGHT,
        "default_ema_alpha": DEFAULT_EMA_ALPHA,
        "facehand_params": count_parameters(fh_model),
        "landmark_mlp_params": count_parameters(mlp_model),
        "facehand_onnx_mb": round(ONNX_FACEHAND_PATH.stat().st_size / (1024 * 1024), 2),
        "landmark_onnx_mb": round(ONNX_LANDMARK_PATH.stat().st_size / (1024 * 1024), 2),
        "onnx_latency_ms": {"facehand_net": round(fh_ms, 2), "landmark_mlp": round(mlp_ms, 3)},
        "expressions": [asdict(c) for c in EXPRESSION_CLASSES],
        "gestures": [asdict(c) for c in GESTURE_CLASSES],
        "metrics": metrics,
    }
    METADATA_PATH.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved metadata -> {METADATA_PATH}")
    print("=== DONE: export_onnx.py ===")


if __name__ == "__main__":
    export_models()

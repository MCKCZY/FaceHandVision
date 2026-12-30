"""Download and prepare real-world RAF-DB, FER2013, and HaGRID-30k datasets.

All downloads and processed artifacts are strictly contained under:
  data/raw/{raf_db,fer2013,hagrid_30k}/
  data/processed/{expressions,gestures}/

Key integrity guarantees:
  1. Official RAF-DB 1..7 integer labels are verified via class-frequency assertions
     before mapping to canonical 0..6 IDs.
  2. Expressions val.csv and test.csv are 100% pure real-world RAF-DB RGB images.
     FER2013 is added ONLY to train.csv for auxiliary minority-class balance.
  3. HaGRID hand crops use 25% square expansion matching runtime MediaPipe crops,
     and train/val/test splits are strictly user-disjoint (`user_id` grouping).
  4. MediaPipe Tasks HandLandmarker extracts deterministic 91-D landmark features
     for gesture crops (plus horizontally mirrored copies) in parallel workers.
"""

from __future__ import annotations

import src.common.env_setup  # noqa: F401 - pin caches inside project

import csv
import io
import json
import os
import random
import shutil
import time
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyarrow.parquet as pq
import requests
from huggingface_hub import HfApi, hf_hub_download
from PIL import Image
from sklearn.model_selection import StratifiedShuffleSplit
from tqdm import tqdm

from src.common.config import (
    EXPR_PROCESSED_DIR,
    FER2013_MAX_PER_CLASS,
    GESTURE_PROCESSED_DIR,
    HAGRID_MAX_PER_CANONICAL_CLASS,
    HAND_CROP_MARGIN,
    HAND_TASK_PATH,
    IMG_SIZE,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    SEED,
)
from src.common.labels import (
    EXPRESSION_CLASSES,
    FER2013_NAME_TO_CANONICAL,
    GESTURE_CLASSES,
    HAGRID_TO_CANONICAL,
    RAFDB_TO_CANONICAL,
)
from src.inference.landmarks import extract_hand_features, mirror_hand_landmarks


def _decode_pil_image(cell: Any) -> Image.Image:
    if isinstance(cell, dict):
        if cell.get("bytes") is not None:
            return Image.open(io.BytesIO(cell["bytes"])).convert("RGB")
        if cell.get("path"):
            return Image.open(cell["path"]).convert("RGB")
    if isinstance(cell, (bytes, bytearray)):
        return Image.open(io.BytesIO(cell)).convert("RGB")
    raise ValueError(f"Unsupported parquet image cell type: {type(cell)}")


def _save_resized_jpeg(img: Image.Image, dst: Path, size: int = IMG_SIZE, quality: int = 92) -> None:
    if img.mode != "RGB":
        img = img.convert("RGB")
    if img.size != (size, size):
        img = img.resize((size, size), Image.Resampling.BICUBIC)
    img.save(dst, format="JPEG", quality=quality)


def _download_with_progress(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 1024 * 1024:
        print(f"Already downloaded: {dst} ({dst.stat().st_size / 1e6:.1f} MB)")
        return
    tmp = dst.with_suffix(dst.suffix + ".part")
    headers = {"User-Agent": "FaceHandVision/1.0"}
    downloaded = tmp.stat().st_size if tmp.exists() else 0
    if downloaded > 0:
        headers["Range"] = f"bytes={downloaded}-"
    with requests.get(url, stream=True, headers=headers, timeout=120) as resp:
        if resp.status_code == 416:
            downloaded = 0
            headers.pop("Range", None)
            resp = requests.get(url, stream=True, headers=headers, timeout=120)
        resp.raise_for_status()
        total = int(resp.headers.get("Content-Length", 0)) + downloaded
        mode = "ab" if downloaded > 0 and resp.status_code == 206 else "wb"
        if mode == "wb":
            downloaded = 0
        with tmp.open(mode) as f, tqdm(total=total or None, initial=downloaded, unit="B", unit_scale=True, desc=dst.name) as pbar:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))
    tmp.replace(dst)


def _square_crop_with_margin(img_bgr: np.ndarray, bbox_xywh_norm: list[float], margin: float) -> np.ndarray | None:
    h, w = img_bgr.shape[:2]
    bx, by, bw, bh = bbox_xywh_norm
    cx = (bx + bw * 0.5) * w
    cy = (by + bh * 0.5) * h
    side = max(bw * w, bh * h) * (1.0 + 2.0 * margin)
    if side < 16:
        return None
    half = side * 0.5
    x1 = int(round(cx - half))
    y1 = int(round(cy - half))
    x2 = int(round(cx + half))
    y2 = int(round(cy + half))
    # Clamp box into image while preserving valid square crop via edge-reflect padding if needed
    px1, py1 = max(0, x1), max(0, y1)
    px2, py2 = min(w, x2), min(h, y2)
    if px2 <= px1 + 8 or py2 <= py1 + 8:
        return None
    crop = img_bgr[py1:py2, px1:px2]
    pad_l = px1 - x1
    pad_t = py1 - y1
    pad_r = x2 - px2
    pad_b = y2 - py2
    if pad_l > 0 or pad_t > 0 or pad_r > 0 or pad_b > 0:
        crop = cv2.copyMakeBorder(crop, pad_t, pad_b, pad_l, pad_r, borderType=cv2.BORDER_REPLICATE)
    return crop


def prepare_expressions() -> dict[str, Any]:
    print("\n=== [1/2] Preparing Facial Expressions (RAF-DB + auxiliary FER2013 train) ===")
    raf_dir = RAW_DATA_DIR / "raf_db"
    fer_dir = RAW_DATA_DIR / "fer2013"
    out_img_dir = EXPR_PROCESSED_DIR / "images"
    out_img_dir.mkdir(parents=True, exist_ok=True)

    # Download RAF-DB parquet files directly into data/raw/raf_db
    raf_train_pq = Path(
        hf_hub_download(
            repo_id="elipaluma/RAF-DB_Kaggle",
            repo_type="dataset",
            filename="data/train-00000-of-00001.parquet",
            local_dir=str(raf_dir),
        )
    )
    raf_test_pq = Path(
        hf_hub_download(
            repo_id="elipaluma/RAF-DB_Kaggle",
            repo_type="dataset",
            filename="data/test-00000-of-00001.parquet",
            local_dir=str(raf_dir),
        )
    )

    train_table = pq.read_table(raf_train_pq)
    test_table = pq.read_table(raf_test_pq)
    raw_train_labels = [int(x) for x in train_table["label"].to_pylist()]
    raw_test_labels = [int(x) for x in test_table["label"].to_pylist()]

    counts = Counter(raw_train_labels)
    print("RAF-DB raw train label counts (1..7):", dict(sorted(counts.items())))
    # Critical frequency sanity assertions verifying official RAF-DB ID mapping:
    # 1=Surprise, 2=Fear, 3=Disgust, 4=Happiness, 5=Sadness, 6=Anger, 7=Neutral
    assert counts[4] > 4500, f"Unexpected RAF-DB count[4] (Happy): {counts[4]}"
    assert counts[7] > 2300, f"Unexpected RAF-DB count[7] (Neutral): {counts[7]}"
    assert counts[5] > 1800, f"Unexpected RAF-DB count[5] (Sad): {counts[5]}"
    assert counts[1] > 1200, f"Unexpected RAF-DB count[1] (Surprise): {counts[1]}"
    assert counts[3] > 650, f"Unexpected RAF-DB count[3] (Disgust): {counts[3]}"
    assert counts[6] > 650, f"Unexpected RAF-DB count[6] (Anger): {counts[6]}"
    assert 150 < counts[2] < 450, f"Unexpected RAF-DB count[2] (Fear): {counts[2]}"
    print("RAF-DB label-mapping frequency assertions PASSED!")

    canon_train_labels = np.array([RAFDB_TO_CANONICAL[x] for x in raw_train_labels], dtype=np.int64)
    canon_test_labels = np.array([RAFDB_TO_CANONICAL[x] for x in raw_test_labels], dtype=np.int64)

    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=SEED)
    raf_tr_idx, raf_val_idx = next(splitter.split(np.zeros(len(canon_train_labels)), canon_train_labels))
    raf_tr_set = set(int(i) for i in raf_tr_idx)

    rows_train: list[dict[str, Any]] = []
    rows_val: list[dict[str, Any]] = []
    rows_test: list[dict[str, Any]] = []

    train_images = train_table["image"].to_pylist()
    for i, (img_cell, lbl) in enumerate(tqdm(zip(train_images, canon_train_labels), total=len(canon_train_labels), desc="RAF-DB train/val")):
        split_tag = "tr" if i in raf_tr_set else "va"
        rel_path = f"images/raf_{split_tag}_{i:05d}.jpg"
        dst = EXPR_PROCESSED_DIR / rel_path
        if not dst.exists():
            img = _decode_pil_image(img_cell)
            _save_resized_jpeg(img, dst)
        rec = {
            "rel_path": rel_path,
            "label": int(lbl),
            "class_key": EXPRESSION_CLASSES[int(lbl)].key,
            "source": "raf_db",
            "sample_weight": 2.0,
        }
        if split_tag == "tr":
            rows_train.append(rec)
        else:
            rows_val.append(rec)

    test_images = test_table["image"].to_pylist()
    for i, (img_cell, lbl) in enumerate(tqdm(zip(test_images, canon_test_labels), total=len(canon_test_labels), desc="RAF-DB test")):
        rel_path = f"images/raf_te_{i:05d}.jpg"
        dst = EXPR_PROCESSED_DIR / rel_path
        if not dst.exists():
            img = _decode_pil_image(img_cell)
            _save_resized_jpeg(img, dst)
        rows_test.append(
            {
                "rel_path": rel_path,
                "label": int(lbl),
                "class_key": EXPRESSION_CLASSES[int(lbl)].key,
                "source": "raf_db",
                "sample_weight": 1.0,
            }
        )

    # Download auxiliary FER2013 dataset (train split only!)
    print("Downloading FER2013 from HuggingFace (Aaryan333/fer2013_train_publicTest_privateTest)...")
    api = HfApi()
    fer_files = [
        f for f in api.list_repo_files("Aaryan333/fer2013_train_publicTest_privateTest", repo_type="dataset")
        if f.endswith(".parquet") and "train" in f.lower()
    ]
    print("FER2013 train parquet files:", fer_files)
    rng = random.Random(SEED)
    fer_by_cls: dict[int, list[tuple[int, Any]]] = defaultdict(list)
    fer_names: list[str] = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]

    for fname in fer_files:
        pq_path = Path(
            hf_hub_download(
                repo_id="Aaryan333/fer2013_train_publicTest_privateTest",
                repo_type="dataset",
                filename=fname,
                local_dir=str(fer_dir),
            )
        )
        tbl = pq.read_table(pq_path)
        meta_raw = tbl.schema.metadata.get(b"huggingface") if tbl.schema.metadata else None
        if meta_raw:
            try:
                hf_meta = json.loads(meta_raw.decode("utf-8"))
                lbl_feat = hf_meta.get("info", {}).get("features", {}).get("label", {})
                if "names" in lbl_feat:
                    fer_names = list(lbl_feat["names"])
            except Exception:
                pass
        print("FER2013 verified label names:", fer_names)
        labels_list = tbl["label"].to_pylist()
        imgs_list = tbl["image"].to_pylist()
        for j, (raw_l, img_c) in enumerate(zip(labels_list, imgs_list)):
            cname = fer_names[int(raw_l)].strip().lower()
            if cname not in FER2013_NAME_TO_CANONICAL:
                continue
            canon_l = FER2013_NAME_TO_CANONICAL[cname]
            fer_by_cls[canon_l].append((j, img_c))

    fer_added = 0
    for canon_l in range(len(EXPRESSION_CLASSES)):
        pool = fer_by_cls[canon_l]
        rng.shuffle(pool)
        # Prioritize minority classes in RAF-DB (fear, disgust, angry, surprise)
        cap = FER2013_MAX_PER_CLASS if canon_l in (0, 1, 2, 4, 5) else 1000
        chosen = pool[:cap]
        for j, img_c in tqdm(chosen, desc=f"FER2013 cls={EXPRESSION_CLASSES[canon_l].key}"):
            rel_path = f"images/fer_tr_{canon_l}_{j:05d}.jpg"
            dst = EXPR_PROCESSED_DIR / rel_path
            if not dst.exists():
                img = _decode_pil_image(img_c)
                _save_resized_jpeg(img, dst)
            rows_train.append(
                {
                    "rel_path": rel_path,
                    "label": int(canon_l),
                    "class_key": EXPRESSION_CLASSES[canon_l].key,
                    "source": "fer2013",
                    "sample_weight": 1.0,
                }
            )
            fer_added += 1

    rng.shuffle(rows_train)
    for split_name, rows in (("train", rows_train), ("val", rows_val), ("test", rows_test)):
        csv_path = EXPR_PROCESSED_DIR / f"{split_name}.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["rel_path", "label", "class_key", "source", "sample_weight"])
            w.writeheader()
            w.writerows(rows)

    summary = {
        "train_total": len(rows_train),
        "train_raf_db": sum(1 for r in rows_train if r["source"] == "raf_db"),
        "train_fer2013": fer_added,
        "val_raf_db": len(rows_val),
        "test_raf_db": len(rows_test),
        "train_class_counts": {EXPRESSION_CLASSES[k].key: v for k, v in sorted(Counter(r["label"] for r in rows_train).items())},
        "val_class_counts": {EXPRESSION_CLASSES[k].key: v for k, v in sorted(Counter(r["label"] for r in rows_val).items())},
        "test_class_counts": {EXPRESSION_CLASSES[k].key: v for k, v in sorted(Counter(r["label"] for r in rows_test).items())},
    }
    print("Expressions dataset ready:", json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


# --- Parallel MediaPipe landmark extractor worker ---
_WORKER_DETECTOR = None


def _init_mp_worker(task_path: str) -> None:
    global _WORKER_DETECTOR
    import mediapipe as mp
    from mediapipe.tasks.python import vision as mp_vision

    base_opts = mp.tasks.BaseOptions(model_asset_path=task_path)
    opts = mp_vision.HandLandmarkerOptions(
        base_options=base_opts,
        running_mode=mp_vision.RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.35,
        min_hand_presence_confidence=0.35,
    )
    _WORKER_DETECTOR = mp_vision.HandLandmarker.create_from_options(opts)


def _extract_single_crop(args: tuple[int, str, int]) -> tuple[int, int, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    row_idx, img_path, label = args
    import mediapipe as mp

    img_bgr = cv2.imread(img_path)
    if img_bgr is None:
        return (row_idx, label, None, None, None)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
    res = _WORKER_DETECTOR.detect(mp_img)
    if not res.hand_landmarks:
        return (row_idx, label, None, None, None)
    lm = res.hand_landmarks[0]
    pts = np.array([[p.x, p.y, p.z] for p in lm], dtype=np.float32)
    handedness = "Right"
    if res.handedness and res.handedness[0]:
        handedness = res.handedness[0][0].category_name or "Right"
    feat = extract_hand_features(pts, handedness)
    pts_flip, hand_flip = mirror_hand_landmarks(pts, handedness)
    feat_flip = extract_hand_features(pts_flip, hand_flip)
    return (row_idx, label, feat, feat_flip, pts)


def prepare_gestures() -> dict[str, Any]:
    print("\n=== [2/2] Preparing Hand Gestures (HaGRID-30k-384p, user-disjoint splits) ===")
    hag_dir = RAW_DATA_DIR / "hagrid_30k"
    zip_path = hag_dir / "hagrid-sample-30k-384p.zip"
    extract_dir = hag_dir / "extracted"
    out_img_dir = GESTURE_PROCESSED_DIR / "images"
    out_img_dir.mkdir(parents=True, exist_ok=True)

    url = "https://huggingface.co/datasets/cj-mills/hagrid-sample-30k-384p/resolve/main/hagrid-sample-30k-384p.zip"
    _download_with_progress(url, zip_path)

    if not extract_dir.exists() or not any(extract_dir.rglob("*.json")):
        extract_dir.mkdir(parents=True, exist_ok=True)
        print(f"Extracting {zip_path} -> {extract_dir} ...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            members = zf.namelist()
            for m in tqdm(members, desc="Extracting HaGRID-30k"):
                zf.extract(m, extract_dir)

    # Locate annotation JSONs and image files
    ann_files = sorted(extract_dir.rglob("*.json"))
    print(f"Found {len(ann_files)} HaGRID annotation JSON files:", [p.name for p in ann_files[:10]])
    if not ann_files:
        raise RuntimeError(f"No annotation JSON files found under {extract_dir}")

    # Index all image files by stem (HaGRID image filenames are UUID.jpg)
    print("Indexing extracted HaGRID images...")
    img_by_stem: dict[str, Path] = {}
    for p in extract_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png"):
            img_by_stem[p.stem] = p
    print(f"Indexed {len(img_by_stem)} HaGRID images")

    # Gather candidate hand crops per canonical class
    candidates_by_cls: dict[int, list[dict[str, Any]]] = defaultdict(list)
    skipped_missing_img = 0
    for ann_path in ann_files:
        try:
            data = json.loads(ann_path.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"  WARN skipping {ann_path.name}: {exc}")
            continue
        if not isinstance(data, dict):
            continue
        for img_id, meta in data.items():
            if not isinstance(meta, dict):
                continue
            img_path = img_by_stem.get(img_id)
            if img_path is None:
                skipped_missing_img += 1
                continue
            bboxes = meta.get("bboxes") or []
            labels = meta.get("labels") or []
            user_id = str(meta.get("user_id") or img_id)
            for box_idx, (bbox, raw_lbl) in enumerate(zip(bboxes, labels)):
                if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
                    continue
                lbl_key = str(raw_lbl).strip().lower()
                if lbl_key not in HAGRID_TO_CANONICAL:
                    continue
                canon_lbl = HAGRID_TO_CANONICAL[lbl_key]
                candidates_by_cls[canon_lbl].append(
                    {
                        "img_id": img_id,
                        "box_idx": box_idx,
                        "img_path": img_path,
                        "bbox": [float(v) for v in bbox],
                        "raw_label": lbl_key,
                        "label": canon_lbl,
                        "user_id": user_id,
                    }
                )

    print(f"Skipped missing images: {skipped_missing_img}")
    rng = random.Random(SEED)
    selected: list[dict[str, Any]] = []
    for cls_idx in range(len(GESTURE_CLASSES)):
        pool = candidates_by_cls[cls_idx]
        rng.shuffle(pool)
        chosen = pool[:HAGRID_MAX_PER_CANONICAL_CLASS]
        selected.extend(chosen)
        print(f"  gesture {cls_idx:2d} ({GESTURE_CLASSES[cls_idx].key:10s}): available={len(pool):5d}, selected={len(chosen):5d}")

    # Strictly user-disjoint 80% train / 10% val / 10% test split
    user_ids = sorted({item["user_id"] for item in selected})
    rng.shuffle(user_ids)
    n_users = len(user_ids)
    val_users = set(user_ids[: max(1, int(round(n_users * 0.10)))])
    test_users = set(user_ids[max(1, int(round(n_users * 0.10))): max(2, int(round(n_users * 0.20)))])
    train_users = set(user_ids) - val_users - test_users
    assert not (train_users & val_users) and not (train_users & test_users) and not (val_users & test_users)
    print(f"User-disjoint split: {len(train_users)} train users, {len(val_users)} val users, {len(test_users)} test users")

    # Crop and save images
    split_rows: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    crop_fail = 0
    for item in tqdm(selected, desc="Cropping HaGRID hands"):
        uid = item["user_id"]
        split = "val" if uid in val_users else ("test" if uid in test_users else "train")
        rel_path = f"images/hag_{item['label']:02d}_{item['img_id']}_{item['box_idx']}.jpg"
        dst = GESTURE_PROCESSED_DIR / rel_path
        if not dst.exists():
            img_bgr = cv2.imread(str(item["img_path"]))
            if img_bgr is None:
                crop_fail += 1
                continue
            crop = _square_crop_with_margin(img_bgr, item["bbox"], margin=HAND_CROP_MARGIN)
            if crop is None:
                crop_fail += 1
                continue
            resized = cv2.resize(crop, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA if crop.shape[0] > IMG_SIZE else cv2.INTER_CUBIC)
            cv2.imwrite(str(dst), resized, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        split_rows[split].append(
            {
                "rel_path": rel_path,
                "label": int(item["label"]),
                "class_key": GESTURE_CLASSES[item["label"]].key,
                "raw_label": item["raw_label"],
                "user_id": uid,
            }
        )

    print(f"Crop failures: {crop_fail}")
    for split_name in ("train", "val", "test"):
        rows = split_rows[split_name]
        rng.shuffle(rows)
        csv_path = GESTURE_PROCESSED_DIR / f"{split_name}.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["rel_path", "label", "class_key", "raw_label", "user_id"])
            w.writeheader()
            w.writerows(rows)

    # Extract 91-D MediaPipe landmarks for each split using parallel workers
    landmark_stats: dict[str, Any] = {}
    n_workers = min(8, os.cpu_count() or 4)
    if not HAND_TASK_PATH.exists():
        raise FileNotFoundError(f"Missing MediaPipe hand model: {HAND_TASK_PATH}")

    for split_name in ("train", "val", "test"):
        rows = split_rows[split_name]
        tasks = [(idx, str(GESTURE_PROCESSED_DIR / r["rel_path"]), int(r["label"])) for idx, r in enumerate(rows)]
        indices: list[int] = []
        labels_out: list[int] = []
        feats: list[np.ndarray] = []
        feats_flip: list[np.ndarray] = []
        raw_lms: list[np.ndarray] = []

        t0 = time.time()
        with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_mp_worker, initargs=(str(HAND_TASK_PATH),)) as ex:
            for row_idx, lbl, feat, feat_flip, pts in tqdm(ex.map(_extract_single_crop, tasks, chunksize=32), total=len(tasks), desc=f"MP Landmarks ({split_name})"):
                if feat is not None:
                    indices.append(row_idx)
                    labels_out.append(lbl)
                    feats.append(feat)
                    feats_flip.append(feat_flip)
                    raw_lms.append(pts)

        npz_path = GESTURE_PROCESSED_DIR / f"landmarks_{split_name}.npz"
        np.savez_compressed(
            npz_path,
            indices=np.asarray(indices, dtype=np.int32),
            labels=np.asarray(labels_out, dtype=np.int64),
            features=np.asarray(feats, dtype=np.float32),
            flipped_features=np.asarray(feats_flip, dtype=np.float32),
            raw_landmarks=np.asarray(raw_lms, dtype=np.float32),
        )
        hit_rate = len(indices) / max(1, len(rows))
        landmark_stats[split_name] = {
            "detected": len(indices),
            "total": len(rows),
            "hit_rate": round(hit_rate, 4),
            "elapsed_sec": round(time.time() - t0, 1),
        }
        print(f"Landmarks [{split_name}]: {len(indices)}/{len(rows)} ({hit_rate*100:.1f}%) in {time.time()-t0:.1f}s")

    summary = {
        "train_total": len(split_rows["train"]),
        "val_total": len(split_rows["val"]),
        "test_total": len(split_rows["test"]),
        "crop_failures": crop_fail,
        "users": {"train": len(train_users), "val": len(val_users), "test": len(test_users)},
        "train_class_counts": {GESTURE_CLASSES[k].key: v for k, v in sorted(Counter(r["label"] for r in split_rows["train"]).items())},
        "val_class_counts": {GESTURE_CLASSES[k].key: v for k, v in sorted(Counter(r["label"] for r in split_rows["val"]).items())},
        "test_class_counts": {GESTURE_CLASSES[k].key: v for k, v in sorted(Counter(r["label"] for r in split_rows["test"]).items())},
        "landmarks": landmark_stats,
    }
    print("Gestures dataset ready:", json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def main() -> None:
    expr_summary = prepare_expressions()
    gest_summary = prepare_gestures()
    full_summary = {
        "expressions": expr_summary,
        "gestures": gest_summary,
        "img_size": IMG_SIZE,
        "hand_crop_margin": HAND_CROP_MARGIN,
        "seed": SEED,
    }
    out = PROCESSED_DATA_DIR / "dataset_summary.json"
    out.write_text(json.dumps(full_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n=== DONE: prepare_datasets.py -> {out} ===")


if __name__ == "__main__":
    main()

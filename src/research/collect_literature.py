"""Collect >= 330 unique, verified literature resources from GitHub, arXiv, and HuggingFace.

All requests run cleanly through documented APIs:
  - GitHub REST search API via authenticated `gh api`
  - arXiv Atom API (`export.arxiv.org/api/query`)
  - HuggingFace Hub REST API (`huggingface.co/api/{datasets,models}`)

Outputs:
  docs/literature/resources_catalog.json
  docs/literature/resources_catalog.csv
  docs/literature/resources_catalog.md
  docs/literature/literature_stats.json
"""

from __future__ import annotations

import src.common.env_setup  # noqa: F401 - pin caches inside project

import csv
import json
import os
import re
import subprocess
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.common.config import LITERATURE_DIR

USER_AGENT = "FaceHandVision-ResearchCollector/1.0 (Academic Study)"

THEME_META: dict[str, dict[str, Any]] = {
    "facial_expression": {
        "zh": "人脸表情识别 (FER)",
        "en": "Facial Expression Recognition",
        "keywords": [
            "facial expression", "emotion", "fer2013", "fer-2013", "raf-db", "rafdb",
            "affectnet", "micro-expression", "micro expression", "au detection",
            "action unit", "smile", "face emotion", "deepface", "hsemotion",
            "fer ", "expression recognition", "affect",
        ],
    },
    "hand_gesture": {
        "zh": "手势与手部关键点识别",
        "en": "Hand Gesture & Landmark Recognition",
        "keywords": [
            "gesture", "hagrid", "hand pose", "hand landmark", "hand tracking",
            "sign language", "asl", "finger", "rock paper scissors", "egocentric hand",
            "hand skeleton", "hand detection", "hand shape", "keypoint",
        ],
    },
    "multitask_affective": {
        "zh": "多任务视觉与情感计算融合",
        "en": "Multi-Task Vision & Affective Computing",
        "keywords": [
            "multi-task", "multitask", "affective", "multimodal", "multi-modal",
            "face and hand", "expression and gesture", "joint training", "shared backbone",
            "body language", "human behavior", "holistic",
        ],
    },
    "lightweight_backbone_edge": {
        "zh": "轻量化骨干网络与边缘推理",
        "en": "Lightweight Backbones & Edge Inference",
        "keywords": [
            "efficientnet", "mobilenet", "mobilevit", "shufflenet", "convnext",
            "lightweight", "onnx", "onnxruntime", "quantiz", "distill", "pruning",
            "edge", "cpu inference", "fast", "tiny", "micro", "timm", "model compression",
        ],
    },
    "xai_visualization_realtime": {
        "zh": "可解释性可视化 (Grad-CAM / XAI)",
        "en": "Explainable AI & CAM Visualization",
        "keywords": [
            "grad-cam", "gradcam", "cam ", "saliency", "explainab", "interpret",
            "heatmap", "attention map", "visualiz", "xai", "activation map",
        ],
    },
    "cv_gui_deployment": {
        "zh": "实时摄像头交互、GUI 与桌面封装",
        "en": "Real-Time Camera GUI & App Packaging",
        "keywords": [
            "pyside", "pyqt", "pyinstaller", "opencv", "webcam", "real-time",
            "realtime", "mediapipe", "desktop", "gui", "camera app", "stream",
            "tracking app", "packaging", "deployment",
        ],
    },
}


def normalize_text(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()


def canonical_url(url: str) -> str:
    u = (url or "").strip().rstrip("/")
    u = re.sub(r"^http://", "https://", u)
    u = re.sub(r"v\d+$", "", u) if "arxiv.org/abs/" in u else u
    return u.lower()


def classify_theme(title: str, description: str, tags: list[str] | None = None, hint: str = "") -> str:
    blob = f"{title} {description} {' '.join(tags or [])}".lower()
    scores: dict[str, int] = {}
    for theme, meta in THEME_META.items():
        score = sum(2 if kw in title.lower() else 1 for kw in meta["keywords"] if kw in blob)
        scores[theme] = score
    # Favor specific domain hints when scores tie or are zero
    if hint in scores:
        scores[hint] += 1
    best_theme = max(scores, key=lambda k: scores[k])
    if scores[best_theme] == 0:
        return hint or "cv_gui_deployment"
    return best_theme


def _extract_year(date_str: str | None) -> int | None:
    if not date_str:
        return None
    m = re.match(r"(\d{4})", str(date_str))
    return int(m.group(1)) if m else None


def fetch_github_repos() -> list[dict[str, Any]]:
    queries = [
        ("facial expression recognition pytorch", "facial_expression", 30),
        ("FER2013 emotion recognition", "facial_expression", 28),
        ("RAF-DB facial expression", "facial_expression", 25),
        ("hand gesture recognition mediapipe", "hand_gesture", 30),
        ("hagrid hand gesture", "hand_gesture", 25),
        ("real-time gesture recognition opencv", "hand_gesture", 28),
        ("multi-task vision efficientnet", "multitask_affective", 25),
        ("affective computing emotion recognition", "multitask_affective", 25),
        ("emotion detection webcam python", "cv_gui_deployment", 28),
        ("grad-cam visualization pytorch", "xai_visualization_realtime", 25),
        ("onnxruntime computer vision python", "lightweight_backbone_edge", 25),
        ("pyside6 opencv camera", "cv_gui_deployment", 25),
        ("mobilenet efficientnet pytorch lightweight", "lightweight_backbone_edge", 20),
    ]
    results: list[dict[str, Any]] = []
    for idx, (q, hint, per_page) in enumerate(queries, 1):
        encoded = urllib.parse.quote(q)
        endpoint = f"search/repositories?q={encoded}&sort=stars&order=desc&per_page={per_page}"
        print(f"[GitHub {idx}/{len(queries)}] Query: {q}")
        try:
            # Restore default XDG_CONFIG_HOME solely for the read-only `gh` plugin CLI shim
            gh_env = os.environ.copy()
            gh_env.pop("XDG_CONFIG_HOME", None)
            gh_env.pop("XDG_DATA_HOME", None)
            proc = subprocess.run(
                ["gh", "api", endpoint],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
                env=gh_env,
            )
            if proc.returncode != 0:
                print(f"  WARN gh api failed ({proc.returncode}): {proc.stderr[:180].strip()}")
                time.sleep(3.0)
                continue
            payload = json.loads(proc.stdout)
            items = payload.get("items", [])
            print(f"  -> fetched {len(items)} repos")
            for it in items:
                full_name = it.get("full_name", "")
                desc = (it.get("description") or "").strip().replace("\n", " ")
                topics = it.get("topics") or []
                results.append(
                    {
                        "source": "GitHub",
                        "id": f"gh:{full_name}",
                        "title": full_name,
                        "url": it.get("html_url", ""),
                        "authors": (it.get("owner") or {}).get("login", ""),
                        "year": _extract_year(it.get("pushed_at") or it.get("updated_at") or it.get("created_at")),
                        "created_year": _extract_year(it.get("created_at")),
                        "stars": int(it.get("stargazers_count") or 0),
                        "downloads": 0,
                        "likes": int(it.get("forks_count") or 0),
                        "language": it.get("language") or "",
                        "license": ((it.get("license") or {}).get("spdx_id") or ""),
                        "tags": topics[:8],
                        "summary": desc[:400],
                        "query": q,
                        "theme": classify_theme(full_name, desc, topics, hint),
                    }
                )
        except Exception as exc:
            print(f"  WARN GitHub query error: {exc}")
        time.sleep(2.3)  # respect 30 req/min search rate limit
    return results


def fetch_arxiv_papers() -> list[dict[str, Any]]:
    queries = [
        ('all:"facial expression recognition" AND (cat:cs.CV OR cat:cs.LG)', "facial_expression", 45),
        ('all:"hand gesture recognition" AND (cat:cs.CV OR cat:cs.HC)', "hand_gesture", 45),
        ('(all:"RAF-DB" OR all:"FER2013" OR all:"AffectNet") AND cat:cs.CV', "facial_expression", 40),
        ('(all:"HaGRID" OR all:"hand landmark" OR all:"skeleton hand gesture") AND cat:cs.CV', "hand_gesture", 40),
        ('(all:"multi-task" AND (all:"facial expression" OR all:"hand gesture")) AND cat:cs.CV', "multitask_affective", 35),
        ('(all:"Grad-CAM" AND (all:"expression" OR all:"gesture" OR all:"efficientnet")) AND cat:cs.CV', "xai_visualization_realtime", 25),
    ]
    ns = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
    results: list[dict[str, Any]] = []
    for idx, (q, hint, max_res) in enumerate(queries, 1):
        params = urllib.parse.urlencode(
            {
                "search_query": q,
                "start": 0,
                "max_results": max_res,
                "sortBy": "submittedDate",
                "sortOrder": "descending",
            }
        )
        url = f"https://export.arxiv.org/api/query?{params}"
        print(f"[arXiv {idx}/{len(queries)}] Query: {q}")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=30) as resp:
                xml_bytes = resp.read()
            root = ET.fromstring(xml_bytes)
            entries = root.findall("atom:entry", ns)
            print(f"  -> fetched {len(entries)} papers")
            for entry in entries:
                raw_id = (entry.findtext("atom:id", default="", namespaces=ns) or "").strip()
                arxiv_id = raw_id.rsplit("/", 1)[-1]
                title = re.sub(r"\s+", " ", (entry.findtext("atom:title", default="", namespaces=ns) or "").strip())
                summary = re.sub(r"\s+", " ", (entry.findtext("atom:summary", default="", namespaces=ns) or "").strip())
                published = (entry.findtext("atom:published", default="", namespaces=ns) or "").strip()
                authors = [
                    (a.findtext("atom:name", default="", namespaces=ns) or "").strip()
                    for a in entry.findall("atom:author", ns)
                ]
                cats = [c.attrib.get("term", "") for c in entry.findall("atom:category", ns) if c.attrib.get("term")]
                if not title or "Error" in title:
                    continue
                arxiv_clean = re.sub(r"v\d+$", "", arxiv_id)
                results.append(
                    {
                        "source": "arXiv",
                        "id": f"arxiv:{arxiv_clean}",
                        "title": title,
                        "url": f"https://arxiv.org/abs/{arxiv_clean}",
                        "authors": ", ".join(authors[:5]) + (" et al." if len(authors) > 5 else ""),
                        "year": _extract_year(published),
                        "created_year": _extract_year(published),
                        "stars": 0,
                        "downloads": 0,
                        "likes": 0,
                        "language": "Paper",
                        "license": "arXiv",
                        "tags": cats[:6],
                        "summary": summary[:450],
                        "query": q,
                        "theme": classify_theme(title, summary, cats, hint),
                    }
                )
        except Exception as exc:
            print(f"  WARN arXiv query error: {exc}")
        time.sleep(3.2)
    return results


def fetch_huggingface_items() -> list[dict[str, Any]]:
    dataset_queries = [
        ("facial-expression", "facial_expression", 15),
        ("fer2013", "facial_expression", 12),
        ("raf-db", "facial_expression", 12),
        ("hand-gesture", "hand_gesture", 15),
        ("hagrid", "hand_gesture", 12),
        ("sign-language", "hand_gesture", 12),
    ]
    model_queries = [
        ("facial-emotion", "facial_expression", 15),
        ("emotion-recognition", "facial_expression", 12),
        ("hand-gesture", "hand_gesture", 12),
        ("efficientnet", "lightweight_backbone_edge", 15),
        ("mobilenetv3", "lightweight_backbone_edge", 12),
    ]
    results: list[dict[str, Any]] = []

    def _query(kind: str, q: str, hint: str, limit: int) -> None:
        encoded = urllib.parse.quote(q)
        endpoint = "datasets" if kind == "dataset" else "models"
        url = f"https://huggingface.co/api/{endpoint}?search={encoded}&sort=downloads&direction=-1&limit={limit}"
        print(f"[HF {kind}] Query: {q}")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=20) as resp:
                items = json.loads(resp.read().decode("utf-8", "ignore"))
            print(f"  -> fetched {len(items)} {endpoint}")
            for it in items:
                item_id = it.get("id", "")
                if not item_id:
                    continue
                tags = [str(t) for t in (it.get("tags") or [])[:8]]
                card_url = (
                    f"https://huggingface.co/datasets/{item_id}"
                    if kind == "dataset"
                    else f"https://huggingface.co/{item_id}"
                )
                created = it.get("createdAt") or it.get("lastModified") or ""
                results.append(
                    {
                        "source": "HuggingFace Dataset" if kind == "dataset" else "HuggingFace Model",
                        "id": f"hf_{kind}:{item_id}",
                        "title": item_id,
                        "url": card_url,
                        "authors": item_id.split("/")[0] if "/" in item_id else "",
                        "year": _extract_year(created),
                        "created_year": _extract_year(created),
                        "stars": 0,
                        "downloads": int(it.get("downloads") or 0),
                        "likes": int(it.get("likes") or 0),
                        "language": "Dataset" if kind == "dataset" else "Model",
                        "license": next((t.split(":", 1)[1] for t in tags if t.startswith("license:")), ""),
                        "tags": tags,
                        "summary": f"HuggingFace {kind} ({it.get('pipeline_tag', 'vision')}) with {it.get('downloads', 0):,} downloads, {it.get('likes', 0)} likes.",
                        "query": q,
                        "theme": classify_theme(item_id, " ".join(tags), tags, hint),
                    }
                )
        except Exception as exc:
            print(f"  WARN HF {kind} query error: {exc}")
        time.sleep(0.4)

    for q, hint, limit in dataset_queries:
        _query("dataset", q, hint, limit)
    for q, hint, limit in model_queries:
        _query("model", q, hint, limit)
    return results


def deduplicate(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen_urls: set[str] = set()
    seen_titles: set[str] = set()
    unique: list[dict[str, Any]] = []
    for it in items:
        u = canonical_url(it.get("url", ""))
        t = normalize_text(it.get("title", ""))
        if not u or not t:
            continue
        if u in seen_urls or t in seen_titles:
            continue
        seen_urls.add(u)
        seen_titles.add(t)
        unique.append(it)
    return unique


def rank_item(it: dict[str, Any]) -> tuple[int, int, int]:
    return (
        int(it.get("stars") or 0),
        int(it.get("downloads") or 0),
        int(it.get("year") or 0),
    )


def write_outputs(items: list[dict[str, Any]]) -> dict[str, Any]:
    LITERATURE_DIR.mkdir(parents=True, exist_ok=True)
    # Sort within each theme by stars/downloads/year descending
    items_sorted = sorted(items, key=lambda x: (x["theme"], -rank_item(x)[0], -rank_item(x)[1], -rank_item(x)[2]))
    for i, it in enumerate(items_sorted, 1):
        it["index"] = i

    source_counts = dict(Counter(it["source"] for it in items_sorted))
    theme_counts = dict(Counter(it["theme"] for it in items_sorted))
    year_counts = dict(sorted(Counter(it["year"] for it in items_sorted if it.get("year") and 2015 <= it["year"] <= 2027).items()))

    top_github = sorted([it for it in items_sorted if it["source"] == "GitHub"], key=lambda x: -x["stars"])[:20]
    top_hf_datasets = sorted([it for it in items_sorted if it["source"] == "HuggingFace Dataset"], key=lambda x: -x["downloads"])[:15]
    top_hf_models = sorted([it for it in items_sorted if it["source"] == "HuggingFace Model"], key=lambda x: -x["downloads"])[:15]
    recent_arxiv = sorted([it for it in items_sorted if it["source"] == "arXiv"], key=lambda x: -(x["year"] or 0))[:25]

    stats = {
        "collected_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_unique": len(items_sorted),
        "source_counts": source_counts,
        "theme_counts": theme_counts,
        "theme_labels_zh": {k: v["zh"] for k, v in THEME_META.items()},
        "year_counts": {str(k): v for k, v in year_counts.items()},
        "top_github": [
            {"title": x["title"], "stars": x["stars"], "url": x["url"], "theme": x["theme"], "year": x["year"], "language": x["language"], "summary": x["summary"]}
            for x in top_github
        ],
        "top_hf_datasets": [
            {"title": x["title"], "downloads": x["downloads"], "likes": x["likes"], "url": x["url"], "theme": x["theme"]}
            for x in top_hf_datasets
        ],
        "top_hf_models": [
            {"title": x["title"], "downloads": x["downloads"], "likes": x["likes"], "url": x["url"], "theme": x["theme"]}
            for x in top_hf_models
        ],
        "recent_arxiv": [
            {"title": x["title"], "authors": x["authors"], "year": x["year"], "url": x["url"], "theme": x["theme"], "summary": x["summary"]}
            for x in recent_arxiv
        ],
    }

    # 1. JSON
    (LITERATURE_DIR / "resources_catalog.json").write_text(
        json.dumps({"stats": {"total_unique": len(items_sorted), "source_counts": source_counts, "theme_counts": theme_counts}, "items": items_sorted}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # 2. CSV
    fields = ["index", "source", "theme", "title", "url", "authors", "year", "stars", "downloads", "likes", "language", "license", "summary"]
    with (LITERATURE_DIR / "resources_catalog.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for it in items_sorted:
            w.writerow(it)

    # 3. Markdown catalog grouped by theme
    lines = [
        "# FaceHandVision 文献与开源资料目录",
        "",
        f"- **收集时间 (UTC)**: `{stats['collected_at_utc']}`",
        f"- **去重后有效条目总数**: **{len(items_sorted)} 篇/项**（要求 ≥ 300）",
        "- **来源分布**: " + "，".join(f"{k}: `{v}`" for k, v in sorted(source_counts.items())),
        "",
        "## 主题分布汇总",
        "",
        "| 主题类别 | 中文说明 | 条目数 |",
        "| :--- | :--- | ---: |",
    ]
    for theme_key, meta in THEME_META.items():
        lines.append(f"| `{theme_key}` | {meta['zh']} | {theme_counts.get(theme_key, 0)} |")
    lines.append("")

    for theme_key, meta in THEME_META.items():
        group = [it for it in items_sorted if it["theme"] == theme_key]
        lines.append(f"## {meta['zh']} ({len(group)} 项)")
        lines.append("")
        lines.append("| # | 来源 | 标题 / 仓库 | 年份 | 热度 (Stars/DL) | 简介 |")
        lines.append("| ---: | :--- | :--- | :---: | ---: | :--- |")
        for idx, it in enumerate(group, 1):
            metric = f"⭐ {it['stars']:,}" if it["stars"] > 0 else (f"⬇️ {it['downloads']:,}" if it["downloads"] > 0 else "—")
            title_clean = it["title"].replace("|", "\\|")
            summary_clean = (it["summary"] or "").replace("|", "\\|").replace("\n", " ")[:120]
            lines.append(f"| {idx} | {it['source']} | [{title_clean}]({it['url']}) | {it.get('year') or '—'} | {metric} | {summary_clean} |")
        lines.append("")

    (LITERATURE_DIR / "resources_catalog.md").write_text("\n".join(lines), encoding="utf-8")

    # 4. Stats JSON
    (LITERATURE_DIR / "literature_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return stats


def main() -> None:
    print("=== FaceHandVision Literature Collector ===")
    raw: list[dict[str, Any]] = []
    raw.extend(fetch_github_repos())
    raw.extend(fetch_arxiv_papers())
    raw.extend(fetch_huggingface_items())
    print(f"Total raw fetched: {len(raw)}")

    unique = deduplicate(raw)
    print(f"Total unique after deduplication: {len(unique)}")
    if len(unique) < 330:
        raise RuntimeError(f"Collected only {len(unique)} unique entries (target >= 330)")

    stats = write_outputs(unique)
    print("=== LITERATURE STATS ===")
    print("Total unique:", stats["total_unique"])
    print("By source:", stats["source_counts"])
    print("By theme:", stats["theme_counts"])
    print(f"Saved catalog to: {LITERATURE_DIR}")


if __name__ == "__main__":
    main()

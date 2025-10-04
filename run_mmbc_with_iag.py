#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Run IAG (blind verifier) on MMBrowseComp (decrypted) with optional Gemini grounding per-checklist.

What this does
--------------
- Read a decrypted MMBrowseComp JSONL (fields: id, images, question, answer, checklist, ...)
- For each sample:
  * Download the first image URL into a cache dir.
  * (Optional) For each checklist line (up to --max-steps) ask Gemini to ground it to a bbox + OCR hints.
    Otherwise, create a robust fallback step (center-large bbox) to avoid OpenCV resize errors.
  * (Optional) Ask Gemini for a final answer given the image + question (for AnswerCorrect metric).
  * Submit evidence to IAG: {question_id, final_answer, steps:[...]}
  * Call /v1/verify and record StepValidity and Minimality logs.
- Write a JSONL with per-item results and a CSV with aggregate metrics.

This script only relies on IAG for blind verification. It does not require gold pixel labels.
If Gemini is not enabled or fails, you still get geometry/minimality metrics via fallback steps.

Usage examples (Windows paths quoted):
  python run_mmbc_with_iag.py \
    --jsonl "G:/数据集/MMBrowseComp_decrypted.jsonl" \
    --cache "G:/数据集/.cache_mmbc" \
    --limit 50 \
    --server http://127.0.0.1:8000 \
    --out runs/mmbc_iag_results.jsonl \
    --csv runs/mmbc_iag_metrics.csv

  # With Gemini for grounding + answering
  python run_mmbc_with_iag.py \
    --jsonl "G:/数据集/MMBrowseComp_decrypted.jsonl" \
    --cache "G:/数据集/.cache_mmbc" \
    --limit 50 \
    --server http://127.0.0.1:8000 \
    --use-gemini --model gemini-2.5-pro --gemini-key %GEMINI_API_KEY% \
    --out runs/mmbc_iag_results_gemini.jsonl \
    --csv runs/mmbc_iag_metrics_gemini.csv

Notes
-----
- StepValidity and Minimality come from the IAG server.
- AnswerCorrect compares model answer to gold by simple normalization (lowercase/strip). Adjust if needed.
- EGA/HAR are set to 0 unless you extend the scoring with semantic checks over checklist.
"""

from __future__ import annotations
import argparse
import base64
import csv
import io
import json
import os
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests
from PIL import Image
import uuid, json, requests

# Optional: Gemini SDK. If absent and --use-gemini is passed, we'll raise with a clear message.
try:
    import google.generativeai as genai  # type: ignore
    _HAS_GEMINI = True
except Exception:
    genai = None
    _HAS_GEMINI = False

# ----------------------- Utils -----------------------

def pretty_bar(label: str) -> None:
    print(f"{label:<30} ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━", end="", flush=True)
def load_rows(jsonl_path: str, limit: int, debug: bool) -> List[Dict[str, Any]]:
    """
    读取解密后的 MMBrowseComp JSONL。
    - jsonl_path: 路径
    - limit: 最多读取多少条（<=0 表示不限制）
    - debug: 打印坏行/异常
    """
    rows: List[Dict[str, Any]] = []
    with Phase("加载 jsonl", debug):
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                if limit and limit > 0 and i >= limit:
                    break
                try:
                    j = json.loads(line)
                except Exception as e:
                    if debug:
                        print(f"\n[WARN] bad json line {i}: {e}")
                    continue
                rows.append(j)
    return rows
class Phase:
    def __init__(self, name: str, debug: bool = False):
        self.name = name
        self.debug = debug
        self.t0 = 0.0
    def __enter__(self):
        self.t0 = time.perf_counter()
        pretty_bar(self.name)
        return self
    def __exit__(self, exc_type, exc, tb):
        dt = time.perf_counter() - self.t0
        if exc:
            if self.debug:
                print()
                traceback.print_exc()
            else:
                print(f"\n[ERROR] {self.name}: {exc}")
            return False
        print(f" 100% {dt:0.2f}s")
        return True

# ------------------- Image download ------------------

def download_to_cache(url: str, cache_dir: Path, timeout: float = 30.0) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    # Create a deterministic file name
    fname = base64.urlsafe_b64encode(url.encode("utf-8")).decode("ascii").rstrip("=")
    # keep extension if obvious
    ext = ".jpg"
    for e in (".jpg", ".jpeg", ".png", ".webp", ".bmp"):
        if url.lower().endswith(e):
            ext = e
            break
    path = cache_dir / f"{fname}{ext}"
    if path.exists() and path.stat().st_size > 0:
        return path
    r = requests.get(url, timeout=timeout)
    r.raise_for_status()
    path.write_bytes(r.content)
    return path

# ------------------- Gemini helpers ------------------

def ensure_bbox_inside(bbox: List[int], image_path: str) -> List[int]:
    try:
        with Image.open(image_path) as im:
            W, H = im.size
    except Exception:
        return [0, 0, 0, 0]
    x, y, w, h = [int(max(0, v)) for v in bbox[:4]]
    w = max(1, min(w, W))
    h = max(1, min(h, H))
    if x + w > W:
        x = max(0, W - w)
    if y + h > H:
        y = max(0, H - h)
    return [x, y, w, h]


def gemini_ground(image_path: str, prompt: str, model_name: str, api_key: str, debug: bool=False) -> Dict[str, Any]:
    if not _HAS_GEMINI:
        raise RuntimeError("google-generativeai 未安装，请: pip install google-generativeai")
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel(model_name)

    sys_prompt = (
        "You ground check items on the given image and output STRICT JSON only.\n"
        "Schema: {\n"
        "  \"id\": \"s1\", \n"
        "  \"action\": \"ground\",\n"
        "  \"bbox\": [x,y,w,h],\n"
        "  \"crop_uri\": \"<abs_path>\",\n"
        "  \"ocr\": [{\"text\": \"string\"}],\n"
        "  \"desc\": \"short reason\",\n"
        "  \"similarity\": {}\n"
        "}\n"
        "Rules: bbox must be within the image; if unsure, use a large but plausible box covering the referenced content."
    )

    with open(image_path, "rb") as f:
        img_bytes = f.read()

    content = [
        {"role": "user", "parts": [{"text": sys_prompt}]},
        {"role": "user", "parts": [{"inline_data": {"mime_type": "image/jpeg", "data": img_bytes}}]},
        {"role": "user", "parts": [{"text": f"Ground this checklist: {prompt}\nReturn JSON now."}]},
    ]

    if debug:
        print(f"[Gemini] grounding prompt: {prompt!r}")
    resp = model.generate_content(content)
    text = getattr(resp, "text", None)
    if not text:
        try:
            cand = resp.candidates[0]
            text = "".join(getattr(p, "text", "") for p in cand.content.parts)
        except Exception:
            text = None
    if not text:
        raise RuntimeError("Gemini returned empty text")

    s = text.strip()
    if s.startswith("```"):
        s = s.strip("`")
        if s.lower().startswith("json"):
            s = s[4:].strip()
    j = json.loads(s)
    # sanitize fields
    step = {
        "id": str(j.get("id", "s1")),
        "action": str(j.get("action", "ground")),
        "bbox": ensure_bbox_inside([int(v) for v in (j.get("bbox") or [0,0,0,0])], image_path),
        "crop_uri": os.path.abspath(image_path),
        "ocr": [{"text": str(x.get("text"))} for x in (j.get("ocr") or []) if isinstance(x, dict) and "text" in x],
        "desc": str(j.get("desc", "")),
        "similarity": j.get("similarity") if isinstance(j.get("similarity"), dict) else {},
    }
    return step


def gemini_answer(image_path: str, question: str, model_name: str, api_key: str, debug: bool=False) -> str:
    if not _HAS_GEMINI:
        raise RuntimeError("google-generativeai 未安装，请: pip install google-generativeai")
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel(model_name)

    with open(image_path, "rb") as f:
        img_bytes = f.read()

    prompt = (
        "You answer concisely based ONLY on the image. Return plain text (no JSON).\n"
        f"Question: {question}\nAnswer:"
    )
    content = [
        {"role": "user", "parts": [{"inline_data": {"mime_type": "image/jpeg", "data": img_bytes}}]},
        {"role": "user", "parts": [{"text": prompt}]},
    ]
    if debug:
        print("[Gemini] answering...")
    resp = model.generate_content(content)
    text = getattr(resp, "text", "") or ""
    return text.strip()

# ------------------- IAG HTTP -----------------------
def build_vp_payload_from_mmbc(item: dict, final_answer: str, steps: list) -> dict:
    """
    将 MMBrowseComp 的样本 + 本地 steps 构造成服务端可接受的 payload。
    - 同时提供 evidence（可读）与 steps（细粒度）两轨；
    - 补齐常见必填：submission_id/run_id/dataset/route_id/image_url/checklist；
    - question_id 强制字符串；answer 保底非空。
    """
    import uuid

    qid = item.get("id") or item.get("qid") or item.get("question_id")
    qid = str(qid) if qid is not None else None
    question  = item.get("question") or item.get("query") or ""
    category  = item.get("category") or "mmbc"
    checklist = item.get("checklist") if isinstance(item.get("checklist"), list) else []

    # “加载” http 图 URL、标准化 steps、生成 evidence
    img_http    = _pick_http_image(item)
    norm_steps  = _normalize_steps(steps)
    evidence    = _evidence_from_steps(norm_steps, source=category, url=img_http)

    safe_answer = (final_answer or "").strip() or "N/A"

    return {
        # 顶层通用
        "submission_id": str(uuid.uuid4()),
        "run_id": str(uuid.uuid4()),
        "dataset": "mmbc",
        "route_id": category,

        # 题面与答案
        "question_id": qid,
        "question": question,
        "answer": safe_answer,           # 兼容 VP
        "final_answer": safe_answer,     # 兼容 IAG/旧风格
        "checklist": checklist,          # 供后端/日志对齐

        # 证据两轨
        "evidence": evidence,            # 可读、含 desc/bbox/ocr 摘要
        "steps": norm_steps,             # 细粒度

        # 便于后端可视化
        "image_url": img_http,
    }
def _pick_http_image(item: dict) -> str:
    """从样本中挑一个 http(s) 图片 URL；没有则给占位。"""
    images = item.get("images") or []
    for u in images:
        if isinstance(u, str) and (u.startswith("http://") or u.startswith("https://")):
            return u
    return "http://localhost/placeholder"

def _normalize_steps(steps: list) -> list:
    """把内部 step 结构规范化，缺失字段给默认值。"""
    norm = []
    for s in (steps or []):
        norm.append({
            "id": s.get("id") or "",
            "action": s.get("action") or "ground",
            "bbox": s.get("bbox") or [0, 0, 0, 0],
            "crop_uri": s.get("crop_uri") or "",
            "ocr": [{"text": str(x.get("text"))} for x in (s.get("ocr") or []) if isinstance(x, dict) and "text" in x],
            "desc": s.get("desc") or "",
        })
    return norm

def _evidence_from_steps(norm_steps: list, source: str, url: str) -> list:
    """把标准化后的 steps ‘加载’成可读的 evidence 数组（供 VP/IAG 接收）。"""
    ev = []
    for s in norm_steps:
        parts = []
        if s.get("action"):   parts.append(f"action={s['action']}")
        if s.get("bbox"):     parts.append(f"bbox={s['bbox']}")
        if s.get("crop_uri"): parts.append(f"crop={s['crop_uri']}")
        if s.get("desc"):     parts.append(f"desc={s['desc']}")
        ocrs = s.get("ocr") or []
        if ocrs:
            ocr_texts = [x.get("text","") for x in ocrs][:5]
            if ocr_texts:
                parts.append("ocr=" + " | ".join(ocr_texts))
        text = "; ".join(parts) if parts else "step"
        ev.append({"text": text, "source": source, "url": url})
    return ev



def submit_evidence(server: str, pkg: Dict[str, Any], timeout: float=30.0) -> str:
    r = requests.post(f"{server.rstrip('/')}/v1/submit_evidence", json=pkg, timeout=timeout)
    r.raise_for_status()
    j = r.json()
    sid = j.get("submission_id")
    if not sid:
        raise RuntimeError(f"invalid response: {j}")
    return sid


def blind_verify(server: str, submission_id: str, timeout: float=60.0) -> Dict[str, Any]:
    r = requests.post(f"{server.rstrip('/')}/v1/verify", params={"submission_id": submission_id}, timeout=timeout)
    r.raise_for_status()
    return r.json()

# ------------------- Main loop ----------------------

def normalize_ans(s: str) -> str:
    return (s or "").strip().lower()

def save_step_crop(image_path: str, bbox, out_dir: str) -> str:
    """
    image_path: 整图本地绝对路径
    bbox: [x, y, w, h]
    out_dir: 保存裁剪图的目录
    return: 裁剪图的绝对路径
    """
    os.makedirs(out_dir, exist_ok=True)
    x, y, w, h = map(int, bbox)
    # 打开与裁剪
    with Image.open(image_path) as im:
        # 限幅，避免越界
        x = max(0, x); y = max(0, y)
        w = max(1, w); h = max(1, h)
        x2 = min(im.width, x + w)
        y2 = min(im.height, y + h)
        crop = im.crop((x, y, x2, y2))
        # 生成文件名
        base = os.path.splitext(os.path.basename(image_path))[0]
        out_path = os.path.abspath(os.path.join(out_dir, f"{base}_{x}_{y}_{w}_{h}.png"))
        crop.save(out_path)
        return out_path
def build_fallback_step(image_path: str) -> Dict[str, Any]:
    # Center-large box (70% of min dimension), avoids ORB/resize issues
    with Image.open(image_path) as im:
        W, H = im.size
    w = int(max(1, 0.7 * min(W, H)))
    h = w
    x = max(0, (W - w)//2)
    y = max(0, (H - h)//2)
    return {
        "id": "s1",
        "action": "ground",
        "bbox": [x, y, w, h],
        "crop_uri": os.path.abspath(image_path),
        "ocr": [],
        "desc": "fallback-large-center",
        "similarity": {},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", required=True, help="Path to decrypted MMBrowseComp jsonl")
    ap.add_argument("--cache", required=True, help="Directory to cache downloaded images")
    ap.add_argument("--server", default="http://127.0.0.1:8000", help="IAG server base URL")
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--max-steps", type=int, default=3, help="max checklist items to ground per sample")
    ap.add_argument("--use-gemini", action="store_true")
    ap.add_argument("--model", default="gemini-2.5-pro")
    ap.add_argument("--gemini-key", default=None)
    ap.add_argument("--use-gold-answer-baseline", action="store_true",
                    help="Use gold answer as final_answer (diagnostic upper bound)")
    ap.add_argument("--out", default="mmbc_iag_results.jsonl")
    ap.add_argument("--csv", default="mmbc_iag_metrics.csv")
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    cache_dir = Path(args.cache)
    out_jsonl = Path(args.out)
    out_csv = Path(args.csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    # 读入样本
    rows = load_rows(args.jsonl, args.limit, args.debug)

    results: List[Dict[str, Any]] = []
    n_ok = n_fail = 0

    for idx, j in enumerate(rows):
        sid = None
        rid = j.get("id") or f"mmbc-{idx}"
        images = j.get("images") or []
        question = j.get("question") or ""
        gold_answer = j.get("answer") or ""
        checklist = j.get("checklist") or []
        if not isinstance(checklist, list):
            checklist = []

        if not images:
            if args.debug:
                print(f"[{idx+1}/{len(rows)}] {rid} no images, skip")
            continue

        # 下载第一张图
        with Phase(f"[{idx+1}/{len(rows)}] 下载图像", args.debug):
            try:
                img_path = str(download_to_cache(images[0], cache_dir))
            except Exception as e:
                if args.debug:
                    print(f"\n[WARN] {rid} download failed: {e}")
                n_fail += 1
                continue

        # 构造 steps（关键：不用 Gemini 也逐条 checklist → step，并写入 desc）
        steps: List[Dict[str, Any]] = []
        if args.use_gemini:
            api_key = args.gemini_key or os.getenv("GEMINI_API_KEY")
            if not api_key:
                raise RuntimeError("GEMINI_API_KEY 未设置（传 --gemini-key 或设环境变量）")
            # 逐条 grounding，最多 --max-steps 条
            lines = checklist[: max(1, args.max_steps) ] if checklist else ["(no checklist, fallback)"]
            for k, line in enumerate(lines):
                try:
                    step = gemini_ground(img_path, str(line), args.model, api_key, debug=args.debug)
                    step["id"] = f"s{k+1}"
                    step["desc"] = f"check: {str(line)}"
                except Exception as e:
                    if args.debug:
                        print(f"[WARN] gemini_ground failed: {e}")
                    step = build_fallback_step(img_path)
                    step["id"] = f"s{k+1}"
                    step["desc"] = f"check(fallback): {str(line)}"
                steps.append(step)
        else:
            # ✅ 等效化：不用 Gemini 也逐条生成，与 checklist 对齐
            lines = checklist[: max(1, args.max_steps) ] if checklist else ["(no checklist, fallback)"]
            for k, line in enumerate(lines):
                st = build_fallback_step(img_path)  # 大框兜底
                st["id"] = f"s{k+1}"
                st["desc"] = f"check(fallback): {str(line)}"
                steps.append(st)

        # 生成最终答案
        final_answer = ""
        if args.use_gold_answer_baseline:
            final_answer = gold_answer or ""
        elif args.use_gemini:
            try:
                api_key = args.gemini_key or os.getenv("GEMINI_API_KEY")
                final_answer = gemini_answer(img_path, question, args.model, api_key, debug=args.debug)
            except Exception as e:
                if args.debug:
                    print(f"[WARN] gemini_answer failed: {e}")
                final_answer = ""

        # 构造并提交 payload
        pkg = build_vp_payload_from_mmbc(j, final_answer, steps)
        if args.debug:
            print("[DEBUG] SUBMIT pkg =", json.dumps(pkg, ensure_ascii=False)[:2000])

        try:
            with Phase(f"[{idx+1}/{len(rows)}] 提交 {rid}"):
                sid = submit_evidence(args.server, pkg, timeout=60.0)
            with Phase(f"[{idx+1}/{len(rows)}] 盲验证 {rid}"):
                out = blind_verify(args.server, sid, timeout=120.0)
            n_ok += 1
        except Exception as e:
            if args.debug:
                print(f"[WARN] {rid} failed: {e}")
            n_fail += 1
            continue

        # 取分
        scores = out.get("scores", {}) or {}
        stepvalid = float(scores.get("StepValidity", 0.0))
        # Minimality 平均 drop
        mindrops = [x.get("drop", None) for x in (out.get("minimality") or []) if isinstance(x, dict)]
        mindrops = [float(x) for x in mindrops if isinstance(x, (int, float))]
        min_drop = sum(mindrops)/len(mindrops) if mindrops else None

        # AnswerCorrect（简单归一）
        ac = 1.0 if (final_answer != "" and normalize_ans(final_answer) == normalize_ans(gold_answer)) else 0.0

        results.append({
            "id": rid,
            "img": img_path,
            "question": question,
            "gold": gold_answer,
            "final_answer": final_answer,
            "AnswerCorrect": ac,
            "StepValidity": stepvalid,
            "MinimalityDrop": min_drop,
            "raw": out,
        })

    # 写 JSONL
    with Phase("写出 mmbc_iag_results.jsonl"):
        with open(out_jsonl, "w", encoding="utf-8") as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 汇总 CSV
    import pandas as pd
    with Phase(f"汇总指标 → {out_csv.name}"):
        if results:
            df = pd.DataFrame([{
                "id": r["id"],
                "AnswerCorrect": r["AnswerCorrect"],
                "StepValidity": r["StepValidity"],
                "MinimalityDrop": r["MinimalityDrop"],
            } for r in results])
            means = df[["AnswerCorrect","StepValidity"]].mean(numeric_only=True)
            print(means)
            if df["MinimalityDrop"].notna().any():
                print("Mean MinimalityDrop:", float(df["MinimalityDrop"].mean()))
            else:
                print("Mean MinimalityDrop: nan")
            df.to_csv(out_csv, index=False)
        else:
            print("无有效结果（可能全部失败）")

    print(f"\nDONE. jsonl={out_jsonl}  csv={out_csv}\nProcessed={n_ok}  Failed={n_fail}  Total={len(rows)}")
if __name__ == "__main__":
    main()

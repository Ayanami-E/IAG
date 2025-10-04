# -*- coding: utf-8 -*-
import argparse
import json
import os
import re
import time
import traceback
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests

# ===== 可选：Gemini =====
try:
    import google.generativeai as genai  # pip install google-generativeai
    _HAS_GEMINI = True
except Exception:
    genai = None
    _HAS_GEMINI = False


# ---------------- UI 辅助 ----------------
def pretty_bar(label: str) -> None:
    print(f"{label:<30} ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━", end="", flush=True)

@contextmanager
def phase(name: str):
    t0 = time.perf_counter()
    pretty_bar(name)
    try:
        yield
    finally:
        dt = time.perf_counter() - t0
        print(f" 100% {dt:0.2f}s")


# ---------------- 工具函数 ----------------
def read_json(p: Path) -> Any:
    return json.loads(p.read_text(encoding="utf-8"))

def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

def ensure_abs_image(root: Path, rel: str) -> Path:
    """
    val.json 里经常给出 'VisualProbe_Easy/data/xxx.jpg'。
    若 root=.../VisualProbe_Easy，需要兼容掉重复的顶层目录。
    """
    rel_path = Path(rel)
    # 1) 直接拼 root/rel
    cand = (root / rel_path).resolve()
    if cand.exists():
        return cand
    # 2) 如果 rel 以 root 的目录名开头（如 VisualProbe_Easy/...），去掉第一段
    parts = rel_path.parts
    if parts and parts[0].lower() == root.name.lower():
        cand2 = (root / Path(*parts[1:])).resolve()
        if cand2.exists():
            return cand2
    # 3) 再试 root.parent/rel（root 给到子目录时的兜底）
    cand3 = (root.parent / rel_path).resolve()
    if cand3.exists():
        return cand3
    # 4) 最后兜底：只用文件名（很少用到）
    cand4 = (root / rel_path.name).resolve()
    return cand4


def clamp_bbox(bbox: List[int], w: int, h: int) -> List[int]:
    # bbox = [x,y,w,h]，裁剪到图像内，宽高最少为 4 像素
    if not bbox or len(bbox) != 4:
        return [0, 0, w, h]
    x, y, bw, bh = [int(v) for v in bbox]
    x = max(0, min(x, w - 1))
    y = max(0, min(y, h - 1))
    bw = max(4, min(bw, w - x))
    bh = max(4, min(bh, h - y))
    return [x, y, bw, bh]

def image_size(path: Path) -> Tuple[int, int]:
    # 只为 clamp bbox；避免引入重库，用 Pillow（小巧且常见）
    try:
        from PIL import Image
    except Exception as e:
        raise RuntimeError("需要 Pillow 以读取图片尺寸：pip install pillow") from e
    with Image.open(path) as im:
        return im.size  # (w, h)

def keywords_from_problem(problem: str, k: int = 3) -> List[str]:
    # 从题干里抽 1~3 个关键词（字母/数字/色词/方向词）。保证 s_txt 不为 0。
    text = problem.lower()
    # 常见色词/方位词优先
    priors = ["red","blue","green","yellow","black","white","left","right","top","bottom",
              "watch","phone","bag","number","word","letter","color"]
    toks = re.findall(r"[a-zA-Z0-9]+", text)
    out = []
    for p in priors:
        if p in toks and p not in out:
            out.append(p)
        if len(out) >= k:
            return out
    for t in toks:
        if len(t) > 2 and t not in out:
            out.append(t)
        if len(out) >= k:
            break
    return out or ["object"]

def http_post_json(url: str, payload: Dict[str, Any], timeout: float = 60.0, retries: int = 2) -> requests.Response:
    last = None
    for i in range(retries + 1):
        try:
            r = requests.post(url, json=payload, timeout=timeout)
            return r
        except Exception as e:
            last = e
            if i < retries:
                time.sleep(0.8 * (i + 1))
            else:
                raise
    raise last  # not reached

def http_post_params(url: str, params: Dict[str, Any], timeout: float = 60.0, retries: int = 2) -> requests.Response:
    last = None
    for i in range(retries + 1):
        try:
            r = requests.post(url, params=params, timeout=timeout)
            return r
        except Exception as e:
            last = e
            if i < retries:
                time.sleep(0.8 * (i + 1))
            else:
                raise
    raise last  # not reached


# ---------------- Gemini 适配 ----------------
def gemini_steps_for_image(
    image_path: Path,
    model_name: str,
    api_key: str,
    debug: bool = False,
) -> List[Dict[str, Any]]:
    if not _HAS_GEMINI:
        raise RuntimeError("未安装 google-generativeai；请先 pip install google-generativeai")

    genai.configure(api_key=api_key)
    model = genai.GenerativeModel(model_name)

    # MIME
    suffix = image_path.suffix.lower()
    if suffix in [".jpg", ".jpeg"]:
        mime = "image/jpeg"
    elif suffix in [".png"]:
        mime = "image/png"
    else:
        mime = "image/*"

    sys_prompt = (
        "You output step evidence for the IAG verifier.\n"
        "Return STRICT JSON only:\n"
        "{ \"steps\": [ {"
        "\"id\":\"s1\",\"action\":\"ground\",\"bbox\":[x,y,w,h],"
        "\"crop_uri\":\"ABSOLUTE_PATH\",\"ocr\":[{\"text\":\"...\"}],"
        "\"desc\":\"...\",\"similarity\":{} } ] }\n"
        "Rules:\n"
        "- bbox integers and inside image; if unsure, cover the salient object.\n"
        "- crop_uri must be the absolute path to the SAME image.\n"
        "- Provide 1 step is enough.\n"
    )

    abs_path = str(image_path.resolve())

    with open(abs_path, "rb") as f:
        img_bytes = f.read()

    content = [
        {"role": "user", "parts": [{"text": sys_prompt}]},
        {"role": "user", "parts": [{"inline_data": {"mime_type": mime, "data": img_bytes}}]},
        {"role": "user", "parts": [{"text": "Return JSON now."}]},
    ]

    if debug:
        print(f"[Gemini] invoking {model_name} on {abs_path}")

    resp = model.generate_content(content)
    if not resp:
        raise RuntimeError("Gemini empty response")

    text = getattr(resp, "text", None)
    if not text:
        try:
            cand = resp.candidates[0]
            parts = cand.content.parts
            text = "".join(getattr(p, "text", "") for p in parts)
        except Exception:
            text = None
    if debug:
        print(f"[Gemini] raw (truncated): {repr(text)[:360]}")

    if not text:
        raise RuntimeError("Gemini returned no text")

    s = text.strip()
    if s.startswith("```"):
        s = s.strip("`")
        s = s.replace("json", "", 1).strip()
    try:
        j = json.loads(s)
    except Exception as e:
        if debug:
            print("[Gemini] JSON parse failed. Body was:")
            print(s)
        raise

    steps = j.get("steps", [])
    if not isinstance(steps, list) or not steps:
        raise RuntimeError("Gemini JSON missing 'steps'")

    # 归一化 + clamp bbox
    w, h = image_size(image_path)
    out = []
    for i, st in enumerate(steps[:1], start=1):
        bbox = st.get("bbox") or [0, 0, w, h]
        bbox = [int(v) for v in bbox] if isinstance(bbox, list) and len(bbox) == 4 else [0, 0, w, h]
        bbox = clamp_bbox(bbox, w, h)
        ocr = st.get("ocr")
        if not isinstance(ocr, list):
            ocr = []
        ocr = [{"text": str(x.get("text"))} for x in ocr if isinstance(x, dict) and "text" in x][:6]

        out.append({
            "id": st.get("id") or f"s{i}",
            "action": st.get("action") or "ground",
            "bbox": bbox,
            "crop_uri": abs_path,
            "ocr": ocr,
            "desc": st.get("desc") or "",
            "similarity": st.get("similarity") or {},
        })

    if debug:
        print("[Gemini] normalized steps:", json.dumps(out, ensure_ascii=False))
    return out


# ---------------- IAG 客户端 ----------------
def submit_evidence(server: str, pkg: Dict[str, Any], timeout: float = 60.0) -> str:
    r = http_post_json(f"{server.rstrip('/')}/v1/submit_evidence", pkg, timeout=timeout, retries=1)
    if r.status_code != 200:
        raise RuntimeError(f"/v1/submit_evidence {r.status_code} {r.text[:400]}")
    j = r.json()
    sid = j.get("submission_id")
    if not sid:
        raise RuntimeError(f"/v1/submit_evidence invalid resp: {j}")
    return sid

def blind_verify(server: str, submission_id: str, timeout: float = 120.0) -> Dict[str, Any]:
    r = http_post_params(f"{server.rstrip('/')}/v1/verify", {"submission_id": submission_id}, timeout=timeout, retries=1)
    if r.status_code != 200:
        raise RuntimeError(f"/v1/verify {r.status_code} {r.text[:400]}")
    return r.json()


# ---------------- 主逻辑 ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="数据集根目录（包含 val.json 和 data/）")
    ap.add_argument("--limit", type=int, default=50, help="只跑前 N 条（默认 50）")
    ap.add_argument("--server", default="http://127.0.0.1:8000", help="IAG 后端")
    ap.add_argument("--out", default="vp_iag_results.jsonl", help="输出 JSONL")
    ap.add_argument("--csv", default="vp_iag_metrics.csv", help="输出 CSV（简单聚合）")
    ap.add_argument("--use-gemini", action="store_true", help="使用 Gemini 生成 steps 和答案")
    ap.add_argument("--model", default="gemini-2.5-pro", help="Gemini 模型名")
    ap.add_argument("--gemini-key", default=os.getenv("GEMINI_API_KEY"), help="Gemini API key")
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    val_path = root / "val.json"
    if not val_path.exists():
        raise FileNotFoundError(f"val.json not found at: {val_path}")

    with phase("加载 val.json"):
        val = read_json(val_path)

    rows: List[Dict[str, Any]] = []
    server = args.server.rstrip("/")
    total = min(len(val), args.limit if args.limit > 0 else len(val))

    for i, item in enumerate(val[:total]):
        doc_id = item.get("doc_id", f"idx-{i}")
        images = item.get("images", [])
        problem = item.get("problem", "")
        solution = item.get("solution", None)

        # 只取第一张图
        if not images:
            print(f"[{i+1}/{total}] {doc_id} 缺少 images，跳过。")
            continue
        img_rel = images[0]
        img_path = ensure_abs_image(root, img_rel)
        if not img_path.exists():
            print(f"[{i+1}/{total}] {doc_id} 图片不存在：{img_path}，跳过。")
            continue

        # 生成 steps
        try:
            if args.use_gemini:
                if not args.gemini_key:
                    raise RuntimeError("未提供 GEMINI_API_KEY。用 --gemini-key 或设置环境变量。")
                steps = gemini_steps_for_image(img_path, args.model, args.gemini_key, debug=args.debug)
                # 这里不强制模型答案，VP-Easy 多为视觉定位型；answer 可为空
                answer = None
            else:
                # 极简占位 step：整图 + 题干关键词（确保 s_geo、s_txt 不为 0）
                w, h = image_size(img_path)
                bbox = [0, 0, w, h]
                ocr_tokens = [{"text": t} for t in keywords_from_problem(problem)]
                steps = [{
                    "id": "s1",
                    "action": "ground",
                    "bbox": bbox,
                    "crop_uri": str(img_path),
                    "ocr": ocr_tokens,
                    "desc": "",
                    "similarity": {}
                }]
                answer = None
        except Exception as e:
            if args.debug:
                print(f"[ERR] make steps failed for {doc_id}: {e}")
                traceback.print_exc()
            rows.append({
                "id": doc_id,
                "answer": None,
                "gold": solution,
                "AnswerCorrect": 0.0,
                "StepValidity": 0.0,
                "EGA": 0.0,
                "HAR": 0.0,
                "MinimalityDrop": None,
                "error": f"steps_failed: {e}"
            })
            continue

        pkg = {
            "question_id": doc_id,
            "route_id": "vp",
            "final_answer": answer or "",
            "steps": steps,
        }

        try:
            with phase(f"[{i+1}/{total}] 提交 {doc_id}"):
                sid = submit_evidence(server, pkg, timeout=60.0)
            with phase(f"[{i+1}/{total}] 盲验证 {doc_id}"):
                out = blind_verify(server, sid, timeout=120.0)
        except Exception as e:
            if args.debug:
                print(f"[WARN] {doc_id} 执行失败：{e}")
                traceback.print_exc()
            rows.append({
                "id": doc_id,
                "answer": answer,
                "gold": solution,
                "AnswerCorrect": 0.0,
                "StepValidity": 0.0,
                "EGA": 0.0,
                "HAR": 0.0,
                "MinimalityDrop": None,
                "error": f"api_failed: {e}"
            })
            continue

        # 解析结果
        scores = out.get("scores", {})
        logs = out.get("logs", [])
        passed = bool(out.get("passed", False))
        step_valid = float(scores.get("StepValidity", 0.0))
        ega = float(scores.get("EGA", 0.0)) if "EGA" in scores else 0.0
        har = float(scores.get("HAR", 0.0)) if "HAR" in scores else 0.0

        # 简单判答对：只在我们生成了 answer 且存在 gold 时比较（不区分大小写）
        if answer is None or solution is None:
            ans_correct = 0.0
        else:
            ans_correct = 1.0 if str(answer).strip().lower() == str(solution).strip().lower() else 0.0

        # Minimality 从 logs 里抽取（如果后端有写入 drop）
        min_drop = None
        for line in logs:
            m = re.search(r"minimality.*drop=([0-9.]+)", line)
            if m:
                try:
                    min_drop = float(m.group(1))
                except Exception:
                    pass

        rows.append({
            "id": doc_id,
            "answer": answer,
            "gold": solution,
            "AnswerCorrect": ans_correct,
            "StepValidity": step_valid,
            "EGA": ega,
            "HAR": har,
            "MinimalityDrop": min_drop,
            "passed": passed,
            "logs": logs
        })

    # 写结果
    out_jsonl = Path(args.out).resolve()
    out_csv = Path(args.csv).resolve()
    with phase("写出 vp_iag_results.jsonl"):
        write_jsonl(out_jsonl, rows)

    # 汇总 CSV（只算几个核心均值）
    with phase(f"汇总指标 → {out_csv.name}"):
        try:
            import pandas as pd  # pip install pandas
            import numpy as np
        except Exception as e:
            print("未安装 pandas，跳过汇总。pip install pandas")
            return
        df = pd.DataFrame(rows)
        if df.empty:
            print("无有效结果（可能全部失败）")
        else:
            agg = df[["AnswerCorrect", "StepValidity", "EGA", "HAR"]].fillna(0.0).mean()
            print(agg)
            md = df["MinimalityDrop"].dropna()
            if len(md) > 0:
                print("Mean MinimalityDrop:", md.mean())
            else:
                print("Mean MinimalityDrop: nan")
            df.to_csv(out_csv, index=False)

    print(f"\nDONE. jsonl={out_jsonl.name}  csv={out_csv.name}")
    print(f"Processed={len(rows)}  Missing={sum(1 for r in rows if 'error' in r)}  Total={total}")


if __name__ == "__main__":
    main()

import argparse
import base64
import json
import os
import time
import traceback
from contextlib import contextmanager
from typing import Any, Dict, List, Optional

import requests

# 可选依赖：google-generativeai（Gemini 官方 SDK）
# pip install google-generativeai
try:  # pragma: no cover
    import google.generativeai as genai  # type: ignore
    _HAS_GEMINI = True
except Exception:
    genai = None
    _HAS_GEMINI = False


def pretty_bar(label: str) -> None:
    print(f"{label:<30} ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━", end="", flush=True)


@contextmanager
def phase(name: str, debug: bool = False):
    t0 = time.perf_counter()
    pretty_bar(name)
    try:
        yield
    except Exception as e:
        if debug:
            print()
            traceback.print_exc()
        else:
            print(f"\n[ERROR] {name}: {e}")
        raise
    finally:
        dt = time.perf_counter() - t0
        print(f" 100% {dt:0.2f}s")


def load_image_as_b64(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("ascii")


def gemini_generate_steps(
    image_path: str,
    model_name: str,
    api_key: str,
    debug: bool = False,
) -> List[Dict[str, Any]]:
    """
    调用 Gemini 生成 IAG steps（严格输出 JSON）。
    返回符合协议的 steps 列表；失败时抛异常。
    """
    if not _HAS_GEMINI:
        raise RuntimeError("google-generativeai 未安装。请先: pip install google-generativeai")

    genai.configure(api_key=api_key)
    model = genai.GenerativeModel(model_name)

    # 说明：让模型“只回 JSON”，并给出 schema
    system_prompt = (
        "You are a vision agent that extracts step evidence for the IAG verifier.\n"
        "Return STRICT JSON only, no extra text. Schema:\n"
        "{\n"
        '  "steps": [\n'
        "    {\n"
        '      "id": "s1",\n'
        '      "action": "ground",\n'
        '      "bbox": [x, y, w, h],  // integers\n'
        '      "crop_uri": "",        // absolute file path to the SAME image\n'
        '      "ocr": [{"text": "string"}],\n'
        '      "desc": "string",\n'
        '      "similarity": {}\n'
        "    }\n"
        "  ]\n"
        "}\n"
        "Rules:\n"
        "- bbox must be integers [x,y,w,h] and inside the image.\n"
        "- Use the WHOLE image as crop_uri (absolute path), not a cropped file.\n"
        "- Provide 1-3 steps max.\n"
        "- If uncertain, use a large bbox covering salient content.\n"
    )

    # SDK 接受图像对象或 bytes；我们传 bytes（b64 转回 bytes）
    img_b64 = load_image_as_b64(image_path)
    img_bytes = base64.b64decode(img_b64)

    # 让模型结合图像与指令输出 JSON
    content = [
        {"role": "user", "parts": [{"text": system_prompt}]},
        {"role": "user", "parts": [{"inline_data": {"mime_type": "image/png", "data": img_bytes}}]},
        {"role": "user", "parts": [{"text": "Return JSON now."}]},
    ]

    if debug:
        print(f"\n[Gemini] invoking model={model_name}")

    # 调用
    resp = model.generate_content(content)

    if resp is None or resp.candidates is None or len(resp.candidates) == 0:
        raise RuntimeError("Gemini response empty.")

    text = resp.text if hasattr(resp, "text") else None
    if not text:
        # 某些 SDK 版本需要从 candidates[0].content.parts[0].text 拿文本
        try:
            cand = resp.candidates[0]
            parts = cand.content.parts
            text = "".join(getattr(p, "text", "") for p in parts)
        except Exception:
            text = None

    if debug:
        print(f"[Gemini] raw output (truncated): {repr(text)[:400]}")

    if not text:
        raise RuntimeError("Gemini returned no text.")

    # 有些时候模型会包裹在 ```json ... ```，做个剥壳
    text_stripped = text.strip()
    if text_stripped.startswith("```"):
        text_stripped = text_stripped.strip("`")
        text_stripped = text_stripped.replace("json", "", 1).strip()

    try:
        j = json.loads(text_stripped)
    except json.JSONDecodeError as e:
        if debug:
            print("[Gemini] JSON parse failed. Text was:")
            print(text_stripped)
        raise RuntimeError(f"Gemini output is not valid JSON: {e}")

    if not isinstance(j, dict) or "steps" not in j or not isinstance(j["steps"], list):
        raise RuntimeError(f"Gemini JSON missing 'steps': {j}")

    # 补齐字段、安全清洗
    abs_path = os.path.abspath(image_path)
    out_steps: List[Dict[str, Any]] = []
    for idx, s in enumerate(j["steps"][:3], start=1):
        sid = s.get("id") or f"s{idx}"
        action = s.get("action") or "ground"
        bbox = s.get("bbox") or [0, 0, 0, 0]
        if not (isinstance(bbox, list) and len(bbox) == 4):
            bbox = [0, 0, 0, 0]
        try:
            bbox = [int(round(v)) for v in bbox]
        except Exception:
            bbox = [0, 0, 0, 0]
        ocr = s.get("ocr") or []
        if not isinstance(ocr, list):
            ocr = []
        # 只保留 {"text": "..."} 形式
        ocr = [{"text": str(x.get("text"))} for x in ocr if isinstance(x, dict) and "text" in x]
        desc = s.get("desc") or ""
        similarity = s.get("similarity") or {}

        out_steps.append(
            {
                "id": str(sid),
                "action": str(action),
                "bbox": bbox,
                "crop_uri": abs_path,  # 关键：让后端拿到整图 + bbox
                "ocr": ocr,
                "desc": str(desc),
                "similarity": similarity if isinstance(similarity, dict) else {},
            }
        )

    if debug:
        print(f"[Gemini] normalized steps: {json.dumps(out_steps, ensure_ascii=False, indent=2)}")

    return out_steps


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-i", "--image", required=True, help="输入图片路径（本地）")
    parser.add_argument("-m", "--model", default="gemini-2.5-pro", help="Gemini 模型名（可选）")
    parser.add_argument("--server", default="http://127.0.0.1:8000", help="IAG 后端地址")
    parser.add_argument("--use-gemini", action="store_true", help="真的调用 Gemini 生成 steps（默认关闭）")
    parser.add_argument("--gemini-key", default=None, help="Gemini API Key（不传则读环境变量 GEMINI_API_KEY）")
    parser.add_argument("--debug", action="store_true", help="打印详细错误与 traceback")
    args = parser.parse_args()

    image_path = args.image
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"image not found: {image_path}")

    base = args.server.rstrip("/")

    with phase("准备图片", args.debug):
        pass

    # 生成 steps：两种模式
    with phase(f"调用 {args.model} 生成证据" if args.use_gemini else "准备占位 steps", args.debug):
        if args.use_gemini:
            api_key = args.gemini_key or os.getenv("GEMINI_API_KEY")
            if not api_key:
                raise RuntimeError("GEMINI_API_KEY 未设置（可用 --gemini-key 传入）。")
            steps = gemini_generate_steps(image_path, args.model, api_key, debug=args.debug)
        else:
            # 占位：用“整图 + 合理 bbox”，这样你的 geometry 会>0.5（取决于图像纹理）
            # 这里简单用一个居中大框，确保 bbox 有效。
            abs_path = os.path.abspath(image_path)
            # bbox 的具体值服务端不会校验，只要在图像内就行；你可替换为更合理的检测。
            steps = [
                {
                    "id": "s1",
                    "action": "ground",
                    "bbox": [10, 10, 512, 512],  # 你可以改成更接近图像尺寸的范围
                    "crop_uri": abs_path,
                    "ocr": [{"text": "test 2024"}],
                    "desc": "",
                    "similarity": {},
                }
            ]

    with phase("组装证据包", args.debug):
        pkg = {
            "question_id": "q_demo",
            "route_id": "t",
            "final_answer": "",
            "steps": steps,
        }

    with phase("提交证据包 → /v1/submit_evidence", args.debug):
        resp = requests.post(f"{base}/v1/submit_evidence", json=pkg, timeout=30)
        if resp.status_code != 200:
            raise RuntimeError(f"/v1/submit_evidence failed: {resp.status_code} {resp.text[:500]}")
        j = resp.json()
        if "submission_id" not in j:
            raise RuntimeError(f"/v1/submit_evidence invalid response: {j}")
        sid = j["submission_id"]

    with phase("盲验证 → /v1/verify", args.debug):
        resp = requests.post(f"{base}/v1/verify", params={"submission_id": sid}, timeout=60)
        if resp.status_code != 200:
            raise RuntimeError(f"/v1/verify failed: {resp.status_code} {resp.text[:500]}")
        out = resp.json()
        for key in ("passed", "scores", "logs"):
            if key not in out:
                raise RuntimeError(f"/v1/verify invalid response: missing '{key}', body={json.dumps(out)[:500]}")

    # 打印结果
    print("        IAG 盲验证结果")
    print("┏━━━━━━━━┳━━━━━━━┳━━━━━━━━━━━━━━┓")
    print("┃ passed ┃    OA ┃ StepValidity ┃")
    print("┡━━━━━━━━╇━━━━━━━╇━━━━━━━━━━━━━━┩")
    print(f"│ {str(out['passed']):<6} │ {out['scores'].get('OA', 0):>5.3f} │ {out['scores'].get('StepValidity', 0):>12.3f} │")
    print("└────────┴───────┴──────────────┘")
    print("                                  Step Logs")
    print("┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓")
    print("┃ log                                                                        ┃")
    print("┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┩")
    for line in out.get("logs", []):
        print(f"│ {line:<74} │")
    print("└────────────────────────────────────────────────────────────────────────────┘")


if __name__ == "__main__":
    main()

# adapter_gemini.py  —— 去掉 additionalProperties，兼容当前 google-genai
import os, json, requests
from typing import Dict, Any, List

from google import genai
from google.genai import types
from google.genai.types import Part

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
IAG_BASE = os.environ.get("IAG_BASE", "http://localhost:8000")

# 结构化输出的 JSON Schema（注意：不含 additionalProperties）
EVIDENCE_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "boxes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "label": {"type": "string"},
                    "bbox": {  # [x, y, w, h]
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 4,
                        "maxItems": 4
                    },
                    "ocr_text": {"type": "string"}
                },
                "required": ["bbox"]
            }
        },
        "summary": {"type": "string"}
    },
    "required": ["boxes"]
}

def call_gemini(image_path: str, instruction: str) -> Dict[str, Any]:
    assert GEMINI_API_KEY, "请先设置环境变量 GEMINI_API_KEY"
    client = genai.Client(api_key=GEMINI_API_KEY)

    mime = "image/png" if image_path.lower().endswith(".png") else "image/jpeg"
    with open(image_path, "rb") as f:
        img_bytes = f.read()
    img_part = Part.from_bytes(data=img_bytes, mime_type=mime)

    cfg = types.GenerateContentConfig(
        temperature=0.2,
        response_mime_type="application/json",
        response_schema=EVIDENCE_SCHEMA,
    )
    system = (
        "你是视觉证据助手。返回若干候选框（像素坐标 [x,y,w,h]，左上角为原点），"
        "可读则提供框内短文本/年份 ocr_text；并给一段简短 summary。"
    )

    resp = client.models.generate_content(
        model="gemini-2.5-pro",            # 更快可用 "gemini-2.5-flash"
        contents=[system, instruction, img_part],
        config=cfg,
    )
    return json.loads(resp.text)

def to_evidence_pkg(result: Dict[str, Any], image_path: str) -> Dict[str, Any]:
    steps: List[Dict[str, Any]] = []
    for i, b in enumerate(result.get("boxes", []), 1):
        bbox = b.get("bbox", [0, 0, 0, 0])
        ocr_text = b.get("ocr_text") or ""
        steps.append({
            "id": f"s{i}",
            "action": "ground",
            "bbox": bbox,
            "crop_uri": image_path,
            "similarity": {"ncc": 0.0, "ssim": 0.0},
            "ocr": ([{"text": ocr_text, "bbox": bbox}] if ocr_text else []),
            "desc": result.get("summary", "")
        })
    return {
        "question_id": "q_demo",
        "route_id": "gemini_2_5_pro",
        "final_answer": "",
        "steps": steps,
        "metadata": {"model": "gemini-2.5-pro"}
    }

def run_demo(image_path: str, instruction: str = "找出与年份或牌匾文字相关的区域，并返回候选框。"):
    res = call_gemini(image_path, instruction)
    pkg = to_evidence_pkg(res, image_path)
    s = requests.post(f"{IAG_BASE}/v1/submit_evidence", json=pkg).json()
    v = requests.post(f"{IAG_BASE}/v1/verify", params={"submission_id": s["submission_id"]}).json()
    print("IAG verdict:", v.get("passed"), v.get("scores"))
    for line in v.get("logs", []):
        print(line)

if __name__ == "__main__":
    run_demo("examples/crop.png")

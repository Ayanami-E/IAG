from __future__ import annotations
import re
from typing import List
from ..schemas import OCRSpan, TextSpec

def score_text(ocr: List[OCRSpan] | None, spec: TextSpec | None) -> float:
    if not ocr or not spec:
        return 0.0
    txt = " ".join([o.text for o in ocr if getattr(o, "text", None)])
    score = 0.0
    # regex
    try:
        if spec.regex and re.search(spec.regex, txt, flags=re.IGNORECASE):
            score += 0.6
    except re.error:
        pass
    # year range
    if spec.year_range:
        y0, y1 = spec.year_range
        years = [int(y) for y in re.findall(r"\b(19|20)\d{2}\b", txt)]
        # 上面的分组会只匹配 19/20，换完整匹配：
        years = [int(y) for y in re.findall(r"\b(?:19|20)\d{2}\b", txt)]
        if any(y0 <= y <= y1 for y in years):
            score += 0.4
    # 回退：只要有文本就给基础分，避免断层
    if score == 0.0 and txt.strip():
        score = 0.5
    return min(1.0, score)

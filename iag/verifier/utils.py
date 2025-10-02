from __future__ import annotations
from typing import List, Optional, Dict, Any
import os, numpy as np, cv2, yaml
import math

def read_img(path: str) -> Optional[np.ndarray]:
    if not path or not os.path.exists(path):
        return None
    # imdecode 兼容中文路径
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)

def crop_by_bbox(img: np.ndarray, bbox: List[float]) -> Optional[np.ndarray]:
    if img is None or not bbox:
        return None
    h, w = img.shape[:2]
    x, y, bw, bh = [int(round(v)) for v in bbox]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(w, x + bw), min(h, y + bh)
    if x0 >= x1 or y0 >= y1:
        return None
    return img[y0:y1, x0:x1].copy()

def geom_mean(vals, weights):
    eps = 1e-6
    total = sum(weights)
    exps = [w/total for w in weights]
    acc = 1.0
    for v, e in zip(vals, exps):
        acc *= max(float(v), eps) ** e
    return float(acc)

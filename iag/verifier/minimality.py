from __future__ import annotations
import numpy as np, cv2, random
from .utils import geom_mean

def occlude(img, ratio=0.1):
    if img is None: 
        return None
    h,w = img.shape[:2]
    area = int(h*w*ratio)
    side = int(max(2, (area) ** 0.5))
    x = random.randint(0, max(0, w-side))
    y = random.randint(0, max(0, h-side))
    out = img.copy()
    cv2.rectangle(out, (x,y), (x+side, y+side), (0,0,0), -1)
    return out

def minimality_pass(score_fn, crop, delta_min=0.30):
    """score_fn: lambda img -> step_score_float"""
    S = score_fn(crop)
    S_ = score_fn(occlude(crop))
    return (S - S_) >= delta_min

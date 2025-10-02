# iag/verifier/geometry.py
from __future__ import annotations

def score_geometry(bbox) -> float:
    """占位实现：只要有 bbox 就给基础分，后续再接 ORB+RANSAC。"""
    return 0.5 if bbox else 0.0

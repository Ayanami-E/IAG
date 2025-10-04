# iag/verifier/geometry.py
from __future__ import annotations
from typing import Iterable, Optional
import numpy as np
import cv2


def _clamp_bbox(bbox, width: int, height: int):
    x, y, w, h = [int(round(float(v))) for v in bbox]
    # 允许传入负值，这里统一钳制
    x = max(0, min(width - 1, x))
    y = max(0, min(height - 1, y))
    # 若 w/h 异常或超过边界，强行落在图内且至少为 1
    w = max(1, min(width - x, w))
    h = max(1, min(height - y, h))
    return x, y, w, h


def _to_gray_u8(img: np.ndarray) -> np.ndarray:
    if img.ndim == 3 and img.shape[2] == 3:
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    elif img.ndim == 2:
        g = img
    else:
        # 不认识的格式，直接创建一个空图触发回退
        return np.zeros((0, 0), dtype=np.uint8)
    if g.dtype != np.uint8:
        # 安全转为 uint8，避免 ORB 内部类型分支导致的异常
        g = cv2.normalize(g, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return g

def score_geometry(bbox, image_bgr) -> float:
    try:
        if image_bgr is None or image_bgr.size == 0:
            return 0.5
        H, W = image_bgr.shape[:2]
        x, y, bw, bh = _clip_bbox_to_image(bbox, W, H)
        crop = image_bgr[y:y+bh, x:x+bw]
        if crop is None or crop.size == 0:
            return 0.5

        # 统一最小尺度，防止 ORB 抽不到 keypoints
        target_min = 128
        ch, cw = crop.shape[:2]
        if min(ch, cw) < target_min:
            scale = target_min / float(min(ch, cw))
            new_w = max(1, int(cw * scale))
            new_h = max(1, int(ch * scale))
            crop = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        gray_full = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        gray_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

        orb = cv2.ORB_create(nfeatures=1000)
        k1, d1 = orb.detectAndCompute(gray_crop, None)
        k2, d2 = orb.detectAndCompute(gray_full, None)
        if d1 is None or d2 is None or len(k1) < 10 or len(k2) < 10:
            return 0.5

        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        matches = bf.knnMatch(d1, d2, k=2)
        good = []
        for m in matches:
            if len(m) == 2 and m[0].distance < 0.75 * m[1].distance:
                good.append(m[0])
        score = min(1.0, len(good) / 200.0)  # 粗略归一
        return float(score)
    except Exception:
        # 任意异常一律软返回
        return 0.5

from __future__ import annotations
from typing import Optional
import numpy as np
import cv2

# 可选依赖：未安装时优雅降级
try:  # pragma: no cover
    from ultralytics import YOLO  # type: ignore
except Exception:  # pragma: no cover
    YOLO = None


def imread_unicode(path: str) -> Optional[np.ndarray]:
    """
    兼容中文/空格/长路径的读图函数。
    """
    if not path:
        return None
    try:
        data = np.fromfile(path, dtype=np.uint8)
    except (FileNotFoundError, OSError):
        return None
    if data.size == 0:
        return None
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    return img


class YoloPresence:
    """
    YOLOv8 存在性打分器：
    - score(image_bgr, bbox=None) -> [0,1]
    - bbox 缺失/越界/近似全图时，直接对整图检测
    """
    def __init__(self, weights: str = "yolov8n.pt", conf: float = 0.25, iou: float = 0.50):
        self.conf = conf
        self.iou = iou
        self._model = None
        if YOLO is None:
            return
        try:
            self._model = YOLO(weights)
        except Exception:
            self._model = None

    def score(self, image_bgr: Optional[np.ndarray], bbox=None) -> float:
        if image_bgr is None or image_bgr.size == 0:
            return 0.0
        if self._model is None:
            return 0.0

        H, W = image_bgr.shape[:2]
        use_full = bbox is None
        if not use_full:
            try:
                x, y, w, h = [int(round(v)) for v in bbox]
            except Exception:
                use_full = True
            else:
                if w <= 1 or h <= 1 or x < 0 or y < 0 or x >= W or y >= H or (w * h) >= 0.9 * (W * H):
                    use_full = True

        crop = image_bgr if use_full else image_bgr[y:y+h, x:x+w]
        if crop is None or crop.size == 0:
            return 0.0
        try:
            pred = self._model.predict(crop, conf=self.conf, iou=self.iou, verbose=False)[0]
        except Exception:
            return 0.0
        if pred is None or len(pred.boxes) == 0:
            return 0.0
        return float(pred.boxes.conf.max().item())

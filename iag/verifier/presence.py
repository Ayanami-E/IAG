from __future__ import annotations
from typing import Optional
import os, numpy as np, cv2
from skimage.metrics import structural_similarity as ssim

from .utils import read_img

class YOLOWrapper:
    """可选：装不上就优雅降级为 None。"""
    def __init__(self, weights: str = "yolov8n.pt", conf: float = 0.25, iou: float = 0.50, enabled: bool = True):
        self.model = None
        self.conf, self.iou = conf, iou
        if not enabled:
            return
        try:
            from ultralytics import YOLO
            self.model = YOLO(weights)
        except Exception:
            self.model = None

    def score(self, img: Optional[np.ndarray]) -> float:
        if img is None or self.model is None:
            return 0.0
        try:
            res = self.model.predict(img, conf=self.conf, iou=self.iou, verbose=False)[0]
            if res.boxes is None or len(res.boxes) == 0:
                return 0.0
            return float(res.boxes.conf.max().item())
        except Exception:
            return 0.0

def template_score(crop: Optional[np.ndarray], templates) -> float:
    """NCC/SSIM 最大值。templates = golden.presence.templates"""
    if crop is None or not templates:
        return 0.0
    crop_g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    best = 0.0
    for t in templates:
        tpl = read_img(t.crop)
        if tpl is None: 
            continue
        tpl_g = cv2.cvtColor(tpl, cv2.COLOR_BGR2GRAY)
        # 尺寸自适应
        th, tw = tpl_g.shape[:2]
        ch, cw = crop_g.shape[:2]
        if th > ch or tw > cw:
            scale = min(ch/max(th,1), cw/max(tw,1))
            if 0 < scale < 1:
                tpl_g = cv2.resize(tpl_g, (max(1,int(tw*scale)), max(1,int(th*scale))), cv2.INTER_AREA)
        # NCC
        res = cv2.matchTemplate(crop_g, tpl_g, cv2.TM_CCOEFF_NORMED)
        ncc = float(res.max()) if res.size else 0.0
        # SSIM（对齐窗口）
        try:
            yx = np.unravel_index(res.argmax(), res.shape)
            y0, x0 = int(yx[0]), int(yx[1])
            win = crop_g[y0:y0+tpl_g.shape[0], x0:x0+tpl_g.shape[1]]
            sscore = ssim(win, tpl_g, data_range=max(1, int(win.max()) - int(win.min()))) if win.size and win.shape==tpl_g.shape else 0.0
        except Exception:
            sscore = 0.0
        best = max(best, ncc, sscore)
    return best

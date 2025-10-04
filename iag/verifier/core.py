from __future__ import annotations
from typing import Tuple, List, Optional, Dict, Any
import os
import random
import numpy as np

from ..schemas import EvidencePackage, GoldenFeature, Verdict, StepScore, StepResult
from .config import Calibration, load_global_cfg
from .presence import YoloPresence, imread_unicode
from .geometry import score_geometry
from .text import score_text
from .utils import geom_mean


class Verifier:
    """
    Presence(YOLO) + Geometry(ORB/RANSAC) + Text + Minimality(遮挡复算)
    - 协议保持不变
    - minimality 仅记录日志，不参与 ok 判定
    """

    def __init__(
        self,
        calib: Calibration,
        weights: Tuple[float, float, float] = (0.45, 0.35, 0.20),
        cfg: Optional[Dict[str, Any]] = None,
    ):
        self.cal = calib
        self.weights = weights
        self.cfg = cfg if cfg is not None else load_global_cfg(os.path.join("configs", "default.yaml"))

        # ---- YOLO 配置 ----
        ycfg = (self.cfg.get("yolo") or {})
        self.yolo_enabled = bool(ycfg.get("enabled", False))
        self.yolo = None
        if self.yolo_enabled:
            self.yolo = YoloPresence(
                weights=ycfg.get("weights", "yolov8n.pt"),
                conf=float(ycfg.get("conf", 0.25)),
                iou=float(ycfg.get("iou", 0.50)),
            )
            if getattr(self.yolo, "_model", None) is None:
                self.yolo_enabled = False

        # YOLO 无检出/异常时的保底分，避免几何平均被 0 拖死
        self.presence_floor = float(ycfg.get("floor", 0.50))

        try:
            yolo_loaded = bool(self.yolo_enabled and getattr(self.yolo, "_model", None) is not None)
            print(f"[IAG] YOLO enabled={self.yolo_enabled} loaded={yolo_loaded} floor={self.presence_floor}")
        except Exception:
            pass

        # ---- Minimality 配置（只写日志，不 gate）----
        mcfg = (self.cfg.get("minimality") or {})
        self.min_enabled = bool(mcfg.get("enabled", False))
        self.min_drop_ratio = float(mcfg.get("drop_ratio", 0.10))
        self.min_delta = float(mcfg.get("delta_min", 0.30))
        self._rng = random.Random()

    # ------- 聚合 -------
    def aggregate(self, s_presence: float, s_geo: float, s_txt: float) -> float:
        return geom_mean([s_presence, s_geo, s_txt], list(self.weights))

    # ------- Presence -------
    def _presence_score(self, image: Optional[np.ndarray], bbox, has_crop: bool) -> float:
        """
        - YOLO 可用 → 用 bbox（异常或近全图则用整图）；无检出则回退 presence_floor
        - YOLO 不可用 → 有图直接给 presence_floor
        """
        if image is None or image.size == 0:
            return 0.0 if not has_crop else (self.presence_floor if not self.yolo_enabled else 0.0)

        use_bbox = bool(bbox)
        if use_bbox:
            H, W = image.shape[:2]
            try:
                x, y, w, h = [int(round(v)) for v in bbox]
            except Exception:
                use_bbox = False
            else:
                if w <= 1 or h <= 1 or x < 0 or y < 0 or x >= W or y >= H or (w * h) >= 0.9 * (W * H):
                    use_bbox = False

        if self.yolo_enabled and self.yolo is not None:
            try:
                s = float(self.yolo.score(image, bbox if use_bbox else None))
                return s if s > 0.0 else self.presence_floor
            except Exception:
                return self.presence_floor

        return self.presence_floor

    # ------- Minimality（只日志）-------
    def _minimality_check(
        self,
        image: np.ndarray,
        bbox,
        has_crop: bool,
        s_presence: float,
        s_geo: float,
        s_txt: float,
    ) -> Tuple[bool, float]:
        if image is None or image.size == 0 or not bbox:
            return False, 0.0
        H, W = image.shape[:2]
        x, y, w, h = [int(round(v)) for v in bbox]
        x = max(0, min(W - 1, x))
        y = max(0, min(H - 1, y))
        w = max(1, min(W - x, w))
        h = max(1, min(H - y, h))
        crop = image[y:y+h, x:x+w]
        if crop.size == 0:
            return False, 0.0

        occluded = crop.copy()
        ch, cw = occluded.shape[:2]
        mh = max(1, int(round(ch * self.min_drop_ratio)))
        mw = max(1, int(round(cw * self.min_drop_ratio)))
        mh = min(mh, ch)
        mw = min(mw, cw)
        ry = self._rng.randint(0, max(0, ch - mh))
        rx = self._rng.randint(0, max(0, cw - mw))
        occluded[ry:ry+mh, rx:rx+mw] = 0

        altered = image.copy()
        altered[y:y+h, x:x+w] = occluded

        original_step = self.aggregate(s_presence, s_geo, s_txt)
        new_presence = self._presence_score(altered, bbox, has_crop)
        new_geo = score_geometry(bbox, altered)
        new_step = self.aggregate(new_presence, new_geo, s_txt)
        delta = original_step - new_step
        return (delta >= self.min_delta), float(delta)

    # ------- Step -------
    def score_step(self, step, golden) -> Tuple[StepScore, List[str]]:
        image: Optional[np.ndarray] = None
        if hasattr(step, "image") and isinstance(step.image, np.ndarray):
            image = step.image
        elif isinstance(step.crop_uri, str):
            image = imread_unicode(step.crop_uri)

        has_crop = image is not None
        s_presence = self._presence_score(image, step.bbox, has_crop)
        s_geo = score_geometry(step.bbox, image)  # 无整图或失败回 0.5
        s_txt = score_text(step.ocr, golden.text if golden else None)

        s_step = self.aggregate(s_presence, s_geo, s_txt)
        votes = int(s_presence > self.cal.t_p) + int(s_geo > self.cal.t_g) + int(s_txt > self.cal.t_t)

        # minimality：只加日志，不 gate
        extra_logs: List[str] = []
        if (
            self.min_enabled
            and image is not None
            and image.size
            and step.bbox
            and s_step > self.cal.t_step
            and votes >= self.cal.K
        ):
            passed_min, delta = self._minimality_check(image, step.bbox, has_crop, s_presence, s_geo, s_txt)
            extra_logs.append(f"minimality {step.id} drop={delta:.2f} pass={passed_min}")

        score = StepScore(
            s_presence=s_presence,
            s_geo=s_geo,
            s_txt=s_txt,
            s_step=s_step,
            votes=votes,
            minimality_pass=True,  # 协议保持 True
        )
        return score, extra_logs

    def verify(self, submission: EvidencePackage, golden: GoldenFeature) -> Verdict:
        results: List[StepResult] = []
        logs: List[str] = []
        for s in submission.steps:
            score, min_logs = self.score_step(s, golden)
            ok = (score.s_step > self.cal.t_step) and (score.votes >= self.cal.K)
            results.append(StepResult(step_id=s.id, ok=ok, score=score))
            logs.append(
                f"step={s.id} s_presence={score.s_presence:.2f} s_geo={score.s_geo:.2f} s_txt={score.s_txt:.2f} s_step={score.s_step:.2f} votes={score.votes} ok={ok}"
            )
            logs.extend(min_logs)
        passed = all(r.ok for r in results) if results else False
        scores = {
            "OA": float(passed),
            "StepValidity": sum(1 for r in results if r.ok) / max(len(results), 1),
        }
        return Verdict(passed=passed, scores=scores, logs=logs, step_results=results)

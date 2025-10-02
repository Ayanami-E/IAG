from __future__ import annotations
from typing import Tuple, List, Optional
import os

from ..schemas import EvidencePackage, GoldenFeature, Verdict, StepScore, StepResult
from .config import Calibration, load_global_cfg
from .utils import read_img, crop_by_bbox, geom_mean
from .presence import YOLOWrapper, template_score
from .text import score_text
from .geometry import score_geometry
# from .minimality import minimality_pass   # 需要时再启用

class Verifier:
    def __init__(self, calib: Calibration, weights: Tuple[float,float,float]=(0.45,0.35,0.20)):
        self.cal = calib
        self.weights = weights

        cfg = load_global_cfg(os.path.join("configs","default.yaml"))
        ycfg = (cfg.get("yolo") or {})
        self.yolo = YOLOWrapper(
            weights=ycfg.get("weights","yolov8n.pt"),
            conf=float(ycfg.get("conf",0.25)),
            iou=float(ycfg.get("iou",0.5)),
            enabled=bool(ycfg.get("enabled", False)),
        )

    # --- Step scoring ---
    def score_presence(self, step, golden, crop_img) -> float:
        s_yolo = self.yolo.score(crop_img)
        s_tpl  = template_score(crop_img, golden.presence.templates if golden.presence else [])
        stub   = 0.5 if step.crop_uri else 0.0  # 回退
        return max(stub, s_yolo, s_tpl)

    def score_step(self, step, golden) -> StepScore:
        base = read_img(step.crop_uri) if step.crop_uri else None
        crop = crop_by_bbox(base, step.bbox) if (base is not None and step.bbox) else (base if base is not None else None)

        sp = self.score_presence(step, golden, crop)
        sg = score_geometry(step.bbox)
        st = score_text(step.ocr, golden.text if golden else None)

        s_step = geom_mean([sp, sg, st], list(self.weights))
        votes = int(sp > self.cal.t_p) + int(sg > self.cal.t_g) + int(st > self.cal.t_t)

        return StepScore(
            s_presence=sp, s_geo=sg, s_txt=st,
            s_step=s_step, votes=votes, minimality_pass=True
        )

    def verify(self, submission: EvidencePackage, golden: GoldenFeature) -> Verdict:
        results: List[StepResult] = []
        for s in submission.steps:
            sc = self.score_step(s, golden)
            ok = (sc.s_step > self.cal.t_step) and (sc.votes >= self.cal.K) and sc.minimality_pass
            results.append(StepResult(step_id=s.id, ok=ok, score=sc))
        passed = all(r.ok for r in results) if results else False
        scores = {
            "OA": float(passed),
            "StepValidity": sum(1 for r in results if r.ok) / max(len(results), 1),
        }
        logs = [
            f"step={r.step_id} s_presence={r.score.s_presence:.2f} s_geo={r.score.s_geo:.2f} s_txt={r.score.s_txt:.2f} s_step={r.score.s_step:.2f} votes={r.score.votes} ok={r.ok}"
            for r in results
        ]
        return Verdict(passed=passed, scores=scores, logs=logs, step_results=results)

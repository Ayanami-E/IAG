from __future__ import annotations
from typing import List, Optional, Dict, Any, Tuple
from pydantic import BaseModel, Field

# -------- Golden Features --------
class Template(BaseModel):
    crop: str
    ncc_min: Optional[float] = None
    ssim_min: Optional[float] = None

class KeypointRef(BaseModel):
    kps: Optional[str] = None

class PresenceSpec(BaseModel):
    class_name: Optional[str] = Field(None, alias="class")
    templates: List[Template] = []
    keypoints: Optional[KeypointRef] = None

class GeometrySpec(BaseModel):
    roi: Optional[List[float]] = None
    shape: Optional[str] = None

class TextSpec(BaseModel):
    regex: Optional[str] = None
    year_range: Optional[Tuple[int, int]] = None

class Weights(BaseModel):
    presence: float = 0.45
    geometry: float = 0.35
    text: float = 0.20

class GoldenFeature(BaseModel):
    feature_id: str
    version: int = 1
    sources: List[str] = []
    presence: Optional[PresenceSpec] = None
    geometry: Optional[GeometrySpec] = None
    text: Optional[TextSpec] = None
    weights: Weights = Weights()

# -------- Evidence Package --------
class OCRSpan(BaseModel):
    text: str
    bbox: Optional[List[float]] = None

class KeypointMatch(BaseModel):
    src: Optional[List[List[float]]] = None
    dst: Optional[List[List[float]]] = None
    inliers: Optional[int] = None
    H: Optional[List[List[float]]] = None

class EvidenceStep(BaseModel):
    id: str
    action: str
    bbox: Optional[List[float]] = None
    mask_rle: Optional[str] = None
    crop_uri: Optional[str] = None
    similarity: Optional[Dict[str, float]] = None
    keypoints: Optional[KeypointMatch] = None
    ocr: Optional[List[OCRSpan]] = None
    desc: Optional[str] = None

class EvidencePackage(BaseModel):
    question_id: str
    route_id: Optional[str] = None
    final_answer: Optional[str] = None
    steps: List[EvidenceStep]
    metadata: Optional[Dict[str, Any]] = None

# -------- Verdict --------
class StepScore(BaseModel):
    s_presence: float = 0.0
    s_geo: float = 0.0
    s_txt: float = 0.0
    s_step: float = 0.0
    votes: int = 0
    minimality_pass: bool = True

class StepResult(BaseModel):
    step_id: str
    ok: bool
    score: StepScore

class Verdict(BaseModel):
    passed: bool
    scores: Dict[str, float] = {}
    logs: List[str] = []
    step_results: List[StepResult] = []

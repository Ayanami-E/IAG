from __future__ import annotations
from dataclasses import dataclass
import yaml

@dataclass
class Calibration:
    t_p: float = 0.75
    t_g: float = 0.70
    t_t: float = 0.80
    t_step: float = 0.78
    K: int = 2
    delta_min: float = 0.30

    @classmethod
    def from_yaml(cls, path: str) -> "Calibration":
        with open(path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        calib = (cfg.get("calib") or {})
        vals = {}
        for k in cls.__annotations__.keys():
            if k in calib:
                vals[k] = calib[k]
        return cls(**vals)

def load_global_cfg(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}

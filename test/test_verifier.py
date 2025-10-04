import sys
from pathlib import Path

import numpy as np
import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from iag.verifier import Verifier, Calibration
from iag.schemas import EvidencePackage, EvidenceStep, OCRSpan, GoldenFeature, TextSpec


def _create_test_image(path):
    img = (np.random.rand(256, 256, 3) * 255).astype(np.uint8)
    cv2.imwrite(str(path), img)


def test_presence_geometry_minimality(tmp_path):
    img_path = tmp_path / "sample.png"
    _create_test_image(img_path)

    submission = EvidencePackage(
        question_id="q_demo",
        steps=[
            EvidenceStep(
                id="s1",
                action="ground",
                bbox=[10, 10, 120, 120],
                crop_uri=str(img_path),
                ocr=[OCRSpan(text="test entry 2024")],
            )
        ],
    )

    golden = GoldenFeature(
        feature_id="golden",
        text=TextSpec(regex="test"),
    )

    calib = Calibration(t_p=0.1, t_g=0.1, t_t=0.1, t_step=0.1, K=1, delta_min=0.0)

    cfg = {
        "yolo": {"enabled": False},
        "minimality": {"enabled": True, "drop_ratio": 0.1, "delta_min": 0.0},
    }

    verifier = Verifier(calib=calib, cfg=cfg)
    verdict = verifier.verify(submission, golden)

    assert "StepValidity" in verdict.scores
    assert any("step=s1" in line for line in verdict.logs)
    assert any(line.startswith("minimality s1") for line in verdict.logs)

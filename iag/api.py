from fastapi import FastAPI, HTTPException, Query
import json, os
from .schemas import EvidencePackage, GoldenFeature
from .verifier import Verifier, Calibration

app = FastAPI(title="IAG Gateway (Step 1)", version="0.1.0")

SUBMISSIONS = {}
VERDICTS = {}

@app.post('/v1/submit_evidence')
def submit_evidence(pkg: EvidencePackage):
    import uuid
    sid = str(uuid.uuid4())
    SUBMISSIONS[sid] = pkg
    return {"submission_id": sid}

@app.post('/v1/verify')
def verify(submission_id: str = Query(...), golden_feature_path: str = "examples/golden_feature.json"):
    if submission_id not in SUBMISSIONS:
        raise HTTPException(status_code=404, detail="submission_id not found")
    pkg = SUBMISSIONS[submission_id]

    try:
        with open(golden_feature_path, 'r', encoding='utf-8') as f:
            gjs = json.load(f)
        golden = GoldenFeature(**gjs)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"failed to load golden feature: {e}")

    calib = Calibration.from_yaml(os.path.join('configs', 'default.yaml'))
    v = Verifier(calib=calib).verify(pkg, golden)
    VERDICTS[submission_id] = v
    return v

@app.get('/v1/submission/{sid}')
def get_submission(sid: str):
    if sid not in SUBMISSIONS:
        raise HTTPException(status_code=404, detail="submission_id not found")
    return {"submission": SUBMISSIONS[sid], "verdict": VERDICTS.get(sid)}

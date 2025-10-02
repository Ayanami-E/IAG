#!/usr/bin/env bash
set -euo pipefail
# 前置：已在本目录启动 IAG API（另一个终端）：uvicorn iag.api:app --reload --port 8000
: "${GEMINI_API_KEY:?请先 export GEMINI_API_KEY=你的key}"
export IAG_BASE="http://localhost:8000"
python adapter_gemini.py

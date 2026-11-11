#!/usr/bin/env bash
# Article 1 (SIMPAT): blocks E1 screening and E0 on LesSerwer.
# Usage: nohup bash scripts/pipeline_e0_e1.sh 12 > pipeline_e0_e1.log 2>&1 &
# Progress: wc -l results/*/runs.jsonl ; status in pipeline_e0_e1.status
set -euo pipefail
cd "$(dirname "$0")/.."
WORKERS="${1:-12}"
PY=.venv/bin/python
echo RUNNING > pipeline_e0_e1.status
trap 'echo FAIL > pipeline_e0_e1.status' ERR
date -u +"start %FT%TZ"
$PY -I -m pytest -q -p no:cacheprovider
# E1 screening first (short runs); confirmation needs lean_candidates set afterwards.
$PY -I scripts/run_design.py --block E1_lean --workers "$WORKERS"
$PY -I scripts/run_design.py --block E0_jirs_consistency --workers "$WORKERS"
$PY -I scripts/run_design.py --block E0_horizon --workers "$WORKERS"
date -u +"end %FT%TZ"
echo DONE > pipeline_e0_e1.status

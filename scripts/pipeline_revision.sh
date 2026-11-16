#!/usr/bin/env bash
# Article 1 (Autonomous Robots): revision block R1 (post hoc, exploratory).
set -euo pipefail
cd "$(dirname "$0")/.."
WORKERS="${1:-12}"
PY=.venv/bin/python
echo RUNNING > pipeline_revision.status
trap "echo FAIL > pipeline_revision.status" ERR
date -u +"start %FT%TZ"
sha256sum configs/design_art1.yaml configs/design_art1_revision.yaml scripts/run_design.py
$PY -I scripts/run_design.py --design configs/design_art1_revision.yaml --block R1_handoff --workers "$WORKERS"
date -u +"end %FT%TZ"
echo DONE > pipeline_revision.status

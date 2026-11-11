#!/usr/bin/env bash
# Article 1 (SIMPAT): supplementary blocks S1-S3 (added after E2-E10, exploratory).
# Usage: setsid nohup bash scripts/pipeline_supplement.sh 8 > pipeline_supplement.log 2>&1 < /dev/null &
set -euo pipefail
cd "$(dirname "$0")/.."
WORKERS="${1:-8}"
PY=.venv/bin/python
echo RUNNING > pipeline_supplement.status
trap 'echo FAIL > pipeline_supplement.status' ERR
date -u +"start %FT%TZ"
sha256sum configs/design_art1.yaml configs/design_art1_supplement.yaml
for block in S1_substitute S2_idle_positioning S3_elevator_scv; do
  date -u +"block $block %FT%TZ"
  $PY -I scripts/run_design.py --design configs/design_art1_supplement.yaml --block "$block" --workers "$WORKERS"
done
date -u +"end %FT%TZ"
echo DONE > pipeline_supplement.status

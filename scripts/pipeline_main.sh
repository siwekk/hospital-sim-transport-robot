#!/usr/bin/env bash
# Article 1 (SIMPAT): blocks E2-E10 with the frozen design.
# Usage: setsid nohup bash scripts/pipeline_main.sh 12 > pipeline_main.log 2>&1 < /dev/null &
set -euo pipefail
cd "$(dirname "$0")/.."
WORKERS="${1:-12}"
PY=.venv/bin/python
echo RUNNING > pipeline_main.status
trap 'echo FAIL > pipeline_main.status' ERR
date -u +"start %FT%TZ"
sha256sum configs/design_art1.yaml
for block in E2_main E3_elevator E4_passengers E5_pickup_ablation E6_fleet_charging \
             E7_cleaning E8_layout E9_lhs E10_mission_log; do
  date -u +"block $block %FT%TZ"
  $PY -I scripts/run_design.py --block "$block" --workers "$WORKERS"
done
date -u +"end %FT%TZ"
echo DONE > pipeline_main.status

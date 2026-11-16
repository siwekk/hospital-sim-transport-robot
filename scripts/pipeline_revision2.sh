#!/usr/bin/env bash
# Article 1 (Autonomous Robots): revision blocks R2 (elevator groups) and R3 (robot use of elevators).
set -euo pipefail
cd "$(dirname "$0")/.."
WORKERS="${1:-12}"
PY=.venv/bin/python
echo RUNNING > pipeline_revision2.status
trap "echo FAIL > pipeline_revision2.status" ERR
date -u +"start %FT%TZ"
sha256sum configs/design_art1.yaml configs/design_art1_revision.yaml scripts/run_design.py src/hospital_sim/*.py data/processed/elevator_node_cars.json
$PY -I -m pytest tests -q -p no:cacheprovider
for block in R2_elevator_groups R3_robot_elevator; do
  date -u +"block $block %FT%TZ"
  $PY -I scripts/run_design.py --design configs/design_art1_revision.yaml --block "$block" --workers "$WORKERS"
done
date -u +"end %FT%TZ"
echo DONE > pipeline_revision2.status

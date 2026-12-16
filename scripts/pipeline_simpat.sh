#!/bin/bash
# First server: block M1_model_factorial and shard 2/3 of M2_sobol. Afterwards the same host ran
# shards 0/3 and 1/3 with --reverse (results_rev0, results_rev1) until both hosts met.
set -e
cd "$(dirname "$0")/.."
P=.venv/bin/python
D=configs/design_art1_simpat.yaml
echo "start $(date -u +%FT%TZ)"
sha256sum configs/design_art1.yaml $D configs/sobol_sample_N512.json scripts/run_design.py src/hospital_sim/simulation.py data/processed/combined_parameters.json
echo "block M1_model_factorial $(date -u +%FT%TZ)"
$P scripts/run_design.py --design $D --block M1_model_factorial --workers 15
echo "block M2_sobol shard 2/3 $(date -u +%FT%TZ)"
$P scripts/run_design.py --design $D --block M2_sobol --shard 2/3 --workers 15
echo "end $(date -u +%FT%TZ)"

#!/bin/bash
# Second server: cross-host check and shards 0/3 and 1/3 of M2_sobol (see the Zenodo README, version 1.2).
cd "$(dirname "$0")/.."
P=.venv/bin/python
D=configs/design_art1_simpat.yaml
echo "start $(date -u +%FT%TZ)"
sha256sum configs/design_art1.yaml $D configs/sobol_sample_N512.json scripts/run_design.py src/hospital_sim/simulation.py data/processed/combined_parameters.json
# cross-host check: first 12 jobs of E2_main, compared later with the runs of the first server
$P scripts/run_design.py --block E2_main --limit 12 --workers 12 --out results_hostcheck
$P scripts/run_design.py --design $D --block M2_sobol --shard 0/3 --workers 17 --out results_s0 > shard0.log 2>&1 &
$P scripts/run_design.py --design $D --block M2_sobol --shard 1/3 --workers 17 --out results_s1 > shard1.log 2>&1 &
wait
echo "end $(date -u +%FT%TZ)"

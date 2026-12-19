# Modeling choices can reverse dispatch rankings in hospital delivery robot simulations

**Krzysztof Siwek**<sup>1</sup> and **Aleksandra Świetlicka**<sup>2</sup>

<sup>1</sup> Faculty of Electrical Engineering, Warsaw University of Technology, Warsaw, Poland
<sup>2</sup> Institute of Automatic Control and Robotics, Poznań University of Technology, Poznań, Poland

Code version 1.2.2 includes the experiment that adds the mean elevator wait to a fixed delay (block M4).

A discrete-event model (Python 3.12, SimPy 4.1) replays 33,079 transport requests of the University Medical Center Freiburg on its pathway network. It includes pickup travel, a shared elevator bank (or, as a variant, the 34 recorded elevator groups), passenger traffic, charging, cleaning, and handoffs that occupy the transporters (or, as a bracket, staff outside the transporter pool). The study is a conditional scenario analysis: outcome levels are not estimates for the Freiburg hospital.

- **Code** (this repository): simulator, experiment runner, analysis scripts, tests.
- **Replication data** includes outputs for all 24,773 runs reported in the article, along with experiment designs, manifests, and analysis tables. [Zenodo 1.3](https://doi.org/10.5281/zenodo.25410007)
- **Input data**: transport requests and pathway network from Hess and Stampa, <https://doi.org/10.5281/zenodo.19085901>. The derived model inputs are in `data/processed/`.

## Layout

```
src/hospital_sim/   simulator: demand, routing (incl. elevator groups), entities, simulation,
                    queueing approximations
configs/            hospital and robot configuration; designs design_art1.yaml (frozen),
                    design_art1_supplement.yaml, design_art1_revision.yaml,
                    design_art1_simpat.yaml, design_art1_simpat_r2.yaml and
                    design_art1_simpat_r3.yaml (post hoc blocks); sobol_sample_N512.json
scripts/            run_design.py (runner), run_factorial_cars.py (block M3), run_delay_wait.py (block M4), analyze_*.py, validate_model.py, strengthen_offline.py,
                    elevator_groups.py, check_identity.py, reconcile_preprint.py,
                    make_assets.py, make_assets_simpat.py and make_assets_review.py (figures
                    and tables of the article),
                    make_sobol_sample.py, pipeline_*.sh
tests/              model, routing, dispatch accounting, queueing and change-specific tests
data/processed/     combined_parameters.json (Freiburg + MIMIC-IV demo task mix),
                    elevator_node_cars.json (cars per elevator node, from num_resources),
                    mimic_parameters.json
```

## Setup

Use Python 3.12 for the pinned replication environment. Create a virtual environment and activate it before running the commands below.

```bash
python -m venv .venv
source .venv/bin/activate  # macOS and Linux
python -m pip install -r requirements.txt
```

On Windows, run these commands in PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Tests

```bash
python -m pytest -q -p no:cacheprovider
```

The suite has 52 tests. Four compare against material that is not part of this repository and are skipped when it is absent: equality with the earlier simulator of the preprint (arXiv:2610.05971, three tests) and equality with outputs of a related study (one test).

## Reproducing the experiments

The designs define the experimental blocks of the article, 24,773 runs in total, about 110 core-hours. `design_art1.yaml` also holds a 20-run consistency block (`E0_jirs_consistency`) that the article does not report.

| Design file | Blocks |
|---|---|
| `configs/design_art1.yaml` (frozen before any comparison of rules) | E0 run length, E1 roster calibration, E2 main comparison, E3 elevator bank, E4 passenger traffic, E5 pickup travel, E6 fleet and charging, E7 cleaning, E8 layout, E9 global sensitivity, E10 mission log |
| `configs/design_art1_supplement.yaml` (post hoc) | S1 extra transporters, S2 idle positioning, S3 elevator bank with hourly logging |
| `configs/design_art1_revision.yaml` (post hoc) | R1 handoffs outside the transporter pool, R2 recorded elevator groups, R3 robot use of elevators, R4 roster sweep, R5 elevator allowance α |
| `configs/design_art1_simpat.yaml` (post hoc) | M1 factorial experiment over three modeling choices, M2 Sobol design (sample in `configs/sobol_sample_N512.json`) |
| `configs/design_art1_simpat_r2.yaml` (post hoc) | M3 cells of M1 with pickup travel and an elevator queue, with three elevator cars |
| `configs/design_art1_simpat_r3.yaml` (post hoc) | M4 cells of M1 with pickup travel and a fixed delay, with the mean wait from the queue model for three or four cars added once per trip involving an elevator |

Each block writes `results/<block>/runs.jsonl` and a manifest with SHA-256 hashes of the design, inputs and code; interrupted runs resume.

```bash
python -I scripts/run_design.py --all --dry-run                                   # runs per block in the main design
python -I scripts/run_design.py --block E2_main --workers 12
python -I scripts/run_design.py --design configs/design_art1_revision.yaml --block R1_handoff --workers 12
python -I scripts/run_design.py --design configs/design_art1_simpat.yaml --block M1_model_factorial --workers 12
python -I scripts/run_design.py --design configs/design_art1_simpat.yaml --block M2_sobol --shard 0/3 --workers 12
python -I scripts/run_factorial_cars.py --workers 12                                # block M3_factorial_3cars
python -I scripts/run_delay_wait.py --workers 12                                    # block M4_delay_wait
```

`--shard K/N` runs every N-th job starting at K, so that a block can be split across hosts, and `--reverse` runs the jobs in reverse order. `scripts/make_sobol_sample.py` regenerates `configs/sobol_sample_N512.json` (scrambled Sobol sequence, seed 107000).

`--quick` runs one warm-up day and one measured day. `--limit N` and `--seeds K` restrict which jobs run. Use a separate output directory for checks, such as `--out results/smoke`. For the 56 control runs with zero added wait, run `python -I scripts/run_delay_wait.py --control --seeds 2 --out results/control_m4`. The `scripts/pipeline_*.sh` files are the shell pipelines used on the compute server.

`scripts/check_identity.py BLOCK [DESIGN] [N]` reruns stored jobs of a block with the current code and reports any field that differs. On the Linux server used for the study, the code with elevator groups and robot elevator options reproduces stored runs of E2, E3/S3 and E4 in every field; on another platform the last binary digit of a few floating-point sums may differ.

## Reproducing the analysis without rerunning

Download `hospital-sim-transport-robot-data.zip` from [Zenodo 1.3](https://doi.org/10.5281/zenodo.25410007) and unpack its `results/` folder into the root of this repository. Run the scripts below to regenerate the analyses from the stored results.

```bash
python -I scripts/analyze_e0_e1.py
python -I scripts/analyze_main.py
python -I scripts/analyze_supplement.py
python -I scripts/validate_model.py routes
python -I scripts/make_assets.py          # writes assets/figures, assets/tables, assets/numbers.json
python -I scripts/make_assets_simpat.py   # factorial, Sobol and common random number tables, assets/numbers_simpat.json
python -I scripts/make_assets_review.py   # variance shares, load index, further outcomes, three cars, assets/numbers_review.json
python -I scripts/analyze_delay_wait.py   # fixed delay with the mean wait (block M4), results/numbers_delay_wait.json
```

The archive includes `results/elevator_groups/groups.json`. To recreate it from the Freiburg dataset, run `python -I scripts/elevator_groups.py "path/to/Freiburg dataset" results/elevator_groups/groups.json`. The input directory must contain `Network.graphml` and `Orders.csv`. Git ignores raw results in `results/`.

For the additional checks on urgent lateness, run `python -I scripts/strengthen_offline.py`. This script runs six new simulations and writes its summary to `results/analysis_strengthen/`.

`make_assets_simpat.py` also writes first-order Sobol indices from the paired-matrix estimator. They are too imprecise for the robot effect with 512 rows; the article reports the direct estimates of `make_assets_review.py`.

## Notes on the code

- Dispatch rules of the preprint (H, ARAD, DA, PX) are kept; added are robot-if-idle (RI) and class-dedicated (CD) rules, a mission log, elevator load statistics, a router-wide building layout transform, and an optional return-to-base positioning rule. With the shift-end fix disabled (`hospital.fix_shift_end_race: false`) the preprint rules reproduce the earlier simulator bit for bit.
- The shift-end fix (default on) corrects a race in the original code in which a request arriving at the exact end of a worker's shift could be lost.
- Handoffs: `robots.schedule_human_support: true` (reference) places loading and receiving in the transporters' queue; `false` gives the bracket in which staff outside the transporter pool handle the robot.
- Elevators: `hospital.elevator_mode: pooled` (reference) uses one bank of `elevator_bank_capacity` cars; `groups` gives every elevator group of the network its own bank with its recorded number of cars (`elevator_node_cars`), each ride queueing at its group, and `elevator_background_utilization` sets the share of car time taken by unobserved use.
- Robot use of elevators: `hospital.robot_elevator_overhead_minutes` adds car time per robot ride, and `hospital.robot_elevator_priority` (`fifo`, `first`, `last`) sets the queue priority of robots. The defaults leave the reference configuration unchanged.
- Modeling choices of block M1: `location_aware_assignment` and `repositioning_enabled` in `hospital` and `robots` (false: no pickup travel), `hospital.explicit_elevator_contention` (false: a ride is a fixed delay without cars or queue), and `robots.schedule_human_support` as above.
- Fixed delay with the mean wait (block M4): `run_delay_wait.py` adds a constant wait to every trip over a route with an elevator at run time and does not change the simulator file; the dispatch estimates do not include the wait. With `--control` the wait is zero, and the runs must reproduce the fixed-delay cells of M1. The results of M4 are part of the Zenodo record from version 1.3.
- Elevator and route checks (`validate_model.py`) are consistency checks of the model, not validation against observed outcomes, which the public data do not permit.

## License and citation

Code: MIT (see `LICENSE`). Cite via `CITATION.cff`. Please also cite the Freiburg dataset above and, for the task mix, the MIMIC-IV demo databases (Johnson et al., PhysioNet, <https://doi.org/10.13026/dp1f-ex47>, <https://doi.org/10.13026/jzz5-vs76>).

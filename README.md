# Hospital delivery robots in simulation: pickup travel, peak hour elevator load and staffed handoffs

**Krzysztof Siwek**<sup>1</sup> and **Aleksandra Świetlicka**<sup>2</sup>

<sup>1</sup> Faculty of Electrical Engineering, Warsaw University of Technology, Warsaw, Poland
<sup>2</sup> Institute of Automatic Control and Robotics, Poznań University of Technology, Poznań, Poland

Code for the article *State based dispatch of hospital delivery robots in simulation: the role of pickup travel, peak hour elevator load and staffed handoffs*.

A discrete event model (Python 3.12, SimPy 4.1) replays 33,079 transport requests of the University Medical Center Freiburg on its pathway network. It includes pickup travel, a shared elevator bank with passenger traffic, charging, cleaning, and staffed handoffs. The study is a conditional scenario analysis: outcome levels are not estimates for the Freiburg hospital.

- **Code** (this repository): simulator, experiment runner, analysis scripts, tests.
- **Data** (Zenodo, DOI to be inserted): raw per-run results of all experiment blocks, frozen designs with manifests, analysis tables.
- **Input data**: transport requests and pathway network from Hess and Stampa, <https://doi.org/10.5281/zenodo.19085901>. The derived model inputs are in `data/processed/`.

## Layout

```
src/hospital_sim/   simulator: demand, routing, entities, simulation, queueing approximations
configs/            hospital and robot configuration, frozen design (design_art1*.yaml)
scripts/            run_design.py (runner), analyze_*.py, validate_model.py, strengthen_offline.py,
                    reconcile_preprint.py, make_assets.py (figures and tables of the article)
tests/              model, routing, dispatch accounting, queueing and change-specific tests
data/processed/     combined_parameters.json (Freiburg + MIMIC-IV demo task mix), mimic_parameters.json
```

## Setup

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt   # Linux/macOS: .venv/bin/python
```

## Tests

```bash
python -m pytest -q -p no:cacheprovider
```

Two tests compare against material that is not part of this repository and are skipped when it is absent: equality with the earlier simulator of the preprint (arXiv:2610.05971) and equality with the JIRS study outputs.

## Reproducing the experiments

The design (`configs/design_art1.yaml`, supplement `configs/design_art1_supplement.yaml`) defines blocks E0–E10 and S1–S3. Each block writes `results/<block>/runs.jsonl` and a manifest with SHA-256 hashes of the design, inputs and code; interrupted runs resume.

```bash
python -I scripts/run_design.py --all --dry-run              # list blocks and run counts
python -I scripts/run_design.py --block E1_lean --workers 12
python -I scripts/run_design.py --block E2_main --workers 12
```

`--quick` (1 + 1 days), `--limit N` and `--seeds K` only check that a block works and do not produce results. A full study takes about two hours on twelve cores. `scripts/pipeline_*.sh` are the shell pipelines used on the compute server.

## Reproducing the analysis without rerunning

Download the Zenodo record and unpack its `results/` folder into the root of this repository, then:

```bash
python -I scripts/analyze_e0_e1.py
python -I scripts/analyze_main.py
python -I scripts/strengthen_offline.py
python -I scripts/analyze_supplement.py
python -I scripts/validate_model.py routes
python -I scripts/make_assets.py          # writes assets/figures, assets/tables, assets/numbers.json
```

The scripts print their exact arguments with `--help`. Raw results are not tracked in git (`.gitignore`).

## Notes on the code

- Dispatch rules of the preprint (H, ARAD, DA, PX) are kept; added are robot-if-idle (RI) and class-dedicated (CD) rules, a mission log, elevator load statistics, a router-wide building layout transform, and an optional return-to-base positioning rule. With the shift-end fix disabled (`hospital.fix_shift_end_race: false`) the preprint rules reproduce the earlier simulator bit for bit.
- The shift-end fix (default on) corrects a race in the original code in which a request arriving at the exact end of a worker's shift could be lost.
- Elevator and route checks (`validate_model.py`) are consistency checks of the model, not validation against observed outcomes, which the public data do not permit.

## License and citation

Code: MIT (see `LICENSE`). Cite via `CITATION.cff`. Please also cite the Freiburg dataset above and, for the task mix, the MIMIC-IV demo databases (Johnson et al., PhysioNet, <https://doi.org/10.13026/dp1f-ex47>, <https://doi.org/10.13026/jzz5-vs76>).

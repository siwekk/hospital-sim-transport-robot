import json
from pathlib import Path


def test_prepared_parameters_if_present():
    path = Path("data/processed/mimic_parameters.json")
    if not path.exists():
        return
    parameters = json.loads(path.read_text(encoding="utf-8"))
    assert len(parameters["arrival_hour_weights"]) == 24
    assert abs(sum(parameters["arrival_hour_weights"]) - 1.0) < 1e-9
    assert abs(sum(parameters["task_mix"].values()) - 1.0) < 1e-9


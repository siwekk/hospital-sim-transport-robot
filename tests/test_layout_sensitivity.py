from scripts.run_layout_sensitivity import transform_layout


def test_layout_transform_changes_distance_and_elevators():
    parameters = {
        "empirical_routes_by_hour": {
            "0": {"entries": [["a", "b", 100.0, 1, 3]]}
        }
    }
    horizontal = transform_layout(parameters, 1.3, "remove")
    vertical = transform_layout(parameters, 0.9, "intensify")
    assert horizontal["empirical_routes_by_hour"]["0"]["entries"][0] == [
        "a",
        "b",
        130.0,
        0,
        0,
    ]
    assert vertical["empirical_routes_by_hour"]["0"]["entries"][0] == [
        "a",
        "b",
        90.0,
        2,
        5,
    ]

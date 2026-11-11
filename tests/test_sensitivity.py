import numpy as np

from scripts.run_sensitivity import latin_hypercube


def test_latin_hypercube_is_reproducible_and_stratified():
    first = latin_hypercube(16, 3, 42)
    second = latin_hypercube(16, 3, 42)
    assert np.array_equal(first, second)
    assert np.all((first >= 0.0) & (first < 1.0))
    for column in range(first.shape[1]):
        strata = np.floor(first[:, column] * 16).astype(int)
        assert sorted(strata) == list(range(16))

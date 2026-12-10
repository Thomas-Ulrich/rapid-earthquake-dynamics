import numpy as np
import pandas as pd
import pytest

from dynworkflow.generate_ensemble_input import (
    compute_fault_sampling,
    generate_param_df,
)


def test_latin_hypercube_keeps_fixed_parameters_and_seed():
    config = {
        "mode": "latin_hypercube",
        "nsamples": 8,
        "latin_hypercube_seed": 42,
        "parameters_structured": {
            "B": [0.9],
            "C": [0.1, 0.9],
            "R": [0.5, 0.9],
            "cohesion": [[0, 0, 1]],
        },
    }

    first = generate_param_df(config, {}, 1, 50)
    second = generate_param_df(config, {}, 1, 50)

    pd.testing.assert_frame_equal(first, second)
    assert first.index.tolist() == list(range(50, 58))
    np.testing.assert_array_equal(first["B"], 0.9)
    assert first["cohesion_value"].tolist() == [(0, 0, 1)] * 8
    for name in ("C", "R"):
        lo, hi = config["parameters_structured"][name]
        strata = np.floor((first[name] - lo) / (hi - lo) * 8).astype(int)
        assert sorted(strata) == list(range(8))


def test_picked_models_pairs_parameters_instead_of_forming_product():
    config = {
        "mode": "picked_models",
        "parameters_structured": {
            "B": [0.7, 0.9],
            "dc": [0.1, 0.4],
            "R": [0.6, 0.7],
            "cohesion": [[0, 0, 1], [1, 2, 3]],
        },
    }
    models = generate_param_df(config, {}, 2, 8)
    assert models.index.tolist() == [8, 9]
    assert models[["B", "dc", "R"]].values.tolist() == [
        [0.7, 0.1, 0.6],
        [0.9, 0.4, 0.7],
    ]
    assert models["cohesion_value"].tolist() == [(0, 0, 1), (1, 2, 3)]


@pytest.mark.parametrize(
    ("duration", "interval"), [(10, 0.25), (15, 0.5), (30, 1), (60, 2.5), (200, 5)]
)
def test_sampling_interval_at_duration_boundaries(duration, interval):
    assert compute_fault_sampling(duration) == interval

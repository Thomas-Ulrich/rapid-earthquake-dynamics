import numpy as np
import pytest

from dynworkflow.rank_models import extract_params_from_prefix, parse_parameter_string


def test_extract_model_parameters_preserves_segment_specific_values():
    result = extract_params_from_prefix(
        "output/dyn-0042_coh0.25_1.0_B1.0_C0.3_R0.55_0.65-energy.csv"
    )
    assert result == {
        "sim_id": 42,
        "coh": (0.25, 1.0),
        "B": 1.0,
        "C": 0.3,
        "R": [0.55, 0.65],
    }


@pytest.mark.parametrize("suffix", ["-energy.csv", "energy.csv"])
def test_extract_model_parameters_accepts_legacy_prefix_without_cohesion(suffix):
    result = extract_params_from_prefix(f"output/dyn-0017_B0.9_C0.1_R0.65{suffix}")
    assert result["sim_id"] == 17
    assert (result["B"], result["C"], result["R"]) == (0.9, 0.1, 0.65)
    assert np.isnan(result["coh"])


def test_extract_model_parameters_marks_unrecognized_files():
    result = extract_params_from_prefix("unrecognized.csv")
    assert result.pop("sim_id") == -1
    assert all(np.isnan(value) for value in result.values())


def test_parse_parameter_ranges_and_cohesion_groups():
    result = parse_parameter_string(
        "B=0.9,1.2 C=0.2 R=0.55,0.65 cohesion=0.25,1,6;1,3,8"
    )
    assert result["B"] == pytest.approx([0.9, 1.2])
    assert result["C"] == [0.2]
    assert result["R"] == [0.55, 0.65]
    assert result["cohesion"] == [[0.25, 1, 6], [1, 3, 8]]

import numpy as np
import pytest

from dynworkflow.stf_loader import load_reference_stfs, trim_trailing_zero
from dynworkflow.utils import compute_simulation_end_time


def test_trim_trailing_zero_keeps_last_nonzero_sample():
    samples = np.array([[0, 0], [1, 2], [2, 1], [3, 0], [4, 0]])
    np.testing.assert_array_equal(trim_trailing_zero(samples), samples[:3])
    np.testing.assert_array_equal(trim_trailing_zero(samples[:3]), samples[:3])


@pytest.mark.parametrize("reference", ["configured", "old_pointer", "usgs", "local"])
def test_reference_moment_rate_units_and_integral(tmp_path, monkeypatch, reference):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "tmp").mkdir()
    values = np.array([[0, 0], [1, 2e18], [2, 2e18], [3, 0]])
    usgs = values * [1, 1e7]
    tag = "finite-source model"
    config = None
    if reference == "configured":
        np.savetxt("reference.mr", usgs, header="USGS\nMoment rate")
        tag = "USGS"
        config = {"reference_STFs": [["reference.mr", tag]]}
    elif reference == "old_pointer":
        (tmp_path / "tmp/reference_STF.txt").write_text("reference.mr\n")
        np.savetxt("reference.mr", usgs, header="USGS\nMoment rate")
    elif reference == "usgs":
        (tmp_path / "tmp/moment_rate_from_finite_source_file_usgs.txt").touch()
        np.savetxt("tmp/moment_rate.mr", usgs, header="USGS\nMoment rate")
    else:
        np.savetxt("tmp/moment_rate_from_finite_source_file.txt", values)

    references, rates, name, moment, magnitude = load_reference_stfs(config)
    assert references == (config["reference_STFs"] if config else [])
    assert name == tag
    np.testing.assert_allclose(rates, values[:3])
    assert moment == pytest.approx(3e18)
    assert magnitude == pytest.approx(2 * np.log10(3e18) / 3 - 6.07)


def test_empty_reference_configuration_explains_required_format():
    with pytest.raises(ValueError, match="reference_STFs not found"):
        load_reference_stfs({"reference_STFs": []})


@pytest.mark.parametrize(("setting", "expected"), [("auto", 29.0), ("50", 50.0)])
def test_simulation_end_time(tmp_path, monkeypatch, setting, expected):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "tmp").mkdir()
    np.savetxt(
        "tmp/moment_rate_from_finite_source_file.txt",
        np.column_stack((np.arange(11), np.ones(11))),
    )
    assert compute_simulation_end_time({"seissol_end_time": setting}) == expected

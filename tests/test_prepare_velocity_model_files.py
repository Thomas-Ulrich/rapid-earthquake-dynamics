import json
import runpy

import numpy as np
import pytest
import yaml

from dynworkflow.prepare_velocity_model_files import generate_arbitrary_velocity_files


@pytest.mark.parametrize("file_format", ["json", "txt"])
def test_velocity_model_outputs_use_si_units(tmp_path, monkeypatch, file_format):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "tmp").mkdir()
    (tmp_path / "yaml_files").mkdir()
    model = tmp_path / f"model.{file_format}"
    if file_format == "json":
        model.write_text(
            json.dumps(
                {
                    "thick": ["2", "10000"],
                    "p_vel": ["6", "8"],
                    "s_vel": ["3", "4"],
                    "dens": ["2.5", "3"],
                    "qa": ["200", "400"],
                    "qb": ["100", "300"],
                }
            )
        )
    else:
        model.write_text(
            "H P_VEL S_VEL DENS QP QS\n2 6 3 2.5 200 100\n10000 8 4 3 400 300\n"
        )

    generate_arbitrary_velocity_files(str(model))

    np.testing.assert_allclose(
        np.loadtxt("tmp/axitra_velocity_model.txt"),
        [[2000, 6000, 3000, 2500, 200, 100], [0, 8000, 4000, 3000, 400, 300]],
    )
    np.testing.assert_allclose(
        np.loadtxt("tmp/depth_vs_rigidity.txt"),
        [[10000, 2.25e10], [-2000.00001, 2.25e10], [-2000, 4.8e10], [-1e10, 4.8e10]],
    )
    material = yaml.load(
        (tmp_path / "yaml_files/material.yaml").read_text(), Loader=yaml.BaseLoader
    )
    assert material["parameters"] == ["rho", "mu", "lambda", "Qp", "Qs"]
    np.testing.assert_allclose(
        [float(value) for value in material["nodes"]["-2000.0"]],
        [3000, 4.8e10, 9.6e10, 400, 300],
    )


def test_velocity_model_rejects_missing_and_invalid_files(tmp_path):
    model = tmp_path / "model.json"
    with pytest.raises(FileNotFoundError, match="Velocity model file not found"):
        generate_arbitrary_velocity_files(str(model))
    model.write_text("{}")
    with pytest.raises(ValueError, match="Error parsing JSON velocity model"):
        generate_arbitrary_velocity_files(str(model))


def test_slipnear_default_velocity_model_can_be_generated(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "tmp").mkdir()
    (tmp_path / "yaml_files").mkdir()

    runpy.run_module(
        "dynworkflow.generate_velocity_model_files_slipnear", run_name="__main__"
    )

    layers = np.loadtxt("tmp/axitra_velocity_model.txt")
    assert layers.shape == (5, 6)
    np.testing.assert_allclose(layers[0], [600, 3300, 1900, 2000, 200, 100])
    assert layers[-1, 0] == 0

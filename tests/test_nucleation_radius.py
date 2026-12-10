import os
import runpy
import sys

import numpy as np
import pytest
import seissolxdmf
import seissolxdmfwriter as sxw

from dynworkflow.estimate_nucleation_radius import (
    compute_area_crit,
    compute_critical_nucleation,
    compute_fmin_interp,
)


@pytest.fixture
def nucleation_case(tmp_path):
    centers = np.array([[0, 0, 0], [175, 0, 0], [280, 0, 0], [300, 180, 0]])
    triangle = np.array([[-50, -50, 0], [100, -50, 0], [-50, 100, 0]])
    xyz = (centers[:, None, :] + triangle).reshape(-1, 3).astype(float)
    connect = np.arange(len(xyz)).reshape(-1, 3)
    fault = tmp_path / "fault"
    sxw.write(str(fault), xyz, connect, {"fault-tag": np.full(len(centers), 3)}, {})
    values = {
        "material": {"lambda": 3e10, "mu": 3e10},
        "slip": {"fault_slip": 1.0},
        "active": {
            "d_c": 0.1,
            "static_strength": 40e6,
            "dynamic_strength": 20e6,
            "tau_0": 30e6,
        },
        "inactive": {
            "d_c": 0.1,
            "static_strength": 20e6,
            "dynamic_strength": 20e6,
            "tau_0": 20e6,
        },
        "bad_dc": {
            "d_c": 0,
            "static_strength": 40e6,
            "dynamic_strength": 20e6,
            "tau_0": 30e6,
        },
    }
    paths = {}
    for name, mapping in values.items():
        path = tmp_path / f"{name}.yaml"
        path.write_text(
            "!ConstantMap\nmap:\n"
            + "".join(f"  {key}: {value}\n" for key, value in mapping.items())
        )
        paths[name] = str(path)
    return str(fault.with_suffix(".xdmf")), centers, paths


@pytest.mark.parametrize("workers", [1, 2])
def test_nucleation_uses_requested_radius_grid_and_keeps_model_order(
    nucleation_case, workers, capsys
):
    fault, _, paths = nucleation_case

    radii = compute_critical_nucleation(
        fault,
        paths["material"],
        paths["slip"],
        [paths["inactive"], paths["active"]],
        [0, 0, 0],
        factor=0.25,
        max_radius=370,
        min_radius=120,
        radius_step=80,
        nproc=workers,
    )

    assert radii == [360, 280]
    messages = capsys.readouterr().out
    assert "criterion not reached" in messages
    assert "cells excluded" in messages


def test_nucleation_rejects_bad_material_and_out_of_fault_hypocenter(nucleation_case):
    fault, centers, paths = nucleation_case
    tags = np.full(len(centers), 3)
    g = np.full(len(centers), 3e10)
    with pytest.raises(ValueError, match="d_c non-finite or <= 0"):
        compute_area_crit(centers, tags, g, g, paths["bad_dc"], compute_fmin_interp())
    with pytest.raises(ValueError, match="non-finite or <= 0 values"):
        compute_area_crit(
            centers, tags, g, np.zeros_like(g), paths["active"], compute_fmin_interp()
        )
    with pytest.raises(ValueError, match="no fault cell within"):
        compute_critical_nucleation(
            fault,
            paths["material"],
            paths["slip"],
            [paths["active"]],
            [1000, 1000, 1000],
            max_radius=100,
            nproc=1,
        )


def test_export_area_crit_writes_readable_xdmf(nucleation_case, tmp_path, monkeypatch):
    fault, centers, paths = nucleation_case
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "export_area_crit",
            fault,
            paths["active"],
            "--materialyaml",
            paths["material"],
        ],
    )
    runpy.run_module("dynworkflow.export_area_crit", run_name="__main__")
    assert os.path.isfile("area_crit.xdmf")
    output = seissolxdmf.seissolxdmf("area_crit.xdmf")
    areas = np.asarray(output.ReadData("area_crit", 0)).ravel()
    assert areas.size == len(centers)
    assert np.all(np.isfinite(areas) & (areas > 0))
    np.testing.assert_allclose(areas, areas[0])

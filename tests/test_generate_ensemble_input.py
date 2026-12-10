# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2024–2025 Thomas Ulrich

import glob
import os
import shutil
import sys
from unittest.mock import Mock, call, patch

import numpy as np
import pytest

from dynworkflow import cli
from kinematic_models.project_fault_tractions_onto_asagi_grid import (
    AffineMap,
    gridto2Dlocal,
)


@pytest.fixture
def step2_test_env(tmp_path):
    # Absolute source data path
    source_dir = os.path.abspath("tests/data/step2")

    # Copy all contents of source_dir into tmp_path directly
    for item in os.listdir(source_dir):
        s = os.path.join(source_dir, item)
        d = tmp_path / item
        if os.path.isdir(s):
            shutil.copytree(s, d)
        else:
            shutil.copy2(s, d)

    # Change to temp working directory
    old_cwd = os.getcwd()
    os.chdir(tmp_path)

    yield tmp_path

    # Restore working directory
    os.chdir(old_cwd)


def test_step2_workflow(step2_test_env, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["redyn", "gen-dr-inputs"])
    with patch(
        "dynworkflow.estimate_nucleation_radius.compute_critical_nucleation",
        side_effect=lambda _fault, _material, _slip, fault_files, _hypo: [
            1000 for _ in fault_files
        ],
    ):
        cli.main()

    assert os.path.exists("yaml_files/Ts0Td0.yaml")
    for k in range(1, 5):
        assert os.path.exists(f"ASAGI_files/basic_inversion{k}_3_cubic.nc")

    # Check that there are 12 parameters files
    param_files = sorted(glob.glob("parameters_dyn_*.par"))
    assert (
        len(param_files) == 12
    ), f"Expected 12 parameter files, found {len(param_files)}"

    # Optionally, check that they are named correctly
    for i, param_file in enumerate(param_files):
        expected_prefix = f"parameters_dyn_{i:04d}_"
        assert os.path.basename(param_file).startswith(
            expected_prefix
        ), f"Unexpected filename: {param_file}"


def test_traction_median_ignores_last_terminator_frame():
    centers = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]])
    mapping = AffineMap(np.array([1, 0, 0]), np.array([0, 1, 0]), 0, 0)
    reader = Mock()
    reader.ReadNdt.return_value = 4
    reader.ReadTimes.return_value = [0, 1, 2, 3]
    samples = [1e6, 3e6, 9e6, 100e6]
    reader.ReadData.side_effect = lambda name, i: np.full(4, samples[i])

    _, grids = gridto2Dlocal(
        reader,
        centers,
        [1, 1],
        0.5,
        mapping,
        ["Ts"],
        np.arange(4),
        use_median_of_n_time_steps=2,
        gaussian_kernel=None,
        edge_clearance=None,
        taper=None,
    )

    np.testing.assert_allclose(grids[0], np.full((3, 3), 6e6))
    assert reader.ReadData.call_args_list == [call("Ts", 1), call("Ts", 2)]

# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Thomas Ulrich

import argparse
import copy
import sys
import types

import numpy as np
import pandas as pd
import pytest
import yaml

from dynworkflow import cli
from dynworkflow import ensemble_kalman as eki
from dynworkflow import step1_args
from dynworkflow.ensemble_kalman_subparser import add_parser
from dynworkflow.generate_ensemble_input import generate_param_df
from dynworkflow.get_walltime_and_ranks_aggregated_job import (
    get_scaled_walltime_and_ranks,
    get_simulation_batch_size,
)


def configuration():
    return {
        "mode": "eki",
        "nsamples": 16,
        "eki_seed": 42,
        "parameters_structured": {
            "B": [0.5, 1.5],
            "C": [0.1, 0.9],
            "R": [0.7],
            "cohesion": [[0.25, 1, 6]],
        },
    }


def generated():
    config = configuration()
    derived = {}
    frame = generate_param_df(config, derived, 1, 10)
    return config, derived, frame


def tables(state):
    ensemble = np.asarray(state["ensemble"])
    observations = pd.DataFrame(
        {
            "observable": ["b", "c"],
            "value": [1.2, 0.3],
            "std": [0.05, 0.05],
        }
    )
    predictions = pd.DataFrame(
        {
            "sim_id": state["sim_ids"],
            "b": ensemble[:, 0],
            "c": ensemble[:, 1],
        }
    )
    return observations, predictions


def test_update_matches_direct_covariance_solve():
    rng = np.random.default_rng(10)
    u = rng.normal(size=(8, 3))
    g = rng.normal(size=(8, 25))
    y = rng.normal(size=25)
    std = rng.uniform(0.2, 2, size=25)
    alpha = 2.3
    a, b = u - u.mean(axis=0), g - g.mean(axis=0)
    cug = a.T @ b / 7
    cgg = b.T @ b / 7
    expected = u + (y - g) @ np.linalg.solve(cgg + alpha * np.diag(std**2), cug.T)
    np.testing.assert_allclose(eki.eki_update(u, g, y, std, alpha), expected)


def test_initial_generation_reproducible_and_bounded():
    config, derived, frame = generated()
    second = generate_param_df(config, {}, 1, 10)
    pd.testing.assert_frame_equal(frame, second)
    assert list(frame.index) == list(range(10, 26))
    assert (frame["R"] == 0.7).all()
    assert (frame["cohesion_idx"] == 0).all()
    assert frame["B"].between(0.5, 1.5).all()
    assert frame["C"].between(0.1, 0.9).all()
    assert derived["eki_state"]["status"] == "awaiting_results"
    with pytest.raises(ValueError, match="eki-update"):
        generate_param_df(config, derived, 1, 26)


def test_iterative_linear_inverse_problem_converges():
    config, derived, _ = generated()
    initial = copy.deepcopy(derived["eki_state"])
    for iteration in range(5):
        old_state = derived["eki_state"]
        observations, predictions = tables(old_state)
        # CSV row order must not determine pairing; old batches can coexist.
        predictions = predictions.iloc[::-1]
        predictions = pd.concat(
            [predictions, pd.DataFrame({"sim_id": [-1], "b": [0.0], "c": [0.0]})]
        )
        new_state = eki.update_from_frames(old_state, observations, predictions)
        assert old_state["status"] == "awaiting_results"
        derived["eki_state"] = new_state
        with pytest.raises(ValueError, match="pending"):
            eki.update_from_frames(new_state, observations, predictions)
        next_id = 26 + iteration * 16
        frame = generate_param_df(config, derived, 1, next_id)
        assert list(frame.index) == list(range(next_id, next_id + 16))
        assert (frame["R"] == 0.7).all()
    state = derived["eki_state"]
    assert state["iteration"] == 5
    assert state["history"][-1]["mean_normalized_squared_misfit"] < (
        state["history"][0]["mean_normalized_squared_misfit"] / 100
    )
    np.testing.assert_allclose(
        np.mean(state["ensemble"], axis=0)[:2], [1.2, 0.3], atol=0.03
    )
    assert initial["iteration"] == 0


@pytest.mark.parametrize("fault", ["missing", "duplicate", "nan", "std", "fractional"])
def test_invalid_results_leave_state_unchanged(fault):
    _, derived, _ = generated()
    state = derived["eki_state"]
    before = copy.deepcopy(state)
    observations, predictions = tables(state)
    if fault == "missing":
        predictions = predictions.iloc[1:]
    elif fault == "duplicate":
        predictions = pd.concat([predictions, predictions.iloc[:1]])
    elif fault == "nan":
        predictions.loc[0, "b"] = np.nan
    elif fault == "std":
        observations.loc[0, "std"] = 0
    else:
        predictions["sim_id"] = predictions["sim_id"].astype(float)
        predictions.loc[0, "sim_id"] = 10.5
    with pytest.raises(ValueError):
        eki.update_from_frames(state, observations, predictions)
    assert state == before


def test_bounds_and_configuration_changes():
    config, derived, _ = generated()
    observations, predictions = tables(derived["eki_state"])
    observations["value"] = [100, -100]
    derived["eki_state"] = eki.update_from_frames(
        derived["eki_state"], observations, predictions
    )
    u = np.array(derived["eki_state"]["ensemble"])
    bounds = np.array(derived["eki_state"]["bounds"])
    assert np.all(u >= bounds[:, 0]) and np.all(u <= bounds[:, 1])
    config["parameters_structured"]["B"] = [0, 10]
    with pytest.raises(ValueError, match="stay fixed"):
        generate_param_df(config, derived, 1, 26)


def test_observations_cannot_change_between_iterations():
    config, derived, _ = generated()
    observations, predictions = tables(derived["eki_state"])
    derived["eki_state"] = eki.update_from_frames(
        derived["eki_state"], observations, predictions
    )
    generate_param_df(config, derived, 1, 26)
    observations, predictions = tables(derived["eki_state"])
    observations.loc[0, "value"] += 1
    with pytest.raises(ValueError, match="Keep observations"):
        eki.update_from_frames(derived["eki_state"], observations, predictions)


@pytest.mark.parametrize("alpha", [0, -1, np.inf, np.nan])
def test_invalid_alpha(alpha):
    with pytest.raises(ValueError, match="positive"):
        eki.eki_update([[0], [1]], [[0], [1]], [1], [1], alpha)


def test_fixed_cohesion_and_ensemble_size_validation():
    config = configuration()
    config["parameters_structured"]["cohesion"].append([1, 2, 3])
    with pytest.raises(ValueError, match="fixed cohesion"):
        generate_param_df(config, {}, 1, 0)
    config = configuration()
    config["nsamples"] = 1
    with pytest.raises(ValueError, match="nsamples"):
        generate_param_df(config, {}, 1, 0)


def test_cli_csv_roundtrip_and_resume(tmp_path):
    _, derived, _ = generated()
    observations, predictions = tables(derived["eki_state"])
    config_file = tmp_path / "derived_config.yaml"
    eki.save_config(config_file, {**derived, "unrelated_setting": 123})
    obs_file, pred_file = tmp_path / "obs.csv", tmp_path / "pred.csv"
    observations.to_csv(obs_file, index=False)
    predictions.to_csv(pred_file, index=False)
    parser = argparse.ArgumentParser()
    add_parser(parser.add_subparsers())
    args = parser.parse_args(
        [
            "eki-update",
            str(obs_file),
            str(pred_file),
            "--derived-config",
            str(config_file),
            "--alpha",
            "2",
        ]
    )
    args.func(args)
    saved = yaml.safe_load(config_file.read_text())
    assert saved["unrelated_setting"] == 123
    assert saved["eki_state"]["status"] == "ready_for_generation"
    before = config_file.read_bytes()
    with pytest.raises(ValueError):
        args.func(args)
    assert config_file.read_bytes() == before
    # Resume with the saved proposal rather than drawing another prior.
    frame = generate_param_df(configuration(), saved, 1, 26)
    np.testing.assert_allclose(
        frame[["B", "C", "R"]].to_numpy(), saved["eki_state"]["ensemble"]
    )


def test_batch_size_uses_eki_members_not_cartesian_product(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "input_config.yaml").write_text("mode: eki\nnsamples: 16\n")
    assert get_simulation_batch_size() == 16
    parser = argparse.ArgumentParser()
    step1_args.add_parser(parser.add_subparsers())
    args = parser.parse_args(
        ["init", "--mode", "eki", "--nsamples", "24", "--eki_seed", "7"]
    )
    assert (args.mode, args.nsamples, args.eki_seed) == ("eki", 24, 7)


def test_small_eki_batch_has_resource_candidate(monkeypatch):
    from dynworkflow import get_walltime_and_ranks_aggregated_job as resources

    monkeypatch.setattr(
        resources,
        "get_log_info",
        lambda _: {
            "runtime_sec": 60,
            "initialization_time": 10,
            "num_ranks": 1,
            "ranks_per_node": 1,
        },
    )
    walltime, nodes = get_scaled_walltime_and_ranks(
        "unused",
        2,
        3,
        {"min": 1, "max": 2, "step": 1, "significant_node_hours": 100},
        1,
        True,
    )
    assert walltime and nodes == 1


def test_eki_cli_generates_two_batches_with_real_templates(tmp_path, monkeypatch):
    from dynworkflow import generate_ensemble_input as generator
    from kinematic_models import project_fault_tractions_onto_asagi_grid

    monkeypatch.chdir(tmp_path)
    # Synthetic fault output stands in for the forward simulation.
    monkeypatch.setattr(
        project_fault_tractions_onto_asagi_grid,
        "generate_input_files",
        lambda *a, **kw: None,
    )
    nucleation = types.ModuleType("dynworkflow.estimate_nucleation_radius")
    nucleation.compute_critical_nucleation = lambda *args: [1000] * len(args[3])
    monkeypatch.setitem(
        sys.modules, "dynworkflow.estimate_nucleation_radius", nucleation
    )
    monkeypatch.setattr(generator, "compute_max_slip", lambda _: 2.0)
    (tmp_path / "output").mkdir()
    (tmp_path / "output/fl33-fault.xdmf").touch()
    input_config = {
        "mode": "eki",
        "nsamples": 4,
        "eki_seed": 42,
        "parameters": "B=0.5,1.5 C=0.1,0.9 R=0.7 cohesion=0.25,1,6",
    }
    eki.save_config("input_config.yaml", input_config)
    eki.save_config(
        "derived_config.yaml",
        {
            "number_of_segments": 1,
            "first_simulation_id": 0,
            "projection": "EPSG:32646",
            "hypocenter": [96.0, 22.0, 10.0],
            "simulation_end_time": 30.0,
            "mesh_file": "mesh.h5",
            "fault_mesh_size": 1000,
            "fault_receiver_file": None,
            "fault_output_type": 4,
        },
    )
    monkeypatch.setattr(sys, "argv", ["redyn", "gen-dr-inputs"])
    cli.main()
    state = yaml.safe_load((tmp_path / "derived_config.yaml").read_text())["eki_state"]
    assert state["sim_ids"] == [0, 1, 2, 3]
    observations, predictions = tables(state)
    observations.to_csv("observations.csv", index=False)
    predictions.to_csv("predictions.csv", index=False)

    monkeypatch.setattr(
        sys, "argv", ["redyn", "eki-update", "observations.csv", "predictions.csv"]
    )
    cli.main()
    proposal = yaml.safe_load((tmp_path / "derived_config.yaml").read_text())[
        "eki_state"
    ]
    assert proposal["status"] == "ready_for_generation"
    assert not np.allclose(proposal["ensemble"], state["ensemble"])

    monkeypatch.setattr(sys, "argv", ["redyn", "gen-dr-inputs"])
    cli.main()
    batch = (tmp_path / "part_1.txt").read_text().splitlines()
    assert len(batch) == 4
    assert all(f"dyn_{i:04d}_" in batch[i - 4] for i in range(4, 8))
    assert len(list(tmp_path.glob("parameters_dyn_*.par"))) == 8
    for filename in batch:
        assert (tmp_path / filename).exists()
    config = yaml.safe_load((tmp_path / "derived_config.yaml").read_text())
    assert config["first_simulation_id"] == 8
    assert config["simulation_batch_size"] == 4
    assert config["eki_state"]["sim_ids"] == [4, 5, 6, 7]
    np.testing.assert_allclose(config["eki_state"]["ensemble"], proposal["ensemble"])


def test_update_is_invariant_to_observable_units():
    _, derived, _ = generated()
    observations, predictions = tables(derived["eki_state"])
    baseline = eki.update_from_frames(derived["eki_state"], observations, predictions)
    observations.loc[0, ["value", "std"]] *= 1e20
    predictions["b"] *= 1e20
    scaled = eki.update_from_frames(derived["eki_state"], observations, predictions)
    np.testing.assert_allclose(scaled["ensemble"], baseline["ensemble"])


def test_dc_and_existing_modes_are_compatible():
    config = configuration()
    parameters = config["parameters_structured"]
    parameters["dc"] = parameters.pop("C")
    frame = generate_param_df(config, {}, 1, 0)
    assert "dc" in frame and "C" not in frame
    grid_config = copy.deepcopy(config)
    grid_config["mode"] = "grid_search"
    derived = {}
    grid = generate_param_df(grid_config, derived, 1, 0)
    assert len(grid) == 4
    assert "eki_state" not in derived
    assert set(zip(grid["B"], grid["dc"])) == {
        (0.5, 0.1),
        (0.5, 0.9),
        (1.5, 0.1),
        (1.5, 0.9),
    }

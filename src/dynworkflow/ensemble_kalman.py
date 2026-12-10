# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Thomas Ulrich

"""Bounded deterministic Ensemble Kalman Inversion for external forward runs.

Observation errors are independent, with standard deviations supplied by the
user. The update uses an ensemble-space solve, avoiding an observation-sized
covariance matrix for waveform or slip vectors.
"""

import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def eki_update(ensemble, predictions, target, std, alpha=1.0):
    """Return u + C_ug (C_gg + alpha Gamma)^-1 (y - G(u)).

    Rows of ensemble and predictions are corresponding members. Gamma is the
    diagonal matrix std**2. No observation perturbations are used.
    """
    u = np.asarray(ensemble, dtype=float)
    g = np.asarray(predictions, dtype=float)
    y = np.asarray(target, dtype=float)
    std = np.asarray(std, dtype=float)
    if u.ndim != 2 or u.shape[0] < 2 or u.shape[1] == 0:
        raise ValueError("EKI requires at least two members and one parameter")
    if g.ndim != 2 or g.shape[0] != u.shape[0] or g.shape[1] == 0:
        raise ValueError("Predictions must have one row per member and observations")
    if y.shape != (g.shape[1],) or std.shape != y.shape:
        raise ValueError("Target and std must match the prediction columns")
    if not all(np.isfinite(a).all() for a in (u, g, y, std)):
        raise ValueError("EKI inputs must be finite; failed simulations need rerunning")
    if np.any(std <= 0) or not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("Observation std and alpha must be finite and positive")

    scale = np.sqrt(len(u) - 1)
    a = (u - u.mean(axis=0)) / scale
    b = ((g - g.mean(axis=0)) / std) / scale
    residual = (y - g) / std
    system = b @ b.T + alpha * np.eye(len(u))
    return u + (residual @ b.T) @ np.linalg.solve(system, a)


def prepare_ensemble(input_config, derived_config, names, first_id):
    """Create/consume an EKI proposal; update the in-memory derived config only.

    The caller persists this config after successful input generation. Repeating
    generation without an intervening update is rejected to prevent skipped runs.
    """
    parameters = input_config["parameters_structured"]
    cohesion = parameters["cohesion"]
    if len(cohesion) != 1 or len(cohesion[0]) != 3:
        raise ValueError("EKI requires one fixed cohesion tuple (K0, K1, depth)")
    values = [np.asarray(parameters[name], dtype=float) for name in names]
    if not values or any(v.size == 0 or not np.isfinite(v).all() for v in values):
        raise ValueError("EKI parameter values must be nonempty and finite")
    bounds = np.array([[v.min(), v.max()] for v in values])
    lower, upper = bounds.T
    if not np.any(upper > lower):
        raise ValueError("EKI needs at least one varying parameter")
    size = input_config.get("nsamples", 32)
    if isinstance(size, bool) or not isinstance(size, int) or size < 2:
        raise ValueError("EKI nsamples must be an integer >= 2")

    state = derived_config.get("eki_state")
    if state is None:
        # Stratified uniform prior over the supplied min/max bounds. Fixed
        # parameters remain fixed, including when only one value was supplied.
        rng = np.random.default_rng(input_config.get("eki_seed", 0))
        unit = np.column_stack(
            [(rng.permutation(size) + rng.random(size)) / size for _ in names]
        )
        ensemble = lower + unit * (upper - lower)
        state = {
            "iteration": 0,
            "names": list(names),
            "bounds": bounds.tolist(),
            "cohesion": list(cohesion[0]),
            "seed": input_config.get("eki_seed", 0),
            "history": [],
        }
    else:
        if (
            state["names"] != list(names)
            or not np.array_equal(state["bounds"], bounds)
            or state["cohesion"] != list(cohesion[0])
            or len(state["ensemble"]) != size
        ):
            raise ValueError(
                "EKI parameters, cohesion, bounds and nsamples must stay fixed"
            )
        if state["status"] != "ready_for_generation":
            raise ValueError(
                "Run the current ensemble and eki-update before regenerating"
            )
        ensemble = np.asarray(state["ensemble"], dtype=float)
    # Copy before changing status so validation errors never mutate the caller.
    state = dict(state)
    state.update(
        ensemble=ensemble.tolist(),
        sim_ids=list(range(first_id, first_id + size)),
        status="awaiting_results",
    )
    derived_config["eki_state"] = state
    return ensemble


def update_from_frames(state, observations, predictions, alpha=1.0):
    """Validate CSV tables and return the next proposal without mutating state.

    observations: columns observable, value, std; predictions: sim_id and one
    column per observable. Extra rows/columns are allowed for previous batches.
    """
    if state["status"] != "awaiting_results":
        raise ValueError("Generate and run the pending EKI ensemble before updating")
    required = {"observable", "value", "std"}
    if not required.issubset(observations.columns) or observations.empty:
        raise ValueError("Observations need nonempty observable,value,std columns")
    if observations["observable"].isna().any():
        raise ValueError("Observable names cannot be empty")
    names = observations["observable"].tolist()
    if any(not isinstance(n, str) or not n.strip() or n == "sim_id" for n in names):
        raise ValueError("Observable names must be nonempty strings other than sim_id")
    if observations["observable"].duplicated().any():
        raise ValueError("Observable names must be unique")
    if "sim_id" not in predictions or not set(names).issubset(predictions.columns):
        raise ValueError("Predictions need sim_id and all named observable columns")
    predictions = predictions.copy()
    ids = pd.to_numeric(predictions["sim_id"], errors="raise")
    if not np.isfinite(ids).all() or (ids != np.floor(ids)).any():
        raise ValueError("Prediction sim_id values must be finite integers")
    predictions["sim_id"] = ids.astype(np.int64)
    current = predictions[predictions["sim_id"].isin(state["sim_ids"])]
    if current["sim_id"].duplicated().any():
        raise ValueError("Duplicate predictions for current ensemble members")
    missing = set(state["sim_ids"]) - set(current["sim_id"])
    if missing:
        raise ValueError(f"Missing predictions for sim_ids {sorted(missing)}")
    g = current.set_index("sim_id").loc[state["sim_ids"], names].to_numpy(float)
    y = observations["value"].to_numpy(float)
    std = observations["std"].to_numpy(float)
    observation_spec = {"names": names, "values": y.tolist(), "std": std.tolist()}
    if "observations" in state and state["observations"] != observation_spec:
        raise ValueError(
            "Keep observations, their order and std fixed between iterations"
        )

    ensemble = np.asarray(state["ensemble"], dtype=float)
    bounds = np.asarray(state["bounds"], dtype=float)
    lower, upper = bounds.T
    width = upper - lower
    # Normalize for numerical conditioning; zero-width parameters stay fixed.
    width = np.where(width > 0, width, 1.0)
    unit = (ensemble - lower) / width
    proposal = eki_update(unit, g, y, std, alpha)
    proposal = np.clip(lower + proposal * width, lower, upper)
    if not np.isfinite(proposal).all():
        raise ValueError("Nonfinite EKI proposal; check observation scales")
    summary = {
        "iteration": state["iteration"],
        "sim_ids": list(state["sim_ids"]),
        "alpha": float(alpha),
        "mean_normalized_squared_misfit": float(np.mean(((g - y) / std) ** 2)),
        "parameter_mean": ensemble.mean(axis=0).tolist(),
    }
    return {
        **state,
        "iteration": state["iteration"] + 1,
        "status": "ready_for_generation",
        "ensemble": proposal.tolist(),
        "sim_ids": [],
        "observations": observation_spec,
        "history": state["history"] + [summary],
    }


def save_config(path, config):
    """Replace the state-containing YAML only after writing it successfully."""
    path = Path(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
            temporary = f.name
            yaml.safe_dump(config, f)
        os.replace(temporary, path)
    finally:
        if temporary is not None and os.path.exists(temporary):
            os.unlink(temporary)


def main(args):
    with open(args.derived_config) as f:
        config = yaml.safe_load(f)
    if "eki_state" not in config:
        raise ValueError("Generate an ensemble with mode=eki before running eki-update")
    next_state = update_from_frames(
        config["eki_state"],
        pd.read_csv(args.observations),
        pd.read_csv(args.predictions),
        args.alpha,
    )
    config["eki_state"] = next_state
    save_config(args.derived_config, config)
    misfit = next_state["history"][-1]["mean_normalized_squared_misfit"]
    print(
        f"Evaluated iteration {next_state['iteration'] - 1}; mean misfit: {misfit:.6g}"
    )
    print("Next ensemble saved. Run redyn gen-dr-inputs to generate its inputs.")

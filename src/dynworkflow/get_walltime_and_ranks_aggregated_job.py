#!/usr/bin/env python3

# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2024–2025 Thomas Ulrich

import argparse
import operator
import re
import socket
import sys
from datetime import datetime
from functools import reduce

import h5py
import numpy as np
import yaml

from dynworkflow import step1_args


def parse_parameter_string(param_str):
    param_str = param_str.replace("_", "")
    input_config = {}
    for match in re.finditer(r"(\w+)=([^\s]+)", param_str):
        key, val = match.group(1), match.group(2)
        if key == "cohesion":
            input_config["cohesion"] = [
                list(map(float, pair.split(","))) for pair in val.split(";")
            ]
        else:
            input_config[key] = [float(v) for v in val.split(",") if v.strip()]
    print("parameters:", input_config)
    return input_config


def get_simulation_batch_size():
    with open("input_config.yaml", "r") as f:
        input_config = yaml.safe_load(f)
    if input_config.get("mode") in ("eki", "latin_hypercube", "score_search"):
        size = input_config.get("nsamples", 32)
        minimum = 2 if input_config["mode"] in ("eki", "score_search") else 1
        if isinstance(size, bool) or not isinstance(size, int) or size < minimum:
            raise ValueError(f"nsamples must be an integer >= {minimum}")
        return size
    parameters_structured = parse_parameter_string(input_config["parameters"])
    n_list = [len(parameters_structured[x]) for x in parameters_structured]
    product = reduce(operator.mul, n_list, 1)
    return product


def parse_timestamp(ts):
    """Try multiple timestamp formats."""
    fmts = [
        "%Y-%m-%d %H:%M:%S.%f",  # new format
        "%a %b %d %H:%M:%S",  # old format
    ]
    for fmt in fmts:
        try:
            return datetime.strptime(ts, fmt)
        except ValueError:
            pass
    return None


def parse_duration(text):
    """Parse durations such as '20 min 11.2452 s', '58.7883 s', '1 h 2 min 3 s'."""
    units = {"d": 86400.0, "h": 3600.0, "min": 60.0, "s": 1.0, "ms": 1e-3}
    total = 0.0
    found = False
    for value, unit in re.findall(
        r"(\d+\.?\d*(?:[eE][+-]?\d+)?)\s*(ms|min|d|h|s)\b", text
    ):
        total += float(value) * units[unit]
        found = True
    return total if found else None


def get_log_info(log_file):
    """
    Extract:
      - initialization_time: walltime between Welcome and end init output
      - runtime_sec: walltime between end init output and Goodbye
      - kernel_time
      - num_ranks
      - ranks_per_node
    """
    # Regex patterns
    patterns = {
        "kernel_time": re.compile(r"Total time spent in compute kernels.*?(\d+\.?\d*)"),
        "num_ranks": re.compile(r"Using MPI with #ranks:\s*(\d+)"),
        "ranks_per_node": re.compile(r"#ranks/node:\s*(\d+)"),
    }

    # Timestamp patterns
    # 1. Define the reusable time fragments
    # New format: 2026-02-15 23:55:57.734
    fmt_new = r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d+"
    # Old format: Sun Feb 15 23:55:57
    fmt_old = r"[A-Za-z]{3} [A-Za-z]{3} +\d{1,2} \d{2}:\d{2}:\d{2}"

    # 2. Combine them into a single "any time" pattern
    time_pat = f"({fmt_new}|{fmt_old})"

    # 3. Create your patterns using f-strings
    welcome_pat = re.compile(rf"{time_pat}.*Welcome to SeisSol")
    init_end_pat = re.compile(rf"{time_pat}.*End init output")
    goodbye_pat = re.compile(rf"{time_pat}.*SeisSol done")

    extracted = {
        "kernel_time": None,
        "num_ranks": None,
        "ranks_per_node": None,
        "runtime_sec": None,
        "initialization_time": None,
    }

    # Progress lines, used to estimate the runtime of crashed jobs
    total_spent_pat = re.compile(r"Total time spent:\s*(.*?)\s*\(per rank")
    expected_pat = re.compile(r"Expected time until finish:\s*(.*?)\s*\(per rank")

    welcome_time = None
    init_end_time = None
    goodbye_time = None
    last_total_spent = None
    last_expected_remaining = None

    with open(log_file, "r") as f:
        for line in f:
            # Progress info (keep the last occurrence)
            m = total_spent_pat.search(line)
            if m:
                val = parse_duration(m.group(1))
                if val is not None:
                    last_total_spent = val
            m = expected_pat.search(line)
            if m:
                val = parse_duration(m.group(1))
                if val is not None:
                    last_expected_remaining = val

            # Standard patterns
            for key, pat in patterns.items():
                if extracted[key] is None:
                    m = pat.search(line)
                    if m:
                        extracted[key] = (
                            float(m.group(1))
                            if key == "kernel_time"
                            else int(m.group(1))
                        )

            # Welcome Timestamp
            m = welcome_pat.search(line)
            if m:
                ts = m.group(1) or m.group(2)
                welcome_time = parse_timestamp(ts)

            # End Init Timestamp
            m = init_end_pat.search(line)
            if m:
                ts = m.group(1) or m.group(2)
                init_end_time = parse_timestamp(ts)

            # Goodbye Timestamp
            m = goodbye_pat.search(line)
            if m:
                ts = m.group(1) or m.group(2)
                goodbye_time = parse_timestamp(ts)

    # --- Calculations ---

    # Initialization: From Welcome to End Init
    if welcome_time and init_end_time:
        extracted["initialization_time"] = (
            init_end_time - welcome_time
        ).total_seconds()

    # Runtime: From End Init to Goodbye
    if init_end_time and goodbye_time:
        extracted["runtime_sec"] = (goodbye_time - init_end_time).total_seconds()
    # Fallback: if init_end wasn't found, use welcome_time for runtime
    elif welcome_time and goodbye_time:
        print("End init output not found in log, using full run_time")
        extracted["runtime_sec"] = (goodbye_time - welcome_time).total_seconds()
    # Fallback for crashed / killed jobs (no "SeisSol done" in the log):
    # estimate the runtime as the last reported "Total time spent" plus the
    # last reported "Expected time until finish".
    elif last_total_spent is not None and last_expected_remaining is not None:
        print(
            "SeisSol done not found in log (job crashed?), estimating runtime as "
            "last 'Total time spent' + 'Expected time until finish'"
        )
        extracted["runtime_sec"] = last_total_spent + last_expected_remaining

    return extracted


def convert_to_hms(target_time):
    hours = int(target_time // 3600)
    minutes = int((target_time % 3600) // 60)
    seconds = int(target_time % 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def get_scaled_walltime_and_ranks(
    log_file,
    simulation_batch_size,
    max_hours,
    nodes_config,
    simulation_time_ratio,
    use_terminator,
):
    extracted = get_log_info(log_file)
    print("reference run infos:", extracted)

    sim_time_ref = extracted["runtime_sec"]
    init_time_ref = extracted["initialization_time"] or 0  # Default to 0 if not found
    nodes_ref = extracted["num_ranks"] / extracted["ranks_per_node"]

    # Compute scaled walltime
    min_nodes = nodes_config["min"]
    max_nodes = nodes_config["max"]
    step_nodes = nodes_config["step"]

    max_nodes1 = (step_nodes * simulation_batch_size) // 3
    max_nodes1 = min(max(min_nodes, max_nodes1), max_nodes)
    candidates = list(range(min_nodes, max_nodes1 + 1, step_nodes))
    safety_factor = 1.15

    node_hours_ensemble = (
        safety_factor
        * (init_time_ref + simulation_time_ratio * sim_time_ref)
        * simulation_batch_size
        * nodes_ref
        / 3600
    )

    if use_terminator:
        node_hours_ensemble *= 0.85
    print(f"estimated node-hours for the ensemble simulation {node_hours_ensemble:.1f}")

    if (not use_terminator) or (
        node_hours_ensemble < nodes_config["significant_node_hours"]
    ):
        divisors = [
            i
            for i in range(1, simulation_batch_size + 1)
            if simulation_batch_size % i == 0
        ]
        # Map divisors to actual node counts and filter by min/max constraints
        candidates_divisor = []
        for d in divisors:
            actual_nodes = d * step_nodes
            if min_nodes <= actual_nodes <= max_nodes:
                candidates_divisor.append(actual_nodes)

        if node_hours_ensemble < nodes_config["significant_node_hours"]:
            candidates_divisor = sorted(list(set(candidates + candidates_divisor)))
        if not use_terminator:
            candidates = candidates_divisor

    print("candidate_nodes: ", candidates)

    chosen_nodes = max_nodes
    walltime = ""

    for nodes in candidates:
        target_sim_time_hours = node_hours_ensemble / nodes
        hours = int(target_sim_time_hours)
        walltime = convert_to_hms(target_sim_time_hours * 3600)

        chosen_nodes = nodes
        if hours < max_hours:
            break

    return walltime, chosen_nodes


def get_mesh_cells(mesh_fname):
    with h5py.File(mesh_fname, "r") as fid:
        return fid["/connect"].shape[0]


# Example usage:
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Estimate wall time and number of nodes given fl33 log file"
    )
    parser.add_argument("log_file", type=str, help="log file from the fl33 run")
    parser.add_argument(
        "--max_hours", type=float, help="max wall time in hours", default=3.0
    )
    parser.add_argument(
        "--node_config",
        help=(
            "coma separated min,max,step number of nodes to be used, or auto,"
            "in which case these numbers are hardcoded depended on the host name"
            " (Lumi or supermucNG 1)"
        ),
        default="auto",
    )
    args = parser.parse_args()
    hostname = socket.gethostname()
    with open("derived_config.yaml", "r") as f:
        config_dict = yaml.safe_load(f)
    mesh_cells = get_mesh_cells(config_dict["mesh_file"])
    simulation_batch_size = get_simulation_batch_size()

    if (
        "pseudo_static_simulation_end_time" in config_dict.keys()
        and "simulation_end_time" in config_dict.keys()
    ):
        simulation_time_ratio = (
            config_dict["simulation_end_time"]
            / config_dict["pseudo_static_simulation_end_time"]
        )
    else:
        simulation_time_ratio = 1.5
    # load first default arguments for backwards compatibility
    input_config = step1_args.get_args()
    with open("input_config.yaml", "r") as f:
        input_config |= yaml.safe_load(f)
    terminator = input_config["terminator"].lower()
    use_terminator = (
        input_config["seissol_end_time"] == "auto"
        if terminator == "auto"
        else terminator == "true"
    )

    def get_node_config(
        mesh_cells,
        simulation_batch_size,
        target_cell_per_nodes,
        min_allowed_nodes,
        max_allowed_nodes,
        significant_node_hours,
    ):
        nodes_per_sim = max(1, int(np.round(mesh_cells / target_cell_per_nodes)))
        min_nodes = ((min_allowed_nodes // nodes_per_sim) + 1) * nodes_per_sim
        max_nodes_raw = min(max_allowed_nodes, nodes_per_sim * simulation_batch_size)
        # Make max_nodes a multiple of nodes_per_sim
        max_nodes = (max_nodes_raw // nodes_per_sim) * nodes_per_sim
        max_nodes = max(max_nodes, min_nodes)

        return {
            "min": min_nodes,
            "max": max_nodes,
            "step": nodes_per_sim,
            "significant_node_hours": significant_node_hours,
        }

    if args.node_config == "auto":
        if hostname.startswith("uan"):
            # LUMI
            nodes_config = get_node_config(
                mesh_cells,
                simulation_batch_size,
                target_cell_per_nodes=1250000,
                min_allowed_nodes=1,
                max_allowed_nodes=1024,
                significant_node_hours=100,
            )
        elif hostname.startswith("login"):
            # supermuc NG
            nodes_config = get_node_config(
                mesh_cells,
                simulation_batch_size,
                target_cell_per_nodes=250000,
                min_allowed_nodes=17,
                max_allowed_nodes=400,
                significant_node_hours=200,
            )
        else:
            raise ValueError(
                "supercomputer is not among the ones with predefined nodes config"
            )
    else:
        items = [int(x.strip()) for x in args.node_config.split(",")]
        assert len(items) == 3, "wrong number of parameters to unpack in node_config"
        nodes_config = {"min": items[0], "max": items[1], "step": items[2]}
    print("nodes_config:", nodes_config)
    try:
        walltime, chosen_nodes = get_scaled_walltime_and_ranks(
            args.log_file,
            simulation_batch_size,
            args.max_hours,
            nodes_config,
            simulation_time_ratio,
            use_terminator,
        )
        print(f"Walltime: {walltime}")
        print(f"Chosen nodes: {chosen_nodes}")
        print(f"Nodes per sim: {nodes_config['step']}")
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)

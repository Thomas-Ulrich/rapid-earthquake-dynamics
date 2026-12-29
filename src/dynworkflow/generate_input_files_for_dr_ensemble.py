#!/usr/bin/env python3

# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2024–2025 Thomas Ulrich

import os

import yaml
from kinematic_models import project_fault_tractions_onto_asagi_grid

from dynworkflow import generate_ensemble_input


def main(args):
    if args.part_file is not None and os.path.exists(args.part_file):
        raise FileExistsError(f"Parameter list already exists: {args.part_file}")

    with open("derived_config.yaml", "r") as f:
        config_dict = yaml.safe_load(f)
    fault_mesh_size = config_dict["fault_mesh_size"]

    fl33_file_candidates = [
        "output_fl33/fl33-fault.xdmf",
        "output/fl33-fault.xdmf",
        "extracted_output/fl33_compacted-fault.xdmf",
        "extracted_output/fl33_extracted-fault.xdmf",
    ]

    try:
        fl33_file = next(f for f in fl33_file_candidates if os.path.exists(f))
    except StopIteration:
        raise FileNotFoundError(
            (
                "None of the fl33-fault.xdmf files were found "
                "in the expected directories."
            )
        )

    project_fault_tractions_onto_asagi_grid.generate_input_files(
        fl33_file,
        fault_mesh_size / 2,
        7,
        gaussian_kernel=fault_mesh_size,
        taper=None,
        paraview_readable=None,
        edge_clearance=8,
    )

    generate_ensemble_input.generate(part_file=args.part_file)

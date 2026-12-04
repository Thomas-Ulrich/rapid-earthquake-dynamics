# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Thomas Ulrich


def add_parser(subparsers):
    parser = subparsers.add_parser(
        "eki-update", help="Update an EKI ensemble from simulated observables"
    )
    parser.add_argument("observations", help="CSV with observable,value,std columns")
    parser.add_argument("predictions", help="CSV with sim_id and observable columns")
    parser.add_argument(
        "--alpha",
        type=float,
        default=1.0,
        help="Positive observation covariance multiplier (larger means smaller steps)",
    )
    parser.add_argument("--derived-config", default="derived_config.yaml")

    def run(args):
        from dynworkflow.ensemble_kalman import main

        main(args)

    parser.set_defaults(func=run)
    return parser

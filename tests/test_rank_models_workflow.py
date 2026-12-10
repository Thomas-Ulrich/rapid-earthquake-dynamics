import sys
from itertools import product

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import yaml

from dynworkflow import cli


def write_run(prefix, time, moment):
    energy = f"{prefix}-energy.csv"
    pd.DataFrame(
        {
            "time": time,
            "variable": "seismic_moment",
            "measurement": moment,
        }
    ).to_csv(energy, index=False)
    prefix.with_name(f"{prefix.name}-fault.xdmf").touch()
    return energy


@pytest.fixture
def reference(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "output").mkdir()
    (tmp_path / "tmp").mkdir()
    time = np.arange(13) / 4
    moment = np.cumsum([0, 0, 0, 1, 2, 2, 2, 1, 0, 0, 0, 0, 0]) * 1.0e18
    np.savetxt(
        "tmp/moment_rate_from_finite_source_file.txt",
        np.column_stack((time, np.gradient(moment, 0.25))),
    )
    return time, moment


def test_rank_models_cli_combines_scores_and_ignores_zero_moment_runs(
    tmp_path, monkeypatch, reference
):
    time, moment = reference
    components = "slip_distribution 2, teleseismic_body_wf, fault_offsets"
    (tmp_path / "input_config.yaml").write_text(
        yaml.safe_dump(
            {
                "parameters": "B=0.9 C=0.1,0.2 R=0.55,0.65 cohesion=0,0,1",
                "mode": "score_search",
                "gof_components": components,
                "teleseismic_body_wf_components": "p 2, s",
                "teleseismic_surface_wf_components": "g",
            }
        )
    )
    (tmp_path / "derived_config.yaml").write_text(
        yaml.safe_dump(
            {
                "reference_STFs": [
                    ["tmp/moment_rate_from_finite_source_file.txt", "test"]
                ],
                "max_shift_STF_sec": "auto",
            }
        )
    )
    params, faults, waveforms = [], [], []
    for sim_id, (c, r) in enumerate(product([0.1, 0.2], [0.55, 0.65]), start=1):
        prefix = tmp_path / "output" / f"dyn_{sim_id:04d}_batch"
        write_run(prefix, time, moment * (1 if sim_id == 1 else 0.75))
        faults.append(f"output/{prefix.name}-fault.xdmf")
        params.append({"id": sim_id, "B": 0.9, "C": c, "R": r, "cohesion_value": 0})
        scores = (
            {"p1": 0.9, "s1": 0.6, "g1": 0.7}
            if sim_id == 1
            else {"p1": 0.5, "s1": 0.4, "g1": 0.6}
        )
        waveforms.extend(
            {
                "sim_id": sim_id,
                "gofa_name": phase,
                "gofa": score,
                "src": ("seissol", prefix.name),
            }
            for phase, score in scores.items()
        )
    write_run(tmp_path / "output/dyn_0005_zero", time, np.zeros_like(moment))
    pd.DataFrame(params).to_csv("simulation_parameters.csv", index=False)
    pd.DataFrame(waveforms).to_pickle("gof_test_global_waveforms_average.pkl")
    pd.DataFrame({"faultfn": faults, "gof_slip": [0.9, 0.6, 0.5, 0.4]}).to_pickle(
        "gof_slip.pkl"
    )
    pd.DataFrame({"faultfn": faults, "offset_rms": [0, 1, 1, 1]}).to_csv(
        "rms_offset.csv", index=False
    )
    monkeypatch.setattr(sys, "argv", ["redyn", "metrics", "rank-models", "output"])

    with plt.rc_context():
        cli.main()

    result = pd.read_pickle("compiled_results.pkl")
    assert result["sim_id"].tolist() == [1, 2, 3, 4]
    pd.testing.assert_frame_equal(
        pd.read_csv("model_scores.csv"), result[["sim_id", "combined_gof"]]
    )
    winner = result.iloc[0]
    assert winner["gof_MRF"] == pytest.approx(1.0)
    assert winner["gof_body_wf"] == pytest.approx(0.8)
    assert winner["combined_gof"] == pytest.approx(0.9)
    assert (tmp_path / "tmp/selected_output.txt").read_text().splitlines() == [
        "dyn_0001_batch",
        "dyn_0002_batch",
        "dyn_0003_batch",
        "dyn_0004_batch",
        "output/dyn-usgs-fault.xdmf",
    ]
    assert (tmp_path / "plots/moment_rate.pdf").read_bytes().startswith(b"%PDF")
    assert (
        (tmp_path / "plots/figure_panelsB0.9_gof.pdf").read_bytes().startswith(b"%PDF")
    )


def test_rank_models_accepts_legacy_setup_without_derived_config(
    tmp_path, monkeypatch, reference
):
    time, moment = reference
    energy = write_run(tmp_path / "output/dyn-0007_B0.9_C0.1_R0.65", time, moment)
    (tmp_path / "input_config.yaml").write_text(
        "parameters: B=0.9 C=0.1 R=0.65\ngof_components: moment_rate_function\n"
    )
    monkeypatch.setattr(
        sys, "argv", ["redyn", "metrics", "rank-models", energy, "--nmax", "1"]
    )
    with plt.rc_context():
        cli.main()
    result = pd.read_pickle("compiled_results.pkl")
    assert result["sim_id"].tolist() == [7]
    assert result["combined_gof"].iloc[0] == pytest.approx(1)

import argparse
import shutil
from pathlib import Path
from unittest.mock import Mock, call

import numpy as np
import pytest
import yaml

from dynworkflow import step1_args, step1_model_setup

DATA = Path(__file__).parent / "data"
PROJECTION = "+proj=tmerc +datum=WGS84 +k=0.9996 +lon_0=37.20 +lat_0=38.01"


@pytest.mark.parametrize("topographic", [False, True])
def test_step1_builds_kinematic_inputs_from_local_files(
    tmp_path, monkeypatch, topographic
):
    monkeypatch.chdir(tmp_path)
    setup = tmp_path / "event"
    (setup / "tmp").mkdir(parents=True)
    source = DATA / "us6000jlqa_multifaults/tmp/basic_inversion.param"
    receiver = tmp_path / "receivers.txt"
    receiver.write_text("0 10 -20\n")
    material = tmp_path / "velocity.txt"
    material.write_text("H P_VEL S_VEL DENS QP QS\n10000 6 3.5 2.7 300 150\n")
    mesh = tmp_path / "custom.puml.h5"
    mesh.write_bytes(b"custom mesh fixture")
    mesh.with_name("custom.xdmf").write_text("<Xdmf/>")
    custom_yaml = tmp_path / "custom.yaml"
    custom_yaml.write_text("parameter: 42\n")
    config = tmp_path / "input.yaml"
    settings = {
        "event_id": "us6000jlqa",
        "finite_fault_model": str(source),
        "velocity_model": material.name,
        "mesh": mesh.name,
        "fault_receiver_file": receiver.name,
        "fault_mesh_size": "2500",
        "hypocenter": "37.2,38.01,10",
        "seissol_end_time": "90",
        "custom_setup_files": [custom_yaml.name],
    }
    generate_mesh = Mock()
    monkeypatch.setattr(step1_model_setup.generate_mesh, "generate", generate_mesh)
    reference_rates = np.array([[0, 0], [1, 2e18], [2, 0]])
    if topographic:
        (tmp_path / "relief.nc").touch()
        np.savetxt("reference.mr", reference_rates, header="USGS\nMoment rate")
        settings.update(
            {
                "mesh": "auto",
                "topography": "relief.nc",
                "topography_mesh_size": 1500,
                "reference_moment_rate_functions": [["reference.mr", "reference"]],
            }
        )

        def empty_moment_rate(*args, **kwargs):
            Path("tmp/moment_rate_from_finite_source_file.txt").touch()

        monkeypatch.setattr(
            step1_model_setup.compute_moment_rate_function, "compute", empty_moment_rate
        )
    config.write_text(yaml.safe_dump(settings))

    get_data = Mock(return_value={"folder_name": str(setup), "projection": PROJECTION})
    monkeypatch.setattr(
        step1_model_setup.get_usgs_finite_fault_data, "get_data", get_data
    )
    monkeypatch.setattr(step1_model_setup.get_repo_info, "get_repo_info", lambda: {})
    system = Mock(return_value=0)
    monkeypatch.setattr(step1_model_setup.os, "system", system)
    args = argparse.Namespace(**(step1_args.get_args() | {"config": str(config)}))

    assert step1_model_setup.run_step1(args) == str(setup)

    get_data.assert_called_once_with(
        "us6000jlqa",
        min_magnitude=6,
        suffix="basic_inversion",
        use_usgs_finite_fault=False,
        download_usgs_fsp=False,
        use_usgs_hypocenter=False,
    )
    derived = yaml.safe_load((setup / "derived_config.yaml").read_text())
    assert derived["number_of_segments"] == 3
    assert derived["fault_mesh_size"] == 2500
    assert derived["spatial_zoom"] % 2 == 1
    assert derived["fault_output_type"] == 5
    assert derived["simulation_end_time"] == 90
    if topographic:
        generate_mesh.assert_called_once_with(
            h_domain=20e3,
            h_fault=2500,
            interactive=False,
            vertex_union_tolerance=500.0,
            topography=str(tmp_path / "relief.nc"),
            projection=PROJECTION,
            topography_mesh_size=1500,
        )
        system.assert_has_calls(
            [call("which pumgen > /dev/null 2>&1"), call("pumgen -s msh4 tmp/mesh.msh")]
        )
        assert derived["mesh_file"] == "tmp/mesh.puml.h5"
        assert derived["reference_STFs"] == [["tmp/reference.mr", "reference"]]
    else:
        generate_mesh.assert_not_called()
        system.assert_called_once_with("which pumgen > /dev/null 2>&1")
        assert derived["mesh_file"] == "tmp/custom.puml.h5"
        assert (setup / "tmp/custom.puml.h5").read_bytes() == mesh.read_bytes()
    assert (setup / "tmp/receivers.txt").read_text() == receiver.read_text()
    assert (setup / "yaml_files/custom.yaml").read_text() == custom_yaml.read_text()
    assert derived["mesh_file"] in (setup / "parameters_fl33.par").read_text()
    time, rate = np.loadtxt(setup / "tmp/moment_rate_from_finite_source_file.txt").T
    if topographic:
        np.testing.assert_allclose(np.column_stack((time, rate)), reference_rates)
    else:
        assert np.trapezoid(rate, time) > 0


@pytest.mark.parametrize(
    ("stations", "is_static", "expected_stf"),
    [("auto", False, "AsymmetricCosine"), ("IU.ANMO", True, "Gaussian")],
)
def test_step1_selects_only_automatic_waveforms(
    tmp_path, monkeypatch, stations, is_static, expected_stf
):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "tmp").mkdir()
    shutil.copyfile(DATA / "us7000pn9s.json", tmp_path / "tmp/us7000pn9s.json")
    mesh = "auto" if stations == "auto" else "custom.puml.h5"
    (tmp_path / "input_config.yaml").write_text(
        yaml.safe_dump(
            {
                "mesh": mesh,
                "regional_seismic_stations": stations,
                "teleseismic_stations": stations,
            }
        )
    )
    (tmp_path / "derived_config.yaml").write_text(
        yaml.safe_dump(
            {
                "is_static_solution": is_static,
                "projection": PROJECTION,
            }
        )
    )
    boundary = Mock()
    output = Mock()
    select = Mock()
    monkeypatch.setattr(
        step1_model_setup.vizualizeBoundaryConditions,
        "generate_boundary_file",
        boundary,
    )
    monkeypatch.setattr(
        step1_model_setup.generate_fault_output_from_fl33_input_files,
        "generate",
        output,
    )
    monkeypatch.setattr(step1_model_setup, "select_stations", select)

    step1_model_setup.select_station_and_download_waveforms()

    expected_mesh = "tmp/mesh.xdmf" if mesh == "auto" else "tmp/custom.xdmf"
    boundary.assert_called_once_with(expected_mesh, "faults")
    assert output.call_args.args[3] == expected_stf
    cfg = yaml.safe_load((tmp_path / "waveforms_config_teleseismic.yaml").read_text())
    if stations == "auto":
        assert [
            (call.kwargs["station_kind"], call.kwargs["number_stations"])
            for call in select.call_args_list
        ] == [("regional", 14), ("global", 10)]
        assert cfg["waveform_plots"][0]["stations"] == []
    else:
        select.assert_not_called()
        assert cfg["waveform_plots"][0]["stations"] == [stations]

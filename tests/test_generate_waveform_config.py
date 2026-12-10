import shutil
from pathlib import Path

import pytest
import yaml

from dynworkflow.generate_waveform_config_from_usgs import generate_waveform_config_file


def test_waveform_config_uses_event_json_and_preserves_existing_config(
    tmp_path, monkeypatch
):
    fixture = Path(__file__).parent / "data/us7000pn9s.json"
    monkeypatch.chdir(tmp_path)
    (tmp_path / "tmp").mkdir()
    (tmp_path / "tmp/velocity_model.json").write_text('{"dens": [2.5]}')
    (tmp_path / "tmp/corrupt.json").write_text("{")
    shutil.copyfile(fixture, "tmp/us7000pn9s.json")
    (tmp_path / "derived_config.yaml").write_text("projection: EPSG:32646\n")
    (tmp_path / "tmp/PointSource_test.h5").touch()

    generate_waveform_config_file(regional_stations="IU.ANMO,IU.PFO")

    regional_path = tmp_path / "waveforms_config_regional.yaml"
    teleseismic_path = tmp_path / "waveforms_config_teleseismic.yaml"
    regional = yaml.safe_load(regional_path.read_text())
    teleseismic = yaml.safe_load(teleseismic_path.read_text())
    assert regional["general"]["projection"] == "EPSG:32646"
    assert regional["waveform_plots"][0]["stations"] == ["IU.ANMO", "IU.PFO"]
    assert all(plot["stations"] == [] for plot in teleseismic["waveform_plots"])
    assert teleseismic["waveform_plots"][0]["t_after"] == 60
    assert teleseismic["waveform_plots"][0]["filter_tmin"] == 10.0
    assert any(
        item.get("source_files") == ["tmp/PointSource_test.h5"]
        for item in teleseismic["synthetics"]
    )

    teleseismic_path.unlink()
    original = regional_path.read_bytes()
    generate_waveform_config_file(
        teleseismic_stations="G.TAM", ignore_source_files=True
    )
    assert regional_path.read_bytes() == original
    teleseismic = yaml.safe_load(teleseismic_path.read_text())
    assert all(plot["stations"] == ["G.TAM"] for plot in teleseismic["waveform_plots"])
    assert "tmp/PointSource_test.h5" not in teleseismic_path.read_text()


def test_waveform_config_reports_missing_event_json(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "tmp").mkdir()
    (tmp_path / "tmp/velocity_model.json").write_text('{"dens": [2.5]}')
    with pytest.raises(FileNotFoundError, match="No USGS event JSON"):
        generate_waveform_config_file()

# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2024–2025 Thomas Ulrich

import json
import os
import shutil
from pathlib import Path
from unittest import mock
from urllib.parse import parse_qs, urlsplit

import numpy as np
import pytest

from dynworkflow import get_usgs_finite_fault_data as usgs
from dynworkflow.get_usgs_finite_fault_data import get_data


@mock.patch("dynworkflow.get_usgs_finite_fault_data.wget_overwrite")
@mock.patch("builtins.input", return_value="y")
def test_get_data_with_mocked_usgs(mock_input, mock_wget, tmp_path):
    # Arrange paths
    test_json_path = os.path.abspath("tests/data/us7000pn9s.json")
    temp_json = tmp_path / "us7000pn9s.json"
    shutil.copyfile(test_json_path, temp_json)

    # Mock wget_overwrite to just "download" the JSON into working dir
    def fake_wget(url, output_file):
        shutil.copyfile(test_json_path, output_file)

    mock_wget.side_effect = fake_wget

    # Change working directory to tmp_path so that folders and files go there
    cwd = os.getcwd()
    os.chdir(tmp_path)

    try:
        # Act
        result = get_data(
            usgs_id_or_dtgeo_npy="us7000pn9s",
            min_magnitude=6.0,
            suffix="_test",
            use_usgs_finite_fault=False,
            download_usgs_fsp=False,
        )

        # Assert
        assert "folder_name" in result
        assert "projection" in result
        assert (
            result["folder_name"]
            == "2025-03-28_Mw7.7_Burma_Myanmar_Earthq_us7000pn9s_1_test"
        )
        assert (
            result["projection"]
            == "+proj=tmerc +datum=WGS84 +k=0.9996 +lon_0=95.92 +lat_0=22.00"
        )
        assert os.path.exists(result["folder_name"])

    finally:
        # Cleanup and restore working dir
        os.chdir(cwd)


def test_dtgeo_dictionary_resolves_event_and_downloads_latest_product(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    event = tmp_path / "event.npy"
    np.save(event, {"ot": "2024-12-05T18:44:16", "lat": 40.37, "lon": -125.025})
    event_detail = {
        "properties": {
            "mag": 7.0,
            "place": "Northern California",
            "time": 1733424256000,
            "products": {
                "origin": [
                    {
                        "updateTime": 1,
                        "properties": {
                            "longitude": "-125.025",
                            "latitude": "40.37",
                            "depth": "10",
                        },
                    },
                    {
                        "updateTime": 2,
                        "properties": {
                            "longitude": "-125.00",
                            "latitude": "40.38",
                            "depth": "12",
                        },
                    },
                ],
                "finite-fault": [
                    {"code": "nc75095651_2", "updateTime": 2000},
                    {"code": "nc75095651_1", "updateTime": 1000},
                ],
            },
        },
    }
    requested = []

    def download(url, output):
        params = parse_qs(urlsplit(url).query)
        path = Path(output)
        if path.name == "out.json":
            assert params["minmagnitude"] == ["6"]
            assert float(params["minlatitude"][0]) == pytest.approx(39.87)
            path.write_text(json.dumps({"features": [{"id": "nc75095651"}]}))
        elif path.suffix == ".json":
            assert params["eventid"] == ["nc75095651"]
            path.write_text(json.dumps(event_detail))
        else:
            assert "/nc75095651_2/us/2000/" in url
            requested.append(path.name)
            path.write_text("fixture")

    monkeypatch.setattr(usgs, "wget_overwrite", download)
    info = usgs.get_data(
        str(event), 6, "_test", download_usgs_fsp=True, use_usgs_hypocenter=True
    )

    assert info["hypocenter"] == [-125, 40.38, 12]
    assert "+lat_0=40.37" in info["projection"]
    assert info["folder_name"].endswith("nc75095651_2_test")
    assert requested == [
        "moment_rate.mr",
        "basic_inversion.param",
        "complete_inversion.fsp",
    ]
    assert (Path(info["folder_name"]) / "tmp/nc75095651.json").is_file()

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyvista as pv
import pytest
from pyproj import Transformer

from dynworkflow.compare_offset import (
    compute_rms_offset,
    get_fault_trace,
    remove_spikes,
)


def test_offset_comparison_uses_surface_slip_and_observation_errors(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "output").mkdir()
    points = np.array(
        [[0, y, z] for y in (0, 1000, 2000) for z in (0, -1000)], dtype=float
    )
    triangles = [3, 0, 1, 2, 3, 1, 3, 2, 3, 2, 3, 4, 3, 3, 5, 4]
    mesh = pv.UnstructuredGrid(triangles, [pv.CellType.TRIANGLE] * 4, points)
    mesh.cell_data["sls"] = [-2.0] * 4
    path = "output/dyn_0001.vtk"
    mesh.save(path)
    np.testing.assert_array_equal(get_fault_trace(mesh), points[::2])

    projection = "+proj=tmerc +datum=WGS84 +k=0.9996 +lon_0=95.93 +lat_0=22.00"
    inverse = Transformer.from_crs(projection, "EPSG:4326", always_xy=True)
    lons, lats = inverse.transform(points[::2, 0], points[::2, 1])
    pd.DataFrame(
        {"lon": lons, "lat": lats, "offset": [2, 3, 2], "error": [1, 2, 1]}
    ).to_csv("offset.csv", index=False)
    (tmp_path / "derived_config.yaml").write_text(
        f"hypocenter: [{lons[1]}, {lats[1]}, 10]\nfolder_name: event\n"
    )
    pd.DataFrame(
        {"id": [0, 1], "faultfn": [path, "previous.vtk"], "offset_rms": [9.0, 0.8]}
    ).to_csv("rms_offset.csv", index=False)

    try:
        compute_rms_offset("output/", "offset.csv", 0.0, True, "dyn_0001")
    finally:
        plt.close("all")

    result = pd.read_csv("rms_offset.csv").set_index("faultfn")
    assert result.loc[path, "offset_rms"] == pytest.approx(1 / 3)
    assert result.loc["previous.vtk", "offset_rms"] == pytest.approx(0.8)
    assert (tmp_path / "figures/comparison_selected_offset.svg").is_file()


def test_offset_despiking_leaves_sustained_step():
    data = np.array([0.0, 0.0, 20.0, 0.0, 0.0, 3.0, 3.0, 3.0])
    np.testing.assert_array_equal(remove_spikes(data), [0, 0, 0, 0, 0, 3, 3, 3])
    assert data[2] == 20

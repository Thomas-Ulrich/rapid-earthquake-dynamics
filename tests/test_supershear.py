import numpy as np
import pandas as pd
import pytest
import seissolxdmfwriter as sxw

from dynworkflow.compute_percentage_supershear import compute_supershear_percentile


def test_supershear_counts_connected_area_and_excludes_low_slip(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "output").mkdir()
    # Six connected triangles, one isolated triangle, one subshear triangle,
    # and one triangle outside the slip mask. All have unit area.
    vertices = [[x, y, 0.0] for x in range(4) for y in (0, 2)]
    cells = []
    for i in range(0, 6, 2):
        cells.extend([[i, i + 2, i + 1], [i + 1, i + 2, i + 3]])
    for offset in (10, 20, 30):
        first = len(vertices)
        vertices.extend([[offset, 0, 0], [offset + 1, 0, 0], [offset, 2, 0]])
        cells.append([first, first + 1, first + 2])
    vr = [3500.0] * 7 + [2500.0, 3500.0]
    asl = [1.0] * 8 + [0.01]
    sxw.write(
        "output/dyn-0001-fault",
        np.array(vertices),
        np.array(cells),
        {"Vr": np.array([vr, vr]), "ASl": np.array([asl, asl])},
        {0.0: 0, 1.0: 1},
    )
    (tmp_path / "output/dyn-kinmod-fault.xdmf").touch()
    material = tmp_path / "material.yaml"
    material.write_text("!ConstantMap\nmap:\n  rho: 2700\n  mu: 24300000000\n")

    compute_supershear_percentile("output", str(material))

    values = pd.read_pickle("percentage_supershear.pkl").set_index("faultfn")[
        "supershear"
    ]
    assert values["output/dyn-0001-fault.xdmf"] == pytest.approx(75)
    assert np.isnan(values["output/dyn-kinmod-fault.xdmf"])

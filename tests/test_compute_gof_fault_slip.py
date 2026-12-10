import numpy as np
import pandas as pd
import pytest
import seissolxdmfwriter as sxw

from dynworkflow.compute_gof_fault_slip import compute_gof_fault_slip


def write_fault(prefix, vertices, triangles, slip):
    slip = np.asarray(slip)
    sxw.write(
        str(prefix),
        vertices,
        np.asarray(triangles),
        {"ASl": np.stack([np.zeros_like(slip), slip])},
        {0.0: 0, 1.0: 1},
    )


def test_fault_slip_gof_matches_triangles_and_weights_by_area(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "output").mkdir()
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 3, 0]], dtype=float)
    triangles = [[0, 1, 2], [0, 1, 3]]
    write_fault("reference-fault", vertices, triangles, [2.0, 3.0])
    write_fault("output/identical-fault", vertices, triangles, [2.0, 3.0])
    # Permute both the vertices and the cells in a run with a 1 m error
    # on the larger triangle. The reference areas are 0.5 and 1.5 m².
    write_fault(
        "output/perturbed-fault", vertices[::-1], [[3, 2, 0], [3, 2, 1]], [4.0, 2.0]
    )

    compute_gof_fault_slip("output", "reference-fault.xdmf")

    result = pd.read_pickle("gof_slip.pkl").set_index("faultfn")["gof_slip"]
    assert result["output/identical-fault.xdmf"] == pytest.approx(1.0)
    assert result["output/perturbed-fault.xdmf"] == pytest.approx(
        np.exp(-np.sqrt(1.5 / (0.5 * 2**2 + 1.5 * 3**2)))
    )


def test_fault_slip_gof_rejects_mismatched_mesh_sizes(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "output").mkdir()
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 3, 0]], dtype=float)
    write_fault("reference-fault", vertices, [[0, 1, 2], [0, 1, 3]], [1.0, 2.0])
    write_fault("output/different-fault", vertices[:3], [[0, 1, 2]], [1.0])

    with pytest.raises(ValueError, match="Mesh node mismatch"):
        compute_gof_fault_slip("output", "reference-fault.xdmf")

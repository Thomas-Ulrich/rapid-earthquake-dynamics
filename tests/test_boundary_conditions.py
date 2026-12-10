import numpy as np
import pytest
import seissolxdmf
import seissolxdmfwriter

from dynworkflow.vizualizeBoundaryConditions import generate_boundary_file


@pytest.mark.parametrize(
    ("selector", "field", "expected"),
    [("all", "BC", [1, 5, 65]), ("faults", "fault-tag", [65]), (5, "BC", [5])],
)
def test_extracts_packed_boundary_tags_from_volume_mesh(
    tmp_path, monkeypatch, selector, field, expected
):
    monkeypatch.chdir(tmp_path)
    # The tetrahedra use separate node IDs for the same interface.
    xyz = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, -1.0],
        ]
    )
    cells = np.array([[0, 1, 2, 3], [4, 5, 6, 7]])
    packed = np.array([65 | (1 << 8) | (5 << 16), 65], dtype=np.int32)
    seissolxdmfwriter.write("mesh", xyz, cells, {"boundary": packed}, {})

    generate_boundary_file("mesh.xdmf", selector)

    mesh = seissolxdmf.seissolxdmf(f"mesh_bc_{selector}.xdmf")
    assert sorted(np.asarray(mesh.ReadData(field)).ravel()) == expected
    assert mesh.ReadConnect().shape == (len(expected), 3)
    if selector == "faults":
        np.testing.assert_array_equal(mesh.ReadGeometry()[:, 2], 0)

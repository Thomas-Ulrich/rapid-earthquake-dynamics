import numpy as np
import pytest
import seissolxdmf
import seissolxdmfwriter as sxw

from dynworkflow.compute_fracture_energy_ensemble import compute_Gc


@pytest.mark.parametrize("from_stress", [False, True])
def test_fracture_energy_uses_slip_limited_distance_and_area(
    tmp_path, monkeypatch, from_stress
):
    monkeypatch.chdir(tmp_path)
    vertices = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, -1.0],
            [0.0, 0.0, -3.0],
            [0.0, 2.0, -1.0],
        ]
    )
    cells = np.array([[0, 1, 2], [0, 1, 3], [1, 4, 2]])
    fields = {
        "fault-tag": np.array([3, 3, 3]),
        "ASl": np.array([[0.0, 0.0, 0.0], [0.2, 1.0, 0.0]]),
        "Mud": np.full((2, 3), 0.3),
    }
    sxw.write("fault", vertices, cells, fields, {0.0: 0, 1.0: 1})
    material = tmp_path / "fault.yaml"
    stress = (
        "  s_xx: -10000000\n  s_yy: -10000000\n  s_zz: -10000000\n"
        "  s_xy: 0\n  s_xz: 0\n  s_yz: 0\n"
        if from_stress
        else "  T_n: -10000000\n"
    )
    material.write_text("!ConstantMap\nmap:\n  mu_s: 0.6\n  d_c: 0.5\n" + stress)
    kwargs = {"ref_vector": [1, 0, 0]} if from_stress else {}
    if from_stress:
        with pytest.raises(ValueError, match="ref_vector"):
            compute_Gc("fault.xdmf", str(material), False)

    gc = compute_Gc("fault.xdmf", str(material), True, **kwargs)

    assert gc == pytest.approx(637_500)
    output = seissolxdmf.seissolxdmf("fault_Gc.xdmf")
    np.testing.assert_allclose(
        np.asarray(output.ReadData("Gc")).ravel(), [300_000, 750_000, 0]
    )

import numpy as np
import pytest

from dynworkflow.prepare_velocity_model_files import read_velocity_model_from_fsp_file
from kinematic_models.multi_fault_plane import MultiFaultPlane


def test_usgs_fsp_loads_segments_and_converts_slip_to_centimetres(tmp_path):
    source = tmp_path / "source.fsp"
    header = """% FINITE-SOURCE RUPTURE MODEL
% Mech : STRK = 20 DIP = 30
% Invs : Nx = 2 Nz = 1
% Invs : Dx = 2 Dz = 3
% Invs : Ntw = 1 Nsg = 2
% VELOCITY-DENSITY STRUCTURE
% No. of layers = 3
%
% DEPTH P_VEL S_VEL DENS QP QS
% [km] [km/s] [km/s] [g/cm^3]
% 0 3 1.7 2.2 200 100
% 1 6 3.5 2.7 400 200
% 10 8 4.5 3.2 600 300
"""
    segments = """% SEGMENT 1 STRIKE = 20 DIP = 30 LEN = 4 WID = 3
% Nsbfs = 2 subfaults
% LAT LON Z SLIP RAKE TRUP RISE
% ----------------------------------
24.0 121.5 1.5 0.6 90 0 2
24.0 121.6 1.5 1.2 90 1 4
% SEGMENT 2 STRIKE = 50 DIP = 40 LEN = 4 WID = 3
% Nsbfs = 2 subfaults
% LAT LON Z SLIP RAKE TRUP RISE
% ----------------------------------
24.1 121.5 2.0 0.3 60 2 3
24.1 121.6 2.0 0.4 60 3 5
"""
    source.write_text(header + segments)

    model = MultiFaultPlane.from_file(source)

    first, second = model.fault_planes
    assert (first.nx, first.ny, first.dx, first.dy) == (2, 1, 2, 3)
    assert first.PSarea_cm2 == pytest.approx(6e10)
    np.testing.assert_allclose(first.slip1, [[60, 120]])
    np.testing.assert_allclose(second.slip1, [[30, 40]])
    np.testing.assert_allclose(second.strike, [[50, 50]])
    np.testing.assert_allclose(second.tacc, [[1.5, 2.5]])
    assert not model.is_static_solution()

    velocity = read_velocity_model_from_fsp_file(source)
    np.testing.assert_allclose(velocity["rho"], [2700, 3200])
    np.testing.assert_allclose(velocity["mu"], [2700 * 3500**2, 3200 * 4500**2])


@pytest.mark.parametrize("with_history", [False, True])
def test_slipnear_preserves_hypocenter_and_pads_deep_edge(tmp_path, with_history):
    source = tmp_path / "source.txt"
    header = (
        " RECTANGULAR DISLOCATION MODEL\n synthetic test data\n"
        " block spacing dx 2.0\n 3.0 km\n 24 121.5 2 hypocenter\n"
    )
    if with_history:
        header += " per subfault: 2\n isoceles triangular functions (s): 0.5\n"
    source.write_text(
        header + " ================================================\n\n"
        "Lat Lon depth(km) slip(cm) rake strike dip ontime "
        "amp1(dyne.cm/s) amp2(dyne.cm/s)\n"
        "24.0 121.5 2.0 30 90 10 45 0 2 1\n"
        "24.0 121.6 2.0 40 90 10 45 1 2 1\n"
        "24.1 121.5 6.0 50 90 10 45 2 2 1\n"
        "24.1 121.6 6.0 60 90 10 45 3 2 1\n"
    )

    model = MultiFaultPlane.from_file(source)
    (plane,) = model.fault_planes
    assert model.hypocenter == [121.5, 24.0, 2.0]
    assert (plane.nx, plane.ny) == (2, 3)
    np.testing.assert_allclose(plane.depth[:, 0], [2, 6, 10])
    np.testing.assert_array_equal(plane.slip1[-1], [0, 0])
    if with_history:
        integrated = np.trapezoid(plane.aSR, dx=plane.dt, axis=-1)
        np.testing.assert_allclose(integrated[:2], 1, atol=1e-10)
        np.testing.assert_allclose(integrated[-1], 0)
    else:
        assert plane.ndt == 0
        np.testing.assert_allclose(plane.rise_time, 10)

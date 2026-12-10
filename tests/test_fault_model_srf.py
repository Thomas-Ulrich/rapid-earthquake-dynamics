import numpy as np
import pytest

from dynworkflow.infer_fault_mesh_size_and_spatial_zoom import infer_quantities
from kinematic_models.multi_fault_plane import MultiFaultPlane

PROJECTION = "+proj=tmerc +datum=WGS84 +k=0.9996 +lon_0=37.2 +lat_0=38.0"


@pytest.fixture
def srf_file(tmp_path):
    path = tmp_path / "source.srf"
    lines = [
        "2.0",
        "# synthetic 3 × 3 source",
        "PLANE 1",
        "37.2 38 3 3 6 6",
        "0 45 1 0 0",
        "POINTS 9",
    ]
    for row in range(3):
        for col in range(3):
            lon, lat = 37.2 + row * 0.02, 38 + col * 0.02
            t0 = 0.5 * (row + col)
            samples = [0, 1, 2, 1, 0]
            if (row, col) == (2, 2):
                samples.append(0)
            if (row, col) == (1, 1):
                samples = []
            slip = 2 if samples else 0
            lines.append(f"{lon:.4f} {lat:.4f} {1 + row} 0 45 4e10 {t0} 0.5 3500 2700")
            lines.append(f"90 {slip} {len(samples)} 0 0 0 0")
            if samples:
                lines += [
                    " ".join(map(str, samples[:3])),
                    " ".join(map(str, samples[3:])),
                ]
    path.write_text("\n".join(lines) + "\n")
    return path


def test_srf_handles_variable_length_time_series_and_crops_late_slip(srf_file):
    model = MultiFaultPlane.from_file(srf_file)
    (plane,) = model.fault_planes
    assert (plane.nx, plane.ny, plane.ndt, plane.dt) == (3, 3, 6, 0.5)
    assert plane.PSarea_cm2 == pytest.approx(4e10)
    np.testing.assert_array_equal(plane.aSR[0, 0], [0, 1, 2, 1, 0, 0])
    np.testing.assert_array_equal(plane.aSR[1, 1], np.zeros(6))
    assert not model.is_static_solution()
    plane.compute_time_array()
    plane.assess_STF_parameters(0.1)
    np.testing.assert_allclose(plane.rise_time, 1.5)
    np.testing.assert_allclose(plane.tacc, 1.0)
    np.testing.assert_allclose(plane.t0[0, 0], 0.5)

    model.temporal_crop(2.0)

    assert plane.slip1[0, 0] == 2
    assert plane.slip1[-1, -1] == pytest.approx(0.01)


def test_refinement_preserves_integrated_slip_and_segment_geometry(srf_file):
    (plane,) = MultiFaultPlane.from_file(srf_file).fault_planes
    plane.compute_xy_from_latlon(PROJECTION)
    plane.compute_time_array()

    refined = plane.upsample_fault(1, 3, 2, PROJECTION)

    assert refined.aSR.shape == (9, 9, 11)
    assert refined.dt == pytest.approx(0.25)
    assert refined.PSarea_cm2 == pytest.approx(plane.PSarea_cm2 / 9)
    assert np.min(refined.t0) >= np.min(plane.t0)
    np.testing.assert_allclose(
        np.trapezoid(refined.aSR, dx=refined.dt, axis=-1), refined.slip1, atol=1e-8
    )
    np.testing.assert_allclose(refined.lon[1::3, 1::3], plane.lon, atol=1e-8)
    np.testing.assert_allclose(refined.lat[1::3, 1::3], plane.lat, atol=1e-8)


def test_infer_mesh_size_from_srf(srf_file):
    zoom, mesh_size, n_segments, is_static = infer_quantities(srf_file, PROJECTION)
    assert zoom > 1 and zoom % 2 == 1
    assert (mesh_size, n_segments, bool(is_static)) == (500, 1, False)

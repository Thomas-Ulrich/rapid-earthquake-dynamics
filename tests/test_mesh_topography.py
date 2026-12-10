from io import BytesIO

import gmsh
import numpy as np
import pytest
import xarray as xr

from dynworkflow import mesh_topography


def test_local_relief_interpolates_across_antimeridian(tmp_path):
    path = tmp_path / "relief.nc"
    # The grid crosses the antimeridian and its latitude axis is descending.
    xr.Dataset(
        {"elevation": (("lat", "lon"), [[-300, -100], [-500, -300]])},
        coords={"lat": [1.0, -1.0], "lon": [179.0, -179.0]},
    ).to_netcdf(path, engine="scipy")

    sample = mesh_topography.load_relief(path, "EPSG:4326", (179.5, -0.5, 180.5, 0.5))
    np.testing.assert_allclose(
        sample(np.array([[180.0, 0.0], [-179.5, 0.5]])), [-300, -200]
    )
    with pytest.raises(ValueError, match="without gaps"):
        sample(np.array([[178.0, 0.0]]))
    with pytest.raises(ValueError, match="entire mesh footprint"):
        mesh_topography.load_relief(path, "EPSG:4326", (178.0, -0.5, 180.5, 0.5))


@pytest.mark.parametrize(("mesh_size", "resolution"), [(1000, 15), (2000, 30)])
def test_auto_relief_requests_resolution_and_saves_grid(
    tmp_path, monkeypatch, mesh_size, resolution
):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "tmp").mkdir()
    dataset = xr.Dataset(
        {"z": (("latitude", "longitude"), np.full((2, 2), -1500.0))},
        coords={"latitude": [39.0, 42.0], "longitude": [234.0, 237.0]},
    )
    path = tmp_path / "response.nc"
    dataset.to_netcdf(path, engine="scipy")

    class Response:
        content = path.read_bytes()

        def raise_for_status(self):
            pass

    def request(url, *, timeout):
        assert f"ETOPO_2022_v1_{resolution}s.nc?" in url
        assert "[(234.970000):(236.030000)]" in url
        return Response()

    monkeypatch.setattr(mesh_topography.requests, "get", request)
    sample = mesh_topography.load_relief(
        "auto", "EPSG:4326", (-125, 40, -124, 41), mesh_size=mesh_size
    )
    np.testing.assert_allclose(sample(np.array([[-124.5, 40.5]])), [-1500])
    with xr.open_dataset(
        BytesIO((tmp_path / "tmp/topography.nc").read_bytes()), engine="scipy"
    ) as saved:
        xr.testing.assert_equal(saved["z"], dataset["z"])


def test_seafloor_deformation_and_receiver_placement(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "tmp").mkdir()
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("bathymetry-test")
        gmsh.model.occ.addBox(0, 0, -25_000, 10_000, 10_000, 25_000)
        gmsh.model.occ.synchronize()
        roof = []
        for dim, tag in gmsh.model.getEntities(2):
            bounds = gmsh.model.getBoundingBox(dim, tag)
            if np.allclose([bounds[2], bounds[5]], 0, atol=1e-6):
                roof.append(tag)
        gmsh.option.setNumber("Mesh.MeshSizeMax", 5_000)
        gmsh.model.mesh.generate(3)
        _, xyz, _ = gmsh.model.mesh.getNodes()
        xyz = xyz.reshape(-1, 3).copy()
        mesh_topography.deform_mesh(lambda xy: np.full(len(xy), -4_000.0), roof)
        _, deformed, _ = gmsh.model.mesh.getNodes()
        expected_z = xyz[:, 2] - 4_000 * np.clip(1 + xyz[:, 2] / 20_000, 0, 1)
        np.testing.assert_allclose(deformed.reshape(-1, 3)[:, 2], expected_z)
    finally:
        gmsh.finalize()

    with np.load("tmp/mesh_free_surface.npz") as surface:
        np.testing.assert_allclose(surface["nodes"][:, 2], -4_000)
    receiver_path = tmp_path / "tmp/seissol_station_5.txt"
    np.savetxt(receiver_path, [[5_000, 5_000, 0], [15_000, 15_000, 0]])
    mesh_topography.place_surface_receivers()
    np.testing.assert_allclose(
        np.loadtxt(receiver_path, ndmin=2), [[5_000, 5_000, -4_001]]
    )

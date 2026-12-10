# SPDX-License-Identifier: MIT

from io import BytesIO
from pathlib import Path

import gmsh
import numpy as np
import requests
import xarray as xr
from pyproj import Transformer
from scipy.interpolate import RegularGridInterpolator


ETOPO_URL = (
    "https://oceanwatch.pifsc.noaa.gov/erddap/griddap/ETOPO_2022_v1_{resolution}s.nc"
)
SURFACE_FILE = Path("tmp/mesh_free_surface.npz")


def _longitude_near(lon, center):
    return center + (lon - center + 180) % 360 - 180


def _download_relief(west, east, south, north, *, resolution):
    # The NOAA grid is pixel-registered and uses longitudes from 0 to 360.
    # Split the request at Greenwich if the footprint spans the longitude seam.
    first_band = int(np.floor(west / 360))
    last_band = int(np.floor(east / 360))
    tiles = []
    url = ETOPO_URL.format(resolution=resolution)
    for band in range(first_band, last_band + 1):
        lon0 = max(0, west - 360 * band)
        lon1 = min(360, east - 360 * band)
        query = f"z[({south:.6f}):({north:.6f})][({lon0:.6f}):({lon1:.6f})]"
        print(
            f"Downloading ETOPO 2022 ({resolution} arc-seconds) "
            f"for {lon0:.2f}–{lon1:.2f}°E, "
            f"{south:.2f}–{north:.2f}°N",
            flush=True,
        )
        try:
            response = requests.get(f"{url}?{query}", timeout=(10, 90))
            response.raise_for_status()
        except requests.RequestException as exc:
            raise RuntimeError(
                "Could not download ETOPO relief. Retry or supply a local NetCDF "
                "grid with --topography."
            ) from exc
        with xr.open_dataset(BytesIO(response.content), engine="scipy") as dataset:
            tiles.append(dataset["z"].load())
    return xr.concat(tiles, dim="longitude") if len(tiles) > 1 else tiles[0]


def load_relief(source, projection, bounds, *, mesh_size=2_000):
    """Return a bilinear elevation sampler for projected XY coordinates."""
    inverse = Transformer.from_crs(projection, "EPSG:4326", always_xy=True)
    x0, y0, x1, y1 = bounds
    center, _ = inverse.transform((x0 + x1) / 2, (y0 + y1) / 2)
    x = np.linspace(x0, x1, 65)
    y = np.linspace(y0, y1, 65)
    perimeter_x = np.concatenate((x, x, np.full_like(y, x0), np.full_like(y, x1)))
    perimeter_y = np.concatenate((np.full_like(x, y0), np.full_like(x, y1), y, y))
    lon, lat = inverse.transform(perimeter_x, perimeter_y)
    lon = _longitude_near(lon, center)
    west, east = lon.min(), lon.max()
    south, north = lat.min(), lat.max()
    grid_bounds = (west, south, east, north)
    if source == "auto":
        relief = _download_relief(
            west - 0.03,
            east + 0.03,
            max(-90, south - 0.03),
            min(90, north + 0.03),
            resolution=15 if mesh_size < 1_500 else 30,
        )
        relief.to_netcdf("tmp/topography.nc", engine="scipy")
        relief = _subset_relief(relief, center, grid_bounds)
    else:
        with xr.open_dataset(source) as dataset:
            for name in ("elevation", "z", "altitude"):
                if name in dataset.data_vars:
                    relief = dataset[name]
                    break
            else:
                raise ValueError(
                    "Expected an elevation, z, or altitude NetCDF variable"
                )
            relief = _subset_relief(relief, center, grid_bounds).load()

    interpolator = RegularGridInterpolator(
        (relief.lat.values, relief.lon.values),
        relief.values,
        bounds_error=False,
        fill_value=np.nan,
    )

    def sample(xy):
        lon, lat = inverse.transform(xy[:, 0], xy[:, 1])
        values = interpolator(np.column_stack((lat, _longitude_near(lon, center))))
        if not np.all(np.isfinite(values)):
            raise ValueError(
                "Topography grid must cover the mesh footprint without gaps"
            )
        return values

    return sample


def _subset_relief(relief, center, bounds):
    relief = relief.rename(
        {
            name: short
            for name, short in (("latitude", "lat"), ("longitude", "lon"))
            if name in relief.dims
        }
    )
    if set(relief.dims) != {"lat", "lon"}:
        raise ValueError("Expected a 2D NetCDF grid with latitude and longitude axes")
    lon = _longitude_near(relief.lon.values, center)
    relief = relief.assign_coords(lon=lon).sortby("lat").sortby("lon")
    # A grid may contain both endpoints of a full longitude cycle.
    _, unique = np.unique(relief.lon.values, return_index=True)
    if len(unique) != relief.sizes["lon"]:
        relief = relief.isel(lon=unique)
    west, south, east, north = bounds
    indices = {}
    for axis, lower, upper in (("lat", south, north), ("lon", west, east)):
        coords = relief[axis].values
        if len(coords) < 2 or coords[0] > lower or coords[-1] < upper:
            raise ValueError("Topography grid must cover the entire mesh footprint")
        start = coords.searchsorted(lower, side="right") - 1
        stop = coords.searchsorted(upper, side="left") + 1
        indices[axis] = slice(start, stop)
    return relief.isel(indices).transpose("lat", "lon")


def deform_mesh(sample, free_surfaces):
    """Move the free surface onto the relief and taper displacement to 20 km."""
    tags, coordinates, _ = gmsh.model.mesh.getNodes()
    coordinates = coordinates.reshape(-1, 3)
    shallow = coordinates[:, 2] > -20_000
    moved = coordinates[shallow]
    weight = np.clip(1 + moved[:, 2] / 20_000, 0, 1)
    moved[:, 2] += sample(moved[:, :2]) * weight
    for tag, xyz in zip(tags[shallow], moved):
        gmsh.model.mesh.setNode(tag, xyz, [])
    coordinates[shallow] = moved

    tetrahedra, _ = gmsh.model.mesh.getElementsByType(4)
    if not len(tetrahedra):
        raise RuntimeError("Topographic mesh contains no tetrahedra")
    quality = gmsh.model.mesh.getElementQualities(tetrahedra, "minSICN")
    if not np.all(np.isfinite(quality) & (quality > 0)):
        raise RuntimeError("Topography produced inverted or degenerate tetrahedra")
    print(f"Topographic mesh minimum signed element quality {quality.min():.4g}")

    triangles = np.concatenate(
        [gmsh.model.mesh.getElementsByType(2, tag)[1] for tag in free_surfaces]
    ).reshape(-1, 3)
    surface_tags, triangles = np.unique(triangles, return_inverse=True)
    order = np.argsort(tags)
    surface_nodes = coordinates[order[np.searchsorted(tags[order], surface_tags)]]
    print(
        f"Mesh free-surface elevation {surface_nodes[:, 2].min():.0f} to "
        f"{surface_nodes[:, 2].max():.0f} m"
    )
    np.savez(SURFACE_FILE, nodes=surface_nodes, triangles=triangles.reshape(-1, 3))


def place_surface_receivers():
    """Update the generated SeisSol receiver files using the meshed surface."""
    files = sorted(Path("tmp").glob("seissol_station_*.txt"))
    if not files:
        return
    from matplotlib.tri import LinearTriInterpolator, Triangulation

    with np.load(SURFACE_FILE) as surface:
        x, y, z = surface["nodes"].T
        interpolation = LinearTriInterpolator(
            Triangulation(x, y, surface["triangles"]), z
        )
    for path in files:
        receivers = np.loadtxt(path, ndmin=2)
        if not receivers.size:
            continue
        elevations = interpolation(receivers[:, 0], receivers[:, 1])
        inside = ~np.ma.getmaskarray(elevations)
        if not inside.all():
            print(f"Skipping {(~inside).sum()} receivers outside the mesh in {path}")
        receivers = receivers[inside]
        # Place receivers just inside the volume to avoid boundary roundoff.
        receivers[:, 2] = elevations.data[inside] - 1.0
        np.savetxt(path, receivers, fmt="%.9f")

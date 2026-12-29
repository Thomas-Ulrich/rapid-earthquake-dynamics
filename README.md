# rapid earthquake dynamics

[![codecov](https://codecov.io/gh/Thomas-Ulrich/rapid-earthquake-dynamics/branch/main/graph/badge.svg)](https://codecov.io/gh/Thomas-Ulrich/rapid-earthquake-dynamics)

Workflows for automated generation of dynamic rupture scenarios from earthquake
fault slip models, enabling rapid source characterization.

## Installing the package

```bash
git clone https://github.com/Thomas-Ulrich/rapid-earthquake-dynamics
cd rapid-earthquake-dynamics
pip install -e .
```

## Installing requirements

### easi library with python bindings

Install and load the easi library with python binding
This can be done, e.g. by installing seissol with:

```bash
spack install -j 8 seissol@master convergence_order=4 dr_quad_rule=dunavant \
    equations=elastic precision=single ^easi +python
# now create a module:
spack module tcl refresh $(spack find -d --format "{name}{/hash:5}" seissol)
# now add the path to the python_wrapper to the python path, e.g. with:
export PYTHONPATH=path_to_spack_installation/linux-sles15-skylake_avx512/easi/1.6.1-gcc-15.1.0-efuzmvl/lib/python3.10/site-packages/easilib/cmake/easi/python_wrapper/:$PYTHONPATH
```

### axitra

Axitra is needed for generating regional waveform synthetics
 (if not using directly SeisSol).

```bash
git clone --branch thomas/remove_logs https://github.com/Thomas-Ulrich/axitra
cd axitra/MOMENT_DISP_F90_OPENMP/src
make all python
```

Finally update `path` under `synthetics` type `axitra` in:
[this file](https://github.com/Thomas-Ulrich/rapid-earthquake-dynamics/blob/main/src/dynworkflow/input_files/waveforms_config_regional.tmpl.yaml)

## Keeping separate parameter lists for queued batches

Run `redyn gen-dr-inputs` once per batch, letting each input generation
finish before starting the next one in the same event directory. The
generator still updates the shared simulation IDs in `derived_config.yaml`.
It writes the first available `part_1.txt`, `part_2.txt`, etc. Use
`--part-file NAME` to choose a new list explicitly. Existing lists are
never overwritten.

In the full Slurm workflow, job 2 writes `part_job_<job2_id>.txt`. Job 3
waits for that job to succeed and reads that specific list, even if a later
batch has been prepared before it starts. To restart from job 3, pass the
list from the intended batch, for example

```bash
bash ../rapid-earthquake-dynamics/run_full_workflow_supercomputer.sh \
  start_from=job3 job1_log_file=logs/123.fl33.out part_file=part_job_456.txt
```

For a single legacy batch, the restart still defaults to `part_1.txt`.

## Adding topography to the automatic mesh

```bash
redyn init --event_id nc75095651 --topography
```

The default free-surface mesh size target is 2,000 m. Set a different target
with `--topography_mesh_size 1000`. The automatic download uses NOAA ETOPO 2022
at 30 arc-seconds for targets of 1,500 m or more and 15 arc-seconds for smaller
targets. It saves the NetCDF subset as `tmp/topography.nc`. For targets below
the available grid spacing, supply a finer local grid to capture additional
terrain detail.

The target element size grows quadratically from the surface to a depth of two
target spacings, then grows linearly with a continuous slope. Fault refinement
can request smaller elements. Smaller targets refine the whole free surface
and can substantially increase the number of tetrahedra.
To use a local grid instead, pass `--topography relief.nc`. The NetCDF must
cover the entire mesh footprint, including the 200 km padding around the
fault. It needs one-dimensional geographic `lat` and `lon` (or `latitude`
and `longitude`) axes and a 2D `elevation`, `z`, or `altitude`
variable in metres, positive upward.

The free surface follows the terrain on land and the seafloor offshore.
The vertical mesh displacement tapers to zero at 20 km below sea level,
so shallow parts of the fault move with the surrounding mesh. This model
has no water layer. Omit `--topography` for the default flat mesh.

## Running the tests locally

```bash
cd rapid-earthquake-dynamics
git lfs install      # Enables Git LFS support for handling large binary files
git lfs pull         # Downloads large files tracked by Git LFS (e.g., .h5, .nc)
docker pull ghcr.io/thomas-ulrich/easi-image:latest
docker run --rm -v "$PWD:/workspace" -w /workspace \
   ghcr.io/thomas-ulrich/easi-image:latest bash -c "pytest --cov=dynworkflow \
   --cov=external --cov=. --cov-report=xml"
```

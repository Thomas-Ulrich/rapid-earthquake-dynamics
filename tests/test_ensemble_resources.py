import h5py
import pytest

from dynworkflow.get_walltime_and_ranks_aggregated_job import (
    get_log_info,
    get_mesh_cells,
    get_scaled_walltime_and_ranks,
    get_simulation_batch_size,
)


@pytest.fixture
def seis_log(tmp_path):
    log = tmp_path / "reference.log"
    log.write_text(
        "2026-04-21 11:00:00.000 Welcome to SeisSol\n"
        "Using MPI with #ranks: 8 (#ranks/node: 4)\n"
        "2026-04-21 11:05:00.000 End init output\n"
        "Total time spent in compute kernels: 1650.5\n"
        "2026-04-21 11:35:00.000 SeisSol done\n"
    )
    return log


def test_walltime_uses_reference_run_and_enforces_job_limit(seis_log):
    assert get_log_info(seis_log) == {
        "kernel_time": 1650.5,
        "num_ranks": 8,
        "ranks_per_node": 4,
        "runtime_sec": 1800,
        "initialization_time": 300,
    }
    nodes_config = {"min": 1, "max": 8, "step": 1, "significant_node_hours": 20}
    assert get_scaled_walltime_and_ranks(seis_log, 8, 3, nodes_config, 1, False) == (
        "02:41:00",
        4,
    )


def test_interrupted_job_uses_latest_progress(seis_log):
    seis_log.write_text(
        seis_log.read_text().split("2026-04-21 11:35")[0]
        + "Total time spent: 3 min (per rank)\n"
        + "Expected time until finish: 12 min (per rank)\n"
        + "Total time spent: 6 min 500 ms (per rank)\n"
        + "Expected time until finish: 10 min (per rank)\n"
    )
    timing = get_log_info(seis_log)
    assert timing["runtime_sec"] == pytest.approx(960.5)
    assert timing["initialization_time"] == 300


def test_batch_size_and_mesh_cell_count(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "input_config.yaml").write_text(
        "parameters: B=0.9,1.2 C=0.1,0.2 R=0.55,0.6,0.65 cohesion=0.25,1,6;1,2,3\n"
    )
    mesh = tmp_path / "mesh.puml.h5"
    with h5py.File(mesh, "w") as data:
        data.create_dataset("connect", shape=(15, 4), dtype=int)
    assert get_mesh_cells(mesh) == 15
    assert get_simulation_batch_size() == 24

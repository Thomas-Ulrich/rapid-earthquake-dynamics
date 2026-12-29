# SPDX-License-Identifier: MIT

import subprocess
from pathlib import Path

LAUNCHER = Path(__file__).resolve().parents[1] / "scripts/common/aggregated_jobs.sh"


def run_batch(folder, job_id, part, fail=""):
    # Source the shared launcher as the two machine-specific wrappers do.
    script = """
        export SLURM_JOB_ID=$1 SLURM_JOB_NUM_NODES=1 SLURM_JOB_NODELIST=local
        TASKS_PER_NODE=1
        failed_parameter=$4
        scontrol() { echo local; }
        srun_cmd() {
            echo "$filename" >> "calls.$SLURM_JOB_ID"
            if [[ "$filename" == "$failed_parameter" ]]; then return 17; fi
        }
        source "$2" "$3" 1
    """
    return subprocess.run(
        ["bash", "-c", script, "launcher", job_id, LAUNCHER, part, fail],
        cwd=folder,
        capture_output=True,
        text=True,
        timeout=30,
    )


def test_retry_failed_simulations(tmp_path):
    (tmp_path / "logs").mkdir()
    first = "parameters_dyn_0001_a.par"
    second = "parameters_dyn_0002_b.par"
    (tmp_path / "part.txt").write_text(f"{first}\n{second}\n")

    result = run_batch(tmp_path, "42", "part.txt", first)
    assert result.returncode == 1, result.stdout + result.stderr
    assert (tmp_path / "calls.42").read_text().splitlines() == [first, second]
    retry = tmp_path / "logs/42_runs/failed.txt"
    assert retry.read_text().splitlines() == [first]

    result = run_batch(tmp_path, "43", retry)
    assert result.returncode == 0, result.stdout + result.stderr
    assert (tmp_path / "calls.43").read_text().splitlines() == [first]
    assert not (tmp_path / "logs/43_runs/failed.txt").exists()
    assert "All jobs completed successfully" in result.stdout

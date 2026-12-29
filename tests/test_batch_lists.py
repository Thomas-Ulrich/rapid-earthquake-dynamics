# SPDX-License-Identifier: MIT

import os
import subprocess
from pathlib import Path

import pytest


def test_parameter_lists_do_not_replace_queued_batches(tmp_path, monkeypatch):
    from dynworkflow.generate_ensemble_input import write_part_file

    monkeypatch.chdir(tmp_path)
    write_part_file(["a.par", "b.par"])
    write_part_file(["c.par"])
    assert Path("part_1.txt").read_text() == "a.par\nb.par\n"
    assert Path("part_2.txt").read_text() == "c.par\n"
    write_part_file(["d.par"], "part_job_42.txt")
    with pytest.raises(FileExistsError):
        write_part_file(["e.par"], "part_job_42.txt")
    assert Path("part_job_42.txt").read_text() == "d.par\n"


def test_workflow_submits_the_matching_list(tmp_path):
    # Use a local scheduler and resource estimate, never the host's Slurm.
    workflow = (
        Path(__file__).resolve().parents[1] / "run_full_workflow_supercomputer.sh"
    )
    event = tmp_path / "event"
    event.mkdir()
    tools = tmp_path / "rapid-earthquake-dynamics/src/dynworkflow"
    tools.mkdir(parents=True)
    commands = {
        "hostname": "echo uan-test",
        "sbatch": 'echo "$@" >> submissions\necho Submitted batch job 42',
        "get_walltime_and_ranks_aggregated_job.py": (
            "echo 'Walltime: 00:30:00'\necho 'Chosen nodes: 4'\necho 'Nodes per sim: 2'"
        ),
    }
    for name, script in commands.items():
        path = tools / name
        path.write_text("#!/bin/bash\n" + script + "\n")
        path.chmod(0o755)

    def submit(*args):
        subprocess.run(
            ["bash", workflow, "job1_log_file=reference.log", *args],
            cwd=event,
            env={**os.environ, "PATH": f"{tools}:{os.environ['PATH']}"},
            check=True,
        )
        return (event / "submissions").read_text().splitlines()

    jobs = submit("start_from=job2")
    assert "--dependency=afterok:42" in jobs[1]
    assert jobs[1].endswith("aggregated_jobs.sh part_job_42.txt 2")
    (event / "part_job_42.txt").write_text("a.par\n")
    (event / "part_1.txt").write_text("previous.par\n")
    with pytest.raises(subprocess.CalledProcessError):
        submit("start_from=job3")
    with pytest.raises(subprocess.CalledProcessError):
        submit("start_from=job3", "part_file=missing.txt")
    jobs = submit("start_from=job3", "part_file=part_job_42.txt")
    assert jobs[4].endswith("aggregated_jobs.sh part_job_42.txt 2")

    (event / "part_job_42.txt").unlink()
    jobs = submit("start_from=job3")
    assert jobs[7].endswith("aggregated_jobs.sh part_1.txt 2")

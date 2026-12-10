import os
import subprocess
from unittest.mock import Mock

from dynworkflow import get_repo_info


def test_reports_git_provenance_against_default_branch_and_version(
    tmp_path, monkeypatch
):
    checkout = tmp_path / "checkout"
    origin = tmp_path / "origin.git"
    checkout.mkdir()
    git_environment = os.environ | {
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
    }

    def git(directory, *args):
        return subprocess.check_output(
            ["git", "-c", "commit.gpgsign=false", *args],
            cwd=directory,
            stderr=subprocess.PIPE,
            env=git_environment,
            text=True,
        ).strip()

    git(checkout, "init", "--initial-branch=main")
    git(checkout, "commit", "--allow-empty", "-m", "Released")
    release = git(checkout, "rev-parse", "HEAD")
    git(checkout, "tag", "v1.2.0")
    git(checkout, "commit", "--allow-empty", "-m", "Main change")
    main = git(checkout, "rev-parse", "HEAD")
    git(tmp_path, "clone", "--bare", str(checkout), str(origin))
    git(checkout, "remote", "add", "origin", str(origin))
    git(checkout, "fetch", "origin")
    git(checkout, "switch", "-c", "feature", release)
    git(checkout, "commit", "--allow-empty", "-m", "Shared feature change")
    git(checkout, "push", "-u", "origin", "feature")
    git(checkout, "commit", "--allow-empty", "-m", "Local feature change")
    latest = git(checkout, "rev-parse", "HEAD")
    nested = checkout / "src"
    nested.mkdir()
    assert get_repo_info.find_git_root(nested) == checkout
    assert get_repo_info.get_git_remote_url(checkout) == str(origin)

    responses = {
        "/tags": [
            {"name": "experimental", "commit": {"sha": "ignored"}},
            {"name": "1.1.0", "commit": {"sha": "older"}},
            {"name": "v1.2.0", "commit": {"sha": release}},
        ],
        "/commits/main": {"sha": main},
    }
    api = "https://api.github.com/repos/example/redyn"
    monkeypatch.setattr(
        get_repo_info.requests,
        "get",
        lambda url: Mock(json=lambda: responses[url.removeprefix(api)]),
    )

    info = get_repo_info.get_version_info("example", "redyn", checkout)

    assert info["current_branch"] == "feature"
    assert info["local_commit"] == latest
    assert info["latest_commit_on_main"] == main
    assert info["highest_version_tag"] == "v1.2.0"
    assert info["commit_distance_to_main"] == {"ahead_by": 2, "behind_by": 1}
    assert info["commit_distance_to_highest_version"] == {"ahead_by": 2, "behind_by": 0}

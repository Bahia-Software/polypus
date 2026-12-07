"""sync-tutorials.yml waits for PyPI as long as release.yml can take to publish.

Publishing a GitHub Release pushes its tag, so release.yml and
sync-tutorials.yml start together, and the sync installs the version that
release.yml has yet to upload (the v0.8.0 sync failed that way and left the
polypus-tutorials mirror on 0.7.2). The sync therefore waits for the version
on PyPI before installing it. These tests fail when the wait moves after the
install, waits for another version, or is shorter than release.yml's longest
path to publish-pypi plus the index/CDN propagation.
"""

from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
WORKFLOWS = REPO / ".github" / "workflows"
SYNC = WORKFLOWS / "sync-tutorials.yml"
RELEASE = WORKFLOWS / "release.yml"

WAIT_STEP = "Wait until PyPI serves the released version"
PIN_STEP = "Pin the just-released version in requirements.txt"
INSTALL_STEP = "Install the pinned release and execute every notebook"

# How long PyPI's index/CDN may take to serve a new upload: the ~20 minutes of
# retries _verify-pypi.yml allows after publish-pypi.
PROPAGATION_MINUTES = 20

# What the sync job needed before it waited for PyPI: the checkouts, the
# install and the execution of every notebook.
REST_OF_JOB_MINUTES = 30


def _load(path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _sync_job():
    return _load(SYNC)["jobs"]["sync"]


def _step(job, name):
    (step,) = [s for s in job["steps"] if s.get("name") == name]
    return step


def _minutes_until(jobs, target):
    """Longest chain of `timeout-minutes` through `needs` that ends at `target`."""
    memo = {}

    def walk(name):
        if name not in memo:
            job = jobs[name]
            needs = job.get("needs", [])
            if isinstance(needs, str):
                needs = [needs]
            memo[name] = job["timeout-minutes"] + max(
                (walk(n) for n in needs), default=0
            )
        return memo[name]

    return walk(target)


def test_the_sync_waits_for_pypi_before_installing():
    names = [s.get("name") for s in _sync_job()["steps"]]
    assert names.index(WAIT_STEP) < names.index(INSTALL_STEP)


def test_the_sync_waits_for_the_version_it_pins():
    job = _sync_job()
    assert (
        _step(job, WAIT_STEP)["env"]["VERSION"]
        == _step(job, PIN_STEP)["env"]["VERSION"]
    )


def test_the_wait_outlasts_release_yml_until_pypi_serves_the_version():
    release_minutes = _minutes_until(_load(RELEASE)["jobs"], "publish-pypi")
    wait = _step(_sync_job(), WAIT_STEP)
    assert (
        int(wait["env"]["PYPI_WAIT_MINUTES"]) >= release_minutes + PROPAGATION_MINUTES
    )


def test_the_timeouts_leave_room_for_the_wait_and_the_rest_of_the_job():
    job = _sync_job()
    wait = _step(job, WAIT_STEP)
    assert wait["timeout-minutes"] > int(wait["env"]["PYPI_WAIT_MINUTES"])
    assert job["timeout-minutes"] >= wait["timeout-minutes"] + REST_OF_JOB_MINUTES

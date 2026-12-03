"""The version check in `_verify-pypi.yml`'s install steps (#668).

With `latest`, `pip install --only-binary=:all:` can fall back to an older
release when the newest one has no wheel for the leg's Python. Both jobs of the
reusable workflow therefore run the same heredoc right after the install and
fail when the installed version is not the one asked for. The tests pull the
snippet out of the workflow text and run it in process, with no network:
`urlopen`, `importlib.metadata.version` and `time.sleep` are replaced.
"""

import http.client
import importlib.metadata
import io
import json
import re
import runpy
import sys
import textwrap
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

WORKFLOW = (
    Path(__file__).resolve().parents[2] / ".github" / "workflows" / "_verify-pypi.yml"
)
HEREDOC = re.compile(
    r"^[ \t]*python - (?P<leg>\w+) <<'VERSION_CHECK'\n(?P<body>.*?)^[ \t]*VERSION_CHECK$",
    re.DOTALL | re.MULTILINE,
)


@pytest.fixture(scope="module")
def workflow_text() -> str:
    if not WORKFLOW.is_file():
        pytest.skip(f"no {WORKFLOW}: tests run outside the repository")
    return WORKFLOW.read_text()


def _jobs(text: str) -> dict[str, str]:
    """The text of the `wheel` and `sdist` jobs, cut at their top-level keys."""
    wheel = text.index("\n  wheel:\n")
    sdist = text.index("\n  sdist:\n")
    assert wheel < sdist, "the jobs changed order: update this helper"
    return {"wheel": text[wheel:sdist], "sdist": text[sdist:]}


def _install_step(job: str) -> str:
    """The step with `id: install`, up to the next step."""
    start = job.index("id: install")
    end = job.find("\n      - name:", start)
    return job[start : end if end != -1 else len(job)]


def _snippets(job: str) -> list[tuple[str, str]]:
    """Every `(leg argument, dedented body)` heredoc of the job."""
    return [(m["leg"], textwrap.dedent(m["body"])) for m in HEREDOC.finditer(job)]


def _only_snippet(text: str, leg: str) -> str:
    found = _snippets(_jobs(text)[leg])
    assert len(found) == 1, f"the {leg} job must carry exactly one VERSION_CHECK"
    assert found[0][0] == leg
    return found[0][1]


def _run(
    monkeypatch,
    capsys,
    tmp_path,
    body,
    *,
    version,
    installed,
    urlopen=None,
    leg="wheel",
):
    """Run the snippet; returns (exit code or None, captured stdout)."""
    monkeypatch.setattr(sys, "argv", ["-", leg])
    monkeypatch.setenv("VERSION", version)
    monkeypatch.setattr(importlib.metadata, "version", lambda name: installed)
    monkeypatch.setattr(time, "sleep", lambda seconds: None)

    def forbidden(*args, **kwargs):
        raise AssertionError("PyPI must not be queried")

    monkeypatch.setattr(urllib.request, "urlopen", urlopen or forbidden)
    code = None
    script = tmp_path / "version_check.py"
    script.write_text(body)
    try:
        runpy.run_path(str(script), run_name="__main__")
    except SystemExit as exit_:
        code = exit_.code
    return code, capsys.readouterr().out


def _pypi(newest):
    """A `urlopen` stand-in that serves `info.version == newest`."""
    payload = json.dumps({"info": {"version": newest}}).encode()
    return lambda url, timeout=None: io.BytesIO(payload)


def test_both_jobs_carry_the_same_check(workflow_text):
    jobs = _jobs(workflow_text)
    bodies = {leg: _only_snippet(workflow_text, leg) for leg in jobs}
    assert bodies["wheel"] == bodies["sdist"]


def test_check_runs_inside_install_before_the_bell_checks(workflow_text):
    for leg, job in _jobs(workflow_text).items():
        step = _install_step(job)
        pip_install = step.index("pip install")
        check = step.index("<<'VERSION_CHECK'")
        bell = step.index("bell.py")
        assert pip_install < check < bell, leg


def test_latest_fails_when_pip_fell_back(monkeypatch, capsys, tmp_path, workflow_text):
    body = _only_snippet(workflow_text, "wheel")
    code, out = _run(
        monkeypatch,
        capsys,
        tmp_path,
        body,
        version="latest",
        installed="0.7.1",
        urlopen=_pypi("0.8.0"),
    )
    assert code not in (None, 0)
    assert "::error::" in out
    assert "0.7.1" in out and "0.8.0" in out
    assert ".".join(map(str, sys.version_info[:2])) in out
    assert "no wheel" in out


def test_latest_fails_when_pip_fell_back_in_the_sdist_job(
    monkeypatch, capsys, tmp_path, workflow_text
):
    body = _only_snippet(workflow_text, "sdist")
    code, out = _run(
        monkeypatch,
        capsys,
        tmp_path,
        body,
        version="latest",
        installed="0.7.1",
        urlopen=_pypi("0.8.0"),
        leg="sdist",
    )
    assert code not in (None, 0)
    assert "::error::" in out
    assert "0.7.1" in out and "0.8.0" in out
    assert ".".join(map(str, sys.version_info[:2])) in out
    # The sdist job claims nothing about wheels.
    assert "no wheel" not in out


def test_latest_passes_when_newest_is_installed(
    monkeypatch, capsys, tmp_path, workflow_text
):
    body = _only_snippet(workflow_text, "sdist")
    code, out = _run(
        monkeypatch,
        capsys,
        tmp_path,
        body,
        version="latest",
        installed="0.8.0",
        urlopen=_pypi("0.8.0"),
        leg="sdist",
    )
    assert code is None
    assert "::error::" not in out
    assert "0.8.0 is the version asked for (latest)" in out


def test_exact_version_never_queries_pypi(monkeypatch, capsys, tmp_path, workflow_text):
    # `_run` installs an `urlopen` that raises when called.
    body = _only_snippet(workflow_text, "wheel")
    code, out = _run(
        monkeypatch, capsys, tmp_path, body, version="0.8.0", installed="0.8.0"
    )
    assert code is None
    assert "0.8.0 is the version asked for (exact)" in out


def test_exact_version_mismatch_fails(monkeypatch, capsys, tmp_path, workflow_text):
    body = _only_snippet(workflow_text, "wheel")
    code, out = _run(
        monkeypatch, capsys, tmp_path, body, version="0.8.0", installed="0.7.1"
    )
    assert code not in (None, 0)
    assert "::error::" in out and "0.8.0" in out and "0.7.1" in out
    # No normalisation: pip would install 0.8.0 for `==0.8`, the check still fails.
    for asked in ("0.8", "v0.8.0"):
        code, out = _run(
            monkeypatch, capsys, tmp_path, body, version=asked, installed="0.8.0"
        )
        assert code not in (None, 0), asked
        assert "::error::" in out and asked in out, asked


def test_pypi_unreachable_fails_after_three_attempts(
    monkeypatch, capsys, tmp_path, workflow_text
):
    body = _only_snippet(workflow_text, "wheel")
    calls = []

    def down(url, timeout=None):
        calls.append(url)
        raise urllib.error.URLError("no route to host")

    code, out = _run(
        monkeypatch,
        capsys,
        tmp_path,
        body,
        version="latest",
        installed="0.8.0",
        urlopen=down,
    )
    assert code not in (None, 0)
    assert "::error::" in out
    assert len(calls) == 3


def test_pypi_retry_recovers(monkeypatch, capsys, tmp_path, workflow_text):
    body = _only_snippet(workflow_text, "wheel")
    attempts = []
    serve = _pypi("0.8.0")

    def flaky(url, timeout=None):
        attempts.append(url)
        if len(attempts) == 1:
            raise urllib.error.URLError("temporary failure")
        return serve(url, timeout)

    code, out = _run(
        monkeypatch,
        capsys,
        tmp_path,
        body,
        version="latest",
        installed="0.8.0",
        urlopen=flaky,
    )
    assert code is None
    assert len(attempts) == 2
    assert "::error::" not in out


def test_pypi_truncated_response_is_retried(
    monkeypatch, capsys, tmp_path, workflow_text
):
    # `http.client.HTTPException` is not an `OSError`: a response cut in the
    # middle must still count as a failed attempt.
    body = _only_snippet(workflow_text, "wheel")
    attempts = []
    serve = _pypi("0.8.0")

    def truncated(url, timeout=None):
        attempts.append(url)
        if len(attempts) == 1:
            raise http.client.IncompleteRead(b"")
        return serve(url, timeout)

    code, out = _run(
        monkeypatch,
        capsys,
        tmp_path,
        body,
        version="latest",
        installed="0.8.0",
        urlopen=truncated,
    )
    assert code is None
    assert len(attempts) == 2
    assert "::error::" not in out


def test_check_reads_the_version_from_the_environment(workflow_text):
    for leg in _jobs(workflow_text):
        body = _only_snippet(workflow_text, leg)
        assert "${{" not in body
        assert 'os.environ["VERSION"]' in body

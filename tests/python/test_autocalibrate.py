"""
Lazy auto-calibration of the gate-parallel threshold (issues #176, #351).

A ``pip install polypus-quantum`` of a published wheel has no post-install hook,
and the CI machine that *builds* the wheel is not the one that *runs* it, so the
threshold is measured on the runtime hardware: ``calibrate_parallel_threshold(
force=False)`` runs once per process, reusing a valid on-disk cache in ~0s and
only measuring on a cold/changed cache (a few seconds: one threshold per window
size, issue #593). Since #351 it runs on the first native statevector run of a
process, not at ``import polypus``.

Contract exercised here:
  * ``import polypus`` measures nothing and writes nothing;
  * the first native run (``statevector``, ``run_quantum_circuit`` /
    ``train`` with ``backend="polypus"``, and the native QML API on its
    default native simulator: ``Model.fit``, ``TrainedModel.predict`` and
    ``run`` (the latter with ``exact=True``), ``qml.expval``, ``qml.jacobian``,
    ``qml.vjp`` and ``qml.kernel_matrix``) calibrates and writes the cache
    (#615);
  * ``Model.fit(exact=True)`` runs on the threshold it has just calibrated,
    not on the default one (#615);
  * an Aer run does not calibrate, nor does the native QML API on Aer;
  * a later process reuses the cache with no measurement;
  * ``POLYPUS_NO_AUTOCALIBRATE=1`` skips calibration entirely;
  * a secondary rank of a SLURM/OpenMPI job (``SLURM_PROCID`` /
    ``OMPI_COMM_WORLD_RANK`` set and not ``0``) skips calibration (issue #214),
    while rank 0 — or no launcher at all — still calibrates;
  * a read-only cache dir does not break the run;
  * with neither ``XDG_CACHE_HOME`` nor ``HOME`` (PowerShell, cmd), Windows
    caches under ``%LOCALAPPDATA%\\polypus`` (issue #416).

Calibration happens at most once per process, so every case runs in its own
child interpreter with a private ``XDG_CACHE_HOME`` (or, for the Windows case,
``LOCALAPPDATA``). The opt-out and rank policy itself is unit-tested in Rust
(``crates/polypus/src/bindings/calibration.rs``), and so is the order of the
cache directory variables (``crates/polypus-sim/src/calibration.rs``).
"""

import json
import os
import subprocess
import sys

import pytest

polypus = pytest.importorskip("polypus")

_CACHE_REL = ("polypus", "parallel_threshold.json")

# Launcher rank variables the implicit calibration consults (issue #214). Cleared
# in every test that expects calibration to run, so the suite behaves the same
# when it is itself launched on a non-zero rank under srun/mpirun.
_RANK_VARS = ("SLURM_PROCID", "OMPI_COMM_WORLD_RANK")

# Prints whether the cache exists after `import polypus` and after the first
# native run; `run` is the code of that run.
_IMPORT_THEN_RUN = """
import os
cache = os.path.join(os.environ["XDG_CACHE_HOME"], "polypus", "parallel_threshold.json")
import polypus
print("AFTER_IMPORT", os.path.isfile(cache), os.listdir(os.environ["XDG_CACHE_HOME"]))
{run}
print("AFTER_RUN", os.path.isfile(cache))
"""

_STATEVECTOR = "polypus.statevector(polypus.Circuit(2).h(0).cx(0, 1))"

# A minimal native QML model: one feature, one qubit, two parameters.
_QML_MODEL = (
    "from polypus.qml import Ansatz, Encoder, Model, Readout\n"
    "model = Model(Encoder(1).angle_encoder('ry'), Ansatz(1).real_amplitudes(1), "
    "Readout([[('z', 0)]]))\n"
)


def _run_child(
    code: str, cache_home, *, optout=False, rank_env=None
) -> subprocess.CompletedProcess:
    """Run `code` in a fresh interpreter with `cache_home` as XDG_CACHE_HOME.

    Auto-calibration is left *enabled* by default here (that is the behaviour
    under test); pass ``optout=True`` to set ``POLYPUS_NO_AUTOCALIBRATE=1``.
    Launcher rank variables are cleared unless given in ``rank_env``.
    """
    env = os.environ.copy()
    env["XDG_CACHE_HOME"] = str(cache_home)
    if optout:
        env["POLYPUS_NO_AUTOCALIBRATE"] = "1"
    else:
        env.pop("POLYPUS_NO_AUTOCALIBRATE", None)
    for var in _RANK_VARS:
        env.pop(var, None)
    env.update(rank_env or {})
    return subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=180,
        env=env,
    )


def _import_then_run(run: str, cache_home, **kwargs) -> str:
    r = _run_child(_IMPORT_THEN_RUN.format(run=run), cache_home, **kwargs)
    assert r.returncode == 0, r.stderr
    return r.stdout


def test_import_has_no_side_effects(tmp_path):
    # Empty cache home, auto-calibration on: import alone creates nothing.
    r = _run_child("import polypus\nprint('IMPORTED')", tmp_path)
    assert r.returncode == 0, r.stderr
    assert "IMPORTED" in r.stdout
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "run",
    [
        _STATEVECTOR,
        "polypus.run_quantum_circuit(polypus.Circuit(2).h(0).measure_all(), "
        "shots=16, infrastructure='local', backend='polypus', seed=1)",
        "polypus.train(polypus.Circuit(1).ry(0, polypus.Param(0)).measure_all(), "
        "polypus.DE(generations=1, population_size=4), shots=8, n_qpus=1, "
        "dimensions=1, expectation_function=lambda b: float(b == '1'), "
        "infrastructure='local', nodes=1, cores_per_qpu=1, id='autocal', "
        "backend='polypus', seed=1)",
        _QML_MODEL + "model.fit([[0.1], [0.2]], "
        "method=polypus.DE(generations=1, population_size=4), shots=8, seed=1)",
        _QML_MODEL
        + "model.bind([0.5] * model.num_params).run([[0.1]], exact=True, seed=1)",
        _QML_MODEL
        + "polypus.qml.expval(model, [[0.1]], [0.5] * model.num_params, shots=16, seed=1)",
        _QML_MODEL
        + "model.bind([0.5] * model.num_params).predict([[0.1]], shots=16, seed=1)",
        _QML_MODEL
        + "polypus.qml.jacobian(model, [[0.1]], [0.5] * model.num_params, shots=16, seed=1)",
        _QML_MODEL
        + "polypus.qml.vjp(model, [[0.1]], [0.5] * model.num_params, [[1.0]], shots=16, seed=1)",
        "from polypus.qml import Encoder\n"
        "polypus.qml.kernel_matrix(Encoder(1).angle_encoder('ry'), [[0.1], [0.2]], "
        "shots=16, seed=1)",
    ],
    ids=[
        "statevector",
        "run_quantum_circuit",
        "train",
        "Model.fit",
        "TrainedModel.run-exact",
        "qml.expval",
        "TrainedModel.predict",
        "qml.jacobian",
        "qml.vjp",
        "qml.kernel_matrix",
    ],
)
def test_first_native_run_calibrates_and_writes_cache(tmp_path, run):
    out = _import_then_run(run, tmp_path)
    assert "AFTER_IMPORT False []" in out, out
    assert "AFTER_RUN True" in out, out
    assert (tmp_path / _CACHE_REL[0] / _CACHE_REL[1]).is_file()


def test_aer_run_does_not_calibrate(tmp_path):
    pytest.importorskip("qiskit_aer")
    run = (
        "polypus.run_quantum_circuit(polypus.Circuit(2).h(0).measure_all(), "
        "shots=16, infrastructure='local', backend='aer', seed=1)"
    )
    out = _import_then_run(run, tmp_path)
    assert "AFTER_RUN False" in out, out


def test_native_fit_exact_runs_on_the_threshold_it_calibrates(tmp_path):
    # Building a simulator fixes the process's threshold, so a `Model.fit`
    # whose exact path built its simulator before calibrating would run on the
    # default threshold and only later processes would see the calibration.
    # The resolution logs which one it chose.
    run = (
        "import logging, sys\n"
        "logging.basicConfig(stream=sys.stdout, format='%(name)s: %(message)s')\n"
        "logging.getLogger('polypus').setLevel(logging.DEBUG)\n"
        "polypus.log_to_python()\n"
        + _QML_MODEL
        + "model.fit([[0.1], [0.2]], method=polypus.DE(generations=1, population_size=4), "
        "exact=True, seed=1)"
    )
    out = _import_then_run(run, tmp_path)
    assert "AFTER_RUN True" in out, out
    assert "polypus.sim.calibration: using cached gate-parallel threshold" in out, out
    assert "no gate-parallel calibration cached" not in out, out


def test_native_qml_on_aer_does_not_calibrate(tmp_path):
    pytest.importorskip("qiskit_aer")
    run = _QML_MODEL + (
        "polypus.qml.expval(model, [[0.1]], [0.5] * model.num_params, shots=16, "
        "backend='aer', seed=1)"
    )
    out = _import_then_run(run, tmp_path)
    assert "AFTER_RUN False" in out, out


def test_later_process_reuses_cache_without_measuring(tmp_path):
    out = _import_then_run(_STATEVECTOR, tmp_path)
    assert "AFTER_RUN True" in out, out

    # A valid cache is reused as-is and never rewritten, so the mtime is
    # unchanged across the second process's first run.
    code = f"""
import os, polypus
cache = os.path.join(os.environ["XDG_CACHE_HOME"], "polypus", "parallel_threshold.json")
before = os.path.getmtime(cache)
{_STATEVECTOR}
print("UNCHANGED", before == os.path.getmtime(cache))
"""
    r = _run_child(code, tmp_path)
    assert r.returncode == 0, r.stderr
    assert "UNCHANGED True" in r.stdout, f"stdout={r.stdout!r} stderr={r.stderr!r}"


def test_optout_env_skips_autocalibration(tmp_path):
    out = _import_then_run(_STATEVECTOR, tmp_path, optout=True)
    assert "AFTER_RUN False" in out, out
    assert not (tmp_path / _CACHE_REL[0]).exists()


def test_optout_set_after_import_is_honoured(tmp_path):
    # The policy is read on the first native run, not at import.
    run = f"os.environ['POLYPUS_NO_AUTOCALIBRATE'] = '1'\n{_STATEVECTOR}"
    out = _import_then_run(run, tmp_path)
    assert "AFTER_RUN False" in out, out


# Caches of earlier layouts, each with the one key they hold and a single
# threshold as its value. All are treated as absent, so the first run
# recalibrates and rewrites the file as a ``schema:4`` map holding only this
# build's entry.
#   * ``schema:2`` (issue #214) keys by bare thread count, so on a shared $HOME
#     it may hold another node's measurement;
#   * ``schema:3`` (issue #593) keys by thread count and CPU but not by the
#     simulator build, so it may hold a threshold measured with older kernels;
#   * ``schema:4`` with a single threshold per key, the layout of an unreleased
#     build of issue #593, before each value became a map of window sizes.
_OLD_SCHEMA_CACHES = [
    pytest.param(2, "999999", id="schema-2-thread-count-only"),
    pytest.param(3, "999999|Foreign CPU @ 1.00GHz|1 KB|1", id="schema-3-no-build"),
    pytest.param(
        4,
        "999999|cpus=999999|Foreign CPU @ 1.00GHz|1 KB|1|code=0123456789abcdef",
        id="schema-4-single-threshold",
    ),
]


@pytest.mark.parametrize(("schema", "key"), _OLD_SCHEMA_CACHES)
def test_first_run_replaces_an_old_schema_cache(tmp_path, schema, key):
    cache_file = tmp_path / _CACHE_REL[0] / _CACHE_REL[1]
    cache_file.parent.mkdir(parents=True)
    cache_file.write_text(json.dumps({"schema": schema, "entries": {key: 14}}))
    r = _run_child(f"import polypus\n{_STATEVECTOR}\nprint('RAN')", tmp_path)
    assert r.returncode == 0, r.stderr
    assert "RAN" in r.stdout
    data = json.loads(cache_file.read_text())
    assert data["schema"] == 4
    assert key not in data["entries"], f"the untrusted schema-{schema} entry is dropped"
    assert len(data["entries"]) == 1
    # The one entry is this build's: it carries the CPU count and the code
    # fingerprint (issue #593).
    (new_key,) = data["entries"]
    assert "|code=" in new_key, new_key
    assert "|cpus=" in new_key, new_key
    # Its value maps window sizes to thresholds, the lone run's ("1") among
    # them, non-decreasing in the window size (issue #593).
    windows = data["entries"][new_key]
    assert isinstance(windows, dict), windows
    assert "1" in windows, windows
    sizes = sorted(int(size) for size in windows)
    assert [str(size) for size in sizes] == sorted(windows, key=int), windows
    thresholds = [windows[str(size)] for size in sizes]
    assert thresholds == sorted(thresholds), windows
    # No torn-write or temp debris next to the cache: only it and its lock file.
    assert sorted(p.name for p in cache_file.parent.iterdir()) == [
        "parallel_threshold.json",
        "parallel_threshold.json.lock",
    ]


@pytest.mark.parametrize("rank_var", _RANK_VARS)
def test_secondary_rank_skips_autocalibration(tmp_path, rank_var):
    out = _import_then_run(_STATEVECTOR, tmp_path, rank_env={rank_var: "1"})
    assert "AFTER_RUN False" in out, out
    assert not (tmp_path / _CACHE_REL[0]).exists()


def test_rank_zero_still_calibrates(tmp_path):
    out = _import_then_run(
        _STATEVECTOR,
        tmp_path,
        rank_env={"SLURM_PROCID": "0", "OMPI_COMM_WORLD_RANK": "0"},
    )
    assert "AFTER_RUN True" in out, out


def test_explicit_calibration_still_runs_on_a_secondary_rank(tmp_path):
    # The rank skip is for the *implicit* path only: an explicit call is the
    # user's deliberate choice (install.sh, a per-node srun) and must still
    # measure and persist on any rank.
    code = """
import polypus
r = polypus.calibrate_parallel_threshold()
print("WRITTEN", r["cache_written"], "REUSED", r["reused_cache"])
"""
    r = _run_child(code, tmp_path, rank_env={"SLURM_PROCID": "3"})
    assert r.returncode == 0, r.stderr
    assert "WRITTEN True REUSED False" in r.stdout, (
        f"stdout={r.stdout!r} stderr={r.stderr!r}"
    )
    assert (tmp_path / _CACHE_REL[0] / _CACHE_REL[1]).is_file()


def test_readonly_cache_dir_does_not_break_the_first_run(tmp_path):
    # The cache dir cannot be created (its parent is a regular file): the
    # calibration cannot persist, and the first run still succeeds.
    blocker = tmp_path / "not-a-dir"
    blocker.write_text("x")
    env = os.environ.copy()
    env["XDG_CACHE_HOME"] = str(blocker)
    env.pop("HOME", None)  # no fallback cache dir either
    env.pop("POLYPUS_NO_AUTOCALIBRATE", None)
    for var in _RANK_VARS:
        env.pop(var, None)
    r = subprocess.run(
        [sys.executable, "-c", f"import polypus\n{_STATEVECTOR}\nprint('RAN')"],
        capture_output=True,
        text=True,
        timeout=180,
        env=env,
    )
    assert r.returncode == 0, r.stderr
    assert "RAN" in r.stdout, f"stdout={r.stdout!r} stderr={r.stderr!r}"


def test_cache_without_xdg_or_home_uses_localappdata_on_windows(tmp_path):
    # PowerShell and cmd define neither XDG_CACHE_HOME nor HOME (issue #416). On
    # Windows the cache then lives in %LOCALAPPDATA%\polypus, so the first native
    # run saves it once and the next process reuses it. Elsewhere LOCALAPPDATA
    # means nothing: with no XDG_CACHE_HOME or HOME nothing is saved, and the
    # runs still succeed.
    env = os.environ.copy()
    for var in ("XDG_CACHE_HOME", "HOME", "POLYPUS_NO_AUTOCALIBRATE", *_RANK_VARS):
        env.pop(var, None)
    env["LOCALAPPDATA"] = str(tmp_path)

    def run_child(code: str) -> str:
        r = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=180,
            env=env,
        )
        assert r.returncode == 0, r.stderr
        return r.stdout

    cache_file = tmp_path / _CACHE_REL[0] / _CACHE_REL[1]
    run_child(f"import polypus\n{_STATEVECTOR}")
    if sys.platform == "win32":
        assert cache_file.is_file(), "the first native run must save the cache"
    else:
        assert list(tmp_path.iterdir()) == []

    out = run_child(
        "import polypus\n"
        "r = polypus.calibrate_parallel_threshold()\n"
        "print(r['reused_cache'], r['cache_written'], r['cache_path'], sep='|')"
    )
    reused, written, path = out.strip().split("|")
    if sys.platform == "win32":
        assert (reused, written, path) == ("True", "False", str(cache_file)), out
    else:
        assert (reused, written, path) == ("False", "False", "None"), out
        assert list(tmp_path.iterdir()) == []

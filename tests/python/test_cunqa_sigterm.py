"""CUNQA families are released when the process is told to stop (issue #437).

SLURM sends SIGTERM before it kills a job (time limit, ``scancel``). The seal
keeps the families the process raised, a registry file per family, and a
SIGTERM handler installed only while one is alive: it drops them, then hands
the signal to the handler that was there before. A family left behind by a
process that died without releasing it is dropped by the next run on the same
host (the reaper). Driven through ``fake_cunqa.FakeCunqa``.
"""

import json
import logging
import os
import signal
import socket
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
from pathlib import Path

import pytest

pytest.importorskip("qiskit_aer")

import polypus  # noqa: E402
from fake_cunqa import FakeCunqa  # noqa: E402

TESTS = Path(__file__).resolve().parent


@pytest.fixture(autouse=True)
def default_sigterm():
    """Every test starts with SIGTERM at its default disposition and leaves it
    as it found it."""
    before = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    yield
    signal.signal(signal.SIGTERM, before)


def _train(**kwargs):
    # DE with a population of 4 on 2 QPUs.
    return polypus.train(
        polypus.Circuit(1).ry(0, polypus.Param(0)).measure_all(),
        polypus.DE(generations=1, population_size=4),
        shots=16,
        n_qpus=2,
        dimensions=1,
        expectation_function=lambda bits: float(bits == "1"),
        infrastructure="cunqa",
        nodes=1,
        cores_per_qpu=1,
        id="sigterm",
        backend="aer",
        seed=3,
        **kwargs,
    )


def _registry():
    # conftest.py gives every test an XDG_RUNTIME_DIR of its own.
    return Path(os.environ["XDG_RUNTIME_DIR"]) / "polypus-families"


def _pidns():
    # What the registry records as this process's PID namespace.
    try:
        return os.stat("/proc/self/ns/pid").st_ino
    except OSError:
        return None


def _records():
    directory = _registry()
    if not directory.is_dir():
        return {}
    return {
        path.stem: json.loads(path.read_text())
        for path in sorted(directory.glob("*.json"))
    }


class Watching(FakeCunqa):
    """Records the SIGTERM disposition and the registry at every ``run``."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.handlers = []
        self.records = []

    def run(self, *args, **kwargs):
        self.handlers.append(signal.getsignal(signal.SIGTERM))
        self.records.append(_records())
        return super().run(*args, **kwargs)


def test_handler_is_installed_only_while_a_family_is_alive(monkeypatch):
    fake = Watching().install(monkeypatch)
    _train()
    assert fake.runs
    assert all(
        callable(h) and h not in (signal.SIG_DFL, signal.SIG_IGN) for h in fake.handlers
    )
    assert signal.getsignal(signal.SIGTERM) is signal.SIG_DFL


def test_record_is_written_while_alive_and_removed_on_drop(monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "4242")
    fake = Watching().install(monkeypatch)
    result = _train()
    assert fake.records[0] == {
        result.id: {
            "family": result.id,
            "pid": os.getpid(),
            "host": socket.gethostname(),
            "pidns": _pidns(),
            "jobid": "4242",
        }
    }
    assert _records() == {}
    assert fake.dropped == [result.id]
    mode = _registry().stat().st_mode & 0o777
    assert mode == 0o700


def test_registry_falls_back_to_the_temp_dir_without_xdg_runtime_dir(
    monkeypatch, tmp_path
):
    seen = []

    class Looking(FakeCunqa):
        def run(self, *args, **kwargs):
            seen.append(sorted(p.name for p in tmp_path.glob("polypus-families-*/*")))
            return super().run(*args, **kwargs)

    Looking().install(monkeypatch)
    monkeypatch.delenv("XDG_RUNTIME_DIR")
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    result = _train()
    assert seen[0] == [f"{result.id}.json"]
    assert (
        tmp_path / f"polypus-families-{os.getuid()}"
    ).stat().st_mode & 0o777 == 0o700


def _raise_family():
    from polypus_python.cunqa import Cunqa

    return Cunqa().get_qpus(n=2, t="00:10:00", n_nodes=1, family_name="fam")


def _sigterm_self(until):
    """Send SIGTERM to this process and let its handler run."""
    os.kill(os.getpid(), signal.SIGTERM)
    deadline = time.monotonic() + 10
    while not until() and time.monotonic() < deadline:
        time.sleep(0.01)


def test_a_previous_handler_that_returns_keeps_the_family(monkeypatch):
    # The usual "stop at the next checkpoint" handler sets a flag and returns:
    # the process goes on, so its QPUs stay.
    calls = []
    signal.signal(signal.SIGTERM, lambda signum, frame: calls.append(signum))
    fake = FakeCunqa().install(monkeypatch)
    from polypus_python.cunqa import Cunqa

    family = _raise_family()
    from polypus_python import cunqa_families

    _sigterm_self(lambda: calls)
    assert calls == [signal.SIGTERM]
    assert fake.dropped == []
    assert list(_records()) == [family]
    wave = Cunqa().run_qcs(qcs=[_ONE_QUBIT], shots=8, family_id=family, seeds=[1])
    assert wave == [{"1": 8}]
    assert cunqa_families.live() == [family]
    Cunqa().drop_qpus(family=family)
    assert fake.dropped == [family]
    assert _records() == {}
    assert cunqa_families.live() == []


class Stop(Exception):
    pass


def test_a_previous_handler_that_raises_releases_the_family_first(monkeypatch):
    # The exception unwinds the run; the family is dropped before it goes on,
    # once, and nothing more runs on it.
    def stop(signum, frame):
        raise Stop

    signal.signal(signal.SIGTERM, stop)
    fake = FakeCunqa().install(monkeypatch)
    from polypus_python.cunqa import Cunqa

    family = _raise_family()
    with pytest.raises(Stop):
        _sigterm_self(lambda: False)
    assert fake.dropped == [family]
    assert _records() == {}
    assert signal.getsignal(signal.SIGTERM) is stop
    with pytest.raises(RuntimeError, match="'fam' was released on SIGTERM"):
        Cunqa().run_qcs(qcs=[_ONE_QUBIT], shots=8, family_id=family, seeds=[1])
    assert fake.runs == []
    # The backend's own release afterwards drops nothing twice.
    Cunqa().drop_qpus(family=family)
    assert fake.names().count("qdrop") == 1


_ONE_QUBIT = (
    'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[1];\ncreg c[1];\n'
    "x q[0];\nmeasure q[0] -> c[0];\n"
)


def test_a_handler_installed_after_ours_is_kept(monkeypatch):
    fake = FakeCunqa().install(monkeypatch)
    from polypus_python.cunqa import Cunqa

    family = Cunqa().get_qpus(n=1, t="00:10:00", n_nodes=1, family_name="fam")

    def mine(signum, frame):
        pass

    signal.signal(signal.SIGTERM, mine)
    Cunqa().drop_qpus(family=family)
    assert signal.getsignal(signal.SIGTERM) is mine
    assert fake.dropped == [family]


@pytest.mark.parametrize("disposition", ["ignored", "set_outside_python"])
def test_a_disposition_polypus_cannot_chain_is_left_alone(monkeypatch, disposition):
    # SIG_IGN is the caller's choice to survive SIGTERM; a handler installed
    # from C (`getsignal` gives None) cannot be called from Python. Neither is
    # replaced; the family is still registered for the reaper.
    if disposition == "ignored":
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        expected = signal.SIG_IGN
    else:
        monkeypatch.setattr(signal, "getsignal", lambda signum: None)
        expected = None
    fake = Watching().install(monkeypatch)
    result = _train()
    assert fake.handlers and all(h is expected for h in fake.handlers)
    assert list(fake.records[0]) == [result.id]
    assert fake.dropped == [result.id]


def test_train_on_another_thread_runs_without_the_handler(monkeypatch, caplog):
    # `signal.signal` works on the main thread only: elsewhere the run goes on,
    # with a warning, and the family is still registered for the reaper.
    fake = Watching().install(monkeypatch)
    outcome = {}

    def target():
        try:
            outcome["result"] = _train()
        except BaseException as error:  # noqa: BLE001 - reported below
            outcome["error"] = error

    with caplog.at_level(logging.WARNING, logger="polypus_python"):
        thread = threading.Thread(target=target)
        thread.start()
        thread.join(timeout=120)
    assert "error" not in outcome, outcome.get("error")
    result = outcome["result"]
    assert all(h is signal.SIG_DFL for h in fake.handlers)
    assert list(fake.records[0]) == [result.id]
    assert fake.dropped == [result.id]
    assert any("SIGTERM" in r.getMessage() for r in caplog.records)


def _dead_pid():
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait()
    return child.pid


def _write_record(directory, family, pid, host, pidns=None):
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    pidns = _pidns() if pidns is None else pidns
    record = {"family": family, "pid": pid, "host": host, "pidns": pidns, "jobid": None}
    (directory / f"{family}.json").write_text(json.dumps(record))


def test_reaper_drops_families_of_dead_processes_on_this_host(monkeypatch):
    fake = FakeCunqa().install(monkeypatch)
    registry = _registry()
    alive = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        here = socket.gethostname()
        # A pid read in another PID namespace (a job in a private one on the
        # same node) says nothing about the processes of this one.
        other_ns = (_pidns() or 0) + 1
        for family, pid, host, pidns in [
            ("stale", _dead_pid(), here, None),
            ("alive", alive.pid, here, None),
            ("elsewhere", _dead_pid(), here + "-other", None),
            ("other_ns", _dead_pid(), here, other_ns),
            ("ours", os.getpid(), here, None),
            ("corrupt", 2**70, here, None),
        ]:
            fake.qraise(1, "00:10:00", family=family)
            _write_record(registry, family, pid, host, pidns)
        (registry / "notes.txt").write_text("not a record")
        (registry / "broken.json").write_text("{")

        result = polypus.run_quantum_circuit(
            polypus.Circuit(1).x(0).measure_all(),
            shots=8,
            n_qpus=1,
            infrastructure="cunqa",
            backend="aer",
            seed=1,
        )
    finally:
        alive.kill()
        alive.wait()
    assert fake.dropped == ["stale", result.id]
    assert sorted(p.name for p in registry.iterdir()) == [
        "alive.json",
        "broken.json",
        "corrupt.json",
        "elsewhere.json",
        "notes.txt",
        "other_ns.json",
        "ours.json",
    ]


def test_reaper_forgets_a_family_it_cannot_drop(monkeypatch, caplog):
    # A stale record whose family is already gone (its walltime ran out): the
    # drop fails, is logged, and the record goes, so it is not retried forever.
    fake = FakeCunqa().install(monkeypatch)
    registry = _registry()
    _write_record(registry, "gone", _dead_pid(), socket.gethostname())
    with caplog.at_level(logging.WARNING, logger="polypus_python"):
        polypus.run_quantum_circuit(
            polypus.Circuit(1).x(0).measure_all(),
            shots=8,
            n_qpus=1,
            infrastructure="cunqa",
            backend="aer",
            seed=1,
        )
    assert not (registry / "gone.json").exists()
    assert [args["families"] for name, args in fake.calls if name == "qdrop"][0] == (
        "gone",
    )
    assert "gone" not in fake.dropped
    # The record cannot tell a job that never got queued from one still
    # holding QPUs: the warning does not claim the QPUs are held.
    (message,) = [r.getMessage() for r in caplog.records if "gone" in r.getMessage()]
    assert "if its job was queued and still runs" in message


@pytest.mark.parametrize("problem", ["group_writable", "symlink"])
def test_an_unsafe_registry_is_not_used(monkeypatch, caplog, tmp_path, problem):
    # Another user able to write the registry could plant a record with a dead
    # pid and have the reaper drop one of our live families.
    fake = Watching().install(monkeypatch)
    registry = _registry()
    if problem == "group_writable":
        registry.mkdir()
        registry.chmod(0o770)
    else:
        (tmp_path / "elsewhere").mkdir(mode=0o700)
        registry.symlink_to(tmp_path / "elsewhere")
    with caplog.at_level(logging.WARNING, logger="polypus_python"):
        result = _train()
    assert fake.dropped == [result.id]
    assert list(registry.iterdir()) == []
    assert any("registry" in r.getMessage() for r in caplog.records)


# A child that trains on a fake CUNQA whose first `gather` blocks, after noting
# "gather" in the journal; the parent then sends SIGTERM.
_CHILD = """
import json, os, signal, sys, time
sys.path.insert(0, {tests!r})
import pytest
import polypus
from fake_cunqa import FakeCunqa

JOURNAL = os.environ["JOURNAL"]

def note(*entry):
    with open(JOURNAL, "a") as f:
        f.write(json.dumps(entry) + "\\n")
        f.flush()
        os.fsync(f.fileno())

class Blocking(FakeCunqa):
    def gather(self, *args, **kwargs):
        note("gather")
        while True:
            time.sleep(0.05)

    def qdrop(self, *args, **kwargs):
        super().qdrop(*args, **kwargs)
        note("qdrop", *args)

fake = Blocking()
fake.install(pytest.MonkeyPatch())
{setup}
polypus.train(
    polypus.Circuit(1).ry(0, polypus.Param(0)).measure_all(),
    polypus.DE(generations=1, population_size=4),
    shots=16, n_qpus=2, dimensions=1,
    expectation_function=lambda bits: float(bits == "1"),
    infrastructure="cunqa", nodes=1, cores_per_qpu=1, id="killed",
    backend="aer", seed=3,
)
note("finished")
"""


def _sigterm_child(tmp_path, setup=""):
    journal = tmp_path / "journal.jsonl"
    runtime = tmp_path / "runtime"
    runtime.mkdir(mode=0o700)
    env = dict(os.environ, JOURNAL=str(journal), XDG_RUNTIME_DIR=str(runtime))
    env["POLYPUS_NO_AUTOCALIBRATE"] = "1"
    code = _CHILD.format(tests=str(TESTS), setup=textwrap.dedent(setup))
    child = subprocess.Popen(
        [sys.executable, "-c", code],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    def entries():
        if not journal.exists():
            return []
        return [json.loads(line) for line in journal.read_text().splitlines()]

    try:
        deadline = time.monotonic() + 120
        while ["gather"] not in entries():
            assert child.poll() is None, child.communicate()[0]
            assert time.monotonic() < deadline, "the child never reached gather"
            time.sleep(0.05)
        child.send_signal(signal.SIGTERM)
        output, _ = child.communicate(timeout=60)
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()
    records = list((runtime / "polypus-families").glob("*.json"))
    return child.returncode, entries(), records, output


def _dropped(entries):
    return [entry[1:] for entry in entries if entry[0] == "qdrop"]


def test_sigterm_mid_train_releases_the_family_and_still_terminates(tmp_path):
    returncode, entries, records, output = _sigterm_child(tmp_path)
    assert returncode == -signal.SIGTERM, output
    (dropped,) = _dropped(entries)
    assert dropped[0].startswith("killed_")
    assert ["finished"] not in entries
    assert records == []


def test_sigterm_mid_train_runs_the_users_handler_then_releases(tmp_path):
    returncode, entries, records, output = _sigterm_child(
        tmp_path,
        setup="""
        def user(signum, frame):
            note("user")
            sys.exit(3)

        signal.signal(signal.SIGTERM, user)
        """,
    )
    assert returncode == 3, output
    names = [entry[0] for entry in entries]
    assert names == ["gather", "user", "qdrop"]
    assert records == []


_LOOKUP_CHILD = """
import os, signal, sys, time
sys.path.insert(0, {tests!r})
import pytest
from fake_cunqa import FakeCunqa

class Stop(Exception):
    pass

def stop(signum, frame):
    raise Stop

class Interrupted(FakeCunqa):
    def get_QPUs(self, *args, **kwargs):
        os.kill(os.getpid(), signal.SIGTERM)
        time.sleep(0.5)
        return super().get_QPUs(*args, **kwargs)

fake = Interrupted()
fake.install(pytest.MonkeyPatch())
from polypus_python.cunqa import Cunqa

signal.signal(signal.SIGTERM, stop)
family = Cunqa().get_qpus(n=1, t="00:10:00", n_nodes=1, family_name="fam")
qasm = 'OPENQASM 2.0; include "qelib1.inc"; qreg q[1]; creg c[1]; measure q[0] -> c[0];'
try:
    Cunqa().run_qcs(qcs=[qasm], shots=4, family_id=family)
except Stop:
    print("stopped", fake.dropped)
"""


def test_sigterm_while_looking_the_qpus_up_does_not_deadlock(tmp_path):
    # The handler forgets the family's QPU handles under the lock the lookup
    # holds on the same thread.
    runtime = tmp_path / "runtime"
    runtime.mkdir(mode=0o700)
    child = subprocess.run(
        [sys.executable, "-c", _LOOKUP_CHILD.format(tests=str(TESTS))],
        env=dict(os.environ, XDG_RUNTIME_DIR=str(runtime)),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert child.returncode == 0, child.stdout + child.stderr
    assert child.stdout.strip() == "stopped ['fam']"


def _families():
    from polypus_python import cunqa_families

    return cunqa_families


def test_a_family_whose_release_fails_is_dropped_by_the_backend_later(monkeypatch):
    # The handler's qdrop failed: the family is not taken for released, so the
    # backend's own release still drops it, and its record stays until then.
    families = _families()
    signal.signal(signal.SIGTERM, lambda signum, frame: _raise(Stop()))
    attempts = []

    def failing():
        attempts.append("handler")
        raise RuntimeError("qdrop is not on PATH")

    families.register("flaky", failing)
    with pytest.raises(Stop):
        _sigterm_self(lambda: False)
    assert attempts == ["handler"]
    assert not families.released("flaky")
    assert list(_records()) == ["flaky"]
    dropped = []
    families.drop("flaky", dropped.append)
    assert dropped == ["flaky"]
    assert _records() == {}


def _raise(error):
    raise error


def test_a_second_sigterm_during_the_release_is_ignored(monkeypatch):
    # SLURM may signal the job again (srun forwarding, a second scancel) while
    # the first SIGTERM is still dropping families: every family is still
    # dropped, and the caller's handler runs once.
    families = _families()
    calls = []

    def stop(signum, frame):
        calls.append(signum)
        raise Stop

    signal.signal(signal.SIGTERM, stop)
    released = []

    def first():
        os.kill(os.getpid(), signal.SIGTERM)
        for _ in range(20):
            time.sleep(0.01)
        released.append("first")

    families.register("first", first)
    families.register("second", lambda: released.append("second"))
    with pytest.raises(Stop):
        _sigterm_self(lambda: False)
    assert released == ["first", "second"]
    assert calls == [signal.SIGTERM]
    assert families.live() == []
    assert signal.getsignal(signal.SIGTERM) is stop


_NESTED_CHILD = """
import json, os, signal, sys, time
sys.path.insert(0, {python!r})
from polypus_python import cunqa_families

def note(entry):
    with open(os.environ["JOURNAL"], "a") as f:
        f.write(entry + "\\n")

def first():
    os.kill(os.getpid(), signal.SIGTERM)
    for _ in range(20):
        time.sleep(0.01)
    note("first")

cunqa_families.register("first", first)
cunqa_families.register("second", lambda: note("second"))
os.kill(os.getpid(), signal.SIGTERM)
time.sleep(5)
note("survived")
"""


def test_a_second_sigterm_does_not_cut_the_release_short_by_default(tmp_path):
    journal = tmp_path / "journal"
    runtime = tmp_path / "runtime"
    runtime.mkdir(mode=0o700)
    python = str(Path(polypus.__file__).resolve().parent.parent)
    child = subprocess.run(
        [sys.executable, "-c", _NESTED_CHILD.format(python=python)],
        env=dict(os.environ, JOURNAL=str(journal), XDG_RUNTIME_DIR=str(runtime)),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert child.returncode == -signal.SIGTERM, child.stdout + child.stderr
    assert journal.read_text().split() == ["first", "second"]


_FORK_CHILD = """
import multiprocessing, os, signal, sys
sys.path.insert(0, {python!r})
from polypus_python import cunqa_families

parent = os.getpid()

def release():
    with open(os.environ["JOURNAL"], "a") as f:
        f.write(f"released by {{os.getpid() == parent}}\\n")

cunqa_families.register("parents", release)
pool = multiprocessing.get_context("fork").Pool(2)
assert pool.apply(os.getpid) != parent
pool.terminate()
pool.join()
print(sorted(p.name for p in cunqa_families.registry_dir().iterdir()))
"""


def test_a_forked_child_does_not_release_the_parents_families(tmp_path):
    # `Pool.terminate()` sends SIGTERM to its fork workers, which inherit the
    # handler and the parent's state: they must not drop the parent's QPUs.
    journal = tmp_path / "journal"
    runtime = tmp_path / "runtime"
    runtime.mkdir(mode=0o700)
    python = str(Path(polypus.__file__).resolve().parent.parent)
    child = subprocess.run(
        [sys.executable, "-c", _FORK_CHILD.format(python=python)],
        env=dict(os.environ, JOURNAL=str(journal), XDG_RUNTIME_DIR=str(runtime)),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert child.returncode == 0, child.stdout + child.stderr
    assert not journal.exists(), journal.read_text()
    assert child.stdout.strip() == "['parents.json']"


class Queued(FakeCunqa):
    """``qraise`` interrupted while SLURM still queues the family's job."""

    def __init__(self, interrupt):
        super().__init__()
        self.interrupt = interrupt

    def qraise(self, *args, **kwargs):
        self._bind("qraise", args, kwargs)
        self.interrupt()
        raise AssertionError("not reached")


@pytest.mark.parametrize("how", ["sigterm", "keyboard_interrupt"])
def test_a_family_interrupted_while_raised_is_left_to_the_reaper(monkeypatch, how):
    # CUNQA's qraise submits the job and then waits for it to run. Interrupted
    # there, the job may still be queued, where qdrop cannot find it by name:
    # the release is tried and the record kept, so a later run reaps it.
    def stop(signum, frame):
        raise Stop

    if how == "sigterm":
        signal.signal(signal.SIGTERM, stop)
        fake = Queued(lambda: _sigterm_self(lambda: False)).install(monkeypatch)
        expected = Stop
    else:
        fake = Queued(lambda: _raise(KeyboardInterrupt())).install(monkeypatch)
        expected = KeyboardInterrupt
    from polypus_python.cunqa import Cunqa

    with pytest.raises(expected):
        Cunqa().get_qpus(n=1, t="00:10:00", n_nodes=1, family_name="queued")
    tried = {args["families"] for name, args in fake.calls if name == "qdrop"}
    assert tried == {("queued",)}
    assert list(_records()) == ["queued"]
    assert _families().live() == []
    assert not _families().released("queued")


def test_a_qraise_that_fails_on_its_own_keeps_the_record_and_warns_of_nothing(
    monkeypatch, caplog
):
    # An ordinary failure (SLURM refused the submission, say) may never have
    # queued a job: the drop is still tried, and its failure logged at INFO.
    refused = RuntimeError("sbatch: error: invalid partition")
    fake = Queued(lambda: _raise(refused)).install(monkeypatch)
    from polypus_python.cunqa import Cunqa

    with caplog.at_level(logging.INFO, logger="polypus_python"):
        with pytest.raises(RuntimeError, match="invalid partition"):
            Cunqa().get_qpus(n=1, t="00:10:00", n_nodes=1, family_name="refused")
    tried = {args["families"] for name, args in fake.calls if name == "qdrop"}
    assert tried == {("refused",)}
    (log,) = [r for r in caplog.records if "refused" in r.getMessage()]
    assert log.levelno == logging.INFO
    assert "it may never have been queued" in log.getMessage()
    assert list(_records()) == ["refused"]
    assert _families().live() == []

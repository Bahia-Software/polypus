"""`polypus.Scheduler`: one backend for several calls (issue #437).

Inside ``with polypus.Scheduler(target, n_qpus=n) as s:``, the entry points
given ``scheduler=s`` (``run_quantum_circuit``, ``train``, ``qml.train`` and
``qml.predict``) run on the backend the scheduler built. On CUNQA that is one
``qraise`` for the whole block and one ``qdrop`` when it ends, also on an
exception. A seeded call gives what it gives without the scheduler (C-7).
Pinned against ``fake_cunqa`` and on Aer and the native simulator.
"""

import gc
import threading

import pytest

pytest.importorskip("qiskit_aer")

import polypus  # noqa: E402
from fake_cunqa import FakeCunqa  # noqa: E402


def _cunqa():
    return polypus.Cunqa(nodes=1, cores_per_qpu=1)


def _run(**where):
    return polypus.run_quantum_circuit(
        polypus.Circuit(2).h(0).cx(0, 1).measure_all(), shots=64, seed=5, **where
    )


def _train(**where):
    return polypus.train(
        polypus.Circuit(1).ry(0, polypus.Param(0)).measure_all(),
        polypus.DE(generations=2, population_size=4),
        shots=16,
        dimensions=1,
        expectation_function=lambda bits: float(bits == "1"),
        id="session",
        seed=3,
        **where,
    )


def _qml_model():
    from qiskit.circuit import ParameterVector, QuantumCircuit

    x = ParameterVector("x", 1)
    theta = ParameterVector("theta", 1)
    feature_map = QuantumCircuit(1)
    feature_map.ry(x[0], 0)
    ansatz = QuantumCircuit(1)
    ansatz.ry(theta[0], 0)
    return feature_map, ansatz


def _qml_train(**where):
    feature_map, ansatz = _qml_model()
    return polypus.qml.train(
        feature_map,
        ansatz,
        [[0.1], [0.7]],
        polypus.DE(generations=2, population_size=4),
        shots=16,
        dimensions=1,
        expectation_function=lambda bits: float(bits == "1"),
        id="session",
        seed=3,
        **where,
    )


def _qml_predict(**where):
    feature_map, ansatz = _qml_model()
    return polypus.qml.predict(
        feature_map, ansatz, [[0.1], [0.7]], [0.4], shots=16, seed=5, **where
    )


def _counts(result):
    return result.counts


def _optimum(result):
    return result.best_params, result.best_fitness


# (call, what a seeded call must reproduce)
ENTRIES = {
    "run_quantum_circuit": (_run, _counts),
    "train": (_train, _optimum),
    "qml.train": (_qml_train, _optimum),
    "qml.predict": (_qml_predict, _counts),
}


def _runs(fake, start=0):
    return [(run["qpu"].index, run["options"].get("seed")) for run in fake.runs[start:]]


@pytest.mark.parametrize("name", list(ENTRIES))
def test_a_seeded_call_in_a_session_gives_what_it_gives_alone(monkeypatch, name):
    # The call in the session is its second, so it runs on a used backend.
    call, value = ENTRIES[name]
    fake = FakeCunqa().install(monkeypatch)
    alone = call(target=_cunqa(), n_qpus=2)
    alone_runs = _runs(fake)

    fake = FakeCunqa().install(monkeypatch)
    with polypus.Scheduler(_cunqa(), n_qpus=2) as scheduler:
        call(scheduler=scheduler)
        start = len(fake.runs)
        again = call(scheduler=scheduler)
    assert value(again) == value(alone)
    assert _runs(fake, start) == alone_runs
    assert fake.names().count("qraise") == 1
    assert fake.names().count("qdrop") == 1


# The native simulator takes no Qiskit circuits, so no QML entry point.
LOCAL = [("aer", name) for name in ENTRIES] + [
    ("native", "run_quantum_circuit"),
    ("native", "train"),
]


@pytest.mark.parametrize(("simulator", "name"), LOCAL)
def test_a_seeded_call_in_a_local_session_gives_what_it_gives_alone(simulator, name):
    call, value = ENTRIES[name]
    target = polypus.Aer() if simulator == "aer" else polypus.Native()
    alone = call(target=target)
    with polypus.Scheduler(target) as scheduler:
        call(scheduler=scheduler)
        again = call(scheduler=scheduler)
    assert value(again) == value(alone)


def test_two_trains_in_a_session_raise_one_family(monkeypatch):
    fake = FakeCunqa().install(monkeypatch)
    with polypus.Scheduler(_cunqa(), n_qpus=2) as scheduler:
        assert fake.names() == ["qraise"]
        _train(scheduler=scheduler)
        _train(scheduler=scheduler)
        assert "qdrop" not in fake.names()
    names = fake.names()
    assert names.count("qraise") == 1
    assert names.count("get_QPUs") == 1
    assert names[-1] == "qdrop"
    assert len(fake.dropped) == 1
    assert {run["qpu"].family for run in fake.runs} == set(fake.dropped)


def test_the_family_is_dropped_when_the_block_raises(monkeypatch):
    fake = FakeCunqa().install(monkeypatch)
    with pytest.raises(RuntimeError, match="stop here"):
        with polypus.Scheduler(_cunqa(), n_qpus=2) as scheduler:
            _train(scheduler=scheduler)
            raise RuntimeError("stop here")
    assert fake.names().count("qdrop") == 1


def test_a_failing_call_keeps_the_family_for_the_next(monkeypatch):
    fake = FakeCunqa().install(monkeypatch)
    with polypus.Scheduler(_cunqa(), n_qpus=2) as scheduler:
        fake.run_error = RuntimeError("vQPU crashed")
        with pytest.raises(RuntimeError, match="vQPU crashed"):
            _train(scheduler=scheduler)
        fake.run_error = None
        _train(scheduler=scheduler)
        assert "qdrop" not in fake.names()
    assert fake.names().count("qraise") == 1
    assert fake.names().count("qdrop") == 1


def test_a_closed_scheduler_is_refused_and_dropped_once(monkeypatch):
    fake = FakeCunqa().install(monkeypatch)
    scheduler = polypus.Scheduler(_cunqa(), n_qpus=2)
    with scheduler:
        _train(scheduler=scheduler)
    scheduler.close()
    scheduler.close()
    assert scheduler.closed
    with pytest.raises(polypus.ConfigurationError, match="closed"):
        _train(scheduler=scheduler)
    with pytest.raises(polypus.ConfigurationError, match="closed"):
        with scheduler:
            pass
    assert fake.names().count("qraise") == 1
    assert fake.names().count("qdrop") == 1


def test_a_scheduler_used_without_with_is_built_on_first_use(monkeypatch):
    fake = FakeCunqa().install(monkeypatch)
    scheduler = polypus.Scheduler(_cunqa(), n_qpus=2)
    assert fake.names() == []
    _train(scheduler=scheduler)
    _train(scheduler=scheduler)
    scheduler.close()
    assert fake.names().count("qraise") == 1
    assert fake.names().count("qdrop") == 1


def test_a_scheduler_dropped_without_close_releases_its_family(monkeypatch):
    fake = FakeCunqa().install(monkeypatch)
    scheduler = polypus.Scheduler(_cunqa(), n_qpus=2)
    _train(scheduler=scheduler)
    del scheduler
    gc.collect()
    assert fake.names().count("qdrop") == 1


class _BlockingGather(FakeCunqa):
    """Its first ``gather`` waits for `release`, so a call stays in flight."""

    def __init__(self):
        super().__init__()
        self.gathering = threading.Event()
        self.release = threading.Event()

    def gather(self, *args, **kwargs):
        self.gathering.set()
        self.release.wait(60)
        return super().gather(*args, **kwargs)


def test_a_scheduler_running_a_call_refuses_another(monkeypatch):
    fake = _BlockingGather().install(monkeypatch)
    outcome = {}

    def first():
        try:
            outcome["result"] = _train(scheduler=scheduler)
        except BaseException as error:  # noqa: BLE001 - checked below
            outcome["error"] = error

    with polypus.Scheduler(_cunqa(), n_qpus=2) as scheduler:
        worker = threading.Thread(target=first)
        worker.start()
        try:
            assert fake.gathering.wait(60)
            with pytest.raises(polypus.ConfigurationError, match="in use"):
                _run(scheduler=scheduler)
        finally:
            fake.release.set()
            worker.join(120)
    assert "error" not in outcome, outcome
    assert fake.names().count("qraise") == 1
    assert fake.names().count("qdrop") == 1


@pytest.mark.parametrize(
    "extra",
    [
        {"target": polypus.Aer()},
        {"infrastructure": "local"},
        {"backend": "polypus"},
        {"nodes": 2},
        {"sim_method": "statevector"},
    ],
    ids=["target", "infrastructure", "backend", "nodes", "sim_method"],
)
def test_a_scheduler_excludes_the_target_arguments(extra):
    with polypus.Scheduler(polypus.Aer()) as scheduler:
        with pytest.raises(polypus.ConfigurationError, match="scheduler"):
            _run(scheduler=scheduler, **extra)


def test_n_qpus_is_the_schedulers_unless_it_differs(monkeypatch):
    FakeCunqa().install(monkeypatch)
    with polypus.Scheduler(_cunqa(), n_qpus=2) as scheduler:
        assert len(_run(scheduler=scheduler).counts) == 2
        assert len(_run(scheduler=scheduler, n_qpus=2).counts) == 2
        with pytest.raises(polypus.ConfigurationError, match="n_qpus"):
            _run(scheduler=scheduler, n_qpus=3)


def test_n_qpus_defaults_to_one_without_a_scheduler():
    assert len(_run(target=polypus.Aer(), n_qpus=None).counts) == 1


def test_the_scheduler_checks_its_arguments():
    with pytest.raises(TypeError):
        polypus.Scheduler("cunqa")
    with pytest.raises(polypus.ConfigurationError, match="n_qpus"):
        polypus.Scheduler(polypus.Aer(), n_qpus=0)
    scheduler = polypus.Scheduler(_cunqa(), n_qpus=2)
    assert scheduler.n_qpus == 2
    assert scheduler.target == _cunqa()
    assert not scheduler.closed
    assert repr(scheduler) == f"Scheduler({_cunqa()!r}, n_qpus=2)"

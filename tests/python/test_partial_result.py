"""
What ``polypus.train``, ``polypus.qml.train`` and ``polypus.qml.Model.fit``
give back when a run fails or is interrupted (issue #436, contract C-5).

The error is raised as before, and carries ``partial_result``: a
``TrainResult`` with what the run had reached at the end of its last iteration
before the failure, or ``None`` when no iteration ended. With
``on_failure="return"`` (``train`` and ``qml.train``), that result is returned
instead, with the error in ``error``. ``train`` and ``qml.train`` run here on
Aer with ``polypus_python.run_qcs`` replaced by a fake that scores each circuit
by its parameters and raises on a chosen call, as a backend that fails does.
"""

import dataclasses
import gc
import math
import re
import sys
import weakref

import pytest

DIMENSIONS = 2
SHOTS = 64
FINAL_SHOTS = 4096

# PyO3 names the argument in a note, which `match` reads only on Python 3.11 and
# later; before, the message has only the type it wanted.
ON_FAILURE_TYPE_ERROR = (
    "on_failure" if sys.version_info >= (3, 11) else "instance of 'str'"
)

_RY = re.compile(r"^ry\(([^)]*)\) q\[(\d+)\];$", re.MULTILINE)


class _BackendDown(Exception):
    """What the fake seam raises on its failing call."""


@dataclasses.dataclass(frozen=True)
class _Frozen(Exception):
    """An exception that refuses new attributes."""

    message: str


class _Unprintable(Exception):
    """An exception whose ``repr`` raises."""

    def __repr__(self):
        raise RuntimeError("no repr")


def _de():
    import polypus

    return polypus.DE(
        generations=4,
        population_size=6,
        strategy="rand1bin",
        tolerance=1e-12,
        patience=100,
    )


def _circuit():
    import polypus

    qc = polypus.Circuit(DIMENSIONS)
    for q in range(DIMENSIONS):
        qc.ry(q, polypus.Param(q))
    qc.measure_all()
    return qc


def _all_ones(bitstring):
    return float(all(b == "1" for b in bitstring))


def _below_zero(bitstring):
    return -1.0 - _all_ones(bitstring)


def _train(
    method=None, *, expectation_function=_all_ones, infrastructure="local", **kwargs
):
    import polypus

    return polypus.train(
        _circuit(),
        method or _de(),
        shots=SHOTS,
        n_qpus=1,
        dimensions=DIMENSIONS,
        expectation_function=expectation_function,
        infrastructure=infrastructure,
        nodes=1,
        cores_per_qpu=1,
        id="partial",
        seed=11,
        **kwargs,
    )


def _qml_train(
    method=None, *, expectation_function=_all_ones, infrastructure="local", **kwargs
):
    import polypus
    from qiskit.circuit import ParameterVector, QuantumCircuit

    x = ParameterVector("x", 1)
    theta = ParameterVector("theta", DIMENSIONS)
    feature_map = QuantumCircuit(1)
    feature_map.rx(x[0], 0)
    ansatz = QuantumCircuit(1)
    ansatz.ry(theta[0], 0)
    ansatz.rz(theta[1], 0)
    return polypus.qml.train(
        feature_map,
        ansatz,
        [[0.3]],
        method or _de(),
        shots=SHOTS,
        n_qpus=1,
        dimensions=DIMENSIONS,
        expectation_function=expectation_function,
        infrastructure=infrastructure,
        nodes=1,
        cores_per_qpu=1,
        id="partial_qml",
        seed=11,
        **kwargs,
    )


def _vqc_candidate(qasm):
    angles = {int(q): float(a) for a, q in _RY.findall(qasm)}
    return [angles[q] for q in range(DIMENSIONS)]


def _qml_candidate(circuit):
    angles = {
        inst.operation.name: float(inst.operation.params[0])
        for inst in circuit.data
        if inst.operation.name in ("ry", "rz")
    }
    return [angles["ry"], angles["rz"]]


ENTRIES = {
    "train": (_train, _vqc_candidate, DIMENSIONS),
    "qml.train": (_qml_train, _qml_candidate, 1),
}


def _probability(candidate):
    a, b = candidate
    return (1.0 + math.sin(3.0 * a + 1.3) * math.cos(2.0 * b - 0.4)) / 2.0


@pytest.fixture
def seam(monkeypatch):
    """A fake local seam: all ones on ``round(shots · p)`` shots, ``p`` a fixed
    function of the circuit's candidate. Its call ``fail_at`` (from 0), or
    every call with ``fail_shots`` shots, raises ``raised`` instead."""
    import polypus_python

    class Seam:
        entry = "train"
        fail_at = None
        fail_shots = None
        raised = _BackendDown
        calls = 0

    def fake_run_qcs(infrastructure, **kwargs):
        call, Seam.calls = Seam.calls, Seam.calls + 1
        shots = kwargs["shots"]
        if call == Seam.fail_at or shots == Seam.fail_shots:
            raise Seam.raised("node lost")
        _, candidate, width = ENTRIES[Seam.entry]
        results = []
        for qc in kwargs["qcs"]:
            ones = round(shots * _probability(candidate(qc)))
            results.append({"1" * width: ones, "0" * width: shots - ones})
        return [{k: v for k, v in r.items() if v} for r in results]

    monkeypatch.setattr(polypus_python, "run_qcs", fake_run_qcs)
    return Seam


class _Watcher:
    """A callback that keeps every record, with the seam calls made by then."""

    def __init__(self, seam):
        self.seam = seam
        self.seen = []
        self.calls = []

    def __call__(self, progress):
        self.seen.append(
            (
                progress.iteration,
                progress.best_fitness,
                progress.best_params,
                progress.evaluations,
            )
        )
        self.calls.append(self.seam.calls)


def _unfailed(seam, entry, **kwargs):
    """The run that does not fail: its result, its iterations as a callback
    sees them, and the seam calls made by the end of each."""
    watcher = _Watcher(seam)
    seam.fail_at = None
    run = ENTRIES[entry][0]
    result = run(callback=watcher, **kwargs)
    seam.calls = 0
    return result, watcher.seen, watcher.calls


def _assert_reached(partial, seen, error):
    """``partial`` holds the iteration of ``seen`` before the failure."""
    iteration, best_fitness, best_params, evaluations = seen[-1]
    assert partial.iterations_run == iteration
    assert partial.best_params == best_params
    assert partial.best_fitness == best_fitness
    assert partial.fitness_history == [f for _, f, _, _ in seen]
    assert partial.n_evaluations == evaluations
    assert not partial.converged
    assert partial.interrupted
    assert partial.error is error
    assert partial.final_params is None
    assert partial.seed == 11


@pytest.mark.integration
@pytest.mark.parametrize("entry", ENTRIES)
def test_a_failed_run_raises_with_what_it_had_reached(seam, entry):
    seam.entry = entry
    _, seen, calls = _unfailed(seam, entry)
    # The first call of iteration 3 fails.
    seam.fail_at = calls[1]
    with pytest.raises(_BackendDown, match="node lost") as info:
        ENTRIES[entry][0]()
    partial = info.value.partial_result
    assert partial.stop_reason == "failed"
    _assert_reached(partial, seen[:2], info.value)


@pytest.mark.integration
@pytest.mark.parametrize("entry", ENTRIES)
def test_on_failure_return_returns_what_it_had_reached(seam, entry):
    seam.entry = entry
    _, seen, calls = _unfailed(seam, entry)
    seam.fail_at = calls[1]
    result = ENTRIES[entry][0](on_failure="return")
    assert isinstance(result.error, _BackendDown)
    assert str(result.error) == "node lost"
    assert result.stop_reason == "failed"
    assert result.error.partial_result is result
    _assert_reached(result, seen[:2], result.error)


@pytest.mark.integration
@pytest.mark.parametrize("entry", ENTRIES)
def test_a_ctrl_c_gives_back_what_the_run_had_reached(seam, entry):
    seam.entry = entry
    _, seen, calls = _unfailed(seam, entry)
    seam.fail_at = calls[1]
    seam.raised = KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt) as info:
        ENTRIES[entry][0]()
    assert info.value.partial_result.stop_reason == "interrupted"
    _assert_reached(info.value.partial_result, seen[:2], info.value)
    seam.calls = 0
    result = ENTRIES[entry][0](on_failure="return")
    assert isinstance(result.error, KeyboardInterrupt)
    assert result.stop_reason == "interrupted"


@pytest.mark.integration
def test_on_failure_return_still_raises_what_ends_the_program(seam):
    # SystemExit asks the program to end: it is raised, with what the run had
    # reached, even with on_failure="return".
    _, seen, calls = _unfailed(seam, "train")
    seam.fail_at = calls[1]
    seam.raised = SystemExit
    with pytest.raises(SystemExit) as info:
        _train(on_failure="return")
    _assert_reached(info.value.partial_result, seen[:2], info.value)


@pytest.mark.integration
def test_an_error_that_refuses_attributes_still_carries_the_partial_result(seam):
    _, seen, calls = _unfailed(seam, "train")
    seam.fail_at = calls[1]
    seam.raised = _Frozen
    with pytest.raises(_Frozen) as info:
        _train()
    _assert_reached(info.value.partial_result, seen[:2], info.value)
    seam.calls = 0
    result = _train(on_failure="return")
    assert isinstance(result.error, _Frozen)
    _assert_reached(result, seen[:2], result.error)


@pytest.mark.integration
def test_the_repr_of_a_partial_result_survives_its_errors(seam):
    _, _, calls = _unfailed(seam, "train")
    seam.fail_at = calls[1]
    seam.raised = _BackendDown
    shown = repr(_train(on_failure="return"))
    assert "interrupted=True" in shown
    assert "error=_BackendDown('node lost')" in shown
    seam.calls = 0
    seam.raised = _Unprintable
    shown = repr(_train(on_failure="return"))
    assert "error=<_Unprintable>" in shown


@pytest.mark.integration
@pytest.mark.parametrize("call", ["first", "last"])
@pytest.mark.parametrize("entry", ENTRIES)
def test_a_failure_before_the_first_iteration_ends_has_no_partial_result(
    seam, entry, call
):
    seam.entry = entry
    _, _, calls = _unfailed(seam, entry)
    seam.fail_at = 0 if call == "first" else calls[0] - 1
    for on_failure in ["raise", "return"]:
        seam.calls = 0
        with pytest.raises(_BackendDown) as info:
            ENTRIES[entry][0](on_failure=on_failure)
        assert info.value.partial_result is None


@pytest.mark.integration
def test_the_failed_batch_never_becomes_the_best(seam):
    # Every real fitness is below zero; a failed batch is scored 0.0 inside
    # the run, which would beat them all. The first call of iteration 2 fails.
    _, _, calls = _unfailed(seam, "train", expectation_function=_below_zero)
    seam.fail_at = calls[0]
    with pytest.raises(_BackendDown) as info:
        _train(expectation_function=_below_zero)
    partial = info.value.partial_result
    assert partial.iterations_run == 1
    assert partial.best_fitness <= -1.0
    assert all(f <= -1.0 for f in partial.fitness_history)


@pytest.mark.integration
@pytest.mark.parametrize("entry", ENTRIES)
def test_a_failed_final_batch_gives_back_the_optimizers_result(seam, entry):
    seam.entry = entry
    finished, _, _ = _unfailed(seam, entry, final_shots=FINAL_SHOTS)
    seam.fail_shots = FINAL_SHOTS
    with pytest.raises(_BackendDown) as info:
        ENTRIES[entry][0](final_shots=FINAL_SHOTS)
    partial = info.value.partial_result
    assert partial.stop_reason == "failed"
    assert partial.interrupted
    assert partial.best_params == finished.best_params
    assert partial.best_fitness == finished.best_fitness
    assert partial.fitness_history == finished.fitness_history
    assert partial.iterations_run == finished.iterations_run
    assert partial.converged == finished.converged
    assert partial.n_evaluations == finished.n_evaluations
    assert partial.final_params is None
    assert partial.final_fitness is None


@pytest.mark.integration
@pytest.mark.parametrize("entry", ENTRIES)
def test_a_run_that_does_not_fail_has_no_error(seam, entry):
    seam.entry = entry
    for on_failure in ["raise", "return"]:
        seam.calls = 0
        result = ENTRIES[entry][0](on_failure=on_failure)
        assert result.error is None
        assert not result.interrupted
        assert result.stop_reason != "failed"


class _Stop(Exception):
    """Raised by the recorder of ``connect_to_infrastructure``."""


@pytest.fixture
def connections(monkeypatch):
    """Record every ``connect_to_infrastructure`` call (the one that raises
    CUNQA QPUs) and stop the run there."""
    import polypus_python

    calls = []

    def record(infrastructure, **kwargs):
        calls.append(infrastructure)
        raise _Stop

    monkeypatch.setattr(polypus_python, "connect_to_infrastructure", record)
    return calls


@pytest.mark.parametrize("entry", ENTRIES)
def test_on_failure_is_checked_before_anything_runs(connections, entry):
    import polypus

    run = ENTRIES[entry][0]
    with pytest.raises(
        polypus.ConfigurationError,
        match=re.escape('on_failure must be "raise" or "return", got "ignore"'),
    ):
        run(infrastructure="cunqa", on_failure="ignore")
    with pytest.raises(TypeError, match=ON_FAILURE_TYPE_ERROR):
        run(infrastructure="cunqa", on_failure=None)
    assert connections == []
    # The control: a valid value gets to the seam.
    for on_failure in ["raise", "return"]:
        with pytest.raises(_Stop):
            run(infrastructure="cunqa", on_failure=on_failure)
    assert connections == ["cunqa", "cunqa"]


@pytest.mark.parametrize("entry", ENTRIES)
def test_on_failure_is_keyword_only(entry):
    import inspect

    import polypus

    function = polypus.train if entry == "train" else polypus.qml.train
    parameter = inspect.signature(function).parameters["on_failure"]
    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
    assert parameter.default == "raise"


@pytest.mark.integration
def test_model_fit_raises_with_what_it_had_reached(monkeypatch):
    # On the local Aer seam with a fake that measures "00" on every shot; the
    # callback raises on iteration 3, after the run kept iteration 3.
    import polypus_python
    from polypus.qml import Ansatz, Encoder, Model, Readout, Z

    def fake_run_qcs(infrastructure, **kwargs):
        return [{"00": kwargs["shots"]} for _ in kwargs["qcs"]]

    monkeypatch.setattr(polypus_python, "run_qcs", fake_run_qcs)
    model = Model(
        Encoder(2).angle_encoder("ry"), Ansatz(2).hardware_efficient(1), Readout([Z(0)])
    )
    seen = []

    def failing(progress):
        seen.append(progress.iteration)
        if progress.iteration == 3:
            raise _BackendDown("disk full")

    with pytest.raises(_BackendDown) as info:
        model.fit(
            [[0.1, 0.2], [0.4, 0.3]],
            method=_de(),
            infrastructure="local",
            seed=11,
            callback=failing,
        )
    partial = info.value.partial_result
    assert seen == [1, 2, 3]
    assert partial.iterations_run == 3
    assert len(partial.fitness_history) == 3
    assert partial.stop_reason == "failed"
    assert partial.error is info.value


@pytest.mark.integration
def test_a_partial_result_and_its_error_are_collected(seam):
    _, _, calls = _unfailed(seam, "train")
    seam.fail_at = calls[1]
    result = _train(on_failure="return")
    # The error and the result refer to each other; the collector frees both.
    assert result.error.partial_result is result
    assert gc.is_tracked(result)
    error = weakref.ref(result.error)
    del result
    gc.collect()
    assert error() is None

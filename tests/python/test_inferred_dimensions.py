"""`dimensions` is optional in `train` and `qml.train` (issue #434).

Omitted, it is the circuit's (or the ansatz's) number of free parameters,
which is what the optimizer binds a candidate to. Given, it is still checked
against that number before any backend exists, for a Qiskit circuit in
`train` too (before #434 only a `polypus.Circuit` was checked, and a Qiskit
mismatch failed inside the run).
"""

import inspect

import pytest

pytest.importorskip("qiskit_aer")

import polypus  # noqa: E402
from fake_cunqa import FakeCunqa  # noqa: E402
from qiskit import QuantumCircuit  # noqa: E402
from qiskit.circuit import Parameter  # noqa: E402


def _native_circuit():
    """Two free parameters."""
    return (
        polypus.Circuit(2)
        .ry(0, polypus.Param(0))
        .ry(1, polypus.Param(1))
        .cx(0, 1)
        .measure_all()
    )


def _qiskit_circuit():
    """Three free parameters."""
    qc = QuantumCircuit(2)
    qc.ry(Parameter("a"), 0)
    qc.ry(Parameter("b"), 1)
    qc.rz(Parameter("c"), 1)
    qc.measure_all()
    return qc


def _cost(bits):
    return float(bits.count("1"))


def _train(qc, **kwargs):
    return polypus.train(
        qc,
        polypus.DE(generations=2, population_size=4),
        shots=32,
        expectation_function=_cost,
        id="dims",
        seed=5,
        **kwargs,
    )


def _qml_train(**kwargs):
    feature_map = QuantumCircuit(1)
    feature_map.ry(Parameter("x"), 0)
    ansatz = QuantumCircuit(1)
    ansatz.ry(Parameter("w0"), 0)
    ansatz.rz(Parameter("w1"), 0)
    return polypus.qml.train(
        feature_map,
        ansatz,
        [[0.1], [0.2]],
        polypus.DE(generations=1, population_size=4),
        shots=16,
        expectation_function=_cost,
        id="dims",
        seed=3,
        **kwargs,
    )


@pytest.mark.parametrize("function", [polypus.train, polypus.qml.train])
def test_dimensions_defaults_to_none(function):
    assert inspect.signature(function).parameters["dimensions"].default is None


@pytest.mark.parametrize(
    ("circuit", "count"),
    [(_native_circuit, 2), (_qiskit_circuit, 3)],
    ids=["native", "qiskit"],
)
def test_train_infers_dimensions_from_the_circuit(circuit, count):
    result = _train(circuit())
    assert len(result.best_params) == count


@pytest.mark.parametrize(
    ("circuit", "count"),
    [(_native_circuit, 2), (_qiskit_circuit, 3)],
    ids=["native", "qiskit"],
)
def test_an_inferred_dimension_trains_as_the_given_one(circuit, count):
    """Seeded, the same run whether `dimensions` is given or inferred (C-7)."""
    inferred = _train(circuit())
    given = _train(circuit(), dimensions=count)
    assert inferred.best_params == given.best_params
    assert inferred.fitness_history == given.fitness_history


def test_qml_train_infers_dimensions_from_the_ansatz():
    inferred = _qml_train()
    given = _qml_train(dimensions=2)
    assert len(inferred.best_params) == 2
    assert inferred.best_params == given.best_params


@pytest.mark.parametrize(
    ("circuit", "given", "count"),
    [(_native_circuit, 3, 2), (_qiskit_circuit, 2, 3)],
    ids=["native", "qiskit"],
)
def test_a_wrong_dimension_is_refused_before_any_backend(
    monkeypatch, circuit, given, count
):
    fake = FakeCunqa().install(monkeypatch)
    with pytest.raises(
        polypus.ConfigurationError,
        match=rf"^dimensions \({given}\) does not match the circuit's free "
        rf"parameters \({count}\)$",
    ):
        _train(circuit(), dimensions=given, infrastructure="cunqa")
    assert fake.calls == []


def test_a_wrong_dimension_is_refused_in_qml_train_before_any_backend(monkeypatch):
    fake = FakeCunqa().install(monkeypatch)
    with pytest.raises(
        polypus.ConfigurationError,
        match=r"^dimensions \(1\) does not match the ansatz's free parameters \(2\)$",
    ):
        _qml_train(dimensions=1, infrastructure="cunqa")
    assert fake.calls == []


def test_a_qc_without_parameters_is_a_type_error_before_any_backend(monkeypatch):
    fake = FakeCunqa().install(monkeypatch)
    with pytest.raises(
        TypeError,
        match="^qc must be a polypus.Circuit or a Qiskit QuantumCircuit, got int$",
    ):
        _train(7, infrastructure="cunqa")
    assert fake.calls == []


def test_an_error_reading_the_parameters_propagates_as_itself(monkeypatch):
    """Only a missing `parameters` makes `qc` the wrong type; an error the
    attribute raises is the caller's to see."""

    class Broken:
        @property
        def parameters(self):
            raise RuntimeError("broken parameters")

    fake = FakeCunqa().install(monkeypatch)
    with pytest.raises(RuntimeError, match="^broken parameters$"):
        _train(Broken(), infrastructure="cunqa")
    assert fake.calls == []

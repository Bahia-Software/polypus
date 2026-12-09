"""`backend="auto"` (issue #434).

On `infrastructure="local"` it runs a `polypus.Circuit` on the native
simulator, unless the call asks for something only Aer does (a `noise_model`,
a `sim_method` other than `"automatic"`), and anything else on Aer. On every
other infrastructure it is the default, `"aer"`. The result reports the
device it chose. It is a string-path value: next to `target=` it conflicts
like any other non-default `backend`.
"""

import json

import pytest

pytest.importorskip("qiskit_aer")

import polypus  # noqa: E402
from fake_cunqa import FakeCunqa  # noqa: E402
from qiskit import QuantumCircuit  # noqa: E402
from qiskit.circuit import Parameter  # noqa: E402
from qiskit_aer.noise import NoiseModel  # noqa: E402


def _bell():
    return polypus.Circuit(2).h(0).cx(0, 1).measure_all()


def _qiskit_bell():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure_all()
    return qc


def _qasm_bell():
    return _bell().to_qasm2()


def _run(qc, **kwargs):
    return polypus.run_quantum_circuit(qc, shots=256, seed=3, **kwargs)


def _native_template():
    return polypus.Circuit(1).ry(0, polypus.Param(0)).measure_all()


def _qiskit_template():
    qc = QuantumCircuit(1)
    qc.ry(Parameter("theta"), 0)
    qc.measure_all()
    return qc


def _train(qc, **kwargs):
    return polypus.train(
        qc,
        polypus.DE(generations=2, population_size=4),
        shots=32,
        expectation_function=lambda bits: float(bits == "1"),
        id="auto",
        seed=5,
        **kwargs,
    )


def _qml_circuits():
    feature_map = QuantumCircuit(1)
    feature_map.ry(Parameter("x"), 0)
    ansatz = QuantumCircuit(1)
    ansatz.ry(Parameter("w"), 0)
    return feature_map, ansatz


def _header_backend(path):
    with open(path, encoding="utf-8") as trace:
        return json.loads(trace.readline())["backend"]


def test_a_native_circuit_runs_on_the_native_simulator():
    auto = _run(_bell(), backend="auto")
    assert auto.backend == "polypus"
    assert auto.counts == _run(_bell(), backend="polypus").counts


@pytest.mark.parametrize(
    "circuit", [_qiskit_bell, _qasm_bell], ids=["qiskit", "openqasm"]
)
def test_any_other_circuit_runs_on_aer(circuit):
    auto = _run(circuit(), backend="auto")
    assert auto.backend == "aer"
    assert auto.counts == _run(circuit(), backend="aer").counts


@pytest.mark.parametrize(
    "kwargs",
    [{"sim_method": "statevector"}, {"noise_model": NoiseModel()}],
    ids=["sim_method", "noise_model"],
)
def test_what_only_aer_does_sends_a_native_circuit_to_aer(kwargs):
    assert _run(_bell(), backend="auto", **kwargs).backend == "aer"


def test_fusion_is_the_native_simulators(tmp_path):
    run = _run(_bell(), backend="auto", fusion=True, trace=tmp_path / "run.jsonl")
    assert run.backend == "polypus"
    assert _header_backend(tmp_path / "run.jsonl") == "polypus"


@pytest.mark.parametrize("entry", ["run", "train"])
def test_fusion_with_a_qiskit_circuit_is_the_fusion_refusal(entry):
    """Auto picks Aer for a Qiskit circuit, which cannot fuse: the error is
    the one `backend="aer"` gets, not the native backend's refusal of a
    Qiskit circuit."""
    call = {
        "run": lambda: _run(_qiskit_bell(), backend="auto", fusion=True),
        "train": lambda: _train(_qiskit_template(), backend="auto", fusion=True),
    }[entry]
    with pytest.raises(
        polypus.ConfigurationError,
        match=r'^fusion=True applies only to the native backend="polypus"; '
        r'backend "aer" on infrastructure "local" cannot fuse gates',
    ):
        call()


def test_on_cunqa_it_is_aer(monkeypatch):
    FakeCunqa().install(monkeypatch)
    run = _run(_bell(), backend="auto", infrastructure="cunqa")
    assert (run.infrastructure, run.backend) == ("cunqa", "aer")


def test_on_qmio_it_is_the_default_backend():
    """Without the `qmio` feature both calls get the same refusal; with it,
    both send OpenQASM (`program_format` is checked in the Rust tests)."""

    def error(backend):
        with pytest.raises(polypus.ConfigurationError) as raised:
            polypus.run_quantum_circuit(
                _bell(), shots=256, backend=backend, infrastructure="qmio"
            )
        return str(raised.value)

    assert error("auto") == error("aer")


@pytest.mark.parametrize(
    ("template", "device"),
    [(_native_template, "polypus"), (_qiskit_template, "aer")],
    ids=["native", "qiskit"],
)
def test_train_runs_where_the_circuit_runs(tmp_path, template, device):
    auto = _train(template(), backend="auto", trace=tmp_path / "auto.jsonl")
    chosen = _train(template(), backend=device)
    assert _header_backend(tmp_path / "auto.jsonl") == device
    assert auto.best_params == chosen.best_params
    assert auto.fitness_history == chosen.fitness_history


def test_qml_predict_runs_on_aer():
    feature_map, ansatz = _qml_circuits()
    run = polypus.qml.predict(
        feature_map, ansatz, [[0.1], [0.4]], [0.3], shots=32, seed=2, backend="auto"
    )
    assert run.backend == "aer"


def test_qml_train_trains_on_aer():
    def train(backend):
        return polypus.qml.train(
            *_qml_circuits(),
            [[0.1], [0.2]],
            polypus.DE(generations=1, population_size=4),
            shots=16,
            expectation_function=lambda bits: float(bits == "1"),
            id="auto",
            seed=3,
            backend=backend,
        )

    assert train("auto").best_params == train("aer").best_params


def test_next_to_a_target_it_conflicts():
    with pytest.raises(
        polypus.ConfigurationError,
        match="^target= cannot be combined with backend;",
    ):
        _run(_bell(), backend="auto", target=polypus.Native())

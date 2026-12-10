"""Keyword-only arguments of the four entry points (issue #434).

After the leading positionals (`qc`; `qc, method`; `feature_map, ansatz,
x_train, method`; `feature_map, ansatz, x, params`) every argument is
keyword-only, so a call cannot pass `shots` where `n_qpus` belongs. `shots`,
`expectation_function` and `id` stay required; `infrastructure`, `n_qpus`,
`nodes` and `cores_per_qpu` default to a local run on one QPU.
"""

import inspect

import pytest

pytest.importorskip("qiskit_aer")

import polypus  # noqa: E402
from qiskit import QuantumCircuit  # noqa: E402
from qiskit.circuit import Parameter  # noqa: E402


def _circuit():
    return polypus.Circuit(1).ry(0, polypus.Param(0)).measure_all()


def _bound_circuit():
    return polypus.Circuit(2).h(0).cx(0, 1).measure_all()


def _method():
    return polypus.DE(generations=2, population_size=4)


def _cost(bits):
    return float(bits == "1")


def _qml_circuits():
    feature_map = QuantumCircuit(1)
    feature_map.ry(Parameter("x"), 0)
    ansatz = QuantumCircuit(1)
    ansatz.ry(Parameter("w"), 0)
    return feature_map, ansatz


FEATURE_MAP, ANSATZ = _qml_circuits()

# The parameters each entry point still takes by position.
LEADING = {
    polypus.run_quantum_circuit: ["qc"],
    polypus.train: ["qc", "method"],
    polypus.qml.train: ["feature_map", "ansatz", "x_train", "method"],
    polypus.qml.predict: ["feature_map", "ansatz", "x", "params"],
}
ENTRY_POINTS = list(LEADING)
ENTRY_IDS = ["run_quantum_circuit", "train", "qml.train", "qml.predict"]


# Calls written against the former signatures, positional past the leading
# arguments, with how many positionals each passes.
OLD_POSITIONAL_CALLS = [
    (
        "run_quantum_circuit",
        lambda: polypus.run_quantum_circuit(_bound_circuit(), 64, "local"),
        1,
        3,
    ),
    (
        "train",
        lambda: polypus.train(
            _circuit(),
            _method(),
            16,
            1,
            1,
            _cost,
            "local",
            1,
            2,
            "positional",
            seed=1,
        ),
        2,
        10,
    ),
    (
        "train",
        lambda: polypus.qml.train(
            FEATURE_MAP,
            ANSATZ,
            [[0.1], [0.2]],
            _method(),
            16,
            1,
            1,
            _cost,
            "local",
            1,
            2,
            "positional",
            seed=1,
        ),
        4,
        12,
    ),
    (
        "predict",
        lambda: polypus.qml.predict(FEATURE_MAP, ANSATZ, [[0.1]], [0.3], 64, "local"),
        4,
        6,
    ),
]


@pytest.mark.parametrize(
    ("name", "call", "allowed", "given"),
    OLD_POSITIONAL_CALLS,
    ids=ENTRY_IDS,
)
def test_a_positional_call_past_the_leading_arguments_is_a_type_error(
    name, call, allowed, given
):
    with pytest.raises(
        TypeError,
        match=rf"^{name}\(\) takes {allowed} positional arguments? but {given} were given$",
    ):
        call()


@pytest.mark.parametrize("function", ENTRY_POINTS, ids=ENTRY_IDS)
def test_only_the_leading_arguments_are_positional(function):
    parameters = inspect.signature(function).parameters.values()
    positional = [
        p.name for p in parameters if p.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
    ]
    assert positional == LEADING[function]
    others = {p.kind for p in parameters if p.name not in LEADING[function]}
    assert others == {inspect.Parameter.KEYWORD_ONLY}


@pytest.mark.parametrize("function", ENTRY_POINTS, ids=ENTRY_IDS)
def test_the_shown_defaults(function):
    parameters = inspect.signature(function).parameters
    shown = {
        name: parameters[name].default
        for name in ("infrastructure", "n_qpus", "nodes", "cores_per_qpu")
    }
    # `n_qpus=None`: 1, or a `scheduler=`'s (#437).
    assert shown == {
        "infrastructure": "local",
        "n_qpus": None,
        "nodes": 1,
        "cores_per_qpu": 2,
    }
    assert parameters["shots"].default is inspect.Parameter.empty


@pytest.mark.parametrize(
    "function", [polypus.train, polypus.qml.train], ids=["train", "qml.train"]
)
def test_a_trainers_objective_and_id_are_required(function):
    parameters = inspect.signature(function).parameters
    for name in ("shots", "expectation_function", "id"):
        assert parameters[name].default is inspect.Parameter.empty, name


@pytest.mark.parametrize("function", ENTRY_POINTS, ids=ENTRY_IDS)
def test_every_shown_parameter_is_accepted_by_keyword(function):
    """A name the signature shows but the function does not take would be an
    unexpected keyword; every call here lacks required arguments instead."""
    for name in inspect.signature(function).parameters:
        with pytest.raises(TypeError) as info:
            function(**{name: None})
        assert "unexpected keyword" not in str(info.value), name


@pytest.mark.parametrize("missing", ["shots", "expectation_function", "id"])
def test_train_names_a_missing_required_argument(missing):
    kwargs = {"shots": 16, "expectation_function": _cost, "id": "kw", "dimensions": 1}
    del kwargs[missing]
    with pytest.raises(TypeError, match=f"'{missing}'"):
        polypus.train(_circuit(), _method(), **kwargs)


def test_run_quantum_circuit_defaults_to_one_local_aer_qpu():
    default = polypus.run_quantum_circuit(_bound_circuit(), shots=64, seed=5)
    explicit = polypus.run_quantum_circuit(
        _bound_circuit(),
        shots=64,
        seed=5,
        infrastructure="local",
        backend="aer",
        n_qpus=1,
    )
    assert (default.infrastructure, default.backend) == ("local", "aer")
    assert default.counts == explicit.counts


def test_train_without_the_allocation_arguments_is_a_local_run():
    default = polypus.train(
        _circuit(),
        _method(),
        shots=64,
        dimensions=1,
        expectation_function=_cost,
        id="kw",
        seed=11,
    )
    explicit = polypus.train(
        _circuit(),
        _method(),
        shots=64,
        dimensions=1,
        expectation_function=_cost,
        id="kw",
        seed=11,
        infrastructure="local",
        n_qpus=1,
        nodes=1,
        cores_per_qpu=2,
    )
    assert default.best_params == explicit.best_params
    assert default.fitness_history == explicit.fitness_history


def test_qml_train_without_the_allocation_arguments_is_a_local_run():
    def train(**kwargs):
        return polypus.qml.train(
            FEATURE_MAP,
            ANSATZ,
            [[0.1], [0.2]],
            _method(),
            shots=32,
            dimensions=1,
            expectation_function=_cost,
            id="kw",
            seed=3,
            **kwargs,
        )

    default = train()
    explicit = train(infrastructure="local", n_qpus=1, nodes=1, cores_per_qpu=2)
    assert default.best_params == explicit.best_params


def test_qml_predict_defaults_to_one_local_aer_qpu():
    run = polypus.qml.predict(FEATURE_MAP, ANSATZ, [[0.1], [0.4]], [0.3], shots=32)
    assert (run.infrastructure, run.backend) == ("local", "aer")
    assert len(run.counts) == 2


def test_infrastructure_at_its_default_still_conflicts_with_a_target():
    """`"local"` is the default now, but naming it next to `target=` is still a
    second, possibly contradictory, choice of where the run goes."""
    with pytest.raises(
        polypus.ConfigurationError,
        match="target= cannot be combined with infrastructure",
    ):
        polypus.train(
            _circuit(),
            _method(),
            shots=16,
            dimensions=1,
            expectation_function=_cost,
            id="kw",
            target=polypus.Qmio(),
            infrastructure="local",
        )

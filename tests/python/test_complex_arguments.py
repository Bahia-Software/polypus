"""
Complex values in the real arguments and attributes of the binding (issue
#637; contracts C-5, C-8 and C-11).

PyO3 reads a float through ``float()``, which NumPy's complex scalars answer by
dropping their imaginary part with a ``ComplexWarning``: a complex NumPy
``params``, ``initial_point``, ``bounds`` or ``matrix`` used to be taken cut,
while the same value as a Python ``complex`` was a ``TypeError`` naming
nothing. The real arguments and settable real attributes below now refuse a
complex value by its type, whatever its imaginary part and whatever holds it,
as the arguments are read and before ``float()`` is ever called (so no
``ComplexWarning``), with a ``TypeError`` whose message names the argument and
the value's position (``params[2]``, ``bounds[1]``, ``linear[1][1]``,
``learning_rate``) on every Python version. A gate angle's message says
``angle``: PyO3 names the parameter only in a note, on Python 3.11 and later.
``x``, ``y`` and the cotangent are ``test_qml_native_complex.py``'s (#602).
"""

import inspect
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import polypus
import pytest
from polypus import qml
from qml_native_helpers import make_model

# Two qubits, angle-encoded: two features per row.
ROWS = [[0.3, 1.2], [0.5, 0.1]]
LABELS = [1.0, -1.0]


@pytest.fixture(autouse=True)
def forbid_execution(monkeypatch):
    """A Qiskit entry point given a valid value would reach the seam; a
    refused one never does."""
    import polypus_python

    def unreachable(*_args, **_kwargs):
        pytest.fail("a refused argument must not reach the backend")

    monkeypatch.setattr(polypus_python, "run_qcs", unreachable)


def _refused(call, at):
    """``call()`` raises the ``TypeError`` for a complex value at ``at``, and
    no warning is raised on the way (``ComplexWarning`` would be an error)."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(TypeError) as raised:
            call()
    assert re.fullmatch(
        rf"{re.escape(at)} is .+, a complex number; it must be a real number "
        r"\(the imaginary part is never dropped, even when it is zero\)",
        str(raised.value),
    ), str(raised.value)
    return raised.value


# ─────────────────────────────────────────────────────────────────────────────
# Complex values and what holds them
# ─────────────────────────────────────────────────────────────────────────────

# One complex value made from the real `v`, whatever its imaginary part.
SCALARS = {
    "python-complex": lambda v: complex(v, 0.5),
    "python-complex-real-valued": lambda v: complex(v, 0.0),
    # complex64 is no subclass of Python's complex.
    "complex64": lambda v: np.complex64(v + 0.5j),
    "complex128": lambda v: np.complex128(v + 0.5j),
    "complex128-real-valued": lambda v: np.complex128(v),
    # complex256 on Linux, complex128 on Windows.
    "clongdouble": lambda v: np.clongdouble(v + 0.5j),
    # A 0-d array is not registered with `numbers.Complex`.
    "0d-array": lambda v: np.array(v + 0.5j),
    "0d-clongdouble": lambda v: np.array(v + 0.5j, dtype=np.clongdouble),
    # Its `float()` is the held NumPy complex scalar's.
    "0d-object": lambda v: np.array(np.complex128(v + 0.5j), dtype=object),
}


def _with(values, at, value):
    copy = list(values)
    copy[at] = value(copy[at])
    return copy


# A flat sequence holding complex values: (container, index of the first).
# A complex dtype makes every value complex, so the first is at 0.
SEQUENCES = {
    "complex128": lambda v: (
        np.array(v, dtype=np.complex128) + np.array([0] * (len(v) - 1) + [0.5j]),
        0,
    ),
    "complex128-real-valued": lambda v: (np.array(v, dtype=np.complex128), 0),
    "complex64": lambda v: (np.array(v, dtype=np.complex64), 0),
    "clongdouble": lambda v: (np.array(v, dtype=np.clongdouble), 0),
    "list-numpy-complex": lambda v: (_with(v, 1, np.complex128), 1),
    "object-array": lambda v: (np.array(_with(v, 1, np.complex128), dtype=object), 1),
    "list-python-complex": lambda v: (_with(v, 1, complex), 1),
    "tuple-numpy-complex": lambda v: (tuple(_with(v, 1, np.complex64)), 1),
    "list-0d-array": lambda v: (_with(v, 1, lambda x: np.array(x + 0.5j)), 1),
    "list-0d-clongdouble": lambda v: (
        _with(v, 1, lambda x: np.array(x + 0.5j, dtype=np.clongdouble)),
        1,
    ),
    "list-0d-object": lambda v: (
        _with(v, 1, lambda x: np.array(np.complex128(x + 0.5j), dtype=object)),
        1,
    ),
}

SCALAR = pytest.mark.parametrize("kind", sorted(SCALARS))
SEQUENCE = pytest.mark.parametrize("container", sorted(SEQUENCES))


def _circuit():
    """A one-qubit `polypus.Circuit` with two free angles."""
    return polypus.Circuit(1).ry(0, polypus.Param(0)).rz(0, polypus.Param(1))


def _qiskit_model():
    """A one-feature map and a two-parameter ansatz, as Qiskit circuits."""
    from qiskit.circuit import ParameterVector, QuantumCircuit

    x = ParameterVector("x", 1)
    theta = ParameterVector("theta", 2)
    feature_map = QuantumCircuit(1)
    feature_map.ry(x[0], 0)
    ansatz = QuantumCircuit(1)
    ansatz.ry(theta[0], 0)
    ansatz.rz(theta[1], 0)
    return feature_map, ansatz


def _zero(_bitstring):
    return 0.0


# ─────────────────────────────────────────────────────────────────────────────
# Sequences: params and initial_point
# ─────────────────────────────────────────────────────────────────────────────


def _sequence_calls():
    """Every flat real sequence, as ``(argument, length, call(values))``."""
    model = make_model(num_qubits=2)
    n = model.num_params
    cotangent = np.ones((len(ROWS), model.num_observables))
    circuit = _circuit()
    feature_map, ansatz = _qiskit_model()
    return {
        "Model.bind": ("params", n, lambda p: model.bind(p)),
        "Model.circuit": ("params", n, lambda p: model.circuit(ROWS[0], p)),
        "qml.expval": ("params", n, lambda p: qml.expval(model, ROWS, p, exact=True)),
        "qml.jacobian": (
            "params",
            n,
            lambda p: qml.jacobian(model, ROWS, p, exact=True),
        ),
        "qml.vjp": (
            "params",
            n,
            lambda p: qml.vjp(model, ROWS, p, cotangent, exact=True),
        ),
        "qml.predict": (
            "params",
            2,
            lambda p: qml.predict(
                feature_map, ansatz, [[0.1]], p, shots=64, infrastructure="local"
            ),
        ),
        "polypus.statevector": ("params", 2, lambda p: polypus.statevector(circuit, p)),
        "Circuit.to_qasm2": ("params", 2, lambda p: circuit.to_qasm2(p)),
        "Circuit.to_qasm3": ("params", 2, lambda p: circuit.to_qasm3(p)),
        "Circuit.to_qir": ("params", 2, lambda p: circuit.to_qir(p)),
        "Circuit.to_qir_bitcode": ("params", 2, lambda p: circuit.to_qir_bitcode(p)),
        "Model.fit": (
            "initial_point",
            n,
            lambda p: model.fit(
                ROWS,
                LABELS,
                method=polypus.Adam(max_iters=1),
                loss="hinge",
                exact=True,
                seed=1,
                initial_point=p,
            ),
        ),
        "qml.train": (
            "initial_point",
            2,
            lambda p: qml.train(
                feature_map,
                ansatz,
                [[0.1], [0.2]],
                polypus.Adam(max_iters=1),
                shots=64,
                n_qpus=1,
                dimensions=2,
                expectation_function=_zero,
                infrastructure="local",
                id="complex",
                initial_point=p,
            ),
        ),
        "polypus.train": (
            "initial_point",
            2,
            lambda p: polypus.train(
                circuit,
                polypus.Adam(max_iters=1),
                shots=64,
                n_qpus=1,
                dimensions=2,
                expectation_function=_zero,
                infrastructure="local",
                id="complex",
                initial_point=p,
            ),
        ),
    }


@pytest.mark.parametrize("entry", sorted(_sequence_calls()))
@SEQUENCE
def test_a_complex_value_in_a_sequence_is_a_type_error_naming_its_position(
    entry, container
):
    name, length, call = _sequence_calls()[entry]
    values, at = SEQUENCES[container]([0.1 * (i + 1) for i in range(length)])
    _refused(lambda: call(values), f"{name}[{at}]")


# ─────────────────────────────────────────────────────────────────────────────
# One value: a scalar argument, or one slot of a tuple
# ─────────────────────────────────────────────────────────────────────────────


def _variance(_params, _a):
    return 0.0


def _value_calls():
    """Every argument holding one real value, alone or in a tuple, as
    ``(name of its position, a valid real value, call(value))``."""
    calls = {
        # Optimizers' scalar settings.
        **{
            f"Adam-{name}": (name, value, lambda v, n=name: polypus.Adam(**{n: v}))
            for name, value in [
                ("learning_rate", 0.1),
                ("beta1", 0.9),
                ("beta2", 0.999),
                ("epsilon", 1e-8),
                ("tolerance", 0.01),
                ("finite_difference_step", 0.2),
            ]
        },
        **{
            f"PSO-{name}": (name, value, lambda v, n=name: polypus.PSO(**{n: v}))
            for name, value in [
                ("inertia_weight", 0.5),
                ("cognitive_weight", 1.0),
                ("social_weight", 1.0),
                ("tolerance", 0.01),
            ]
        },
        **{
            f"QNG-{name}": (
                name,
                value,
                lambda v, n=name: polypus.QNG(_variance, **{n: v}),
            )
            for name, value in [
                ("learning_rate", 0.1),
                ("finite_difference_step", 0.1),
                ("tikhonov_reg", 0.05),
            ]
        },
        **{
            f"DE-{name}": (name, value, lambda v, n=name: polypus.DE(**{n: v}))
            for name, value in [
                ("tolerance", 0.01),
                ("mutation_factor", 0.5),
                ("crossover_rate", 0.5),
            ]
        },
        **{
            f"CMAES-{name}": (name, value, lambda v, n=name: polypus.CMAES(**{n: v}))
            for name, value in [("sigma0", 1.0), ("tolerance", 0.01)]
        },
        **{
            f"SPSA-{name}": (name, value, lambda v, n=name: polypus.SPSA(**{n: v}))
            for name, value in [
                ("perturbation", 0.1),
                ("target_step", 0.63),
                ("alpha", 0.602),
                ("gamma", 0.101),
                ("stability_constant", 0.0),
            ]
        },
        "Rotosolve-tolerance": (
            "tolerance",
            0.01,
            lambda v: polypus.Rotosolve(tolerance=v),
        ),
        # Bounds: a pair.
        "Adam-bounds": ("bounds[1]", 1.0, lambda v: polypus.Adam(bounds=(-1.0, v))),
        "PSO-bounds": ("bounds[0]", -1.0, lambda v: polypus.PSO(bounds=(v, 1.0))),
        "QNG-bounds": (
            "bounds[1]",
            1.0,
            lambda v: polypus.QNG(_variance, bounds=(-1.0, v)),
        ),
        # Qubo and Ising.
        "Qubo-linear": (
            "linear[1][1]",
            0.5,
            lambda v: polypus.Qubo(2, linear=[(0, 0.5), (1, v)]),
        ),
        "Qubo-quadratic": (
            "quadratic[0][2]",
            0.5,
            lambda v: polypus.Qubo(2, quadratic=[(0, 1, v)]),
        ),
        "Qubo-constant": ("constant", 0.5, lambda v: polypus.Qubo(2, constant=v)),
        "Qubo-scale": ("scale", -1.0, lambda v: polypus.Qubo(2, scale=v)),
        "Qubo.from_matrix-scale": (
            "scale",
            -1.0,
            lambda v: polypus.Qubo.from_matrix(ROWS, scale=v),
        ),
        "Ising-fields": (
            "fields[0][1]",
            0.5,
            lambda v: polypus.Ising(2, fields=[(0, v)]),
        ),
        "Ising-couplings": (
            "couplings[1][2]",
            0.5,
            lambda v: polypus.Ising(2, couplings=[(0, 1, 0.5), (1, 0, v)]),
        ),
        "Ising-constant": ("constant", 0.5, lambda v: polypus.Ising(2, constant=v)),
        "Ising-scale": ("scale", -1.0, lambda v: polypus.Ising(2, scale=v)),
        # qml.Observable, qml.Readout and qml.Dataset.
        "qml.Observable-terms": (
            "terms[1][0]",
            0.5,
            lambda v: qml.Observable([(1.0, qml.Z(0)), (v, qml.Z(1))]),
        ),
        "qml.Readout-threshold": (
            "threshold",
            0.0,
            lambda v: qml.Readout([qml.Z(0)], decision="threshold", threshold=v),
        ),
        "Dataset.train_test_split-test_fraction": (
            "test_fraction",
            0.5,
            lambda v: qml.Dataset(ROWS, LABELS).train_test_split(v, seed=1),
        ),
        "Dataset.scale_features_to-lo": (
            "lo",
            0.0,
            lambda v: qml.Dataset(ROWS).scale_features_to(v, 1.0),
        ),
        "Dataset.scale_features_to-hi": (
            "hi",
            1.0,
            lambda v: qml.Dataset(ROWS).scale_features_to(0.0, v),
        ),
        "Dataset.scale_features_with-ranges": (
            "ranges[0][1]",
            1.0,
            lambda v: qml.Dataset(ROWS).scale_features_with(
                [(0.0, v), (0.0, 1.0)], 0.0, 1.0
            ),
        ),
        "Dataset.scale_features_with-lo": (
            "lo",
            0.0,
            lambda v: qml.Dataset(ROWS).scale_features_with(
                [(0.0, 1.0), (0.0, 1.0)], v, 1.0
            ),
        ),
        "Dataset.scale_features_with-hi": (
            "hi",
            1.0,
            lambda v: qml.Dataset(ROWS).scale_features_with(
                [(0.0, 1.0), (0.0, 1.0)], 0.0, v
            ),
        ),
        # Gate angles: the message says `angle` (the parameter's name is in
        # PyO3's note, on Python 3.11 and later).
        "Circuit.rx-theta": ("angle", 0.5, lambda v: polypus.Circuit(1).rx(0, v)),
        "Circuit.u-lam": ("angle", 0.5, lambda v: polypus.Circuit(1).u(0, 0.1, 0.2, v)),
        "Circuit.cp-theta": ("angle", 0.5, lambda v: polypus.Circuit(2).cp(0, 1, v)),
    }
    return calls


@pytest.mark.parametrize("entry", sorted(_value_calls()))
@SCALAR
def test_a_complex_value_is_a_type_error_naming_its_argument(entry, kind):
    at, real, call = _value_calls()[entry]
    call(real)  # the real value is accepted
    _refused(lambda: call(SCALARS[kind](real)), at)


@pytest.mark.parametrize("gate", ["rx", "u"])
def test_a_complex_angle_is_named_by_pyo3s_note(gate):
    if gate == "rx":
        err = _refused(lambda: polypus.Circuit(1).rx(0, np.complex128(0.5)), "angle")
        name = "theta"
    else:
        err = _refused(
            lambda: polypus.Circuit(1).u(0, 0.1, 0.2, np.complex64(0.5)), "angle"
        )
        name = "lam"
    if sys.version_info >= (3, 11):
        assert err.__notes__ == [f"while processing '{name}'"]
    else:
        assert not hasattr(err, "__notes__")


# A 2-D `matrix` for `Qubo.from_matrix`: (container, (row, column) of the
# first complex value).
MATRICES = {
    "complex128": lambda m: (np.array(m, dtype=np.complex128) + 0.5j, (0, 0)),
    "complex128-real-valued": lambda m: (np.array(m, dtype=np.complex128), (0, 0)),
    "complex64": lambda m: (np.array(m, dtype=np.complex64), (0, 0)),
    "clongdouble": lambda m: (np.array(m, dtype=np.clongdouble), (0, 0)),
    "list-numpy-complex": lambda m: ([m[0], [np.complex128(m[1][0]), m[1][1]]], (1, 0)),
    "object-array": lambda m: (
        np.array([m[0], [np.complex128(m[1][0]), m[1][1]]], dtype=object),
        (1, 0),
    ),
    "list-python-complex": lambda m: ([m[0], [complex(m[1][0]), m[1][1]]], (1, 0)),
    "list-0d-object": lambda m: (
        [m[0], [np.array(np.complex128(m[1][0] + 0.5j), dtype=object), m[1][1]]],
        (1, 0),
    ),
}


@pytest.mark.parametrize("container", sorted(MATRICES))
def test_a_complex_value_in_a_matrix_is_a_type_error_naming_its_position(container):
    matrix, (r, c) = MATRICES[container](ROWS)
    _refused(lambda: polypus.Qubo.from_matrix(matrix), f"matrix[{r}][{c}]")


# ─────────────────────────────────────────────────────────────────────────────
# Settable attributes of the optimizers
# ─────────────────────────────────────────────────────────────────────────────

SETTERS = {
    "Adam": [
        "learning_rate",
        "beta1",
        "beta2",
        "epsilon",
        "bounds",
        "tolerance",
        "finite_difference_step",
    ],
    "PSO": [
        "bounds",
        "inertia_weight",
        "cognitive_weight",
        "social_weight",
        "tolerance",
    ],
    "QNG": ["bounds", "learning_rate", "finite_difference_step", "tikhonov_reg"],
    "DE": ["tolerance", "mutation_factor", "crossover_rate"],
    "CMAES": ["sigma0", "tolerance"],
    "SPSA": ["perturbation", "target_step", "alpha", "gamma", "stability_constant"],
    "Rotosolve": ["tolerance"],
}
ATTRIBUTES = pytest.mark.parametrize(
    ("optimizer", "attribute"),
    [
        (optimizer, attribute)
        for optimizer, names in SETTERS.items()
        for attribute in names
    ],
)


def _optimizer(name):
    if name == "QNG":
        return polypus.QNG(_variance)
    return getattr(polypus, name)()


@pytest.mark.parametrize("optimizer", sorted(SETTERS))
def test_every_settable_real_attribute_is_listed(optimizer):
    """`SETTERS` is every attribute of the optimizer that holds a float, or a
    pair of floats, and that Python can assign (25 fields and DE's two rates,
    set here so that they hold one): a new one must be added there, so that
    the tests above cover it (a guard: this passes on main too)."""
    opt = _optimizer(optimizer)
    if optimizer == "DE":
        opt.mutation_factor = opt.crossover_rate = 0.5
    found = set()
    for name in dir(type(opt)):
        if type(getattr(type(opt), name)).__name__ != "getset_descriptor":
            continue
        value = getattr(opt, name)
        real = isinstance(value, float) or (
            isinstance(value, tuple) and all(isinstance(v, float) for v in value)
        )
        if not real:
            continue
        try:
            setattr(opt, name, value)
        except AttributeError:
            continue
        found.add(name)
    assert found == set(SETTERS[optimizer])
    assert sum(len(names) for names in SETTERS.values()) == 27


BINDINGS = Path(__file__).resolve().parents[2] / "crates/polypus/src/bindings"
FILE_OF = {
    "Adam": "adam.rs",
    "PSO": "pso.rs",
    "QNG": "qng.rs",
    "DE": "de.rs",
    "CMAES": "cmaes.rs",
    "SPSA": "spsa.rs",
    "Rotosolve": "rotosolve.rs",
}


def _real_setters(source):
    """The names of the `#[setter] fn set_<name>(…)` of `source` whose
    parameter list (up to the `)` that closes it) holds an `f64`."""
    names = []
    for match in re.finditer(r"#\[setter\]\s*fn set_(\w+)\(", source):
        depth, end = 1, match.end()
        while depth:
            depth += {"(": 1, ")": -1}.get(source[end], 0)
            end += 1
        if "f64" in source[match.end() : end]:
            names.append(match.group(1))
    return names


# A field, `pub`, `pub(…)` or private: its name and its type, up to the comma.
_FIELD = r"(?:pub(?:\([^)]*\))?\s+)?(\w+)\s*:\s*([^,\n]+),"


def _automatic_real_setters(source):
    """The fields of `source` that PyO3 makes settable and whose type holds an
    `f64`: those under a `#[pyo3(…set…)]`, `pub`, `pub(…)` or private, and
    every field of a `#[pyclass(…set_all…)]` struct (other attributes, such
    as an `#[allow(…)]`, may stand between the `#[pyclass]` and the
    struct)."""
    names = [
        name
        for args, name, type_ in (
            f.groups() for f in re.finditer(r"#\[pyo3\(([^)]*)\)\]\s*" + _FIELD, source)
        )
        if "set" in (arg.strip() for arg in args.split(",")) and "f64" in type_
    ]
    structs = re.finditer(
        r"#\[pyclass\(([^)]*)\)\]\s*(?:#\[[^\]]*\]\s*)*"
        r"(?:pub(?:\([^)]*\))?\s+)?struct\s+\w+\s*\{",
        source,
    )
    for struct in structs:
        if "set_all" not in (arg.strip() for arg in struct.group(1).split(",")):
            continue
        depth, end = 1, struct.end()
        while depth:
            depth += {"{": 1, "}": -1}.get(source[end], 0)
            end += 1
        body = source[struct.end() : end - 1]
        names += [name for name, type_ in re.findall(_FIELD, body) if "f64" in type_]
    return names


def test_no_settable_real_attribute_is_missing_from_the_source_scan():
    """Every settable real attribute of every class of the binding, read from
    the source: none is an automatic setter (a `#[pyo3(get, set)]` field,
    `pub`, `pub(…)` or private, or a field of a `#[pyclass(set_all)]` struct,
    which would take a complex value cut), and the explicit `#[setter]`s that
    take an `f64` are exactly `SETTERS`. The source is read because, from
    Python, a read-only `getset_descriptor` cannot be told from a settable one
    without an instance, so `test_every_settable_real_attribute_is_listed`
    sees only the classes `SETTERS` names. A guard against a new attribute: it reads the
    source tree it runs in, not the installed wheel."""
    if not BINDINGS.is_dir():
        pytest.skip("needs the source tree")
    explicit, automatic = set(), set()
    for path in sorted(BINDINGS.glob("*.rs")):
        if path.name == "extract.rs":
            continue
        source = path.read_text(encoding="utf-8")
        explicit |= {(path.name, name) for name in _real_setters(source)}
        automatic |= {(path.name, name) for name in _automatic_real_setters(source)}
    assert automatic == set()
    assert explicit == {
        (FILE_OF[optimizer], attribute)
        for optimizer, names in SETTERS.items()
        for attribute in names
    }


@ATTRIBUTES
@SCALAR
def test_assigning_a_complex_value_is_a_type_error_and_changes_nothing(
    optimizer, attribute, kind
):
    opt = _optimizer(optimizer)
    before = getattr(opt, attribute)
    if attribute == "bounds":
        value, at = (-1.0, SCALARS[kind](1.0)), "bounds[1]"
    else:
        value, at = SCALARS[kind](0.25), attribute
    _refused(lambda: setattr(opt, attribute, value), at)
    assert getattr(opt, attribute) == before


@ATTRIBUTES
def test_assigning_a_real_value_still_sets_it(optimizer, attribute):
    """A NumPy real value or a `bool` is read as before (a regression guard:
    this passes on main too)."""
    opt = _optimizer(optimizer)
    if attribute == "bounds":
        opt.bounds = (np.float32(-1.0), np.int64(2))
        assert opt.bounds == (-1.0, 2.0)
        opt.bounds = (False, True)
        assert opt.bounds == (0.0, 1.0)
    else:
        setattr(opt, attribute, np.float32(0.25))
        assert getattr(opt, attribute) == 0.25
        setattr(opt, attribute, True)
        assert getattr(opt, attribute) == 1.0


@pytest.mark.parametrize("attribute", ["mutation_factor", "crossover_rate"])
def test_de_rates_still_take_none(attribute):
    """`None` still means DE's default rate (a regression guard)."""
    opt = polypus.DE(**{attribute: 0.5})
    setattr(opt, attribute, None)
    assert getattr(opt, attribute) is None


# ─────────────────────────────────────────────────────────────────────────────
# Order: the complex params before every other error of the primitives
# ─────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("primitive", ["expval", "jacobian", "vjp"])
def test_complex_params_come_before_any_other_error_of_a_primitive(primitive):
    """`params` is read with the arguments, in their order: its `TypeError`
    comes before that of `shots=True` (an execution integer, read after it)
    and that of a `model` that is not one (checked in the body)."""
    model = make_model(num_qubits=2)
    params = np.zeros(model.num_params, dtype=np.complex128)
    args = ("not a model", ROWS, params)
    if primitive == "vjp":
        args += (np.ones((len(ROWS), model.num_observables)),)
    _refused(lambda: getattr(qml, primitive)(*args, shots=True), "params[0]")


def test_complex_params_come_before_the_checks_of_x_in_qml_predict():
    """`qml.predict` reads `params` with the arguments, before it checks the
    rows of `x` (here a row of the wrong width) in its body."""
    feature_map, ansatz = _qiskit_model()
    _refused(
        lambda: qml.predict(
            feature_map,
            ansatz,
            [[0.1, 0.2]],
            [0.1, np.complex128(0.2)],
            shots=64,
            infrastructure="local",
        ),
        "params[1]",
    )


# ─────────────────────────────────────────────────────────────────────────────
# Unchanged: real values, None, and PyO3's errors for what is not complex
# ─────────────────────────────────────────────────────────────────────────────

# Real parameter values, exactly representable as float32, in the containers
# PyO3 has always read.
REAL_CONTAINERS = {
    "list-float": lambda v: [float(x) for x in v],
    "float64": lambda v: np.array(v, dtype=np.float64),
    "float32": lambda v: np.array(v, dtype=np.float32),
    "list-float32": lambda v: [np.float32(x) for x in v],
    "tuple": lambda v: tuple(v),
}


@pytest.mark.parametrize("container", sorted(REAL_CONTAINERS))
def test_real_values_give_the_same_results_in_every_container(container):
    """Bit for bit the results of a list of Python floats (a regression
    guard: this passes on main too)."""
    model = make_model(num_qubits=2)
    params = [0.25 * (i + 1) for i in range(model.num_params)]
    given = REAL_CONTAINERS[container](params)
    reference = qml.expval(model, ROWS, params, exact=True)
    assert qml.expval(model, ROWS, given, exact=True).tobytes() == reference.tobytes()
    assert model.bind(given).predict(ROWS, exact=True) == model.bind(params).predict(
        ROWS, exact=True
    )
    circuit = _circuit()
    assert circuit.to_qasm2(given[:2]) == circuit.to_qasm2(params[:2])
    assert (
        polypus.statevector(circuit, given[:2]).tobytes()
        == polypus.statevector(circuit, params[:2]).tobytes()
    )
    assert polypus.Adam(bounds=tuple(given[:2])).bounds == (0.25, 0.5)


# A real 2-D `matrix` for `Qubo.from_matrix`, in the containers PyO3 has
# always read.
REAL_MATRICES = {
    "list-float": lambda: [[1.0, 2.0], [0.0, 3.0]],
    "float64": lambda: np.array([[1.0, 2.0], [0.0, 3.0]], dtype=np.float64),
    "float32": lambda: np.array([[1.0, 2.0], [0.0, 3.0]], dtype=np.float32),
    "int64": lambda: np.array([[1, 2], [0, 3]], dtype=np.int64),
    "list-float32": lambda: [
        [np.float32(1.0), np.float32(2.0)],
        [np.float32(0.0), np.float32(3.0)],
    ],
    "tuple-rows": lambda: ((1.0, 2.0), (0.0, 3.0)),
}


@pytest.mark.parametrize("container", sorted(REAL_MATRICES))
def test_real_matrices_read_as_before(container):
    """A real matrix builds the `Qubo` the list does, with no warning (a
    regression guard: this passes on main too). `Qubo` exposes no
    coefficients, so its `repr` and the bound check below stand for them."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        qubo = polypus.Qubo.from_matrix(REAL_MATRICES[container](), scale=-1.0)
    assert repr(qubo) == "Qubo(num_vars=2)"


def test_a_real_matrix_array_is_checked_as_a_list_is():
    """A `float64` array, whose values skip the per-value complex check, still
    reaches the coefficient bound with the values the list gives: the same
    `ValueError` above it and none at it (a regression guard: this passes on
    main too)."""
    third = sys.float_info.max / 2**65 / 3
    over = [[2 * third, third], [third, 0.0]]
    with pytest.raises(ValueError) as from_list:
        polypus.Qubo.from_matrix(over)
    with pytest.raises(ValueError) as from_array:
        polypus.Qubo.from_matrix(np.array(over, dtype=np.float64))
    assert str(from_array.value) == str(from_list.value)
    polypus.Qubo.from_matrix(np.array([[third, 0.0], [0.0, third]], dtype=np.float64))


def test_integers_and_bools_read_as_before():
    """An integer array, an integer and a `bool` read as the float they are
    (a regression guard: this passes on main too)."""
    model = make_model(num_qubits=2)
    n = model.num_params
    ints = np.arange(n, dtype=np.int64)
    assert (
        qml.expval(model, ROWS, ints, exact=True).tobytes()
        == qml.expval(model, ROWS, [float(i) for i in range(n)], exact=True).tobytes()
    )
    bools = [True] + [0.5] * (n - 1)
    assert (
        qml.expval(model, ROWS, bools, exact=True).tobytes()
        == qml.expval(model, ROWS, [1.0] + [0.5] * (n - 1), exact=True).tobytes()
    )
    np_bools = [np.True_] + [0.5] * (n - 1)
    assert (
        qml.expval(model, ROWS, np_bools, exact=True).tobytes()
        == qml.expval(model, ROWS, [1.0] + [0.5] * (n - 1), exact=True).tobytes()
    )
    assert polypus.Adam(learning_rate=True).learning_rate == 1.0
    assert polypus.Adam(bounds=(False, 2)).bounds == (0.0, 2.0)
    assert polypus.Adam(bounds=(np.False_, np.int64(2))).bounds == (0.0, 2.0)
    circuit = _circuit()
    int_params = np.array([1, 2], dtype=np.int64)
    assert circuit.to_qasm2(int_params) == circuit.to_qasm2([1.0, 2.0])
    assert (
        polypus.statevector(circuit, int_params).tobytes()
        == polypus.statevector(circuit, [1.0, 2.0]).tobytes()
    )


def test_none_still_means_none():
    """An explicit `None` in an optional argument is the default (a
    regression guard)."""
    circuit = polypus.Circuit(1).h(0)
    assert circuit.to_qasm2(None) == circuit.to_qasm2()
    assert (
        polypus.statevector(circuit, None).tolist()
        == polypus.statevector(circuit).tolist()
    )
    assert polypus.DE(mutation_factor=None).mutation_factor is None
    assert repr(qml.Readout([qml.Z(0)], threshold=None)) == repr(
        qml.Readout([qml.Z(0)])
    )
    assert repr(polypus.Qubo(2, linear=None, quadratic=None)) == "Qubo(num_vars=2)"
    model = make_model(num_qubits=2)
    assert model.circuit(ROWS[0], None).num_params == model.num_params


def _pyo3_error(call):
    with pytest.raises(Exception) as raised:
        call()
    err = raised.value
    notes = getattr(err, "__notes__", None)
    return type(err).__name__, str(err), notes


def _model_bind(params):
    return make_model(num_qubits=2).bind(params)


def _setattr_bounds(value):
    opt = polypus.Adam()
    opt.bounds = value


# The errors PyO3 raised on main for what is not complex, with the argument
# its note names; captured from the wheel of `origin/main` before #637.
STRUCTURE_ERRORS = [
    (lambda: _model_bind("ab"), "TypeError", "Can't extract `str` to `Vec`", "params"),
    (
        lambda: _model_bind(3.0),
        "TypeError",
        "'float' object is not an instance of 'Sequence'",
        "params",
    ),
    (
        lambda: _model_bind([1.0, "x"]),
        "TypeError",
        "must be real number, not str",
        "params",
    ),
    (
        lambda: polypus.Qubo(2, linear=[(0,)]),
        "ValueError",
        "expected tuple of length 2, but got tuple of length 1",
        "linear",
    ),
    (
        lambda: polypus.Qubo(2, linear=[("a", 1.0)]),
        "TypeError",
        "'str' object cannot be interpreted as an integer",
        "linear",
    ),
    (
        lambda: polypus.Qubo.from_matrix([[1.0], "ab"]),
        "TypeError",
        "Can't extract `str` to `Vec`",
        "matrix",
    ),
    (
        lambda: polypus.Adam(bounds=[0, 1]),
        "TypeError",
        "'list' object is not an instance of 'tuple'",
        "bounds",
    ),
    (
        lambda: polypus.Adam(learning_rate="x"),
        "TypeError",
        "must be real number, not str",
        "learning_rate",
    ),
    (
        lambda: _setattr_bounds((0,)),
        "ValueError",
        "expected tuple of length 2, but got tuple of length 1",
        "bounds",
    ),
    (
        lambda: qml.Observable([[1.0, qml.Z(0)]]),
        "TypeError",
        "'list' object is not an instance of 'tuple'",
        "terms",
    ),
]


@pytest.mark.parametrize(
    ("call", "kind", "message", "argument"),
    STRUCTURE_ERRORS,
    ids=[f"{argument}-{i}" for i, (_, _, _, argument) in enumerate(STRUCTURE_ERRORS)],
)
def test_pyo3s_errors_for_what_is_not_complex_are_unchanged(
    call, kind, message, argument
):
    """The readers keep PyO3's own errors, and its note naming the argument
    (a regression guard: this passes on main too)."""
    notes = [f"while processing '{argument}'"] if sys.version_info >= (3, 11) else None
    assert _pyo3_error(call) == (kind, message, notes)


def test_deleting_an_attribute_is_still_refused():
    opt = polypus.Adam()
    with pytest.raises(AttributeError, match="property has no deleter"):
        del opt.bounds
    with pytest.raises(AttributeError, match="property has no deleter"):
        del opt.learning_rate


# Signatures as they were on main: the readers change no parameter's type.
SIGNATURES = {
    "Adam": (
        polypus.Adam,
        "(max_iters=100, learning_rate=0.1, beta1=0.9, beta2=0.999, epsilon=1e-08, "
        "bounds=Ellipsis, tolerance=0.01, patience=20, finite_difference_step=0.2, "
        "rule='adam', seed=None)",
    ),
    "DE": (
        polypus.DE,
        "(generations=100, population_size=50, tolerance=0.01, patience=20, "
        "seed=None, strategy='rand1bin', mutation_factor=None, crossover_rate=None)",
    ),
    "Qubo": (
        polypus.Qubo,
        "(num_vars, linear=None, quadratic=None, constant=0.0, scale=1.0)",
    ),
    "Qubo.from_matrix": (polypus.Qubo.from_matrix, "(matrix, scale=1.0)"),
    "Model.circuit": (qml.Model.circuit, "(self, /, x, params=None)"),
    "Dataset.scale_features_with": (
        qml.Dataset.scale_features_with,
        "(self, /, ranges, lo, hi)",
    ),
    "statevector": (polypus.statevector, "(qc, params=None, fusion=True)"),
    "qml.expval": (
        qml.expval,
        "(model, x, params, *, shots=1024, infrastructure='local', n_qpus=1, "
        "nodes=1, cores_per_qpu=2, walltime=None, options=None, "
        "sim_method='automatic', noise_model=None, backend=None, seed=None, "
        "exact=False)",
    ),
}


@pytest.mark.parametrize("name", sorted(SIGNATURES))
def test_signatures_unchanged(name):
    obj, signature = SIGNATURES[name]
    assert str(inspect.signature(obj)) == signature


def test_attribute_docs_unchanged():
    """The explicit setters keep the field's docstring on the property."""
    assert polypus.Adam.bounds.__doc__.startswith(
        "Range the initial parameters are drawn from"
    )
    assert polypus.Adam.learning_rate.__doc__.startswith("Step size, finite and `> 0`.")

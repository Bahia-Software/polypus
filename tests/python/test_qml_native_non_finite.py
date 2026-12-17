"""
Non-finite values at the native QML entry points (issue #695; contract C-11,
"Data", ``circuit`` and ``kernel_matrix``).

A ``NaN`` or infinite value in the rows was refused by every native reader,
but named as ``non-finite feature at sample 1, index 0`` where the Qiskit path
(``qml.train``/``qml.predict``, C-8) says ``x_train[1][0] is NaN; every feature
must be a finite number``. Every native reader of rows now names it the
Qiskit way, with the argument (``x``, ``x1``, ``x2``), its 0-based position
and its value: the first in row-major order, ``x[c]`` for the one sample of
``circuit``, and a label of ``qml.Dataset(x, y)`` as ``fit``'s ``y`` already
was. Only the message is shared: each reader keeps its exception. Every
refusal happens before a backend exists.
"""

import math

import numpy as np
import polypus
import pytest
from polypus import qml
from qml_native_helpers import make_model

# Two qubits, angle-encoded: two features per row.
ROWS = [[0.3, 1.2], [0.5, 0.1]]
LABELS = [1.0, -1.0]

# Each non-finite value and how Rust's `f64` `Display` shows it.
NON_FINITE = pytest.mark.parametrize(
    ("value", "shown"),
    [(math.nan, "NaN"), (math.inf, "inf"), (-math.inf, "-inf")],
    ids=["nan", "inf", "-inf"],
)

# A list, and a NumPy float64 array (whose values skip the per-value check of
# a complex value: the fast path of the reader).
CONTAINERS = {
    "list": lambda values: values,
    "float64": lambda values: np.array(values, dtype=np.float64),
}
CONTAINER = pytest.mark.parametrize("container", sorted(CONTAINERS))


def _model():
    return make_model(num_qubits=2)


def _params(model):
    return [0.1 + 0.2 * i for i in range(model.num_params)]


def _feature(position, shown):
    return f"{position} is {shown}; every feature must be a finite number"


def _refused(call, error, message):
    """`call()` raises exactly `error` (not a subclass) with exactly `message`."""
    with pytest.raises(ValueError) as raised:
        call()
    assert type(raised.value) is error, type(raised.value)
    assert str(raised.value) == message


# ─────────────────────────────────────────────────────────────────────────────
# x: every entry point that reads rows
# ─────────────────────────────────────────────────────────────────────────────


def _row_calls():
    """Every native entry point that reads rows, as `(argument, exception,
    call(x))`."""
    model = _model()
    params = _params(model)
    trained = model.bind(params)
    encoder = qml.Encoder(2).angle_encoder("ry")
    cotangent = np.ones((len(ROWS), model.num_observables))
    config = polypus.ConfigurationError
    return {
        "expval": ("x", config, lambda x: qml.expval(model, x, params, exact=True)),
        "jacobian": ("x", config, lambda x: qml.jacobian(model, x, params, exact=True)),
        "vjp": (
            "x",
            config,
            lambda x: qml.vjp(model, x, params, cotangent, exact=True),
        ),
        "fit": (
            "x",
            config,
            lambda x: model.fit(
                x,
                LABELS,
                method=polypus.Adam(max_iters=1),
                loss="hinge",
                exact=True,
                seed=1,
            ),
        ),
        "predict": ("x", config, lambda x: trained.predict(x, exact=True)),
        "run": ("x", config, lambda x: trained.run(x, exact=True)),
        # A plain `ValueError`, as the other checks of `Dataset` raise.
        "Dataset": ("x", ValueError, lambda x: qml.Dataset(x)),
        # No `x1: ` prefix here, unlike the other checks of the rows.
        "kernel_matrix-x1": (
            "x1",
            config,
            lambda x: qml.kernel_matrix(encoder, x, exact=True),
        ),
        "kernel_matrix-x2": (
            "x2",
            config,
            lambda x: qml.kernel_matrix(encoder, ROWS, x, exact=True),
        ),
    }


ROW_CALLS = pytest.mark.parametrize("entry", sorted(_row_calls()))


class TestNonFiniteRows:
    @ROW_CALLS
    @NON_FINITE
    @CONTAINER
    def test_named_by_its_row_and_column_with_its_value(
        self, entry, value, shown, container
    ):
        name, error, call = _row_calls()[entry]
        x = CONTAINERS[container]([[0.3, 1.2], [value, 0.1]])
        _refused(lambda: call(x), error, _feature(f"{name}[1][0]", shown))

    @ROW_CALLS
    @CONTAINER
    def test_only_the_first_in_row_major_order_is_named(self, entry, container):
        name, error, call = _row_calls()[entry]
        x = CONTAINERS[container]([[0.3, math.nan], [math.inf, 0.1]])
        _refused(lambda: call(x), error, _feature(f"{name}[0][1]", "NaN"))


# ─────────────────────────────────────────────────────────────────────────────
# x: one sample, for circuit
# ─────────────────────────────────────────────────────────────────────────────


def _circuit_calls():
    model = _model()
    params = _params(model)
    trained = model.bind(params)
    return {
        "Model.circuit": lambda x: model.circuit(x),
        "Model.circuit-params": lambda x: model.circuit(x, params),
        "TrainedModel.circuit": lambda x: trained.circuit(x),
    }


class TestNonFiniteSample:
    @pytest.mark.parametrize("entry", sorted(_circuit_calls()))
    @NON_FINITE
    @CONTAINER
    def test_named_by_its_index_with_its_value(self, entry, value, shown, container):
        # One sample: its position in `x`, with no row; a plain `ValueError`,
        # as `circuit` raises for every check of `x`.
        x = CONTAINERS[container]([0.3, value])
        _refused(
            lambda: _circuit_calls()[entry](x), ValueError, _feature("x[1]", shown)
        )


# ─────────────────────────────────────────────────────────────────────────────
# y: qml.Dataset, and fit's as before
# ─────────────────────────────────────────────────────────────────────────────


class TestNonFiniteLabels:
    @NON_FINITE
    @CONTAINER
    def test_dataset(self, value, shown, container):
        y = CONTAINERS[container]([1.0, value])
        _refused(
            lambda: qml.Dataset(ROWS, y),
            ValueError,
            f"y[1] is {shown}; labels must be finite numbers",
        )

    def test_fit_is_named_as_before(self):
        # C-8's label check, which `fit`'s `y` goes through: the text
        # `qml.Dataset` now shares, as a `polypus.ConfigurationError`.
        _refused(
            lambda: _model().fit(
                ROWS,
                [1.0, math.nan],
                method=polypus.Adam(max_iters=1),
                loss="hinge",
                exact=True,
                seed=1,
            ),
            polypus.ConfigurationError,
            "y[1] is NaN; labels must be finite numbers",
        )

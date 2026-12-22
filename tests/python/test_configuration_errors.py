"""Configuration errors are raised before any backend exists (issue #418).

With ``infrastructure="cunqa"``, creating the backend runs ``qraise``, which
requests a SLURM allocation. ``train`` and ``qml.train`` therefore check every
argument, the optimizer and the observable included, before they create it:
against ``fake_cunqa.FakeCunqa`` an invalid configuration fails with no CUNQA
call at all.

Every such check raises ``polypus.ConfigurationError``, a ``PolypusError`` that
is also a ``ValueError``.
"""

import functools
import re

import pytest

pytest.importorskip("qiskit_aer")

import polypus  # noqa: E402
from fake_cunqa import FakeCunqa  # noqa: E402
from qiskit import QuantumCircuit  # noqa: E402
from qiskit.circuit import Parameter  # noqa: E402


def _execution_defaults(kwargs):
    """The execution arguments of a valid call on CUNQA, each one overridable
    by a keyword argument."""
    kwargs.setdefault("infrastructure", "cunqa")
    kwargs.setdefault("shots", 16)
    kwargs.setdefault("n_qpus", 1)
    kwargs.setdefault("nodes", 1)
    kwargs.setdefault("cores_per_qpu", 1)
    kwargs.setdefault("seed", 3)
    return kwargs


def _train(**kwargs):
    kwargs.setdefault("method", polypus.DE(generations=1, population_size=4))
    kwargs.setdefault("expectation_function", lambda bits: float(bits == "1"))
    kwargs.setdefault("dimensions", 1)
    kwargs.setdefault("id", "config_check")
    return polypus.train(
        polypus.Circuit(1).ry(0, polypus.Param(0)).measure_all(),
        **_execution_defaults(kwargs),
    )


def _qml_circuits():
    feature_map = QuantumCircuit(1)
    feature_map.ry(Parameter("x"), 0)
    ansatz = QuantumCircuit(1)
    ansatz.ry(Parameter("w"), 0)
    return feature_map, ansatz


def _qml_train(**kwargs):
    kwargs.setdefault("method", polypus.DE(generations=1, population_size=4))
    kwargs.setdefault("expectation_function", lambda bits: float(bits == "1"))
    kwargs.setdefault("dimensions", 1)
    kwargs.setdefault("id", "config_check")
    return polypus.qml.train(
        *_qml_circuits(), [[0.1], [0.2]], **_execution_defaults(kwargs)
    )


def _run(**kwargs):
    return polypus.run_quantum_circuit(
        polypus.Circuit(1).h(0).measure_all(), **_execution_defaults(kwargs)
    )


def _predict(**kwargs):
    kwargs.setdefault("params", [0.3])
    return polypus.qml.predict(
        *_qml_circuits(), [[0.1], [0.2]], **_execution_defaults(kwargs)
    )


ENTRY_POINTS = {"train": _train, "qml.train": _qml_train}

# The Qiskit entry points, each a valid call on CUNQA unless its keyword
# arguments say otherwise (#672).
QISKIT_ENTRY_POINTS = {
    "run_quantum_circuit": _run,
    "train": _train,
    "qml.train": _qml_train,
    "qml.predict": _predict,
}


@pytest.mark.parametrize("entry_point", sorted(ENTRY_POINTS))
class TestNoAllocationForAnInvalidConfiguration:
    def test_a_population_too_small_requests_nothing(self, monkeypatch, entry_point):
        fake = FakeCunqa().install(monkeypatch)
        with pytest.raises(polypus.ConfigurationError, match="population_size"):
            ENTRY_POINTS[entry_point](method=polypus.DE(population_size=3))
        assert fake.calls == []

    @pytest.mark.parametrize(
        ("method", "match"),
        [
            pytest.param(
                lambda: polypus.PSO(bounds=(-1.7e308, 1.7e308)),
                "upper - lower must be finite",
                id="pso-width",
            ),
            pytest.param(
                lambda: polypus.Adam(bounds=(-1.7e308, 1.7e308)),
                "upper - lower must be finite",
                id="adam-width",
            ),
            pytest.param(
                lambda: polypus.QNG(lambda theta, a: 1.0, bounds=(-1.7e308, 1.7e308)),
                "upper - lower must be finite",
                id="qng-width",
            ),
            pytest.param(
                lambda: polypus.PSO(bounds=(0.0, 1e-323)),
                re.escape("(upper - lower) * 0.1 must be > 0"),
                id="pso-velocity",
            ),
        ],
    )
    def test_bounds_that_cannot_be_sampled_request_nothing(
        self, monkeypatch, entry_point, method, match
    ):
        # Finite and ordered, but the width overflows or, for PSO, a tenth of
        # it rounds to 0: the sampler used to panic once the backend existed
        # (#736).
        fake = FakeCunqa().install(monkeypatch)
        with pytest.raises(polypus.ConfigurationError, match=match):
            ENTRY_POINTS[entry_point](method=method())
        assert fake.calls == []

    def test_an_invalid_observable_requests_nothing(self, monkeypatch, entry_point):
        fake = FakeCunqa().install(monkeypatch)
        with pytest.raises(TypeError, match="expectation_function"):
            ENTRY_POINTS[entry_point](expectation_function=42)
        assert fake.calls == []

    def test_a_valid_configuration_reaches_cunqa(self, monkeypatch, entry_point):
        # The two tests above would pass if CUNQA were never reached at all.
        fake = FakeCunqa().install(monkeypatch)
        ENTRY_POINTS[entry_point]()
        assert fake.names()[0] == "qraise"


class TestConfigurationErrorClass:
    def test_is_a_polypus_error_and_a_value_error(self):
        assert issubclass(polypus.ConfigurationError, polypus.PolypusError)
        assert issubclass(polypus.ConfigurationError, ValueError)
        assert polypus.ConfigurationError.__module__ == "polypus"

    @pytest.mark.parametrize(
        "call",
        [
            pytest.param(
                lambda: _train(method=polypus.DE(population_size=3)), id="optimizer"
            ),
            pytest.param(lambda: _train(infrastructure="nowhere"), id="infrastructure"),
            pytest.param(lambda: _train(walltime="1-00:00:00"), id="walltime"),
            pytest.param(lambda: polypus.DE(strategy="best1bin"), id="de-strategy"),
            pytest.param(lambda: polypus.Adam(rule="sgd"), id="adam-rule"),
            # An optimizer's integer out of its type, passed or set (#681).
            pytest.param(lambda: polypus.DE(generations=-1), id="de-generations"),
            pytest.param(
                lambda: setattr(polypus.Adam(), "max_iters", 2**32),
                id="adam-max_iters-set",
            ),
            pytest.param(
                lambda: polypus.run_quantum_circuit(
                    polypus.Circuit(1).h(0).measure_all(),
                    shots=0,
                    infrastructure="local",
                ),
                id="shots",
            ),
            pytest.param(
                lambda: _qml_train(infrastructure="local", backend="polypus"),
                id="qml-native-backend",
            ),
        ],
    )
    def test_configuration_checks_raise_it(self, monkeypatch, call):
        # `_train` defaults to CUNQA: a check that regressed past the backend
        # must reach the fake, never a real qraise.
        fake = FakeCunqa().install(monkeypatch)
        with pytest.raises(polypus.ConfigurationError):
            call()
        assert fake.calls == []


class TestQmlTrainRejectsQmio:
    def test_like_qml_predict(self):
        # The QML model is a Qiskit circuit, which QMIO cannot serialize.
        with pytest.raises(
            polypus.ConfigurationError, match="cannot serialize the Qiskit circuits"
        ):
            _qml_train(infrastructure="qmio")


# ── The native QML API (`Model.fit`, `TrainedModel.predict`/`run`) ──────────

_UNSET = object()


def _fit(x=_UNSET, y=_UNSET, **kwargs):
    from qml_native_helpers import X, Y, make_model

    kwargs.setdefault("method", polypus.DE(generations=1, population_size=4))
    kwargs.setdefault("loss", "hinge")
    kwargs.setdefault("infrastructure", "cunqa")
    kwargs.setdefault("shots", 16)
    kwargs.setdefault("nodes", 1)
    kwargs.setdefault("cores_per_qpu", 1)
    kwargs.setdefault("seed", 3)
    return make_model().fit(
        X if x is _UNSET else x,
        Y if y is _UNSET else y,
        id="config_check",
        **kwargs,
    )


def _trained():
    from qml_native_helpers import make_model

    model = make_model()
    return model.bind([0.1] * model.num_params)


def _infer(entry_point, x=_UNSET, **kwargs):
    from qml_native_helpers import X

    kwargs.setdefault("infrastructure", "cunqa")
    kwargs.setdefault("shots", 16)
    kwargs.setdefault("nodes", 1)
    kwargs.setdefault("cores_per_qpu", 1)
    return getattr(_trained(), entry_point)(X if x is _UNSET else x, **kwargs)


def _primitive(
    entry_point, x=_UNSET, params=_UNSET, model=None, cotangent=_UNSET, **kwargs
):
    """`qml.<entry_point>` on CUNQA; `qml.vjp` gets a cotangent of ones of the
    right shape unless one is given."""
    from qml_native_helpers import X, make_model

    model = model or make_model()
    x = X if x is _UNSET else x
    kwargs.setdefault("infrastructure", "cunqa")
    kwargs.setdefault("shots", 16)
    kwargs.setdefault("nodes", 1)
    kwargs.setdefault("cores_per_qpu", 1)
    args = [model, x, [0.1] * model.num_params if params is _UNSET else params]
    if entry_point == "vjp":
        if cotangent is _UNSET:
            cotangent = [[1.0] * model.num_observables for _ in range(len(x))]
        args.append(cotangent)
    return getattr(polypus.qml, entry_point)(*args, **kwargs)


def _kernel(x1=_UNSET, x2=None, encoder=None, **kwargs):
    from qml_native_helpers import X

    kwargs.setdefault("infrastructure", "cunqa")
    kwargs.setdefault("shots", 16)
    kwargs.setdefault("nodes", 1)
    kwargs.setdefault("cores_per_qpu", 1)
    return polypus.qml.kernel_matrix(
        encoder or polypus.qml.Encoder(1).angle_encoder("ry"),
        X if x1 is _UNSET else x1,
        x2,
        **kwargs,
    )


def _amplitude_model():
    from qml_native_helpers import make_model

    return make_model(encoder=polypus.qml.Encoder(1).amplitude_encoder())


# Every native entry point that takes the execution integers, each a valid call
# on CUNQA unless its keyword arguments say otherwise.
NATIVE_ENTRY_POINTS = {
    "fit": _fit,
    "predict": functools.partial(_infer, "predict"),
    "run": functools.partial(_infer, "run"),
    "expval": functools.partial(_primitive, "expval"),
    "jacobian": functools.partial(_primitive, "jacobian"),
    "vjp": functools.partial(_primitive, "vjp"),
    "kernel_matrix": _kernel,
}

# The execution integers and a value each of their types cannot hold, on
# either side: `shots`, `n_qpus`, `nodes`, `cores_per_qpu` are `u32`, `seed` a
# `u64`.
OUT_OF_RANGE = [
    *[
        (argument, value)
        for argument in ("shots", "n_qpus", "nodes", "cores_per_qpu")
        for value in (-1, 2**32)
    ],
    ("seed", -1),
    ("seed", 2**64),
]


class TestNativeQmlChecksRaiseIt:
    """The native API's own checks raise `ConfigurationError` too, before any
    backend exists. The builders (`Encoder`, `Ansatz`, `Readout`, `Dataset`,
    `qml.load`) keep a plain `ValueError`, as `polypus.Circuit`'s do."""

    @pytest.mark.parametrize(
        ("call", "match"),
        [
            pytest.param(lambda: _fit(loss="l2"), "unknown loss", id="unknown-loss"),
            pytest.param(
                lambda: _fit(y=None), "needs labels", id="loss-without-labels"
            ),
            pytest.param(
                lambda: _fit(loss=None), "needs a loss", id="labels-without-loss"
            ),
            pytest.param(
                lambda: _fit(loss="expectation"),
                "does not use labels",
                id="expectation-with-labels",
            ),
            pytest.param(
                lambda: _fit(x=polypus.qml.Dataset([[0.1], [2.9]], [1, -1]), y=[1, -1]),
                "carries its own labels",
                id="dataset-and-y",
            ),
            pytest.param(lambda: _fit(batch_size=6), "batch_size", id="batch-size"),
            pytest.param(
                lambda: _fit(batch_size=-1), "batch_size", id="batch-size-negative"
            ),
            pytest.param(
                lambda: _fit(batch_size=2**70),
                "batch_size",
                id="batch-size-beyond-usize",
            ),
            pytest.param(lambda: _fit(exact=True), "exact=True", id="fit-exact"),
            pytest.param(
                lambda: _fit(x=[[0.1, 0.2], [2.9, 2.8]], y=[1, -1]),
                None,
                id="fit-too-many-features",
            ),
            pytest.param(
                lambda: _fit(x=[[0.1], [2.9, 2.8]], y=[1, -1]),
                None,
                id="fit-ragged-rows",
            ),
            pytest.param(
                lambda: _fit(method=polypus.Rotosolve()),
                "polypus.Rotosolve",
                id="rotosolve",
            ),
            pytest.param(
                lambda: _fit(initial_point=[0.1]),
                "invalid initial_point",
                id="fit-initial-point",
            ),
            pytest.param(
                lambda: _fit(final_shots=0), "final_shots", id="fit-final-shots"
            ),
            pytest.param(
                lambda: _fit(infrastructure="local", exact=True, final_shots=4096),
                "final_shots does not apply with exact=True",
                id="fit-final-shots-exact",
            ),
            pytest.param(
                lambda: _infer("predict", exact=True), "exact=True", id="predict-exact"
            ),
            pytest.param(
                lambda: _infer("predict", x=[[0.1, 0.2]]),
                None,
                id="predict-too-many-features",
            ),
            pytest.param(
                lambda: _infer("run", infrastructure="qmio", seed=1),
                "seed is not supported",
                id="run-seed-on-qmio",
            ),
            *[
                case
                for entry in ("expval", "jacobian", "vjp")
                for case in (
                    pytest.param(
                        lambda entry=entry: _primitive(entry, exact=True),
                        "exact=True",
                        id=f"{entry}-exact",
                    ),
                    pytest.param(
                        lambda entry=entry: _primitive(entry, x=[[0.1, 0.2]]),
                        None,
                        id=f"{entry}-too-many-features",
                    ),
                    pytest.param(
                        lambda entry=entry: _primitive(entry, params=[0.1]),
                        "params has 1 values",
                        id=f"{entry}-params-count",
                    ),
                    pytest.param(
                        lambda entry=entry: _primitive(
                            entry, params=[0.1, float("nan")]
                        ),
                        r"params\[1\]",
                        id=f"{entry}-params-not-finite",
                    ),
                    pytest.param(
                        lambda entry=entry: _primitive(
                            entry, infrastructure="qmio", seed=1
                        ),
                        "seed is not supported",
                        id=f"{entry}-seed-on-qmio",
                    ),
                )
            ],
            *[
                case
                for entry in ("jacobian", "vjp")
                for case in (
                    pytest.param(
                        lambda entry=entry: _primitive(entry, wrt="theta"),
                        "unknown wrt",
                        id=f"{entry}-wrt",
                    ),
                    pytest.param(
                        lambda entry=entry: _primitive(
                            entry, model=_amplitude_model(), wrt="inputs"
                        ),
                        "amplitude encoder",
                        id=f"{entry}-amplitude-inputs",
                    ),
                )
            ],
            pytest.param(
                lambda: _primitive("vjp", cotangent=[[1.0]] * 5),
                r"shape \(rows, observables\) = \(6, 1\), got \(5, 1\)",
                id="vjp-cotangent-rows",
            ),
            pytest.param(
                lambda: _primitive("vjp", cotangent=[[1.0, 1.0]] * 6),
                r"= \(6, 1\), got \(6, 2\)",
                id="vjp-cotangent-observables",
            ),
            pytest.param(
                lambda: _primitive("vjp", cotangent=[1.0] * 6),
                r"= \(6, 1\), got \(6,\)",
                id="vjp-cotangent-1d",
            ),
            pytest.param(
                lambda: _primitive("vjp", cotangent=[[1.0]] * 5 + [[1.0, 2.0]]),
                r"\(rows, observables\) = \(6, 1\)",
                id="vjp-cotangent-ragged",
            ),
            pytest.param(lambda: _kernel(shots=0), "shots", id="kernel-shots"),
            pytest.param(lambda: _kernel(exact=True), "exact=True", id="kernel-exact"),
            pytest.param(
                lambda: _kernel(x1=[]), "x1: dataset is empty", id="kernel-x1"
            ),
            pytest.param(
                lambda: _kernel(x1=[[0.1, 0.2]]),
                "x1: layer needs 2 active qubit",
                id="kernel-too-many-features",
            ),
            pytest.param(
                lambda: _kernel(
                    x1=[[0.0, 0.0]],
                    encoder=polypus.qml.Encoder(1).amplitude_encoder(),
                ),
                "x1: amplitude encoding",
                id="kernel-zero-sample",
            ),
            pytest.param(
                lambda: _kernel(x2=[[0.1], [0.2, 0.3]]),
                "x2: ragged",
                id="kernel-x2-ragged",
            ),
            pytest.param(
                lambda: _kernel(
                    x1=[[0.1, 0.2]],
                    x2=[[0.1]],
                    encoder=polypus.qml.Encoder(2).angle_encoder("ry"),
                ),
                "x2 has 1 feature",
                id="kernel-x2-width",
            ),
            pytest.param(
                lambda: _kernel(infrastructure="qmio", seed=1),
                "seed is not supported",
                id="kernel-seed-on-qmio",
            ),
        ],
    )
    def test_before_any_cunqa_call(self, monkeypatch, call, match):
        fake = FakeCunqa().install(monkeypatch)
        with pytest.raises(polypus.ConfigurationError, match=match):
            call()
        assert fake.calls == []

    @pytest.mark.parametrize("entry", list(NATIVE_ENTRY_POINTS))
    @pytest.mark.parametrize(("argument", "value"), OUT_OF_RANGE)
    def test_an_execution_integer_out_of_range_before_any_cunqa_call(
        self, monkeypatch, entry, argument, value
    ):
        # A negative or oversized `shots`, `n_qpus`, `nodes`, `cores_per_qpu`
        # or `seed` is refused by name and value (#607), never with PyO3's
        # `OverflowError`, which is not a `ValueError`.
        fake = FakeCunqa().install(monkeypatch)
        with pytest.raises(
            polypus.ConfigurationError, match=rf"^{argument} must be .*, got {value}$"
        ):
            NATIVE_ENTRY_POINTS[entry](**{argument: value})
        assert fake.calls == []

    @pytest.mark.parametrize("entry", list(NATIVE_ENTRY_POINTS))
    @pytest.mark.parametrize("argument", ["nodes", "cores_per_qpu"])
    @pytest.mark.parametrize("value", [-1, 2**32])
    def test_nodes_and_cores_out_of_range_are_refused_off_cunqa_too(
        self, entry, argument, value
    ):
        # `0` is refused on CUNQA only, but no infrastructure takes a value its
        # type cannot hold.
        with pytest.raises(
            polypus.ConfigurationError, match=rf"^{argument} must be .*, got {value}$"
        ):
            NATIVE_ENTRY_POINTS[entry](infrastructure="local", **{argument: value})

    def test_a_valid_native_configuration_reaches_cunqa(self, monkeypatch):
        # The checks above would pass if CUNQA were never reached at all.
        fake = FakeCunqa().install(monkeypatch)
        _fit()
        assert fake.names()[0] == "qraise"
        fake = FakeCunqa().install(monkeypatch)
        _infer("predict")
        assert fake.names()[0] == "qraise"
        for entry in ("expval", "jacobian", "vjp"):
            fake = FakeCunqa().install(monkeypatch)
            _primitive(entry)
            assert fake.names()[0] == "qraise"
        fake = FakeCunqa().install(monkeypatch)
        _kernel()
        assert fake.names()[0] == "qraise"

    @pytest.mark.parametrize(
        ("earlier", "later", "match"),
        [
            # The cotangent comes after `params`...
            ({"params": [0.1]}, {"cotangent": [[1.0]]}, "params has 1 values"),
            # ...and after the rows, whose count it is checked against...
            ({"x": [[0.1, 0.2]] * 6}, {"cotangent": [[1.0]]}, None),
            # ...and before the model and rows against `wrt`...
            (
                {"cotangent": [[1.0]]},
                {"model": _amplitude_model(), "wrt": "inputs"},
                "cotangent must have shape",
            ),
            # ...and before a seed on qmio.
            (
                {"cotangent": [[1.0]]},
                {"infrastructure": "qmio", "seed": 1},
                "cotangent must have shape",
            ),
            # The execution arguments come before it.
            ({"exact": True}, {"cotangent": [[1.0]]}, "exact=True"),
        ],
    )
    def test_vjp_checks_the_cotangent_right_after_params(
        self, monkeypatch, earlier, later, match
    ):
        fake = FakeCunqa().install(monkeypatch)
        with pytest.raises(polypus.ConfigurationError, match=match) as raised:
            _primitive("vjp", **{**later, **earlier})
        if match is None:
            assert "cotangent" not in str(raised.value)
        assert fake.calls == []

    def test_vjp_reads_the_cotangent_values_as_x_before_any_cunqa_call(
        self, monkeypatch
    ):
        # A value that is not a real number is the `TypeError` `x` raises for
        # one (DBFerPra's review of #577), still before any backend exists; a
        # complex one too, whatever holds it (#602).
        import numpy as np

        fake = FakeCunqa().install(monkeypatch)
        for bad in (
            [["a"]] * 6,
            [[None]] * 6,
            [[1.0 + 2.0j]] * 6,
            np.ones((6, 1), dtype=complex),
        ):
            with pytest.raises(TypeError, match="cotangent must hold real numbers"):
                _primitive("vjp", cotangent=bad)
        # In an object array, read value by value: the message names the value.
        complex_scalars = np.ones((6, 1), dtype=object)
        complex_scalars[3, 0] = np.complex128(1)
        with pytest.raises(TypeError, match=r"cotangent\[3\]\[0\] is .+, a complex"):
            _primitive("vjp", cotangent=complex_scalars)
        assert fake.calls == []

    def test_vjp_takes_the_model_type_error_first(self, monkeypatch):
        fake = FakeCunqa().install(monkeypatch)
        with pytest.raises(TypeError, match="qml.vjp takes a polypus.qml.Model"):
            polypus.qml.vjp("model", [[0.1]], [0.1], [["a"]], wrt="theta")
        assert fake.calls == []

    @pytest.mark.parametrize("entry", ["expval", "jacobian", "vjp"])
    def test_a_primitive_runs_every_block_on_one_allocation(self, monkeypatch, entry):
        # Enough rows for several blocks on this host (2 × cores rows each):
        # still one `qraise`, every circuit on that family, and one `qdrop`.
        import os

        fake = FakeCunqa().install(monkeypatch)
        rows = [[0.1 * (i % 30)] for i in range(6 * len(os.sched_getaffinity(0)) + 1)]
        # `qml.vjp`'s parameter product sums the rows: its input one has one each.
        wrt = {"wrt": "inputs"} if entry == "vjp" else {}
        values = _primitive(entry, x=rows, **wrt)
        assert len(values) == len(rows)
        names = fake.names()
        assert names.count("qraise") == 1 and names[0] == "qraise", names
        assert names.count("qdrop") == 1 and names[-1] == "qdrop", names

    def test_a_kernel_runs_every_block_on_one_allocation(self, monkeypatch):
        # More pairs than one block holds on this host (2 × cores pairs each):
        # one `qraise`, the N(N+1)/2 circuits on that family, one `qdrop`.
        import os

        fake = FakeCunqa().install(monkeypatch)
        n = 2 * len(os.sched_getaffinity(0)) + 3
        rows = [[0.1 * (i % 30)] for i in range(n)]
        k = _kernel(x1=rows)
        assert k.shape == (n, n)
        assert len(fake.runs) == n * (n + 1) // 2
        names = fake.names()
        assert names.count("qraise") == 1 and names[0] == "qraise", names
        assert names.count("qdrop") == 1 and names[-1] == "qdrop", names


class TestQiskitExecutionIntegers:
    """The execution integers of the Qiskit entry points follow the native
    API's rule (#672, contract C-11): a negative or oversized one is a
    `polypus.ConfigurationError` naming it, before any CUNQA call, never
    PyO3's `OverflowError`, which is not a `ValueError`."""

    @pytest.mark.parametrize("entry", list(QISKIT_ENTRY_POINTS))
    @pytest.mark.parametrize(("argument", "value"), OUT_OF_RANGE)
    def test_an_execution_integer_out_of_range_before_any_cunqa_call(
        self, monkeypatch, entry, argument, value
    ):
        fake = FakeCunqa().install(monkeypatch)
        with pytest.raises(
            polypus.ConfigurationError, match=rf"^{argument} must be .*, got {value}$"
        ):
            QISKIT_ENTRY_POINTS[entry](**{argument: value})
        assert fake.calls == []

    @pytest.mark.parametrize("entry", list(QISKIT_ENTRY_POINTS))
    @pytest.mark.parametrize(
        ("argument", "value", "message"),
        [
            ("shots", -1, "shots must be >= 1, got -1"),
            ("shots", 2**32, "shots must be at most 4294967295, got 4294967296"),
            ("n_qpus", -1, "n_qpus must be >= 1, got -1"),
            ("n_qpus", 2**32, "n_qpus must be at most 4294967295, got 4294967296"),
            (
                "nodes",
                -1,
                "nodes must be >= 1 for the 'cunqa' infrastructure, got -1",
            ),
            ("nodes", 2**32, "nodes must be at most 4294967295, got 4294967296"),
            (
                "cores_per_qpu",
                -1,
                "cores_per_qpu must be >= 1 for the 'cunqa' infrastructure, got -1",
            ),
            (
                "cores_per_qpu",
                2**32,
                "cores_per_qpu must be at most 4294967295, got 4294967296",
            ),
            ("seed", -1, "seed must be an integer >= 0 or None, got -1"),
            (
                "seed",
                2**64,
                "seed must be at most 18446744073709551615, got 18446744073709551616",
            ),
        ],
    )
    def test_the_messages_are_the_native_apis(
        self, monkeypatch, entry, argument, value, message
    ):
        fake = FakeCunqa().install(monkeypatch)
        with pytest.raises(polypus.ConfigurationError) as raised:
            QISKIT_ENTRY_POINTS[entry](**{argument: value})
        assert str(raised.value) == message
        assert fake.calls == []

    @pytest.mark.parametrize("entry", ["train", "qml.train"])
    @pytest.mark.parametrize(
        ("value", "message"),
        [
            (-1, "dimensions must be an integer >= 0, got -1"),
            (2**32, "dimensions must be at most 4294967295, got 4294967296"),
        ],
    )
    def test_dimensions_out_of_range_before_any_cunqa_call(
        self, monkeypatch, entry, value, message
    ):
        fake = FakeCunqa().install(monkeypatch)
        with pytest.raises(polypus.ConfigurationError) as raised:
            QISKIT_ENTRY_POINTS[entry](dimensions=value)
        assert str(raised.value) == message
        assert fake.calls == []

    @pytest.mark.parametrize("entry", list(QISKIT_ENTRY_POINTS))
    @pytest.mark.parametrize("argument", ["nodes", "cores_per_qpu"])
    @pytest.mark.parametrize("value", [-1, 2**32])
    def test_nodes_and_cores_out_of_range_are_refused_off_cunqa_too(
        self, entry, argument, value
    ):
        # `0` is refused on CUNQA only, but no infrastructure takes a value its
        # type cannot hold; a negative one has its type's bound off CUNQA.
        with pytest.raises(
            polypus.ConfigurationError, match=rf"^{argument} must be .*, got {value}$"
        ) as raised:
            QISKIT_ENTRY_POINTS[entry](infrastructure="local", **{argument: value})
        if value == -1:
            assert str(raised.value) == f"{argument} must be an integer >= 0, got -1"

    @pytest.mark.parametrize("entry", list(QISKIT_ENTRY_POINTS))
    def test_a_valid_configuration_reaches_cunqa(self, monkeypatch, entry):
        # The checks above would pass if CUNQA were never reached at all.
        fake = FakeCunqa().install(monkeypatch)
        QISKIT_ENTRY_POINTS[entry]()
        assert fake.names()[0] == "qraise"

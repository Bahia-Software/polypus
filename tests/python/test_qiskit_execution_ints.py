"""The execution integers of the Qiskit entry points (#672, contract C-11).

`shots`, `n_qpus`, `nodes` and `cores_per_qpu` (unsigned 32-bit) and `seed`
(unsigned 64-bit) of `run_quantum_circuit`, `train`, `qml.train` and
`qml.predict`, and `dimensions` (unsigned 32-bit) of `train` and `qml.train`,
follow the rule of the native QML API (#607): a `bool` or another type is a
`TypeError` and an object with `__index__` (a NumPy integer) is the integer it
returns, all before any CUNQA call. Each out-of-range value is checked at its
place in the order of the checks, which this file pins; the refusals
themselves are in `test_configuration_errors.py`.

Some cases here pass on the code before #672 too and are guards, not
discriminating tests: a `float`, a `str` or a complex was already a
`TypeError`, `None` was already taken where it is, and the largest value of
each type already passed PyO3's conversion. Each says so.
"""

import inspect

import pytest

pytest.importorskip("qiskit_aer")

import numpy as np  # noqa: E402
import polypus  # noqa: E402
from fake_cunqa import FakeCunqa  # noqa: E402
from test_configuration_errors import (  # noqa: E402
    QISKIT_ENTRY_POINTS,
    _predict,
    _qml_circuits,
    _qml_train,
    _run,
)

INTEGERS = ["shots", "n_qpus", "nodes", "cores_per_qpu", "seed"]

# Each entry point with every integer it takes.
ARGUMENTS = [
    (entry, argument)
    for entry in QISKIT_ENTRY_POINTS
    for argument in INTEGERS
    + (["dimensions"] if entry in ("train", "qml.train") else [])
]
ARGUMENT_IDS = [f"{entry}-{argument}" for entry, argument in ARGUMENTS]

# Python's bools and NumPy's: `numpy.bool_` is not a Python `bool`. With a
# recent NumPy its `__index__` already raises `TypeError`, so only the message
# tells the new check apart for it.
BOOLS = [True, False, np.True_, np.False_]
BOOL_IDS = ["True", "False", "np.True_", "np.False_"]


class TestTypes:
    @pytest.mark.parametrize(("entry", "argument"), ARGUMENTS, ids=ARGUMENT_IDS)
    @pytest.mark.parametrize("value", BOOLS, ids=BOOL_IDS)
    def test_a_bool_is_a_type_error_before_any_cunqa_call(
        self, monkeypatch, entry, argument, value
    ):
        # Python makes a `bool` an `int`, but `True` is not one shot. No `$`:
        # on Python 3.11 and later PyO3 adds a note naming the argument.
        fake = FakeCunqa().install(monkeypatch)
        with pytest.raises(
            TypeError, match=rf"^expected an integer, got a bool \({value}\)"
        ):
            QISKIT_ENTRY_POINTS[entry](**{argument: value})
        assert fake.calls == []

    @pytest.mark.parametrize(("entry", "argument"), ARGUMENTS, ids=ARGUMENT_IDS)
    @pytest.mark.parametrize("value", [16.0, "16", 16j])
    def test_another_type_is_a_type_error_before_any_cunqa_call(
        self, monkeypatch, entry, argument, value
    ):
        # Guard: already a `TypeError` before #672.
        fake = FakeCunqa().install(monkeypatch)
        with pytest.raises(TypeError):
            QISKIT_ENTRY_POINTS[entry](**{argument: value})
        assert fake.calls == []

    @pytest.mark.parametrize(
        ("entry", "argument"),
        [(entry, argument) for entry in QISKIT_ENTRY_POINTS for argument in ["shots"]],
    )
    def test_none_is_a_type_error_where_the_argument_does_not_take_it(
        self, monkeypatch, entry, argument
    ):
        fake = FakeCunqa().install(monkeypatch)
        with pytest.raises(TypeError):
            QISKIT_ENTRY_POINTS[entry](**{argument: None})
        assert fake.calls == []


class TestNone:
    """Guards: `None` keeps meaning "not given" where it did."""

    @pytest.mark.parametrize("entry", sorted(QISKIT_ENTRY_POINTS))
    def test_none_allocation_reaches_cunqa_as_the_defaults(self, monkeypatch, entry):
        fake = FakeCunqa().install(monkeypatch)
        QISKIT_ENTRY_POINTS[entry](nodes=None, cores_per_qpu=None, seed=None)
        assert fake.names()[0] == "qraise"
        qraise = fake.calls[0][1]
        assert (qraise["n_nodes"], qraise["cores_per_qpu"]) == (1, 2)

    @pytest.mark.parametrize("entry", sorted(QISKIT_ENTRY_POINTS))
    def test_none_n_qpus_raises_one_qpu(self, monkeypatch, entry):
        # `n_qpus=None` is the default since #437: one QPU without a scheduler.
        fake = FakeCunqa().install(monkeypatch)
        QISKIT_ENTRY_POINTS[entry](n_qpus=None)
        assert fake.names()[0] == "qraise"
        assert fake.calls[0][1]["n"] == 1


class TestNumpyIntegers:
    @pytest.mark.parametrize("entry", list(QISKIT_ENTRY_POINTS))
    def test_numpy_integers_reach_cunqa_as_the_integers_they_hold(
        self, monkeypatch, entry
    ):
        fake = FakeCunqa().install(monkeypatch)
        QISKIT_ENTRY_POINTS[entry](
            shots=np.int64(16),
            n_qpus=np.int32(1),
            nodes=np.uint32(1),
            cores_per_qpu=np.int64(3),
            seed=np.uint64(5),
            **({"dimensions": np.int64(1)} if entry in ("train", "qml.train") else {}),
        )
        assert fake.names()[0] == "qraise"
        qraise = fake.calls[0][1]
        assert (qraise["n"], qraise["n_nodes"], qraise["cores_per_qpu"]) == (1, 1, 3)
        assert fake.runs and {run["options"]["shots"] for run in fake.runs} == {16}

    @pytest.mark.parametrize(("entry", "argument"), ARGUMENTS, ids=ARGUMENT_IDS)
    def test_a_negative_numpy_integer_is_refused_by_its_value(
        self, monkeypatch, entry, argument
    ):
        # The integer, not its `repr` (`np.int64(-1)`).
        fake = FakeCunqa().install(monkeypatch)
        with pytest.raises(
            polypus.ConfigurationError, match=rf"^{argument} must be .*, got -1$"
        ):
            QISKIT_ENTRY_POINTS[entry](**{argument: np.int64(-1)})
        assert fake.calls == []

    @pytest.mark.parametrize("entry", list(QISKIT_ENTRY_POINTS))
    def test_an_oversized_numpy_integer_is_refused_by_its_value(
        self, monkeypatch, entry
    ):
        fake = FakeCunqa().install(monkeypatch)
        with pytest.raises(
            polypus.ConfigurationError,
            match=r"^shots must be at most 4294967295, got 18446744073709551615$",
        ):
            QISKIT_ENTRY_POINTS[entry](shots=np.uint64(2**64 - 1))
        assert fake.calls == []


class TestOrder:
    """Where each range check sits among the others (C-11)."""

    @pytest.mark.parametrize("entry", list(QISKIT_ENTRY_POINTS))
    def test_a_conflict_with_target_comes_before_a_range(self, monkeypatch, entry):
        # Given at all, even out of range, `nodes` is the conflict.
        fake = FakeCunqa().install(monkeypatch)
        with pytest.raises(
            polypus.ConfigurationError, match="target= cannot be combined with nodes"
        ):
            QISKIT_ENTRY_POINTS[entry](
                infrastructure=None,
                target=polypus.Aer(),
                nodes=-1,
                cores_per_qpu=None,
            )
        assert fake.calls == []

    @pytest.mark.parametrize("entry", list(QISKIT_ENTRY_POINTS))
    def test_shots_come_before_n_qpus_and_the_allocation(self, monkeypatch, entry):
        fake = FakeCunqa().install(monkeypatch)
        with pytest.raises(polypus.ConfigurationError, match="^shots must be"):
            QISKIT_ENTRY_POINTS[entry](
                shots=-1, n_qpus=-1, nodes=-1, cores_per_qpu=-1, walltime="soon"
            )
        assert fake.calls == []

    @pytest.mark.parametrize("entry", list(QISKIT_ENTRY_POINTS))
    def test_the_minimum_of_shots_comes_before_the_range_of_n_qpus(
        self, monkeypatch, entry
    ):
        fake = FakeCunqa().install(monkeypatch)
        with pytest.raises(
            polypus.ConfigurationError, match=r"^shots must be >= 1, got 0$"
        ):
            QISKIT_ENTRY_POINTS[entry](shots=0, n_qpus=-1)
        assert fake.calls == []

    @pytest.mark.parametrize("entry", list(QISKIT_ENTRY_POINTS))
    def test_the_minimum_of_nodes_comes_before_the_range_of_cores_on_cunqa(
        self, monkeypatch, entry
    ):
        fake = FakeCunqa().install(monkeypatch)
        with pytest.raises(
            polypus.ConfigurationError,
            match=r"^nodes must be >= 1 for the 'cunqa' infrastructure, got 0$",
        ):
            QISKIT_ENTRY_POINTS[entry](nodes=0, cores_per_qpu=-1)
        assert fake.calls == []

    @pytest.mark.parametrize("entry", list(QISKIT_ENTRY_POINTS))
    def test_nodes_and_cores_come_before_the_walltime(self, monkeypatch, entry):
        fake = FakeCunqa().install(monkeypatch)
        with pytest.raises(polypus.ConfigurationError, match="^cores_per_qpu must be"):
            QISKIT_ENTRY_POINTS[entry](cores_per_qpu=2**32, walltime="soon")
        assert fake.calls == []

    @pytest.mark.parametrize("entry", ["train", "qml.train"])
    def test_the_id_comes_before_the_seed(self, monkeypatch, entry):
        fake = FakeCunqa().install(monkeypatch)
        with pytest.raises(polypus.ConfigurationError, match="invalid character"):
            QISKIT_ENTRY_POINTS[entry](id="a b", seed=-1)
        assert fake.calls == []

    def test_run_checks_the_circuit_before_the_seed(self, monkeypatch):
        fake = FakeCunqa().install(monkeypatch)
        unbound = polypus.Circuit(1).ry(0, polypus.Param(0)).measure_all()
        with pytest.raises(polypus.ConfigurationError, match="unbound parameters"):
            polypus.run_quantum_circuit(
                unbound,
                shots=16,
                infrastructure="cunqa",
                nodes=1,
                cores_per_qpu=1,
                seed=-1,
            )
        assert fake.calls == []

    def test_run_checks_the_seed_range_before_its_refusal_on_qmio(self):
        with pytest.raises(
            polypus.ConfigurationError,
            match=r"^seed must be an integer >= 0 or None, got -1$",
        ):
            _run(infrastructure="qmio", seed=-1)
        # The control: a seed in range is refused there.
        with pytest.raises(polypus.ConfigurationError, match="seed is not supported"):
            _run(infrastructure="qmio", seed=1)

    @pytest.mark.parametrize("entry", ["train", "qml.train"])
    def test_the_seed_comes_before_dimensions(self, monkeypatch, entry):
        fake = FakeCunqa().install(monkeypatch)
        with pytest.raises(polypus.ConfigurationError, match="^seed must be"):
            QISKIT_ENTRY_POINTS[entry](seed=-1, dimensions=-1)
        assert fake.calls == []

    @pytest.mark.parametrize("entry", ["train", "qml.train"])
    def test_the_range_of_dimensions_comes_before_the_parameter_count(
        self, monkeypatch, entry
    ):
        # Both circuits have one parameter: `2` does not match, `-1` is out of
        # range, which is checked first.
        fake = FakeCunqa().install(monkeypatch)
        with pytest.raises(polypus.ConfigurationError, match="does not match"):
            QISKIT_ENTRY_POINTS[entry](dimensions=2)
        with pytest.raises(
            polypus.ConfigurationError,
            match=r"^dimensions must be an integer >= 0, got -1$",
        ):
            QISKIT_ENTRY_POINTS[entry](dimensions=-1)
        assert fake.calls == []

    @pytest.mark.parametrize("entry", ["train", "qml.train"])
    def test_the_range_of_dimensions_comes_before_the_optimizer(
        self, monkeypatch, entry
    ):
        fake = FakeCunqa().install(monkeypatch)
        with pytest.raises(polypus.ConfigurationError, match="^dimensions must be"):
            QISKIT_ENTRY_POINTS[entry](
                dimensions=2**32, method=polypus.DE(population_size=3)
            )
        assert fake.calls == []

    def test_qml_train_checks_the_seed_before_the_native_backend(self, monkeypatch):
        fake = FakeCunqa().install(monkeypatch)
        with pytest.raises(polypus.ConfigurationError, match="^seed must be"):
            _qml_train(infrastructure="local", backend="polypus", seed=-1)
        assert fake.calls == []

    def test_predict_checks_the_seed_after_the_rows(self, monkeypatch):
        # The rows against the feature map come first.
        fake = FakeCunqa().install(monkeypatch)
        with pytest.raises(polypus.ConfigurationError) as raised:
            _predict(params=[0.1, 0.2], seed=-1)
        assert "params" in str(raised.value)
        with pytest.raises(polypus.ConfigurationError, match="at least one sample"):
            polypus.qml.predict(
                *_qml_circuits(),
                [],
                [0.3],
                shots=16,
                infrastructure="cunqa",
                nodes=1,
                cores_per_qpu=1,
                seed=-1,
            )
        assert fake.calls == []

    @pytest.mark.parametrize("entry", ["train", "qml.train"])
    def test_final_shots_is_read_before_any_check(self, monkeypatch, entry):
        # A `bool` is refused as the arguments are read, before the optimizer.
        fake = FakeCunqa().install(monkeypatch)
        with pytest.raises(TypeError, match="got a bool"):
            QISKIT_ENTRY_POINTS[entry](
                method=polypus.DE(population_size=3), final_shots=True
            )
        assert fake.calls == []


class TestZero:
    @pytest.mark.parametrize("entry", list(QISKIT_ENTRY_POINTS))
    @pytest.mark.parametrize("argument", ["shots", "n_qpus"])
    def test_zero_keeps_its_message(self, monkeypatch, entry, argument):
        fake = FakeCunqa().install(monkeypatch)
        with pytest.raises(
            polypus.ConfigurationError, match=rf"^{argument} must be >= 1, got 0$"
        ):
            QISKIT_ENTRY_POINTS[entry](**{argument: 0})
        assert fake.calls == []

    @pytest.mark.parametrize("entry", list(QISKIT_ENTRY_POINTS))
    def test_zero_nodes_and_cores_are_still_taken_off_cunqa(self, entry):
        # Guard: only CUNQA's allocation reads them, so `0` stays harmless
        # elsewhere (the call runs on Aer).
        QISKIT_ENTRY_POINTS[entry](infrastructure="local", nodes=0, cores_per_qpu=0)


class TestLargestValues:
    """The largest value each type holds passes its range: the call goes on
    to the next check, which refuses it, before any CUNQA call. Guards for
    the new range checks (an off-by-one there would fail them)."""

    @pytest.mark.parametrize("entry", list(QISKIT_ENTRY_POINTS))
    @pytest.mark.parametrize(
        "integers",
        [
            {"shots": 2**32 - 1, "n_qpus": 2**32 - 1},
            {"nodes": 2**32 - 1, "cores_per_qpu": 2**32 - 1},
        ],
        ids=["shots-and-n_qpus", "nodes-and-cores_per_qpu"],
    )
    def test_the_largest_u32_reaches_the_walltime_check(
        self, monkeypatch, entry, integers
    ):
        fake = FakeCunqa().install(monkeypatch)
        with pytest.raises(polypus.ConfigurationError, match="walltime"):
            QISKIT_ENTRY_POINTS[entry](walltime="soon", **integers)
        assert fake.calls == []

    @pytest.mark.parametrize("entry", ["train", "qml.train"])
    def test_the_largest_u32_dimensions_reaches_the_parameter_count(
        self, monkeypatch, entry
    ):
        fake = FakeCunqa().install(monkeypatch)
        with pytest.raises(polypus.ConfigurationError, match="does not match"):
            QISKIT_ENTRY_POINTS[entry](dimensions=2**32 - 1)
        assert fake.calls == []

    @pytest.mark.parametrize("entry", list(QISKIT_ENTRY_POINTS))
    def test_the_largest_u64_seed_reaches_the_seed_range_of_cunqa(
        self, monkeypatch, entry
    ):
        # CUNQA's QPUs run on Aer, which takes a seed below 2**63 (C-7).
        fake = FakeCunqa().install(monkeypatch)
        with pytest.raises(
            polypus.ConfigurationError,
            match=rf"^seed {2**64 - 1} is out of range for",
        ):
            QISKIT_ENTRY_POINTS[entry](seed=2**64 - 1)
        assert fake.calls == []


class TestSignatures:
    @pytest.mark.parametrize(
        ("function", "defaults"),
        [
            (
                polypus.run_quantum_circuit,
                {"n_qpus": None, "nodes": 1, "cores_per_qpu": 2, "seed": None},
            ),
            (
                polypus.qml.predict,
                {"n_qpus": None, "nodes": 1, "cores_per_qpu": 2, "seed": None},
            ),
            (
                polypus.train,
                {
                    "nodes": 1,
                    "cores_per_qpu": 2,
                    "seed": None,
                    "final_shots": None,
                },
            ),
            (
                polypus.qml.train,
                {
                    "nodes": 1,
                    "cores_per_qpu": 2,
                    "seed": None,
                    "final_shots": None,
                },
            ),
        ],
        ids=["run_quantum_circuit", "qml.predict", "train", "qml.train"],
    )
    def test_the_signature_still_shows_the_defaults(self, function, defaults):
        parameters = inspect.signature(function).parameters
        assert {name: parameters[name].default for name in defaults} == defaults
        assert all(p.default is not Ellipsis for p in parameters.values())

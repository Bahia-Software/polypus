"""The builders' integers follow the execution integers' rule (contract C-11,
**Builder integers**; issue #681).

Every integer setting of ``DE``, ``PSO``, ``QNG``, ``CMAES``, ``Adam``,
``SPSA`` and ``Rotosolve``, passed or set, and every integer of
``polypus.Circuit``, ``Param``, ``qft``, ``shor_order_finding``, ``Qubo`` and
``Ising`` is read the one way the binding reads integers: a ``bool`` (NumPy's
``bool_`` included) or a ``float`` is a ``TypeError``, a NumPy integer is the
integer it holds, and a negative one or one larger than its type holds is
refused naming the argument and the value, never with PyO3's
``OverflowError``. The class is the object's: ``polypus.ConfigurationError``
for an optimizer, a plain ``ValueError`` for a circuit or an observable. Only
the bound of the type is checked here; an optimizer setting's own minimum
(C-5) is still checked when ``train`` starts.

Nothing here runs a circuit: the C-5 cases stop before any backend exists,
against ``fake_cunqa.FakeCunqa``.
"""

import inspect

import numpy as np
import polypus
import pytest
from fake_cunqa import FakeCunqa
from polypus.circuits.templates import (
    qft,
    shor_order_finding,
    shor_order_finding_semiclassical,
)

U32_MAX = 2**32 - 1
U64_MAX = 2**64 - 1
USIZE_MAX = 2**64 - 1  # the 64-bit platforms Polypus ships wheels for

NOT_INTEGERS = [True, np.True_, 4.0]
NOT_INTEGER_IDS = ["bool", "numpy-bool", "float"]


def _variance(*_args):
    return 0.0


# ── Optimizers ──────────────────────────────────────────────────────────────

# Each optimizer, built with only the given keyword arguments.
OPTIMIZERS = {
    "DE": polypus.DE,
    "PSO": polypus.PSO,
    "QNG": lambda **kwargs: polypus.QNG(_variance, **kwargs),
    "CMAES": polypus.CMAES,
    "Adam": polypus.Adam,
    "SPSA": polypus.SPSA,
    "Rotosolve": polypus.Rotosolve,
}

# (optimizer, setting, largest value, takes None): every integer setting.
SETTINGS = [
    ("DE", "generations", U32_MAX, False),
    ("DE", "population_size", U32_MAX, False),
    ("DE", "patience", U32_MAX, False),
    ("DE", "seed", U64_MAX, True),
    ("PSO", "generations", U32_MAX, False),
    ("PSO", "population_size", U32_MAX, False),
    ("PSO", "seed", U64_MAX, True),
    ("QNG", "max_iters", U32_MAX, False),
    ("QNG", "seed", U64_MAX, True),
    ("CMAES", "generations", U32_MAX, False),
    ("CMAES", "population_size", U32_MAX, True),
    ("CMAES", "patience", U32_MAX, False),
    ("CMAES", "restarts", U32_MAX, False),
    ("CMAES", "seed", U64_MAX, True),
    ("Adam", "max_iters", U32_MAX, False),
    ("Adam", "patience", U32_MAX, False),
    ("Adam", "seed", U64_MAX, True),
    ("SPSA", "max_iters", U32_MAX, False),
    ("SPSA", "resamplings", U32_MAX, False),
    ("SPSA", "eval_interval", U32_MAX, False),
    ("SPSA", "seed", U64_MAX, True),
    ("Rotosolve", "sweeps", U32_MAX, False),
    ("Rotosolve", "reevaluate_every", U32_MAX, False),
    ("Rotosolve", "patience", U32_MAX, False),
    ("Rotosolve", "seed", U64_MAX, True),
]
SETTING_IDS = [f"{optimizer}.{name}" for optimizer, name, _, _ in SETTINGS]


def _lowest(takes_none):
    return "an integer >= 0 or None" if takes_none else "an integer >= 0"


def _refusals(name, largest, takes_none):
    """The out-of-range values of a setting and their exact messages."""
    return [
        (-1, f"{name} must be {_lowest(takes_none)}, got -1"),
        (largest + 1, f"{name} must be at most {largest}, got {largest + 1}"),
    ]


@pytest.mark.parametrize(
    ("optimizer", "name", "largest", "takes_none"), SETTINGS, ids=SETTING_IDS
)
class TestOptimizerSettings:
    def test_an_out_of_range_value_is_a_configuration_error_at_construction(
        self, optimizer, name, largest, takes_none
    ):
        for value, message in _refusals(name, largest, takes_none):
            with pytest.raises(polypus.ConfigurationError) as err:
                OPTIMIZERS[optimizer](**{name: value})
            assert str(err.value) == message

    def test_an_out_of_range_value_is_a_configuration_error_when_set(
        self, optimizer, name, largest, takes_none
    ):
        built = OPTIMIZERS[optimizer](**{name: 7})
        for value, message in _refusals(name, largest, takes_none):
            with pytest.raises(polypus.ConfigurationError) as err:
                setattr(built, name, value)
            assert str(err.value) == message
            assert getattr(built, name) == 7, (
                "a refused value leaves the setting as it was"
            )

    @pytest.mark.parametrize("value", NOT_INTEGERS, ids=NOT_INTEGER_IDS)
    def test_a_value_that_is_not_an_integer_is_a_type_error(
        self, optimizer, name, largest, takes_none, value
    ):
        with pytest.raises(TypeError):
            OPTIMIZERS[optimizer](**{name: value})
        built = OPTIMIZERS[optimizer](**{name: 7})
        with pytest.raises(TypeError):
            setattr(built, name, value)
        assert getattr(built, name) == 7

    def test_a_numpy_integer_and_the_whole_type_are_taken(
        self, optimizer, name, largest, takes_none
    ):
        built = OPTIMIZERS[optimizer](**{name: np.int64(5)})
        assert getattr(built, name) == 5
        assert type(getattr(built, name)) is int
        for value in (0, largest):
            setattr(built, name, value)
            assert getattr(built, name) == value
        assert getattr(OPTIMIZERS[optimizer](**{name: largest}), name) == largest
        setattr(built, name, np.uint32(9))
        assert getattr(built, name) == 9

    def test_none_is_taken_only_where_the_setting_takes_it(
        self, optimizer, name, largest, takes_none
    ):
        built = OPTIMIZERS[optimizer](**{name: 7})
        if takes_none:
            assert getattr(OPTIMIZERS[optimizer](**{name: None}), name) is None
            setattr(built, name, None)
            assert getattr(built, name) is None
        else:
            with pytest.raises(TypeError):
                OPTIMIZERS[optimizer](**{name: None})
            with pytest.raises(TypeError):
                setattr(built, name, None)
            assert getattr(built, name) == 7

    def test_the_setting_cannot_be_deleted(self, optimizer, name, largest, takes_none):
        built = OPTIMIZERS[optimizer](**{name: 7})
        with pytest.raises(AttributeError):
            delattr(built, name)
        assert getattr(built, name) == 7


# The signatures of `main` before #681, printed by `inspect.signature`: the
# integers' defaults are still literals, never `...` (`sigma0` was not a
# literal before either; `bounds` has been `None` since #431).
OPTIMIZER_SIGNATURES = {
    polypus.DE: "(generations=100, population_size=50, tolerance=0.01, patience=20, "
    "seed=None, strategy='rand1bin', mutation_factor=None, crossover_rate=None)",
    polypus.PSO: "(generations=100, population_size=50, bounds=None, "
    "inertia_weight=0.5, cognitive_weight=1.0, social_weight=1.0, tolerance=0.01, "
    "seed=None)",
    polypus.QNG: "(variance_function, max_iters=100, bounds=None, learning_rate=0.1, "
    "finite_difference_step=0.1, tikhonov_reg=0.05, seed=None)",
    polypus.CMAES: "(generations=100, population_size=None, sigma0=Ellipsis, "
    "tolerance=0.01, patience=20, restarts=0, seed=None)",
    polypus.Adam: "(max_iters=100, learning_rate=0.1, beta1=0.9, beta2=0.999, "
    "epsilon=1e-08, bounds=None, tolerance=0.01, patience=20, "
    "finite_difference_step=0.2, rule='adam', seed=None)",
    polypus.SPSA: "(max_iters=300, resamplings=1, perturbation=0.1, target_step=0.63, "
    "alpha=0.602, gamma=0.101, eval_interval=20, seed=None, stability_constant=0.0)",
    polypus.Rotosolve: "(sweeps=10, reevaluate_every=5, tolerance=0.01, patience=2, "
    "seed=None)",
}


@pytest.mark.parametrize(
    "optimizer", list(OPTIMIZER_SIGNATURES), ids=lambda cls: cls.__name__
)
def test_an_optimizer_signature_still_shows_its_defaults(optimizer):
    assert str(inspect.signature(optimizer)) == OPTIMIZER_SIGNATURES[optimizer]


def test_the_defaults_are_the_documented_values():
    # The values behind the signatures above, read back from the objects.
    de = polypus.DE()
    assert (de.generations, de.population_size, de.patience, de.seed) == (
        100,
        50,
        20,
        None,
    )
    cmaes = polypus.CMAES()
    assert (
        cmaes.generations,
        cmaes.population_size,
        cmaes.patience,
        cmaes.restarts,
    ) == (
        100,
        None,
        20,
        0,
    )
    spsa = polypus.SPSA()
    assert (spsa.max_iters, spsa.resamplings, spsa.eval_interval) == (300, 1, 20)
    rotosolve = polypus.Rotosolve()
    assert (rotosolve.sweeps, rotosolve.reevaluate_every, rotosolve.patience) == (
        10,
        5,
        2,
    )


class TestOptimizerOrderOfChecks:
    def test_a_type_error_comes_before_any_range(self):
        with pytest.raises(TypeError):
            polypus.DE(generations=-1, seed=True)

    def test_the_ranges_follow_the_signature(self):
        with pytest.raises(polypus.ConfigurationError, match="^population_size "):
            polypus.DE(patience=-1, population_size=2**32, seed=-1)
        with pytest.raises(polypus.ConfigurationError, match="^patience "):
            polypus.CMAES(seed=-1, restarts=-1, patience=-1)

    def test_a_range_comes_before_the_strategy_rule_and_rates(self):
        with pytest.raises(polypus.ConfigurationError, match="^generations "):
            polypus.DE(generations=-1, strategy="nope")
        with pytest.raises(polypus.ConfigurationError, match="^seed "):
            polypus.DE(seed=-1, strategy="shade", mutation_factor=0.5)
        with pytest.raises(polypus.ConfigurationError, match="^max_iters "):
            polypus.Adam(max_iters=-1, rule="nope")


class TestOptimizerMinimumsStayInTrain:
    """C-5's minimums are not checked when a setting is passed or set: the
    object is built, and `train` refuses it before any backend exists."""

    def test_zero_generations_of_de_is_still_a_valid_setting(self):
        # DE has no minimum of generations: 0 evaluates the first population.
        de = polypus.DE(generations=0)
        assert de.generations == 0
        de.generations = 0
        assert de.generations == 0

    @pytest.mark.parametrize(
        ("method", "message"),
        [
            (
                lambda: polypus.Adam(max_iters=0),
                "invalid max_iters: must be at least 1",
            ),
            (
                lambda: polypus.CMAES(generations=0),
                "invalid generations: must be at least 1",
            ),
            (
                lambda: polypus.DE(population_size=3),
                "population_size must be at least 4",
            ),
            (
                lambda: polypus.PSO(population_size=0),
                "invalid population_size: must be at least 1",
            ),
        ],
        ids=[
            "adam-max_iters",
            "cmaes-generations",
            "de-population_size",
            "pso-population_size",
        ],
    )
    def test_a_setting_below_its_minimum_is_built_and_refused_by_train(
        self, monkeypatch, method, message
    ):
        built = method()
        fake = FakeCunqa().install(monkeypatch)
        with pytest.raises(polypus.ConfigurationError, match=f"^{message}"):
            polypus.train(
                polypus.Circuit(1).ry(0, polypus.Param(0)).measure_all(),
                method=built,
                expectation_function=lambda bits: float(bits == "1"),
                dimensions=1,
                infrastructure="cunqa",
                shots=16,
                n_qpus=1,
                nodes=1,
                cores_per_qpu=1,
                id="builder_integers",
            )
        assert fake.calls == []


# ── Circuits ────────────────────────────────────────────────────────────────

# Every gate of `polypus.Circuit`: its integer arguments, in order, and the
# number of angles after them.
GATES = {
    "h": (["qubit"], 0),
    "x": (["qubit"], 0),
    "y": (["qubit"], 0),
    "z": (["qubit"], 0),
    "s": (["qubit"], 0),
    "t": (["qubit"], 0),
    "sdg": (["qubit"], 0),
    "tdg": (["qubit"], 0),
    "id": (["qubit"], 0),
    "sx": (["qubit"], 0),
    "sxdg": (["qubit"], 0),
    "rx": (["qubit"], 1),
    "ry": (["qubit"], 1),
    "rz": (["qubit"], 1),
    "p": (["qubit"], 1),
    "u1": (["qubit"], 1),
    "u0": (["qubit"], 1),
    "u2": (["qubit"], 2),
    "u": (["qubit"], 3),
    "cx": (["control", "target"], 0),
    "cz": (["control", "target"], 0),
    "cy": (["control", "target"], 0),
    "ch": (["control", "target"], 0),
    "csx": (["control", "target"], 0),
    "crx": (["control", "target"], 1),
    "cry": (["control", "target"], 1),
    "crz": (["control", "target"], 1),
    "cu3": (["control", "target"], 3),
    "cu": (["control", "target"], 4),
    "swap": (["q0", "q1"], 0),
    "rzz": (["q0", "q1"], 1),
    "rxx": (["q0", "q1"], 1),
    "cp": (["q0", "q1"], 1),
    "cu1": (["q0", "q1"], 1),
    "ccx": (["control0", "control1", "target"], 0),
    "rccx": (["control0", "control1", "target"], 0),
    "cswap": (["control", "target0", "target1"], 0),
    "rc3x": (["c0", "c1", "c2", "target"], 0),
    "c3x": (["c0", "c1", "c2", "target"], 0),
    "c3sqrtx": (["c0", "c1", "c2", "target"], 0),
    "c4x": (["c0", "c1", "c2", "c3", "target"], 0),
    "measure": (["qubit", "cbit"], 0),
}

# The public methods of `polypus.Circuit` that are not gates, each with its
# own tests below (`barrier`, `compose`, `draw`, `reset`, `if_bit`) or taking
# no integer.
NOT_GATES = {
    "barrier",
    "compose",
    "draw",
    "reset",
    "if_bit",
    "measure_all",
    "from_qasm2",
    "from_qasm3",
    "to_qasm2",
    "to_qasm3",
    "to_qir",
    "to_qir_bitcode",
}

ANGLE_NAMES = ["theta", "phi", "lam", "gamma"]


def test_the_gate_table_covers_every_method_of_circuit():
    methods = {
        name
        for name, member in inspect.getmembers(polypus.Circuit)
        if not name.startswith("_") and callable(member)
    }
    assert methods == set(GATES) | NOT_GATES


@pytest.mark.parametrize("gate", sorted(GATES))
def test_the_gate_table_matches_each_signature(gate):
    integers, angles = GATES[gate]
    parameters = list(inspect.signature(getattr(polypus.Circuit, gate)).parameters)
    assert parameters[0] == "self"
    assert parameters[1 : 1 + len(integers)] == integers
    assert all(name in ANGLE_NAMES for name in parameters[1 + len(integers) :])
    assert len(parameters) == 1 + len(integers) + angles


def _gate_cases():
    for gate, (integers, _) in sorted(GATES.items()):
        for position, name in enumerate(integers):
            yield pytest.param(gate, position, name, id=f"{gate}-{name}")


def _snapshot(qc):
    return (len(qc), qc.num_params, qc.num_clbits, qc.to_qasm3())


def _call_gate(qc, gate, position, value):
    integers, angles = GATES[gate]
    args = list(range(len(integers)))
    args[position] = value
    # An expression as the first angle, so that the refusal is checked on the
    # path that stores an expression in the circuit too.
    angle_args = [polypus.Param(3) * 2] + [0.5] * (angles - 1) if angles else []
    return getattr(qc, gate)(*args, *angle_args)


@pytest.mark.parametrize(("gate", "position", "name"), list(_gate_cases()))
class TestGateIntegers:
    def test_an_out_of_range_integer_is_a_plain_value_error(self, gate, position, name):
        qc = polypus.Circuit(5).h(0)
        before = _snapshot(qc)
        for value, message in [
            (-1, f"{name} must be an integer >= 0, got -1"),
            (2**64, f"{name} must be at most {USIZE_MAX}, got {2**64}"),
        ]:
            with pytest.raises(ValueError) as err:
                _call_gate(qc, gate, position, value)
            assert type(err.value) is ValueError
            assert str(err.value) == message
            assert _snapshot(qc) == before, (
                "a refused integer leaves the circuit unchanged"
            )

    @pytest.mark.parametrize("value", NOT_INTEGERS, ids=NOT_INTEGER_IDS)
    def test_a_value_that_is_not_an_integer_is_a_type_error(
        self, gate, position, name, value
    ):
        qc = polypus.Circuit(5).h(0)
        before = _snapshot(qc)
        with pytest.raises(TypeError):
            _call_gate(qc, gate, position, value)
        assert _snapshot(qc) == before

    def test_a_numpy_integer_is_the_integer_it_holds(self, gate, position, name):
        with_numpy = _call_gate(polypus.Circuit(5), gate, position, np.int64(position))
        with_int = _call_gate(polypus.Circuit(5), gate, position, position)
        assert with_numpy.to_qasm3() == with_int.to_qasm3()


class TestCircuitIntegers:
    def _refused(self, call, message):
        with pytest.raises(ValueError) as err:
            call()
        assert type(err.value) is ValueError
        assert str(err.value) == message

    def test_num_qubits(self):
        self._refused(
            lambda: polypus.Circuit(-1), "num_qubits must be an integer >= 0, got -1"
        )
        self._refused(
            lambda: polypus.Circuit(2**64),
            f"num_qubits must be at most {USIZE_MAX}, got {2**64}",
        )
        for value in NOT_INTEGERS:
            with pytest.raises(TypeError):
                polypus.Circuit(value)
        assert polypus.Circuit(np.int64(3)).num_qubits == 3

    @pytest.mark.parametrize(
        ("method", "name"), [("reset", "qubit"), ("if_bit", "cbit")]
    )
    def test_the_dynamic_builders(self, method, name):
        qc = polypus.Circuit(2).h(0).measure(0, 0)
        before = _snapshot(qc)
        call = getattr(qc, method)
        self._refused(lambda: call(-1), f"{name} must be an integer >= 0, got -1")
        self._refused(
            lambda: call(2**64), f"{name} must be at most {USIZE_MAX}, got {2**64}"
        )
        for value in NOT_INTEGERS:
            with pytest.raises(TypeError):
                call(value)
        assert _snapshot(qc) == before
        if method == "reset":
            assert qc.reset(np.int64(1)).is_dynamic
        else:
            with qc.if_bit(np.int64(0)):
                qc.x(1)
            assert qc.is_dynamic

    @pytest.mark.parametrize("method", ["barrier", "compose"])
    def test_a_list_of_qubits_names_the_position(self, method):
        qc = polypus.Circuit(3).h(0)
        before = _snapshot(qc)

        def call(qubits):
            if method == "barrier":
                return qc.barrier(qubits=qubits)
            return qc.compose(polypus.Circuit(2).cx(0, 1), qubits=qubits)

        self._refused(
            lambda: call([0, -1]), "qubits[1] must be an integer >= 0, got -1"
        )
        self._refused(
            lambda: call([2**64, 1]),
            f"qubits[0] must be at most {USIZE_MAX}, got {2**64}",
        )
        for value in NOT_INTEGERS:
            with pytest.raises(TypeError):
                call([0, value])
        assert _snapshot(qc) == before
        call([np.int64(2), 1])
        assert len(qc) == before[0] + 1, (
            "a NumPy integer is taken as the qubit it holds"
        )

    def test_draw_fold(self):
        qc = polypus.Circuit(2).h(0).cx(0, 1)
        self._refused(lambda: qc.draw(fold=-1), "fold must be an integer >= 0, got -1")
        self._refused(
            lambda: qc.draw(fold=2**64),
            f"fold must be at most {USIZE_MAX}, got {2**64}",
        )
        for value in NOT_INTEGERS:
            with pytest.raises(TypeError):
                qc.draw(fold=value)
        assert qc.draw(fold=np.int64(30)) == qc.draw(fold=30)
        wide = polypus.Circuit(1)
        for _ in range(40):
            wide.h(0)
        assert "»" in wide.draw(fold=np.int64(30)), "a NumPy fold folds"
        assert "»" not in wide.draw(fold=None), "None never folds"

    def test_param_index(self):
        self._refused(
            lambda: polypus.Param(-1), "index must be an integer >= 0, got -1"
        )
        self._refused(
            lambda: polypus.Param(2**64),
            f"index must be at most {USIZE_MAX}, got {2**64}",
        )
        for value in NOT_INTEGERS:
            with pytest.raises(TypeError):
                polypus.Param(value)
        assert polypus.Param(np.int64(4)).index == 4

    def test_qft(self):
        self._refused(lambda: qft(-1), "num_qubits must be an integer >= 0, got -1")
        self._refused(
            lambda: qft(2**64), f"num_qubits must be at most {USIZE_MAX}, got {2**64}"
        )
        for value in NOT_INTEGERS:
            with pytest.raises(TypeError):
                qft(value)
        assert qft(np.int64(3)).to_qasm3() == qft(3).to_qasm3()

    @pytest.mark.parametrize(
        ("args", "message"),
        [
            ((-7, 15), "a must be an integer >= 0, got -7"),
            ((7, -15), "modulus must be an integer >= 0, got -15"),
            ((7, 15, -1), "counting_qubits must be an integer >= 0, got -1"),
            ((2**64, 15), f"a must be at most {U64_MAX}, got {2**64}"),
            ((7, 2**64), f"modulus must be at most {U64_MAX}, got {2**64}"),
            (
                (7, 15, 2**64),
                f"counting_qubits must be at most {USIZE_MAX}, got {2**64}",
            ),
            # The ranges in the order of the signature.
            ((-7, -15, -1), "a must be an integer >= 0, got -7"),
        ],
    )
    def test_shor_order_finding(self, args, message):
        self._refused(lambda: shor_order_finding(*args), message)

    @pytest.mark.parametrize("position", [0, 1, 2])
    def test_shor_order_finding_types(self, position):
        for value in NOT_INTEGERS:
            args = [7, 15, 4]
            args[position] = value
            with pytest.raises(TypeError):
                shor_order_finding(*args)
        args = [7, 15, 4]
        args[position] = np.int64(args[position])
        assert (
            shor_order_finding(*args).to_qasm3()
            == shor_order_finding(7, 15, 4).to_qasm3()
        )

    @pytest.mark.parametrize(
        ("args", "message"),
        [
            ((-7, 15), "a must be an integer >= 0, got -7"),
            ((7, -15), "modulus must be an integer >= 0, got -15"),
            ((7, 15, -1), "rounds must be an integer >= 0, got -1"),
            ((7, 15, 2**64), f"rounds must be at most {USIZE_MAX}, got {2**64}"),
        ],
    )
    def test_shor_order_finding_semiclassical(self, args, message):
        self._refused(lambda: shor_order_finding_semiclassical(*args), message)
        for position in range(len(args)):
            for value in NOT_INTEGERS:
                bad = [7, 15, 2][: len(args)]
                bad[position] = value
                with pytest.raises(TypeError):
                    shor_order_finding_semiclassical(*bad)

    def test_the_signatures_still_show_their_defaults(self):
        # As on `main` before #681.
        assert str(inspect.signature(polypus.Circuit)) == "(num_qubits)"
        assert str(inspect.signature(polypus.Param)) == "(index)"
        assert str(inspect.signature(qft)) == "(num_qubits, inverse=False, swaps=True)"
        assert (
            str(inspect.signature(shor_order_finding))
            == "(a, modulus, counting_qubits=None)"
        )
        assert (
            str(inspect.signature(polypus.Circuit.draw))
            == "(self, /, output='text', *, ascii=False, fold=80)"
        )
        assert (
            str(inspect.signature(polypus.Circuit.barrier)) == "(self, /, qubits=None)"
        )
        assert (
            str(inspect.signature(polypus.Circuit.compose))
            == "(self, /, other, qubits=None)"
        )


# ── Observables ─────────────────────────────────────────────────────────────

OBSERVABLES = {
    "Qubo": (polypus.Qubo, "linear", "quadratic"),
    "Ising": (polypus.Ising, "fields", "couplings"),
}


@pytest.mark.parametrize("observable", sorted(OBSERVABLES))
class TestObservableIntegers:
    def _refused(self, call, message):
        with pytest.raises(ValueError) as err:
            call()
        assert type(err.value) is ValueError
        assert str(err.value) == message

    def test_num_vars(self, observable):
        cls, _, _ = OBSERVABLES[observable]
        self._refused(lambda: cls(-1), "num_vars must be an integer >= 0, got -1")
        self._refused(
            lambda: cls(2**64), f"num_vars must be at most {USIZE_MAX}, got {2**64}"
        )
        for value in NOT_INTEGERS:
            with pytest.raises(TypeError):
                cls(value)
        assert cls(np.int64(3)).num_vars == 3

    def test_a_single_term_index_names_its_position(self, observable):
        cls, single, _ = OBSERVABLES[observable]
        self._refused(
            lambda: cls(3, **{single: [(0, 1.0), (-1, 2.0)]}),
            f"{single}[1][0] must be an integer >= 0, got -1",
        )
        self._refused(
            lambda: cls(3, **{single: [(2**64, 1.0)]}),
            f"{single}[0][0] must be at most {USIZE_MAX}, got {2**64}",
        )
        for value in NOT_INTEGERS:
            with pytest.raises(TypeError):
                cls(3, **{single: [(value, 1.0)]})

    def test_a_pair_term_index_names_its_position(self, observable):
        cls, _, pair = OBSERVABLES[observable]
        terms = [(0, 1, 1.0), (1, 2, 1.0), (0, -1, 1.0)]
        self._refused(
            lambda: cls(3, **{pair: terms}),
            f"{pair}[2][1] must be an integer >= 0, got -1",
        )
        self._refused(
            lambda: cls(3, **{pair: [(2**64, 1, 1.0)]}),
            f"{pair}[0][0] must be at most {USIZE_MAX}, got {2**64}",
        )
        for value in NOT_INTEGERS:
            with pytest.raises(TypeError):
                cls(3, **{pair: [(0, value, 1.0)]})

    def test_numpy_indices_are_taken(self, observable):
        cls, single, pair = OBSERVABLES[observable]
        with_numpy = cls(
            np.int64(3),
            **{single: [(np.int64(2), 1.5)], pair: [(np.int64(0), np.int64(1), -0.5)]},
        )
        with_int = cls(3, **{single: [(2, 1.5)], pair: [(0, 1, -0.5)]})
        assert repr(with_numpy) == repr(with_int)
        assert with_numpy.num_vars == with_int.num_vars == 3

    def test_the_signature_still_shows_its_defaults(self, observable):
        cls, single, pair = OBSERVABLES[observable]
        assert (
            str(inspect.signature(cls))
            == f"(num_vars, {single}=None, {pair}=None, constant=0.0, scale=1.0)"
        )

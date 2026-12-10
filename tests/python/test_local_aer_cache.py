"""The local backend reuses one ``AerSimulator`` across calls (issue #430).

``polypus_python.local`` keeps the simulators it builds in ``_SIMULATORS``,
keyed by the class (read from the module at each call), the method, the noise
model (by identity) and that model's ``basis_gates``. A call's own limits
(``max_parallel_experiments``, ``max_memory_mb``) and seed go to ``run``, so a
reused simulator gives the counts a fresh one gives and never carries one
call's limits into the next.

Like ``TestAerBatching`` in ``test_qasm_import.py``, the tests that count
constructions replace ``AerSimulator`` in ``polypus_python.local`` with a
subclass (``monkeypatch.setattr``); the autouse fixture in ``conftest.py`` empties
the cache after every test of the suite.
"""

import threading

import pytest

pytestmark = pytest.mark.integration

SEED = 1234
SHOTS = 2000
BELL = (
    'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\ncreg c[2];\n'
    "h q[0];\ncx q[0],q[1];\nrx(0.3) q[1];\nmeasure q -> c;\n"
)


@pytest.fixture
def spy(monkeypatch):
    """Replace the module's ``AerSimulator`` with a subclass that records each
    construction and the options of each ``run``. ``_aer_basis`` builds a
    default ``AerSimulator()`` once per process to read its basis; it runs
    first, with the real class, so the spy sees only the cache's simulators."""
    import polypus_python.local as local

    local._aer_basis()

    class Spy(local.AerSimulator):
        built = []
        runs = []

        def __init__(self, *args, **kwargs):
            Spy.built.append(kwargs)
            super().__init__(*args, **kwargs)

        def run(self, circuits, **kwargs):
            Spy.runs.append((self, kwargs))
            return super().run(circuits, **kwargs)

    monkeypatch.setattr(local, "AerSimulator", Spy)
    return Spy


def _run_qcs(**kwargs):
    import polypus_python

    args = dict(
        qcs=[BELL],
        shots=SHOTS,
        sim_method="automatic",
        max_parallel_experiments=1,
        seed=SEED,
    )
    args.update(kwargs)
    return polypus_python.run_qcs("local", **args)


def _noise():
    from qiskit_aer.noise import NoiseModel, depolarizing_error

    noise = NoiseModel()
    noise.add_all_qubit_quantum_error(depolarizing_error(0.1, 2), ["cx"])
    return noise


def test_two_equal_calls_build_one_simulator(spy):
    _run_qcs()
    _run_qcs()
    assert len(spy.built) == 1
    assert len(spy.runs) == 2
    assert spy.runs[0][0] is spy.runs[1][0]


def test_a_noise_model_or_its_basis_gates_changing_builds_another(spy):
    from qiskit_aer.noise import depolarizing_error

    noise = _noise()
    _run_qcs(noise_model=noise)
    _run_qcs(noise_model=noise)
    assert len(spy.built) == 1

    basis = tuple(noise.basis_gates)
    noise.add_all_qubit_quantum_error(depolarizing_error(0.1, 1), ["h"])
    assert tuple(noise.basis_gates) != basis, "the error must change the basis gates"
    _run_qcs(noise_model=noise)
    assert len(spy.built) == 2

    _run_qcs(noise_model=_noise())
    assert len(spy.built) == 3


def test_the_least_recently_used_of_five_keys_is_built_again(spy):
    methods = [
        "automatic",
        "statevector",
        "density_matrix",
        "stabilizer",
        "matrix_product_state",
    ]

    def run(method):
        _run_qcs(
            qcs=["OPENQASM 2.0;\nqreg q[1];\ncreg c[1];\nmeasure q -> c;\n"],
            sim_method=method,
        )

    for method in methods[:4]:
        run(method)
    assert len(spy.built) == 4
    # The first key, used again, is now the most recently used.
    run(methods[0])
    assert len(spy.built) == 4, "a kept key is not built again"
    run(methods[4])
    assert len(spy.built) == 5
    run(methods[0])
    assert len(spy.built) == 5, "a key used since it was stored is kept"
    run(methods[1])
    assert len(spy.built) == 6, "the least recently used key was dropped"


def test_each_call_s_limits_go_to_its_run_and_never_stay(spy):
    _run_qcs(max_parallel_experiments=3, max_memory_mb=4096)
    _run_qcs(max_parallel_experiments=1)
    (simulator,) = {id(sim): sim for sim, _ in spy.runs}.values()
    assert spy.built == [{"method": "automatic", "noise_model": None}]
    default = type(simulator)._default_options()
    assert (
        simulator.options.max_parallel_experiments == default.max_parallel_experiments
    )
    assert simulator.options.max_memory_mb == default.max_memory_mb
    first, second = (kwargs for _, kwargs in spy.runs)
    assert first["max_parallel_experiments"] == 3
    assert first["max_memory_mb"] == 4096
    assert second["max_parallel_experiments"] == 1
    assert "max_memory_mb" not in second


def test_a_reused_simulator_counts_like_a_fresh_aer_simulator():
    """Ideal and noisy calls interleaved, each first on a new simulator and
    then on the kept one: every count matches a fresh ``AerSimulator``'s."""
    from qiskit import QuantumCircuit
    from qiskit_aer import AerSimulator

    noise = _noise()
    direct = {
        label: AerSimulator(noise_model=model)
        .run(QuantumCircuit.from_qasm_str(BELL), shots=SHOTS, seed_simulator=SEED)
        .result()
        .get_counts()
        for label, model in (("ideal", None), ("noisy", noise))
    }
    assert direct["ideal"] != direct["noisy"], "the noise must show in the counts"
    for label, model in [("ideal", None), ("noisy", noise)] * 2:
        (counts,) = _run_qcs(noise_model=model)
        assert counts == direct[label], label


class _NotIterableBasis:
    basis_gates = 5


class _UnhashableBasis:
    basis_gates = [["x"]]


class _RaisingBasis:
    @property
    def basis_gates(self):
        raise RuntimeError("no basis gates here")


@pytest.mark.parametrize(
    "make",
    [object, _NotIterableBasis, _UnhashableBasis, _RaisingBasis],
    ids=["no-basis", "not-iterable", "unhashable", "raising"],
)
def test_a_noise_model_that_is_not_one_fails_as_it_does_on_aer(make):
    """Whatever a bad noise model's basis gates do to the simulator's key, the
    caller gets the exception Aer raises for it, class and message."""
    from qiskit_aer import AerSimulator

    with pytest.raises(Exception) as fresh:
        AerSimulator(noise_model=make())
    with pytest.raises(fresh.type) as sealed:
        _run_qcs(noise_model=make())
    assert str(sealed.value) == str(fresh.value)


def test_two_threads_with_different_limits_each_get_their_own():
    """Both threads run a 20-qubit circuit (16 MiB of state) on one shared
    simulator (same method, no noise model): the one with a 1 MiB limit is
    refused every time, the one without runs every time."""
    import polypus

    big = polypus.Circuit(20).h(0)
    for q in range(19):
        big = big.cx(q, q + 1)
    big = big.t(0).measure_all().to_qasm2()
    outcomes = {"limited": [], "free": []}
    errors = []
    start = threading.Barrier(2, timeout=60)

    def limited():
        start.wait()
        for _ in range(10):
            try:
                _run_qcs(qcs=[big], shots=8, max_memory_mb=1)
                outcomes["limited"].append("ran")
            except polypus.InsufficientMemoryError:
                outcomes["limited"].append("refused")
            except Exception as e:  # reported below, not lost in the thread
                errors.append(e)

    def free():
        start.wait()
        for _ in range(10):
            try:
                outcomes["free"].append(_run_qcs(qcs=[big], shots=8)[0])
            except Exception as e:
                errors.append(e)

    threads = [threading.Thread(target=limited), threading.Thread(target=free)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=120)
    assert not any(thread.is_alive() for thread in threads), "a run hung"
    assert errors == []
    assert outcomes["limited"] == ["refused"] * 10
    (reference,) = _run_qcs(qcs=[big], shots=8)
    assert outcomes["free"] == [reference] * 10

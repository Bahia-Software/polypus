"""The CUNQA run flow end to end, against a fake CUNQA SDK (issue #357).

``polypus.run_quantum_circuit`` and ``polypus.train`` with
``infrastructure="cunqa"`` go through the Rust ``CunqaBackend`` and the
``polypus_python.cunqa`` seal into ``fake_cunqa.FakeCunqa``, which binds every
call against CUNQA's real signatures at one release tag and simulates each job
with Aer. Pinned here: the ``qraise`` reservation, one ``run`` per QPU with the
run options, ``gather``, the release with ``qdrop`` (also after a failure), the
C-3 counts shape and the C-7 per-QPU seeds (the run's on QPU 0, a SplitMix64
stream of it on the others, #635), the C-3 keys the seal makes
of what CUNQA 3.0.0 returns for a circuit without measurements (#253) and with
several or wider classical registers (#304), and one ``get_QPUs`` per family
rather than per wave (#437).
"""

import pytest

pytest.importorskip("qiskit_aer")

import polypus  # noqa: E402
from fake_cunqa import (  # noqa: E402
    CIRCUIT_FORMS,
    NO_COUNTS_ERROR,
    SUPPORTED_TAGS,
    WIDE_REGISTERS,
    FakeCunqa,
    circuit_in_form,
)
from qiskit import QuantumCircuit  # noqa: E402
from qiskit.circuit import Parameter as QiskitParameter  # noqa: E402
from seed_reference import qpu_seed as _qpu_seed  # noqa: E402
from seed_reference import stream_seed as _stream_seed  # noqa: E402

_MASK = 0x7FFFFFFFFFFFFFFF


def _uniform3():
    return polypus.Circuit(3).h(0).h(1).h(2).measure_all()


def _run(fake, monkeypatch, qc=None, **kwargs):
    fake.install(monkeypatch)
    kwargs.setdefault("shots", 64)
    kwargs.setdefault("n_qpus", 2)
    return polypus.run_quantum_circuit(
        _uniform3() if qc is None else qc,
        infrastructure="cunqa",
        backend="aer",
        **kwargs,
    )


def _args(fake, name):
    return [arguments for called, arguments in fake.calls if called == name]


@pytest.mark.parametrize("tag", SUPPORTED_TAGS)
def test_run_flow_end_to_end(monkeypatch, tag):
    fake = FakeCunqa(tag)
    result = _run(
        fake,
        monkeypatch,
        seed=11,
        nodes=1,
        cores_per_qpu=4,
        walltime="02:00:00",
        sim_method="statevector",
    )

    assert fake.names() == ["qraise", "get_QPUs", "run", "run", "gather", "qdrop"]
    (raised,) = _args(fake, "qraise")
    assert (raised["n"], raised["t"]) == (2, "02:00:00")
    assert raised["family"] == result.id
    assert raised["n_nodes"] == 1
    assert raised["cores_per_qpu"] == 4
    assert raised["co_located"] is True and raised["quantum_comm"] is False
    (lookup,) = _args(fake, "get_QPUs")
    assert lookup == {"co_located": True, "family": result.id}

    # One job per QPU, in order, with the split shots and the run options.
    assert [run["qpu"].index for run in fake.runs] == [0, 1]
    assert all(isinstance(run["circuit"], QuantumCircuit) for run in fake.runs)
    assert [run["options"] for run in fake.runs] == [
        {"shots": 32, "transpile": False, "method": "statevector", "seed": 11},
        {
            "shots": 32,
            "transpile": False,
            "method": "statevector",
            "seed": _qpu_seed(11, 1),
        },
    ]
    assert fake.dropped == [result.id]

    # C-3: one dict per QPU, n_qpus long, keys num_clbits wide, shots conserved.
    assert len(result.counts) == 2
    for counts in result.counts:
        assert sum(counts.values()) == 32
        assert all(len(key) == 3 and set(key) <= {"0", "1"} for key in counts)
        assert all(isinstance(n, int) for n in counts.values())
    assert sum(result.merged_counts.values()) == 64
    assert result.seed == 11
    assert result.infrastructure == "cunqa"


def test_the_reference_stream_matches_rust():
    # seed_reference.stream_seed is polypus_backend::stream_seed: SplitMix64
    # seeded with state 0 gives the value `stream_seed_is_pinned` pins in
    # crates/polypus-backend/src/seed.rs.
    assert _stream_seed(0, 0) == 0xE220A8397B1DCDAF
    # A non-zero base, so the mixing of the base seed is checked too; the Rust
    # qpu_seed tests pin the same two values.
    assert _stream_seed(42, 9) == 0x3E69C285108DBB77
    assert _qpu_seed(42, 9) == 0x20667245060A8EED


def test_counts_match_aer_with_the_same_per_qpu_seed(monkeypatch):
    # The counts are the vQPUs' own, unmodified: QPU i equals Aer run with
    # its QPU's seed, the run's on QPU 0 (C-7).
    from qiskit_aer import AerSimulator

    result = _run(FakeCunqa(), monkeypatch, seed=5)
    qc = QuantumCircuit.from_qasm_str(_uniform3().to_qasm2())
    for i, counts in enumerate(result.counts):
        expected = AerSimulator().run(qc, shots=32, seed_simulator=_qpu_seed(5, i))
        assert counts == expected.result().get_counts()


def test_same_seed_reproduces_counts(monkeypatch):
    # C-7: same seed and batch, same counts, on every QPU.
    first = _run(FakeCunqa(), monkeypatch, seed=2024)
    second = _run(FakeCunqa(), monkeypatch, seed=2024)
    assert first.counts == second.counts


def test_qpus_get_distinct_seeds(monkeypatch):
    # C-7: each QPU gets its own seed, the run's on QPU 0, so replicas of one
    # circuit are not copies of each other.
    fake = FakeCunqa()
    result = _run(fake, monkeypatch, seed=7, n_qpus=4, shots=400)
    seeds = [run["options"]["seed"] for run in fake.runs]
    assert seeds == [_qpu_seed(7, k) for k in range(4)]
    assert seeds[0] == 7 and len(set(seeds)) == 4
    assert len({tuple(sorted(c.items())) for c in result.counts}) == 4


def test_neighbouring_seeds_do_not_share_qpus_shifted_by_one(monkeypatch):
    # #635: with `seed + k`, QPU k of seed s ran with the seed of QPU k - 1 of
    # seed s + 1, so repetitions seeded 0, 1, 2, ... overlapped across QPUs;
    # now they meet only by a SplitMix64 collision (chance about 2**-63).
    runs = {}
    for seed in (40, 41):
        fake = FakeCunqa()
        _run(fake, monkeypatch, seed=seed, n_qpus=3)
        runs[seed] = [run["options"]["seed"] for run in fake.runs]
    assert all(runs[40][k] != runs[41][k - 1] for k in (1, 2))
    assert not set(runs[40]) & set(runs[41])


def test_every_qpu_seed_is_inside_the_aer_range(monkeypatch):
    # CUNQA's vQPUs are Aer-based: the largest seed they take is 2**63 - 1, and
    # every QPU's seed is masked to 63 bits.
    fake = FakeCunqa()
    _run(fake, monkeypatch, seed=_MASK, n_qpus=3)
    seeds = [run["options"]["seed"] for run in fake.runs]
    assert seeds == [_qpu_seed(_MASK, k) for k in range(3)]
    assert seeds[0] == _MASK and all(0 <= s <= _MASK for s in seeds)


@pytest.mark.parametrize("seed", [2**63, 2**64 - 1])
def test_a_seed_of_two_to_the_63_or_more_is_rejected_before_any_qpu(monkeypatch, seed):
    # C-7, #393: it used to reach the QPUs masked to 63 bits, so it reported a
    # seed Aer never received. Now it is a ConfigurationError (a ValueError)
    # raised before CUNQA is touched: no family is raised and nothing runs.
    fake = FakeCunqa()
    with pytest.raises(
        polypus.ConfigurationError,
        match=rf"seed {seed} is out of range for CUNQA's simulated QPUs "
        r'\(infrastructure="cunqa" or target=polypus\.Cunqa\(\.\.\.\)\)',
    ):
        _run(fake, monkeypatch, seed=seed)
    assert fake.calls == []
    assert fake.runs == []


def test_unseeded_run_reports_a_seed_that_replays_it(monkeypatch):
    # C-7: `seed=None` draws one; the reported seed reproduces the counts.
    first = _run(FakeCunqa(), monkeypatch)
    assert isinstance(first.seed, int)
    replay = _run(FakeCunqa(), monkeypatch, seed=first.seed)
    assert replay.counts == first.counts


def test_qiskit_circuit_runs_as_given(monkeypatch):
    qc = QuantumCircuit(2, 2)
    qc.x(1)
    qc.measure([0, 1], [0, 1])
    fake = FakeCunqa()
    result = _run(fake, monkeypatch, qc=qc, seed=1, shots=20)
    assert result.counts == [{"10": 10}, {"10": 10}]
    assert result.merged_counts == {"10": 20}


def _foreign_if_test():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(1)
    qc.measure(1, 1)
    return qc


def _foreign_reset():
    qc = QuantumCircuit(1, 1)
    qc.x(0)
    qc.reset(0)
    qc.measure(0, 0)
    return qc


_QASM_IF = (
    'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\ncreg c[2];\nx q[0];\n'
    "measure q[0] -> c[0];\nif(c==1) x q[1];\nmeasure q[1] -> c[1];\n"
)

# What the CUNQA path raises for a dynamic circuit (ADR 0011, C-4).
_DYNAMIC_REASON = 'infrastructure="cunqa" does not run dynamic circuits'


@pytest.mark.parametrize(
    "make",
    [
        _foreign_if_test,
        _foreign_reset,
        lambda: polypus.Circuit(1).measure(0, 0).x(0),
        lambda: _QASM_IF,
    ],
    ids=["qiskit_if_test", "qiskit_reset", "native_measure_x", "qasm_if"],
)
def test_cunqa_rejects_foreign_dynamic_qiskit_circuit(monkeypatch, make):
    # CUNQA's dynamic executor drops conditions and resets without an error,
    # so a dynamic circuit, a foreign Qiskit one included, is a CunqaError
    # raised before any QPU is raised: no `qraise`, no job.
    fake = FakeCunqa()
    with pytest.raises(polypus.CunqaError, match=_DYNAMIC_REASON):
        _run(fake, monkeypatch, qc=make(), seed=1)
    assert fake.calls == []
    assert fake.runs == []


def test_train_rejects_a_dynamic_template_before_any_qpu(monkeypatch):
    fake = FakeCunqa().install(monkeypatch)
    with pytest.raises(polypus.CunqaError, match=_DYNAMIC_REASON):
        polypus.train(
            polypus.Circuit(1).ry(0, polypus.Param(0)).measure(0, 0).x(0),
            polypus.DE(generations=1, population_size=4),
            shots=16,
            n_qpus=2,
            dimensions=1,
            expectation_function=lambda bits: float(bits == "1"),
            infrastructure="cunqa",
            nodes=1,
            cores_per_qpu=1,
            id="cunqa_dynamic",
            backend="aer",
            seed=3,
        )
    assert fake.calls == []


@pytest.mark.parametrize("make", [_foreign_if_test, _foreign_reset])
def test_the_seal_rejects_a_dynamic_circuit_it_is_handed(monkeypatch, make):
    # The seal's own check, for a circuit that reaches `run_qcs` without the
    # entry points' (a QML model's circuits): still no job.
    fake = FakeCunqa().install(monkeypatch)
    from polypus_python.cunqa import Cunqa

    fake.qraise(1, "00:10:00", family="fam")
    before = fake.names()
    with pytest.raises(polypus.CunqaError, match=_DYNAMIC_REASON):
        Cunqa().run_qcs(qcs=[make()], shots=8, family_id="fam")
    # Refused before the seal looks up a QPU, converts or runs anything.
    assert fake.names() == before
    assert fake.runs == []


def test_qpus_are_dropped_when_a_job_fails(monkeypatch):
    # The reservation is released even when the run raises (RAII, C-1).
    fake = FakeCunqa(run_error=RuntimeError("vQPU crashed"))
    with pytest.raises(RuntimeError, match="vQPU crashed"):
        _run(fake, monkeypatch, seed=1)
    assert fake.names()[-1] == "qdrop"
    assert fake.dropped == list(fake.families)


def _train(id="cunqa_flow"):
    # DE with a population of 4 on 2 QPUs: one wave of 4 by default.
    return polypus.train(
        polypus.Circuit(1).ry(0, polypus.Param(0)).measure_all(),
        polypus.DE(generations=1, population_size=4),
        shots=16,
        n_qpus=2,
        dimensions=1,
        expectation_function=lambda bits: float(bits == "1"),
        infrastructure="cunqa",
        nodes=1,
        cores_per_qpu=1,
        id=id,
        backend="aer",
        seed=3,
    )


def test_train_runs_each_wave_on_the_family(monkeypatch):
    # A DE population is evaluated in waves on the one family raised for
    # the whole training, each QPU seeded as in waves of n_qpus circuits.
    fake = FakeCunqa().install(monkeypatch)
    result = _train()
    names = fake.names()
    assert names.count("qraise") == 1 and names[-1] == "qdrop"
    assert fake.dropped == [result.id]
    assert len(fake.runs) >= 4
    for run in fake.runs:
        assert run["options"]["shots"] == 16
        assert run["qpu"].family == result.id
    # Within a wave, QPU i gets the wave's seed on QPU 0 and its stream on the
    # others; the first wave's seed is the run's, the next ones their own
    # (C-7, test_seed_streams.py).
    first, second = fake.runs[:2], fake.runs[2:4]
    assert [run["options"]["seed"] for run in first] == [3, _qpu_seed(3, 1)]
    wave = _stream_seed(3, 1)
    assert [run["options"]["seed"] for run in second] == [
        _qpu_seed(wave, 0),
        _qpu_seed(wave, 1),
    ]


def test_two_circuits_per_qpu_by_default_share_one_wave(monkeypatch):
    # #437: CUNQA 3.0.0's vQPUs queue their jobs (one at a time, first in first
    # out), so a wave sends two circuits to each QPU and gathers them once.
    fake = FakeCunqa().install(monkeypatch)
    _train()
    names = fake.names()
    assert names[: names.index("gather")].count("run") == 4
    assert [run["qpu"].index for run in fake.runs[:4]] == [0, 1, 0, 1]


def _qml_model():
    theta, x = QiskitParameter("theta"), QiskitParameter("x")
    feature_map = QuantumCircuit(1)
    feature_map.ry(x, 0)
    ansatz = QuantumCircuit(1)
    ansatz.ry(theta, 0)
    return feature_map, ansatz


def _on_cunqa(name, circuits_per_qpu):
    # Each entry point on 3 QPUs, with batches that do not fill every QPU.
    target = polypus.Cunqa(nodes=1, cores_per_qpu=1, circuits_per_qpu=circuits_per_qpu)
    one_bit = {"expectation_function": lambda bits: float(bits == "1")}
    if name == "run_quantum_circuit":
        result = polypus.run_quantum_circuit(
            _uniform3(), shots=64, n_qpus=3, target=target, seed=3
        )
        return result.counts
    if name == "train":
        result = polypus.train(
            polypus.Circuit(1).ry(0, polypus.Param(0)).measure_all(),
            polypus.DE(generations=2, population_size=7),
            shots=16,
            n_qpus=3,
            dimensions=1,
            target=target,
            id="per_qpu",
            seed=3,
            **one_bit,
        )
        return result.best_params, result.best_fitness
    feature_map, ansatz = _qml_model()
    if name == "qml.train":
        result = polypus.qml.train(
            feature_map,
            ansatz,
            [[0.1], [0.4], [0.7]],
            polypus.DE(generations=2, population_size=5),
            shots=16,
            n_qpus=3,
            dimensions=1,
            target=target,
            id="per_qpu",
            seed=3,
            **one_bit,
        )
        return result.best_params, result.best_fitness
    result = polypus.qml.predict(
        feature_map,
        ansatz,
        [[0.1], [0.2], [0.3], [0.4], [0.5], [0.6], [0.7]],
        [0.4],
        shots=16,
        n_qpus=3,
        target=target,
        seed=3,
    )
    return result.counts


@pytest.mark.parametrize("circuits_per_qpu", [2, 3])
@pytest.mark.parametrize(
    "name", ["run_quantum_circuit", "train", "qml.train", "qml.predict"]
)
def test_seeded_results_do_not_depend_on_circuits_per_qpu(
    monkeypatch, name, circuits_per_qpu
):
    # C-7: a wave of k * n_qpus circuits is seeded as k waves of n_qpus
    # circuits were, so every circuit runs on the same QPU with the same seed.
    def run(k):
        fake = FakeCunqa().install(monkeypatch)
        value = _on_cunqa(name, k)
        runs = [(run["qpu"].index, run["options"]["seed"]) for run in fake.runs]
        return value, runs, fake.names().count("gather")

    one, many = run(1), run(circuits_per_qpu)
    assert many[:2] == one[:2]
    if name != "run_quantum_circuit":
        # One circuit's shots split across the QPUs: a single wave either way.
        assert many[2] < one[2]


@pytest.mark.parametrize(
    ("tag", "first_wave"), [("2.4.0", 2), ("3.0.0", 4), ("3.1.0", 4)]
)
def test_a_qpu_gets_a_second_job_only_on_a_cunqa_that_queues_them(
    monkeypatch, tag, first_wave
):
    # CUNQA 2.4's vQPU server shares one ZeroMQ socket between two threads
    # without a lock, safe only with one job in flight: there, a wave is
    # gathered one job per QPU at a time. Same seeds, same result (C-7).
    fake = FakeCunqa(tag).install(monkeypatch)
    result = _train()
    names = fake.names()
    assert names[: names.index("gather")].count("run") == first_wave
    reference = FakeCunqa("3.0.0").install(monkeypatch)
    expected = _train()
    assert (result.best_params, result.best_fitness) == (
        expected.best_params,
        expected.best_fitness,
    )
    seeds = [run["options"]["seed"] for run in fake.runs]
    assert seeds == [run["options"]["seed"] for run in reference.runs]


def test_a_family_without_qpus_is_a_clear_error(monkeypatch):
    fake = FakeCunqa().install(monkeypatch)
    from polypus_python.cunqa import Cunqa

    fake.qraise(0, "00:10:00", family="empty")
    with pytest.raises(RuntimeError, match="CUNQA family 'empty' has no QPUs"):
        Cunqa().run_qcs(qcs=[_ONE_QUBIT], shots=8, family_id="empty", seeds=[1])


def test_a_family_that_was_empty_once_is_looked_up_again(monkeypatch):
    # An empty lookup is not cached: the family's QPUs can appear later.
    fake = FakeCunqa().install(monkeypatch)
    from polypus_python.cunqa import Cunqa

    def wave():
        return Cunqa().run_qcs(qcs=[_ONE_QUBIT], shots=8, family_id="late", seeds=[1])

    fake.qraise(1, "00:10:00", family="late")
    qpus, fake.families["late"] = fake.families["late"], []
    with pytest.raises(RuntimeError, match="has no QPUs"):
        wave()
    fake.families["late"] = qpus
    assert wave() == [{"1": 8}]


def test_a_qdrop_without_a_signature_gets_one_job_per_qpu(monkeypatch):
    # `inspect.signature` raises for some C-level callables. Whether that CUNQA
    # queues jobs is then unknown, so each QPU has one job in flight.
    fake = FakeCunqa("3.0.0").install(monkeypatch)
    import polypus_python.cunqa as seal

    class NoSignature:
        __signature__ = "not a signature"

        def __call__(self, *families):
            return fake.qdrop(*families)

    monkeypatch.setattr(seal, "qdrop", NoSignature())
    fake.qraise(2, "00:10:00", family="fam")
    counts = seal.Cunqa().run_qcs(
        qcs=[_ONE_QUBIT] * 4, shots=8, family_id="fam", seeds=[1, 2, 3, 4]
    )
    assert counts == [{"1": 8}] * 4
    names = fake.names()
    assert names[: names.index("gather")].count("run") == 2


def test_get_qpus_runs_once_per_family(monkeypatch):
    # #437: the QPU handles are looked up once per family, not once per wave.
    fake = FakeCunqa().install(monkeypatch)
    _train()
    assert len(fake.runs) >= 4
    assert fake.names().count("get_QPUs") == 1


_ONE_QUBIT = (
    'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[1];\ncreg c[1];\n'
    "x q[0];\nmeasure q[0] -> c[0];\n"
)


@pytest.mark.parametrize(
    "stage,error",
    [
        ("run", RuntimeError("vQPU crashed")),
        ("gather", RuntimeError("vQPU crashed")),
        ("gather", KeyboardInterrupt()),
    ],
    ids=["run", "gather", "gather_interrupted"],
)
def test_failed_wave_refreshes_the_qpus(monkeypatch, stage, error):
    # #437: after a wave fails or is interrupted in `run` or `gather`, the next
    # wave looks the family's QPUs up again instead of trusting the cached
    # handles. Seal level: on the Rust side a failed wave ends the run.
    fake = FakeCunqa().install(monkeypatch)
    from polypus_python.cunqa import Cunqa

    fake.qraise(2, "00:10:00", family="fam")

    def wave():
        return Cunqa().run_qcs(qcs=[_ONE_QUBIT], shots=8, family_id="fam", seeds=[1])

    assert wave() == wave() == [{"1": 8}]
    assert fake.names().count("get_QPUs") == 1

    setattr(fake, f"{stage}_error", error)
    with pytest.raises(type(error)):
        wave()
    setattr(fake, f"{stage}_error", None)
    assert wave() == [{"1": 8}]
    assert fake.names().count("get_QPUs") == 2


def test_family_raised_again_after_qdrop_gets_its_new_qpus(monkeypatch):
    # #437: `qdrop` forgets the family's handles, so a family raised again
    # under the same name is looked up afresh (the fake rejects stale QPUs).
    fake = FakeCunqa().install(monkeypatch)
    from polypus_python.cunqa import Cunqa

    def wave():
        return Cunqa().run_qcs(qcs=[_ONE_QUBIT], shots=8, family_id="fam", seeds=[1])

    fake.qraise(2, "00:10:00", family="fam")
    assert wave() == [{"1": 8}]
    Cunqa().drop_qpus(family="fam")
    fake.qraise(2, "00:10:00", family="fam")
    assert wave() == [{"1": 8}]
    assert fake.names().count("get_QPUs") == 2
    assert fake.runs[-1]["qpu"] is fake.families["fam"][0]


def test_fake_raises_a_dropped_family_again_with_new_qpus():
    fake = FakeCunqa()
    family = fake.qraise(1, "00:10:00", family="f")
    stale = fake.get_QPUs(family=family)[0]
    fake.qdrop(family)
    fake.qraise(1, "00:10:00", family="f")
    measured = QuantumCircuit(1, 1)
    measured.measure(0, 0)
    with pytest.raises(TypeError, match="live family"):
        fake.run(measured, stale, shots=4)
    job = fake.run(measured, fake.get_QPUs(family=family)[0], shots=4)
    assert job.counts == {"0": 4}


def test_uneven_shot_split_gives_every_replica_its_own_qpu_and_seed(monkeypatch):
    fake = FakeCunqa()
    result = _run(fake, monkeypatch, seed=11, shots=10, n_qpus=3)
    assert [sum(c.values()) for c in result.counts] == [4, 3, 3]
    assert sorted(run["qpu"].index for run in fake.runs) == [0, 1, 2]
    by_qpu = {run["qpu"].index: run["options"]["seed"] for run in fake.runs}
    assert by_qpu == {k: _qpu_seed(11, k) for k in range(3)}


def test_run_qcs_refuses_a_seed_count_that_is_not_the_circuit_count(monkeypatch):
    # C-1: the Rust side sends one seed per circuit; anything else is a
    # contract break, refused before any job runs.
    fake = FakeCunqa().install(monkeypatch)
    from polypus_python.cunqa import Cunqa

    fake.qraise(2, "00:10:00", family="fam")
    with pytest.raises(ValueError, match="2 seed"):
        Cunqa().run_qcs(qcs=[_ONE_QUBIT], shots=8, family_id="fam", seeds=[1, 2])
    with pytest.raises(ValueError, match="0 seed"):
        Cunqa().run_qcs(qcs=[_ONE_QUBIT], shots=8, family_id="fam", seeds=[])
    assert fake.runs == []


def test_fewer_shots_than_qpus_runs_only_the_replicas_with_shots(monkeypatch):
    # C-3, as on the local backend: a replica apportioned no shots runs
    # nothing and is an empty dict, so `counts` stays `n_qpus` long.
    fake = FakeCunqa()
    result = _run(fake, monkeypatch, seed=11, shots=2, n_qpus=3)
    assert [sum(c.values()) for c in result.counts] == [1, 1, 0]
    assert result.counts[2] == {}
    assert sorted(run["qpu"].index for run in fake.runs) == [0, 1]


def test_run_qcs_returning_the_wrong_shape_is_backend_error(monkeypatch):
    # C-1: a seam call that succeeds with something other than
    # list[dict[str, int]] is a Rust-side conversion failure, as on the local
    # path (test_seam_extraction.py); the QPUs are still released.
    import polypus_python

    fake = FakeCunqa()
    monkeypatch.setattr(polypus_python, "run_qcs", lambda *a, **k: ["not", "dicts"])
    with pytest.raises(polypus.BackendError, match="list\\[dict\\[str, int\\]\\]"):
        _run(fake, monkeypatch, seed=1)
    assert fake.names()[-1] == "qdrop"
    assert fake.dropped == list(fake.families)


def test_several_registers_give_one_key_without_spaces(monkeypatch):
    # CUNQA 3.0.0 keys this "00 010" (#304).
    qasm = (
        'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\ncreg a[2];\ncreg b[3];\n'
        "x q[1];\nmeasure q[1] -> a[1];\n"
    )
    result = _run(FakeCunqa(), monkeypatch, qc=qasm, seed=1, shots=8)
    assert result.merged_counts == {"00010": 8}


def test_fake_fails_a_circuit_without_measurements_like_cunqa():
    # So the seal's read-out, not the fake, is what the next test pins.
    fake = FakeCunqa()
    family = fake.qraise(1, "00:10:00", family="f")
    job = fake.run(QuantumCircuit(2), fake.get_QPUs(family=family)[0], shots=4)
    with pytest.raises(RuntimeError) as error:
        fake.gather([job])
    assert str(error.value) == NO_COUNTS_ERROR


@pytest.mark.parametrize("n_qpus", [1, 2])
def test_circuit_without_measurements_reads_the_full_register(monkeypatch, n_qpus):
    # #253
    qc = polypus.Circuit(2).x(0)
    result = _run(FakeCunqa(), monkeypatch, qc=qc, seed=3, shots=8, n_qpus=n_qpus)
    assert len(result.counts) == n_qpus
    assert result.merged_counts == {"01": 8}


@pytest.mark.parametrize("form", CIRCUIT_FORMS)
@pytest.mark.parametrize(
    "name,qasm2,qasm3,key", WIDE_REGISTERS, ids=[c[0] for c in WIDE_REGISTERS]
)
def test_declared_classical_width_is_kept(monkeypatch, name, qasm2, qasm3, key, form):
    # #304
    qc = circuit_in_form(form, qasm2, qasm3)
    result = _run(FakeCunqa(), monkeypatch, qc=qc, seed=5, shots=8)
    assert result.merged_counts == {key: 8}

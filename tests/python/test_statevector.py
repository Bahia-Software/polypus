"""
Cross-validation of the pure-Rust ``polypus-sim`` statevector backend against
Qiskit's reference simulator (``qiskit.quantum_info.Statevector``).

``polypus.statevector(circuit, params)`` runs the native Rust backend directly
on a ``polypus.Circuit`` (no OpenQASM round-trip). Here we build the *same*
circuit independently with Qiskit gate calls and assert the amplitudes match to
1e-10. The randomized test exercises the whole gate set over many circuits.

Both backends use the little-endian convention (qubit 0 is the least-significant
bit), so the amplitude arrays are compared directly — and both are NumPy arrays
of ``complex128`` (``test_returns_a_complex128_numpy_array`` pins the Polypus
side, which the ``np.asarray`` in ``_compare`` would otherwise not notice).

The two tests at the end cover the *qubit ceiling* at the seam (issue #86): the
dense statevector backend caps circuits at ``polypus_sim::MAX_QUBITS``
(30 ≈ 16 GiB) and must reject anything larger with a ``ValueError`` before
allocating — the Python-visible half of the guard already tested in Rust
(``crates/polypus-sim/tests/scalability.rs``).
"""

import math
import random
import time

import numpy as np
import pytest

qiskit = pytest.importorskip("qiskit")
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

PI = math.pi


def _compare(polypus_amps, qc, atol=1e-10):
    """Assert polypus amplitudes equal Qiskit's reference statevector."""
    got = np.asarray(polypus_amps, dtype=complex)
    ref = Statevector(qc).data
    assert got.shape == ref.shape, f"shape {got.shape} != {ref.shape}"
    assert np.allclose(got, ref, atol=atol), (
        f"\npolypus = {np.round(got, 4)}\nqiskit  = {np.round(ref, 4)}"
    )


def test_returns_a_complex128_numpy_array():
    """The `2^n` amplitudes cross the seam as a `numpy.ndarray` of `complex128`,
    not as a `list` of boxed Python `complex` objects: it is the dtype every
    consumer wants (NumPy, and Qiskit's own `Statevector.data`) and it is far
    cheaper to hand over, because the Rust buffer is moved into the array instead
    of being converted element by element (measured at 26-30 qubits: a gateless
    30-qubit call went from 29.7s to 5.0s — see `docs/ENGINEERING.md` §4).

    Asserted on its own because the correctness tests above all funnel through
    `np.asarray`, which accepts a list just as happily and would therefore not
    catch a regression to the old return type."""
    import polypus

    amps = polypus.statevector(polypus.Circuit(3).h(0).cx(0, 1))

    assert isinstance(amps, np.ndarray), f"expected np.ndarray, got {type(amps)!r}"
    assert amps.dtype == np.complex128, f"expected complex128, got {amps.dtype}"
    assert amps.shape == (8,), (
        f"expected one amplitude per basis state; got {amps.shape}"
    )


def test_bell_matches_qiskit():
    import polypus

    p = polypus.Circuit(2).h(0).cx(0, 1)
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    _compare(polypus.statevector(p), qc)


def test_ghz_matches_qiskit():
    import polypus

    p = polypus.Circuit(3).h(0).cx(0, 1).cx(1, 2)
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    _compare(polypus.statevector(p), qc)


def test_single_qubit_gate_zoo():
    import polypus

    p = (
        polypus.Circuit(1)
        .h(0)
        .t(0)
        .s(0)
        .rx(0, 0.3)
        .ry(0, -1.1)
        .rz(0, 0.7)
        .u(0, 0.5, 1.2, -0.4)
    )
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.t(0)
    qc.s(0)
    qc.rx(0.3, 0)
    qc.ry(-1.1, 0)
    qc.rz(0.7, 0)
    qc.u(0.5, 1.2, -0.4, 0)
    _compare(polypus.statevector(p), qc)


def test_two_qubit_interactions():
    import polypus

    p = polypus.Circuit(2).h(0).h(1).rzz(0, 1, 0.9).rxx(0, 1, -0.6).cz(0, 1)
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.h(1)
    qc.rzz(0.9, 0, 1)
    qc.rxx(-0.6, 0, 1)
    qc.cz(0, 1)
    _compare(polypus.statevector(p), qc)


def test_parameterized_binding_matches():
    import polypus

    # Param(0) is reused to confirm shared bindings resolve identically.
    p = (
        polypus.Circuit(3)
        .h(0)
        .rzz(0, 1, polypus.Param(0))
        .rx(2, polypus.Param(1))
        .ry(1, polypus.Param(0))
    )
    vals = [0.31, 1.27]
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.rzz(vals[0], 0, 1)
    qc.rx(vals[1], 2)
    qc.ry(vals[0], 1)
    _compare(polypus.statevector(p, vals), qc)


def test_qaoa_layer_matches():
    import polypus

    edges = [(0, 1), (1, 2), (2, 3), (3, 0)]
    beta, gamma = 0.8, 0.4

    p = polypus.Circuit(4)
    for q in range(4):
        p = p.h(q)
    for a, b in edges:
        p = p.rzz(a, b, gamma)
    for q in range(4):
        p = p.rx(q, beta)

    qc = QuantumCircuit(4)
    for q in range(4):
        qc.h(q)
    for a, b in edges:
        qc.rzz(gamma, a, b)
    for q in range(4):
        qc.rx(beta, q)

    _compare(polypus.statevector(p), qc)


def _distinct_pair(n, rng):
    a = rng.randrange(n)
    b = rng.randrange(n)
    while b == a:
        b = rng.randrange(n)
    return a, b


def _apply_random_gate(p, qc, n, rng):
    """Apply one identical random gate to the polypus and Qiskit circuits."""
    single = ["h", "x", "y", "z", "s", "t", "sdg", "tdg"]
    rot = ["rx", "ry", "rz"]
    two = ["cx", "cz"]
    two_param = ["rzz", "rxx"]
    pool = single + rot + ["u"]
    if n >= 2:
        pool += two + two_param

    g = rng.choice(pool)
    if g in single:
        q = rng.randrange(n)
        p = getattr(p, g)(q)
        getattr(qc, g)(q)
    elif g in rot:
        q = rng.randrange(n)
        th = rng.uniform(-PI, PI)
        p = getattr(p, g)(q, th)
        getattr(qc, g)(th, q)
    elif g == "u":
        q = rng.randrange(n)
        a, b, c = (rng.uniform(-PI, PI) for _ in range(3))
        p = p.u(q, a, b, c)
        qc.u(a, b, c, q)
    elif g in two:
        a, b = _distinct_pair(n, rng)
        p = getattr(p, g)(a, b)
        getattr(qc, g)(a, b)
    else:  # two_param
        a, b = _distinct_pair(n, rng)
        th = rng.uniform(-PI, PI)
        p = getattr(p, g)(a, b, th)
        getattr(qc, g)(th, a, b)
    return p


def test_random_circuits_match_qiskit():
    import polypus

    rng = random.Random(2024)
    for _ in range(25):
        n = rng.randint(1, 5)
        depth = rng.randint(5, 30)
        p = polypus.Circuit(n)
        qc = QuantumCircuit(n)
        for _ in range(depth):
            p = _apply_random_gate(p, qc, n, rng)
        _compare(polypus.statevector(p), qc)


def test_long_diagonal_run_matches_qiskit():
    """A diagonal-heavy circuit whose single run of consecutive diagonal gates is
    far longer than the backend's fusion cap (``MAX_FUSED_DIAGONAL_RUN`` = 64):
    the native path fuses such a run into one buffer pass (chunked at the cap),
    and its ``statevector`` output must stay bit-for-bit what applying the gates
    one at a time gives — which Qiskit's reference computes gate by gate.

    The run mixes every diagonal instruction (``z, s, t, sdg, tdg, rz`` and
    ``cz, rzz, cp``) on varied qubits, over a non-trivial (superposed) input so
    the phases actually matter. The register has 8 qubits because the backend
    fuses nothing on fewer (#425)."""
    import polypus

    n = 8
    p = polypus.Circuit(n)
    qc = QuantumCircuit(n)
    for q in range(n):
        p = p.h(q)
        qc.h(q)

    # 150 > 64: one unbroken diagonal run spanning several fused passes.
    for k in range(150):
        q = k % n
        r = (k + 1) % n
        kind = k % 9
        if kind == 0:
            p = p.z(q)
            qc.z(q)
        elif kind == 1:
            p = p.s(q)
            qc.s(q)
        elif kind == 2:
            p = p.t(q)
            qc.t(q)
        elif kind == 3:
            p = p.sdg(q)
            qc.sdg(q)
        elif kind == 4:
            p = p.tdg(q)
            qc.tdg(q)
        elif kind == 5:
            th = 0.1 * k
            p = p.rz(q, th)
            qc.rz(th, q)
        elif kind == 6:
            p = p.cz(q, r)
            qc.cz(q, r)
        elif kind == 7:
            th = -0.07 * k
            p = p.rzz(q, r, th)
            qc.rzz(th, q, r)
        else:
            th = 0.05 * k
            p = p.cp(q, r, th)
            qc.cp(th, q, r)

    _compare(polypus.statevector(p), qc)


def test_dense_fusion_mixed_matches_qiskit():
    """A hardware-efficient-ansatz shape (the circuit the dense connected-qubit
    fusion of issue #132 targets) with diagonal gates interleaved, so the fused
    dense path, the diagonal-run path (#131) and the flush-on-boundary logic
    between them are all exercised in one circuit.

    Each layer applies ``rx``/``ry`` on every qubit and a brickwork of ``cx``
    entanglers (so rotations fuse with the ``cx`` they share a qubit with into one
    composed 2-qubit matrix), then a run of diagonal gates (``rz``/``cz``/``rzz``)
    that forces the open dense components to flush before it. The fused native
    output must stay bit-for-bit what applying every gate one at a time gives —
    which Qiskit computes gate by gate — to 1e-10. The register has 8 qubits
    because the backend fuses nothing on fewer (#425), and the rotations make
    every group heavy enough for its cost rule to compose it."""
    import polypus

    n = 8
    p = polypus.Circuit(n)
    qc = QuantumCircuit(n)
    for layer in range(4):
        for q in range(n):
            a = 0.3 + 0.1 * layer + 0.05 * q
            b = -0.2 - 0.07 * q
            p = p.rx(q, a).ry(q, b)
            qc.rx(a, q)
            qc.ry(b, q)
        # Brickwork entanglers: pairing alternates each layer so a cx bridges
        # components built in the previous layer, forcing >2-qubit flushes.
        for s in range(layer % 2, n - 1, 2):
            p = p.cx(s, s + 1)
            qc.cx(s, s + 1)
        # A diagonal run: a hard boundary that flushes the open dense components.
        for q in range(n):
            r = (q + 1) % n
            p = p.rz(q, 0.11 * (q + 1)).cz(q, r).rzz(q, r, -0.09 * (layer + 1))
            qc.rz(0.11 * (q + 1), q)
            qc.cz(q, r)
            qc.rzz(-0.09 * (layer + 1), q, r)

    _compare(polypus.statevector(p), qc)


def test_fusion_false_matches_fusion_true_and_qiskit():
    """``fusion=False`` opts out of both fusion mechanisms (#131, #132) for a
    strictly gate-by-gate simulation of exactly the circuit as written.
    Fusion only changes performance, never the result, so on a circuit shaped
    to trigger both mechanisms (dense connected components *and* a diagonal
    run — the same shape as ``test_dense_fusion_mixed_matches_qiskit``) the
    unfused output must still match Qiskit, and therefore the fused output
    too. The register has 8 qubits because the backend fuses nothing on fewer
    (#425)."""
    import polypus

    n = 8
    p = polypus.Circuit(n)
    qc = QuantumCircuit(n)
    for q in range(n):
        p = p.rx(q, 0.3 + 0.1 * q).ry(q, -0.2 - 0.05 * q)
        qc.rx(0.3 + 0.1 * q, q)
        qc.ry(-0.2 - 0.05 * q, q)
    for s in range(0, n - 1, 2):
        p = p.cx(s, s + 1)
        qc.cx(s, s + 1)
    for q in range(n):
        r = (q + 1) % n
        p = p.rz(q, 0.11 * (q + 1)).cz(q, r).rzz(q, r, -0.09)
        qc.rz(0.11 * (q + 1), q)
        qc.cz(q, r)
        qc.rzz(-0.09, q, r)

    fused = polypus.statevector(p)
    unfused = polypus.statevector(p, fusion=False)
    _compare(unfused, qc)
    assert np.allclose(fused, unfused, atol=1e-10)


# ``polypus_sim::MAX_QUBITS``. Not exposed to Python (the constant belongs to the
# simulator, not to the seam), so it is mirrored here — keep both in sync.
_MAX_QUBITS = 40


def test_qubit_ceiling_is_documented_at_the_seam():
    """The ceiling has to be discoverable from Python, not only from the Rust
    source: `help(polypus.statevector)` must state it."""
    import polypus

    doc = polypus.statevector.__doc__ or ""
    assert "MAX_QUBITS" in doc and str(_MAX_QUBITS) in doc, (
        f"statevector.__doc__ must document the qubit ceiling; got:\n{doc}"
    )


# Above the ceiling: 41 is the first rejected value (32 TiB) and 64 exceeds
# addressable memory entirely — an unguarded run would not merely be slow, it
# would take the interpreter down with it. Between 31 and 40 qubits the memory
# budget decides instead (issue #428, see test_memory_budget.py).
@pytest.mark.parametrize("num_qubits", [_MAX_QUBITS + 1, 64])
def test_rejects_circuits_above_the_qubit_ceiling(num_qubits):
    """`statevector` must refuse a circuit larger than the backend's ceiling
    with a `ValueError` (contract C-1's failure mode), raised *before* the
    `2^n` allocation is attempted."""
    import polypus

    qc = polypus.Circuit(num_qubits).h(0)

    start = time.perf_counter()
    with pytest.raises(ValueError) as excinfo:
        polypus.statevector(qc)
    elapsed = time.perf_counter() - start

    message = str(excinfo.value)
    assert str(num_qubits) in message and str(_MAX_QUBITS) in message, (
        f"the error must name the requested count and the limit; got: {message!r}"
    )
    assert "qubit" in message.lower(), f"unexpected error message: {message!r}"
    # The guard is a single comparison, so the call returns essentially
    # instantly. A slow failure would mean allocation was attempted first.
    assert elapsed < 1.0, (
        f"rejection took {elapsed:.3f}s — the guard must fire before any "
        f"2^{num_qubits} allocation"
    )


@pytest.mark.parametrize(
    "build",
    [
        lambda c: c.measure(0, 0).x(0),
        lambda c: c.h(0).measure_all().x(1),
    ],
    ids=["measure_then_x", "measure_all_then_x"],
)
def test_rejects_a_dynamic_circuit(build):
    """A gate after a measurement makes the circuit dynamic (contract C-4, ADR
    0011): it has no single final state, so `statevector` refuses it with the
    `ValueError` its other circuit errors raise, never a no-op measurement.
    The circuit is as wide as the ceiling allows: refused before the memory
    budget, the allocation or a gate (a later refusal would raise the budget's
    error or take far longer)."""
    import polypus

    qc = build(polypus.Circuit(_MAX_QUBITS))
    start = time.perf_counter()
    with pytest.raises(ValueError, match="does not support dynamic circuits"):
        polypus.statevector(qc)
    assert time.perf_counter() - start < 1.0

"""
Native against Aer on dynamic circuits (ADR 0011): the same distribution.

Each circuit runs through ``polypus.run_quantum_circuit`` on Aer (the
OpenQASM 2.0 export) and on the native branch-splitting simulator, 8192 shots
each. The two count maps must have the same key width, and a two-sample
chi-squared test must not reject equality at p = 1e-6. Where the distribution
is known, each backend is also checked against it. A failure is a bug in one
backend, not noise: the seeds are fixed, so the outcome is reproducible.

The random set is 20 circuits on 3 qubits with 10 instructions each, from a
fixed seed. ``POLYPUS_DYNAMIC_HARNESS_EXTENDED=1`` adds 200 more, up to 5
qubits and 16 instructions, and the semiclassical Shor check for N = 21
(``just dynamic-aer`` sets it).
"""

import math
import os
import random
import time

import polypus
import pytest

SHOTS = 8192
P_MIN = 1e-6
# Cells whose two counts add up to less than this are pooled into one cell, so
# that the chi-squared approximation holds.
MIN_CELL = 10


# ── chi-squared ──────────────────────────────────────────────────────────────


def _gamma_q(a, x):
    """Regularised upper incomplete gamma ``Q(a, x)``."""
    if x <= 0.0:
        return 1.0
    lead = -x + a * math.log(x) - math.lgamma(a)
    if x < a + 1.0:
        ap, total, term = a, 1.0 / a, 1.0 / a
        for _ in range(10_000):
            ap += 1.0
            term *= x / ap
            total += term
            if abs(term) < abs(total) * 1e-15:
                break
        return 1.0 - total * math.exp(lead)
    tiny = 1e-300
    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / b
    h = d
    for i in range(1, 10_000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        d = tiny if abs(d) < tiny else d
        c = b + an / c
        c = tiny if abs(c) < tiny else c
        d = 1.0 / d
        step = d * c
        h *= step
        if abs(step - 1.0) < 1e-15:
            break
    return math.exp(lead) * h


def _p_value(stat, df):
    return 1.0 if df == 0 else _gamma_q(df / 2.0, stat / 2.0)


def _pool(cells):
    """Pool the cells (tuples of counts) whose total is under ``MIN_CELL``."""
    big = [c for c in cells if sum(c) >= MIN_CELL]
    small = [c for c in cells if sum(c) < MIN_CELL]
    if small:
        big.append(tuple(map(sum, zip(*small))))
    return big


def two_sample_p(a, b):
    """P-value of "``a`` and ``b`` are draws from one distribution"."""
    na, nb = sum(a.values()), sum(b.values())
    cells = _pool([(a.get(k, 0), b.get(k, 0)) for k in sorted(set(a) | set(b))])
    ra, rb = math.sqrt(nb / na), math.sqrt(na / nb)
    stat = sum((ra * x - rb * y) ** 2 / (x + y) for x, y in cells)
    return _p_value(stat, len(cells) - 1)


def goodness_of_fit_p(counts, expected):
    """P-value of ``counts`` against ``expected`` (key -> probability)."""
    impossible = {k: n for k, n in counts.items() if expected.get(k, 0.0) == 0.0}
    if impossible:
        return 0.0
    shots = sum(counts.values())
    cells = [(counts.get(k, 0), q * shots) for k, q in expected.items() if q > 0]
    stat = sum((o - e) ** 2 / e for o, e in cells)
    return _p_value(stat, len(cells) - 1)


def test_chi2_helpers_match_known_values():
    # Upper tail of chi2(1) at 3.841 and of chi2(4) at 9.488 is 0.05.
    assert abs(_gamma_q(0.5, 3.841459 / 2) - 0.05) < 1e-5
    assert abs(_gamma_q(2.0, 9.487729 / 2) - 0.05) < 1e-5
    same = {"0": 500, "1": 500}
    assert two_sample_p(same, same) == 1.0
    assert two_sample_p({"0": 1000}, {"1": 1000}) < 1e-100
    # Two rare outcomes on one side only are pooled, not a failure.
    assert two_sample_p({"0": 995, "1": 3, "10": 2}, {"0": 1000}) > 0.01
    assert goodness_of_fit_p({"0": 10}, {"1": 1.0}) == 0.0


# ── running ──────────────────────────────────────────────────────────────────


def _counts(qc, backend, seed):
    result = polypus.run_quantum_circuit(
        qc, shots=SHOTS, infrastructure="local", backend=backend, seed=seed
    )
    [counts] = result.counts
    assert sum(counts.values()) == SHOTS, (backend, counts)
    return counts


def _width(qc):
    # Contract C-3: the implicit register's width, or a full read-out of
    # every qubit when nothing is measured (ruling R10).
    return qc.num_clbits or qc.num_qubits


def compare(qc, seed, expected=None):
    """Run ``qc`` on both backends; return the two-sample p-value."""
    assert qc.is_dynamic
    aer = _counts(qc, "aer", seed)
    native = _counts(qc, "polypus", seed + 1)
    width = _width(qc)
    for name, counts in (("aer", aer), ("native", native)):
        assert {len(k) for k in counts} == {width}, (name, counts)
        if expected is not None:
            p = goodness_of_fit_p(counts, expected)
            assert p > P_MIN, (
                f"{name} against the analytic distribution: p = {p}, {counts}"
            )
    p = two_sample_p(aer, native)
    assert p > P_MIN, f"aer and native differ: p = {p}\naer {aer}\nnative {native}"
    return p


# ── named circuits ───────────────────────────────────────────────────────────


def test_teleportation():
    theta = 1.2
    p1 = math.sin(theta / 2) ** 2
    qc = polypus.Circuit(3).ry(0, theta).h(1).cx(1, 2).cx(0, 1).h(0)
    qc.measure(0, 0).measure(1, 1)
    with qc.if_bit(1):
        qc.x(2)
    with qc.if_bit(0):
        qc.z(2)
    qc.measure(2, 2)
    # c0 and c1 uniform, c2 carries the teleported state.
    expected = {
        f"{c2}{c1}{c0}": 0.25 * (p1 if c2 else 1 - p1)
        for c0 in (0, 1)
        for c1 in (0, 1)
        for c2 in (0, 1)
    }
    compare(qc, 11, expected)


def test_active_reset():
    theta = 2.0
    p1 = math.sin(theta / 2) ** 2
    qc = polypus.Circuit(1).ry(0, theta).measure(0, 0)
    with qc.if_bit(0):
        qc.x(0)
    qc.measure(0, 1)
    compare(qc, 13, {"00": 1 - p1, "01": p1})


def test_conditional_phase_semiclassical_qpe():
    # Two-bit semiclassical QPE of P(2 pi * 3/4) on |1>: the low bit from
    # CP(2 theta), then the high bit from CP(theta) with the phase of the low
    # bit removed by a conditional P(-pi/2). Both bits are 1 on every shot.
    theta = 2 * math.pi * 3 / 4
    qc = polypus.Circuit(2).x(1).h(0).cp(0, 1, 2 * theta).h(0).measure(0, 0)
    qc.reset(0).h(0).cp(0, 1, theta)
    with qc.if_bit(0):
        qc.p(0, -math.pi / 2)
    qc.h(0).measure(0, 1)
    compare(qc, 17, {"11": 1.0})


# The three cases the native leaf-deferral rule guards (design, "Native
# simulator").
DEFERRAL_CASES = {
    # A reset after the measurement: c0 must stay uniform, not read 0.
    "reset_after_measure": (
        lambda: polypus.Circuit(2).h(0).measure(0, 0).reset(0).h(1).measure(1, 1),
        {"00": 0.25, "01": 0.25, "10": 0.25, "11": 0.25},
    ),
    # c0 is overwritten by a 1 and then read: c0 = 1, so c1 = 1, on every shot.
    "overwritten_bit": (
        lambda: _overwritten_bit(),
        {"11": 1.0},
    ),
    # A mid-circuit MeasureAll writes c0; a condition reads it.
    "mid_circuit_measure_all": (
        lambda: _measure_all_then_if(polypus.Circuit(2).h(0)),
        {"000": 0.5, "101": 0.5},
    ),
}


def _overwritten_bit():
    qc = polypus.Circuit(3).h(0).measure(0, 0).x(1).measure(1, 0)
    with qc.if_bit(0):
        qc.x(2)
    return qc.measure(2, 1)


def _measure_all_then_if(qc):
    qc.measure_all()
    with qc.if_bit(0):
        qc.x(1)
    return qc.measure(1, 2)


@pytest.mark.parametrize("name", sorted(DEFERRAL_CASES))
def test_leaf_deferral_cases(name):
    build, expected = DEFERRAL_CASES[name]
    compare(build(), 19, expected)


def test_if_bit_after_measure_all_reads_the_measured_bit():
    qc = _measure_all_then_if(polypus.Circuit(2).x(0))
    aer = _counts(qc, "aer", 23)
    native = _counts(qc, "polypus", 23)
    assert aer == native == {"101": SHOTS}


# ── semiclassical Shor ───────────────────────────────────────────────────────

# The semiclassical template on Aer against the textbook template on native,
# both read with clbit j as bit 2**j of the phase estimate y. Aer simulates a
# dynamic circuit shot by shot, so it runs fewer shots: at 1024 shots N = 15
# (11 qubits) takes about 20 s, N = 21 (13 qubits) about 130 s on 8 cores, so
# N = 21 runs with the extended set. Four rounds: a = 7 has order 4 modulo 15,
# peaks at 0, 4, 8 and 12 of 16; a = 2 has order 6 modulo 21, spread over all 16.
SHOR_ROUNDS = 4
SHOR_AER_SHOTS = 1024


def check_semiclassical_shor(a, modulus):
    from polypus.circuits.templates import (
        shor_order_finding,
        shor_order_finding_semiclassical,
    )

    semiclassical = shor_order_finding_semiclassical(a, modulus, SHOR_ROUNDS)
    aer = polypus.run_quantum_circuit(
        semiclassical,
        shots=SHOR_AER_SHOTS,
        infrastructure="local",
        backend="aer",
        seed=29,
    ).counts[0]
    textbook = shor_order_finding(a, modulus, SHOR_ROUNDS)
    for k in range(SHOR_ROUNDS):
        textbook.measure(k, k)
    native = _counts(textbook, "polypus", 31)
    assert sum(aer.values()) == SHOR_AER_SHOTS
    assert {len(k) for k in aer} == {len(k) for k in native} == {SHOR_ROUNDS}
    p = two_sample_p(aer, native)
    print(f"\nN = {modulus}: p = {p:.3g}")
    assert p > P_MIN, f"N = {modulus}: p = {p}\naer {aer}\nnative {native}"
    # The test bites: the same Aer counts read MSB-first are rejected.
    reversed_aer = {k[::-1]: n for k, n in aer.items()}
    p_reversed = two_sample_p(reversed_aer, native)
    print(f"N = {modulus}, bit-reversed: p = {p_reversed:.3g}")
    assert p_reversed < P_MIN, f"N = {modulus}: p = {p_reversed}"


def test_semiclassical_shor_n15_on_aer_matches_textbook_on_native():
    check_semiclassical_shor(7, 15)


# ── random circuits ──────────────────────────────────────────────────────────

ONE_QUBIT = ("h", "x", "s", "sx", "t")
ONE_QUBIT_ANGLE = ("rx", "ry", "rz", "p")
TWO_QUBIT = ("cx", "cz", "swap")
TWO_QUBIT_ANGLE = ("cp", "rzz", "cry")


def _unitary(rng, qc, n, kinds):
    """Append one random unitary; returns its kind."""
    two = n > 1 and rng.random() < 0.4
    if two:
        a, b = rng.sample(range(n), 2)
        if rng.random() < 0.5:
            name = rng.choice(TWO_QUBIT)
            getattr(qc, name)(a, b)
        else:
            name = rng.choice(TWO_QUBIT_ANGLE)
            getattr(qc, name)(a, b, rng.uniform(-math.pi, math.pi))
    else:
        q = rng.randrange(n)
        if rng.random() < 0.5:
            getattr(qc, rng.choice(ONE_QUBIT))(q)
        else:
            getattr(qc, rng.choice(ONE_QUBIT_ANGLE))(q, rng.uniform(-math.pi, math.pi))
    kinds.add("unitary2" if two else "unitary1")


def random_dynamic_circuit(rng, n, length):
    """A circuit of ``length`` random instructions on ``n`` qubits, then
    terminal (deferred) measurements of a random subset of the qubits.

    Returns the circuit and the set of instruction kinds it used."""
    while True:
        qc = polypus.Circuit(n)
        kinds = set()
        for _ in range(length):
            r = rng.random()
            if r < 0.40:
                _unitary(rng, qc, n, kinds)
            elif r < 0.60:
                qc.measure(rng.randrange(n), rng.randrange(n))
                kinds.add("measure")
            elif r < 0.63:
                qc.measure_all()
                kinds.add("measure_all")
            elif r < 0.75:
                qc.reset(rng.randrange(n))
                kinds.add("reset")
            else:
                inner = set()
                with qc.if_bit(rng.randrange(n)):
                    _unitary(rng, qc, n, inner)
                kinds |= {f"if_{k}" for k in inner}
        terminal = [q for q in range(n) if rng.random() < 0.6]
        for q in terminal:
            qc.measure(q, rng.randrange(n))
        if terminal:
            kinds.add("terminal_measure")
        if qc.is_dynamic:
            return qc, kinds


def _random_set(seed, count, max_qubits, length):
    rng = random.Random(seed)
    return [
        random_dynamic_circuit(rng, rng.randint(min(3, max_qubits), max_qubits), length)
        for _ in range(count)
    ]


def _check_random_set(circuits, seed):
    start = time.monotonic()
    worst, failures, kinds = 1.0, [], set()
    for i, (qc, used) in enumerate(circuits):
        kinds |= used
        try:
            p = compare(qc, seed + 2 * i)
        except AssertionError as error:
            failures.append(f"circuit {i}:\n{qc.to_qasm2()}\n{error}")
            continue
        worst = min(worst, p)
    print(
        f"\n{len(circuits)} random dynamic circuits, {SHOTS} shots per backend, "
        f"worst p-value {worst:.3g}, {time.monotonic() - start:.1f} s"
    )
    assert not failures, "\n\n".join(failures)
    return kinds


def test_random_dynamic_circuits():
    kinds = _check_random_set(_random_set(20261214, 20, 3, 10), 1000)
    # The set exercises every instruction kind it is meant to.
    assert kinds >= {
        "unitary1",
        "unitary2",
        "measure",
        "measure_all",
        "reset",
        "if_unitary1",
        "if_unitary2",
        "terminal_measure",
    }, kinds


# Defined only when asked for, not skipped: CI fails on unlisted skips.
if os.environ.get("POLYPUS_DYNAMIC_HARNESS_EXTENDED") == "1":

    def test_random_dynamic_circuits_extended():
        _check_random_set(_random_set(20261215, 200, 5, 16), 5000)

    def test_semiclassical_shor_n21_on_aer_matches_textbook_on_native():
        check_semiclassical_shor(2, 21)

"""
Ctrl+C responsiveness and GIL release during long-running calls
(issues #36, #73, #86 and #110).

Acceptance criterion: a ``KeyboardInterrupt`` takes effect *promptly* while
``polypus.train`` (native backend), ``polypus.qml.train`` (Qiskit/Aer backend)
or ``polypus.qml.Model.fit`` (native QML) is running, rather than being ignored
until the whole optimization finishes. ``polypus.train`` with
``polypus.External`` (issue #399) gets the same check, with the interrupt
landing in a batch or in the external optimizer's ``ask()``.
``polypus.train`` and ``Model.fit`` are checked again with a ``callback``
(issue #500), which attaches after every iteration. A minibatched
native QML run also re-scores its result on the whole training set at the end;
that step is checked for GIL release directly, with a background thread.

``run_quantum_circuit`` (issue #73) is covered here too: it releases the GIL
around the whole run, in both orchestration variants (``AlgorithmSingleRun``
for ``n_qpus == 1``, ``DistributeByShotsRun`` for ``n_qpus > 1``). Three
properties are asserted: a pending SIGINT surfaces as a ``KeyboardInterrupt``
(not ``COMPLETED``); it does so *during* the native simulation, not when it
ends (issue #438); and another Python thread makes real progress while a
native run is in flight (proving the GIL is actually released). Since #438 the
planner runs a long native wave (by its estimated work; the ones here are) on
a scoped thread and polls the interrupt guard from the calling thread every
25 ms; on a Ctrl+C it calls the backend's
``cancel()``, which stops the simulation at its next checkpoint. The SIGINT
children pin ``RAYON_NUM_THREADS=1`` (forcing the native statevector sim
single-threaded, see ``polypus-sim`` `parallel` kernels) so that a run's
duration does not depend on the runner's core count. The "responds" children
are sized to ~1.5s single-threaded — still in flight when SIGINT arrives
``_DELAY_BEFORE_SIGINT_S`` after READY, and inside ``_INTERRUPT_DEADLINE_S``
even if the run had to complete; the "stops mid-wave" children compare the
interrupted run against a completed one measured in the same process.

The GIL-release tests instead use a small (sub-``parallel_threshold``) circuit
that never engages the rayon pool at all, so the native run occupies a single
core and leaves the others free for the counter thread — the only configuration
in which a CPU-bound Python thread can be *observed* to make progress, and thus
prove the GIL was released, even on a 2-core runner.

``polypus.statevector`` (issue #86) gets the same GIL-release proof at the end
of this module, plus two SIGINT tests. It is interruptible mid-run too, by
its own means (issue #110): ``polypus-sim``'s gate loop polls an
injected, Python-agnostic cancellation hook, and ``statevector`` supplies one
that reacquires the GIL and calls ``py.check_signals()``, so a pending Ctrl+C
stops the simulation part-way through the gate sequence instead of waiting for
it to finish. This matters because the qubit ceiling
(``polypus_sim::MAX_QUBITS``, covered in ``test_statevector.py``) bounds a run's
*memory*, not its wall-clock time: cost scales with gates × ``2^n`` and nothing
bounds the gate count. The two tests split along that line —
``test_statevector_responds_to_sigint_mid_simulation`` proves the gate loop
itself is cut short (by comparing against a completed run of the same circuit),
while ``test_statevector_responds_to_sigint_promptly`` covers the remaining
post-run boundary, which is all a run dominated by ``Statevector::new``'s
``2^n`` allocation can offer. See ``docs/ENGINEERING.md`` §3.

Why both entry points: `train`'s `VqcOracle` and `qml.train`'s `QmlOracle`
both evaluate through the Planner, which each entry point runs inside `detach`,
but on different backends — the GIL-free native statevector simulator for
`train`, and the Qiskit/Aer backend for `qml.train`, which attaches to the
interpreter again for every wave (see ``docs/ENGINEERING.md`` §3). Only the
calling (main) thread can have a pending SIGINT turned into
`KeyboardInterrupt` (`PyErr_CheckSignals` is a no-op off the main thread); in
both cases that is the thread running the Planner, whose interrupt guard is
what honors it: between waves on Aer, and also during a wave on the native
backend, whose waves the Planner watches (issue #438;
``test_native_training_stops_mid_wave``). Both paths need their own proof.

Why a subprocess rather than an in-process background thread:

* Isolation — the SIGINT goes to the child, so a mishandled signal can never
  abort the pytest session itself.
* No hang on regression — the child is given an effectively unbounded training
  budget (so a *completed* run would take far longer than the interrupt window),
  and the parent enforces a hard wall-clock timeout: if the child does not
  respond to SIGINT, the parent kills it and fails with a clear message instead
  of blocking forever.
* The child's `train`/`qml.train` runs on *its* main thread, which is where
  CPython delivers signals — matching real interactive use.

Manual verification (complementary to these automated tests):

    $ python -c "
    import polypus
    qc = polypus.Circuit(16)
    for q in range(16): qc = qc.h(q)
    for i in range(4): qc = qc.ry(i, polypus.Param(i))
    for q in range(15): qc = qc.cx(q, q + 1)
    qc = qc.measure_all()
    polypus.train(qc, polypus.DE(generations=1500, population_size=8),
                  shots=1024, n_qpus=1, dimensions=4,
                  expectation_function=lambda b: float(b.count('1')),
                  infrastructure='local', nodes=1, cores_per_qpu=1,
                  id='manual', backend='polypus')
    "
    # ...then press Ctrl+C: training must stop within about a second with a
    # KeyboardInterrupt traceback, not run for the full ~minute-long budget.
    # Swap in polypus.qml.train(...) (see TestQmlTrainSeed in
    # test_seed_reproducibility.py for its call shape) to check the QML path
    # the same way.
"""

import os
import select
import signal
import subprocess
import sys
import time

import pytest
from call_trace import check_trace, read_trace

pytestmark = pytest.mark.integration

# Generous margins (the true interrupt latency is well under a second): these
# bounds only need to be far below the "completed run" budget below to prove
# "promptly", not pin down an exact latency — avoids flakiness from CI jitter.
#
# `POLYPUS_TEST_TIME_SCALE` multiplies the deadlines and timeouts (never the
# delays before a SIGINT, which a slower run only makes safer) for a build that
# runs several times slower: the Python coverage job in sonar.yml sets it, since
# its extension is instrumented for coverage. The uninstrumented runs in ci.yml
# keep the bounds as written.
_TIME_SCALE = float(os.environ.get("POLYPUS_TEST_TIME_SCALE", "1"))
_READY_TIMEOUT_S = 60.0 * _TIME_SCALE  # child import + one warm-up generation
_DELAY_BEFORE_SIGINT_S = 0.5  # let the GIL-free optimization get going
_INTERRUPT_DEADLINE_S = 5.0 * _TIME_SCALE  # real value <1s, full run far longer

# The child trains on the native backend with a budget whose *completed* run
# takes far longer than the interrupt window (~a minute), so any prompt exit
# proves the interrupt was honored. A one-off warm-up run forces the
# `polypus_python` / qiskit import (done lazily on the first evaluation) *before*
# the timed window, and READY is printed only once training has started, so the
# measured elapsed reflects interrupt latency and not process/import warm-up.
#
# Sizing note: the 16-qubit circuit makes each generation's simulation the
# dominant cost (~tens of ms), so a *completed* run takes far longer than 20s,
# while the number of generations is small enough that the post-interrupt
# wind-down (the optimizer's own per-generation bookkeeping, with evaluation
# short-circuited) stays in the millisecond range. Ctrl+C is captured within
# one generation; what follows is negligible.
#
# This landscape is degenerate too (a fixed circuit with no training data;
# only 4 of the 16 qubits carry a trainable rotation), so the fitness plateaus
# and DE's default `patience=20` early-stops it in well under a second — same
# hazard as `_QML_CHILD` below. `patience` is set far above `generations` so
# only the interrupt (never convergence) can end the run.
_NATIVE_CHILD = r"""
import sys, time
import polypus

qc = polypus.Circuit(16)
for q in range(16):
    qc = qc.h(q)
for i in range(4):
    qc = qc.ry(i, polypus.Param(i))
for q in range(15):
    qc = qc.cx(q, q + 1)
qc = qc.measure_all()

def expect(bitstring):
    return float(bitstring.count("1"))

# Warm up the lazy import path (and JIT-free code paths) with a 1-generation run.
polypus.train(
    qc, polypus.DE(generations=1, population_size=8, tolerance=1e-12),
    shots=1024, n_qpus=1, dimensions=4, expectation_function=expect,
    infrastructure="local", nodes=1, cores_per_qpu=1, id="warmup", backend="polypus",
)

print("READY", flush=True)
start = time.time()
try:
    polypus.train(
        qc,
        polypus.DE(
            generations=1500, population_size=8, tolerance=1e-12, patience=3000
        ),
        shots=1024,
        n_qpus=1,
        dimensions=4,
        expectation_function=expect,
        infrastructure="local",
        nodes=1,
        cores_per_qpu=1,
        id="interrupt_test",
        backend="polypus",
    )
    print("COMPLETED", flush=True)
except KeyboardInterrupt:
    print(f"KEYBOARDINTERRUPT {time.time() - start:.3f}", flush=True)
except BaseException as exc:  # e.g. a PanicException from a swallowed error
    print(f"OTHER {type(exc).__name__}", flush=True)
    sys.exit(1)
"""

# Same shape as `_NATIVE_CHILD`, but exercising `QmlOracle` (Qiskit/Aer, native
# backend rejected — see `docs/CONTRACTS.md` C-7) instead of `VqcOracle`. Each
# generation here costs ~10ms (measured: 4 training circuits x population_size=6
# through Aer), so 100000 generations is far beyond anything the interrupt
# window (well under a second) could let complete on iteration count alone —
# but this landscape is degenerate enough (all-zero `x_train`, a 4-parameter
# ansatz) that DE's default `patience=20` early-stops it in ~40 generations
# (measured), well under `_DELAY_BEFORE_SIGINT_S`. `patience` is set far above
# `generations` below so only the interrupt (never convergence) can end the run.
_QML_CHILD = r"""
import sys, time
import numpy as np
import polypus
from qiskit.circuit.library import real_amplitudes, zz_feature_map

feature_map = zz_feature_map(feature_dimension=2, reps=1)
ansatz = real_amplitudes(num_qubits=2, reps=1)
x_train = np.zeros((4, 2))

def expect(bitstring):
    return sum(int(c) for c in bitstring) / len(bitstring)

# Warm up the lazy import path (qiskit/Aer) with a 1-generation run.
polypus.qml.train(
    feature_map, ansatz, x_train,
    polypus.DE(generations=1, population_size=6, tolerance=1e-12),
    shots=64, n_qpus=1, dimensions=len(ansatz.parameters),
    expectation_function=expect,
    infrastructure="local", nodes=1, cores_per_qpu=1, id="warmup",
)

print("READY", flush=True)
start = time.time()
try:
    polypus.qml.train(
        feature_map, ansatz, x_train,
        polypus.DE(
            generations=100000, population_size=6, tolerance=1e-12, patience=200000
        ),
        shots=64, n_qpus=1, dimensions=len(ansatz.parameters),
        expectation_function=expect,
        infrastructure="local", nodes=1, cores_per_qpu=1, id="qml_interrupt_test",
    )
    print("COMPLETED", flush=True)
except KeyboardInterrupt:
    print(f"KEYBOARDINTERRUPT {time.time() - start:.3f}", flush=True)
except BaseException as exc:  # e.g. a PanicException from a swallowed error
    print(f"OTHER {type(exc).__name__}", flush=True)
    sys.exit(1)
"""


def _assert_responds_to_sigint_promptly(
    child_code, *, failure_hint, env=None, delay=None, deadline=None
):
    """Run `child_code` in a subprocess, SIGINT it mid-run, and assert a real
    `KeyboardInterrupt` was raised well before a completed run could finish.
    Shared by the training, run_quantum_circuit and statevector variants below
    — they differ only in which entry point/backend the child script exercises
    (and, for run_quantum_circuit, an `env` that pins the sim single-threaded).
    `delay`/`deadline` default to the module-wide `_DELAY_BEFORE_SIGINT_S` /
    `_INTERRUPT_DEADLINE_S`; the statevector variants override `delay` because
    their whole run lasts a few seconds (rather than the others' generation/shot
    budgets), so the SIGINT has to arrive sooner — see their tests for why.

    Returns `(elapsed, ready_fields)`: the interrupt latency the child measured
    itself, and whatever it printed after `READY` on its first line (the mid-run
    statevector test uses that channel to carry a completed-run baseline it
    measured in the same process, on the same machine)."""
    delay = _DELAY_BEFORE_SIGINT_S if delay is None else delay
    deadline = _INTERRUPT_DEADLINE_S if deadline is None else deadline
    proc = subprocess.Popen(
        [sys.executable, "-c", child_code],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    try:
        # Wait for the child to reach the training loop before interrupting.
        ready, _, _ = select.select([proc.stdout], [], [], _READY_TIMEOUT_S)
        if not ready:
            raise AssertionError("child did not start training within the timeout")
        first_line = proc.stdout.readline().strip()
        ready_fields = first_line.split()
        assert ready_fields[:1] == ["READY"], (
            f"unexpected child startup output {first_line!r}; "
            f"stderr:\n{proc.stderr.read()}"
        )

        time.sleep(delay)
        proc.send_signal(signal.SIGINT)

        try:
            out, err = proc.communicate(timeout=deadline)
        except subprocess.TimeoutExpired:
            proc.kill()
            out, err = proc.communicate()
            pytest.fail(
                f"{failure_hint} did not respond to SIGINT within "
                f"{deadline}s.\nstdout:\n{out}\nstderr:\n{err}"
            )
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()

    # A real KeyboardInterrupt must have been raised — not a PanicException
    # (which is what swallowing the signal with `.expect()` would produce) and
    # not "COMPLETED" (the run must not have finished the huge budget).
    assert "KEYBOARDINTERRUPT" in out, (
        f"expected a KeyboardInterrupt; got stdout:\n{out}\nstderr:\n{err}"
    )
    elapsed = float(out.split("KEYBOARDINTERRUPT", 1)[1].split()[0])
    assert elapsed < deadline, (
        f"interrupt was honored but not promptly: {elapsed:.2f}s "
        f"(a full run would take far longer)"
    )
    return elapsed, ready_fields[1:]


def test_native_training_responds_to_sigint_promptly():
    _assert_responds_to_sigint_promptly(
        _NATIVE_CHILD,
        failure_hint=(
            "native-backend training (VqcOracle) — the GIL is likely held "
            "end-to-end or check_signals is missing"
        ),
    )


# The same native run with a `callback` (issue #500): it is called after
# every generation, attaching to the interpreter each time, and checks for a
# pending signal before the user's code runs, so Ctrl+C still raises
# `KeyboardInterrupt` promptly. The callback never stops the run.
_ID_LINE = 'id="interrupt_test",'
assert _NATIVE_CHILD.count(_ID_LINE) == 1
_NATIVE_CHILD_WITH_CALLBACK = _NATIVE_CHILD.replace(
    _ID_LINE, _ID_LINE + " callback=lambda progress: None,"
)


def test_native_training_with_a_callback_responds_to_sigint_promptly():
    _assert_responds_to_sigint_promptly(
        _NATIVE_CHILD_WITH_CALLBACK,
        failure_hint=(
            "native-backend training with a callback — the callback bridge is "
            "likely holding the GIL or swallowing the pending signal"
        ),
    )


# Mid-wave interruption of `train` (issue #438): the native backend's waves are
# watched by the planner, so a SIGINT during a long wave stops it in flight
# instead of being honored when the wave ends. `_NATIVE_CHILD` above cannot
# tell the two apart (its waves last tens of ms); this child makes one wave
# last over a second: DE's smallest population (4), one 18-qubit circuit per
# candidate of ~0.37s single-threaded (`RAYON_NUM_THREADS=1`), so a wave of
# four is ~1.5s (measured with the #427 kernels on a 16-core x86-64 node: 1.47s
# at 60 layers, 0.98s at 40; interrupted after 0.30s, ratio 0.21).
#
# The baseline is a wave of this very run, measured in the same child: a
# `generations=1` DE run makes two waves, the initial population and the
# generation's trials (both four circuits), and its call trace gives each
# wave's own duration (`dt`), so the comparison is with a wave, not with the
# whole warm-up. The parent asserts the interrupted run took under
# `_MID_WAVE_MAX_FRACTION` of the shorter one: without the watching the
# interrupt lands when the first wave ends (~1.0 of it); with it, after the
# 0.3s delay plus about two 25 ms intervals.
_NATIVE_MID_WAVE_LAYERS = 60

_NATIVE_MID_WAVE_CHILD = r"""
import json, os, sys, tempfile, time
import polypus

qc = polypus.Circuit(18)
for q in range(18):
    qc = qc.h(q)
for _ in range(__LAYERS__):
    for q in range(17):
        qc = qc.cx(q, q + 1)
    for q in range(18):
        qc = qc.rx(q, 0.3)
qc = qc.ry(0, polypus.Param(0)).measure_all()

def expect(bitstring):
    return float(bitstring.count("1"))

common = dict(
    shots=64, n_qpus=1, dimensions=1, expectation_function=expect,
    infrastructure="local", nodes=1, cores_per_qpu=1, backend="polypus",
)

# Warm-up and baseline: two waves of four circuits, timed by the trace.
path = os.path.join(tempfile.mkdtemp(), "warmup.jsonl")
polypus.train(
    qc, polypus.DE(generations=1, population_size=4, tolerance=1e-12),
    id="warmup", trace=path, **common,
)
with open(path) as trace:
    waves = [line["dt"] / 1e9 for line in map(json.loads, trace) if line["ev"] == "wave"]

print(f"READY {min(waves):.3f} {len(waves)}", flush=True)
start = time.time()
try:
    polypus.train(
        qc,
        polypus.DE(
            generations=1000, population_size=4, tolerance=1e-12, patience=2000
        ),
        id="mid_wave",
        **common,
    )
    print("COMPLETED", flush=True)
except KeyboardInterrupt:
    print(f"KEYBOARDINTERRUPT {time.time() - start:.3f}", flush=True)
except BaseException as exc:  # e.g. a PanicException from a swallowed error
    print(f"OTHER {type(exc).__name__}", flush=True)
    sys.exit(1)
""".replace("__LAYERS__", str(_NATIVE_MID_WAVE_LAYERS))


def test_native_training_stops_mid_wave():
    elapsed, ready_fields = _assert_responds_to_sigint_promptly(
        _NATIVE_MID_WAVE_CHILD,
        failure_hint="native-backend training (VqcOracle), mid-wave",
        env=_SINGLE_THREADED_ENV,
        delay=_MID_WAVE_DELAY_BEFORE_SIGINT_S,
    )
    wave, waves = float(ready_fields[0]), int(ready_fields[1])
    assert waves == 2, f"a generations=1 DE run made {waves} waves, not 2"
    assert elapsed < wave * _MID_WAVE_MAX_FRACTION, (
        f"the KeyboardInterrupt was raised after {elapsed:.2f}s, but one wave "
        f"of this run takes {wave:.2f}s — the interrupt was honored when the "
        f"wave *finished*: the planner is not watching the native wave, or the "
        f"backend's cancel() does not stop it"
    )


def test_trace_on_interrupt(tmp_path):
    # Contract C-12: Ctrl+C reaches the edge as the KeyboardInterrupt of
    # `check_signals` inside a backend error, not as a cancelled run
    # (`InfrastructureError::Cancelled`); the trace still closes "cancelled".
    path = tmp_path / "interrupted.jsonl"
    _assert_responds_to_sigint_promptly(
        _NATIVE_CHILD.replace(_ID_LINE, _ID_LINE + f" trace={str(path)!r},"),
        failure_hint=(
            "native training with a call trace — the trace likely holds the "
            "GIL or the run"
        ),
    )
    # Read as every trace of the tests is: each line against the schema, then
    # the whole trace against what a closed trace satisfies.
    trace = read_trace(path)
    check_trace(trace)
    assert trace.end["status"] == "cancelled"


def test_qml_training_responds_to_sigint_promptly():
    _assert_responds_to_sigint_promptly(
        _QML_CHILD,
        failure_hint=(
            "qml.train (QmlOracle) — the Planner's between-wave interrupt "
            "guard (SignalInterrupt) is likely not attached to the run token, "
            "or the GIL is not released around the optimizer"
        ),
    )


# `polypus.External` (issue #399): the run is detached, and the external
# optimizer's `ask()` and `tell()` attach only for their own calls. A Ctrl+C
# that lands during a batch is honoured between waves, or before the library's
# next call; one that lands while `ask()` runs is raised inside it. Both reach
# the caller as `KeyboardInterrupt`. `__PAUSE__` is how long each `ask()`
# sleeps: 0 keeps the run in the native simulation of `_NATIVE_CHILD`'s
# circuit, 0.2 puts most of each round inside `ask()`. The search never ends
# and the budget is far beyond the window, so only the interrupt stops it.
_EXTERNAL_CHILD = r"""
import random, sys, time
import polypus

qc = polypus.Circuit(16)
for q in range(16):
    qc = qc.h(q)
for i in range(4):
    qc = qc.ry(i, polypus.Param(i))
for q in range(15):
    qc = qc.cx(q, q + 1)
qc = qc.measure_all()

def expect(bitstring):
    return float(bitstring.count("1"))

class Search:
    def __init__(self):
        self.random = random.Random(0)
    def ask(self):
        time.sleep(__PAUSE__)
        return [[self.random.uniform(0.0, 6.28) for _ in range(4)] for _ in range(8)]
    def tell(self, candidates, values):
        pass

def train(max_evaluations, ident):
    return polypus.train(
        qc, polypus.External(Search(), max_evaluations),
        shots=1024, n_qpus=1, dimensions=4, expectation_function=expect,
        infrastructure="local", nodes=1, cores_per_qpu=1, id=ident,
        backend="polypus",
    )

# Warm up the lazy import path with one batch.
train(8, "warmup")

print("READY", flush=True)
start = time.time()
try:
    train(10**12, "external_interrupt_test")
    print("COMPLETED", flush=True)
except KeyboardInterrupt:
    print(f"KEYBOARDINTERRUPT {time.time() - start:.3f}", flush=True)
except BaseException as exc:  # e.g. a PanicException from a swallowed error
    print(f"OTHER {type(exc).__name__}", flush=True)
    sys.exit(1)
"""


@pytest.mark.parametrize("pause", ["0", "0.2"], ids=["in-batch", "in-ask"])
def test_external_training_responds_to_sigint_promptly(pause):
    _assert_responds_to_sigint_promptly(
        _EXTERNAL_CHILD.replace("__PAUSE__", pause),
        failure_hint=(
            "train with polypus.External — the GIL is likely held between the "
            "external optimizer's calls, or its KeyboardInterrupt is not "
            "recorded in the run's error slot"
        ),
    )


# --------------------------------------------------------------------------- #
# Native QML: polypus.qml.Model.fit (contract C-11)
# --------------------------------------------------------------------------- #

# Same shape as `_NATIVE_CHILD`, through the native QML oracle
# (`QmlSource::Native`) on the native simulator. 12 qubits and 16 samples make
# each generation's batch a few tens of ms; `patience` far above `generations`
# keeps convergence from ending the run, so only the interrupt can.
_NATIVE_QML_CHILD = r"""
import sys, time
import polypus
from polypus import qml

model = qml.Model(
    qml.Encoder(12).angle_encoder("ry"),
    qml.Ansatz(12).hardware_efficient(2),
    qml.Readout([qml.Z(0)], decision="sign"),
)
x = [[0.1 * ((i + j) % 7) for j in range(12)] for i in range(16)]
y = [1 if i % 2 else -1 for i in range(16)]

# Warm up the native path with a one-generation run.
model.fit(x, y, method=polypus.DE(generations=1, population_size=8), loss="hinge")

print("READY", flush=True)
start = time.time()
try:
    model.fit(
        x, y,
        method=polypus.DE(
            generations=100000, population_size=8, tolerance=1e-12, patience=200000
        ),
        loss="hinge",
        id="native_qml_interrupt_test",
    )
    print("COMPLETED", flush=True)
except KeyboardInterrupt:
    print(f"KEYBOARDINTERRUPT {time.time() - start:.3f}", flush=True)
except BaseException as exc:  # e.g. a PanicException from a swallowed error
    print(f"OTHER {type(exc).__name__}", flush=True)
    sys.exit(1)
"""


def test_native_qml_training_responds_to_sigint_promptly():
    _assert_responds_to_sigint_promptly(
        _NATIVE_QML_CHILD,
        failure_hint=(
            "Model.fit (the native QML oracle) — the interrupt guard is likely "
            "not attached to the run token, or the GIL is held around the run"
        ),
    )


# `Model.fit` with a `callback` (issue #500), as for `train` above.
_FIT_ID_LINE = 'id="native_qml_interrupt_test",'
assert _NATIVE_QML_CHILD.count(_FIT_ID_LINE) == 1
_NATIVE_QML_CHILD_WITH_CALLBACK = _NATIVE_QML_CHILD.replace(
    _FIT_ID_LINE, _FIT_ID_LINE + " callback=lambda progress: None,"
)


def test_native_qml_training_with_a_callback_responds_to_sigint_promptly():
    _assert_responds_to_sigint_promptly(
        _NATIVE_QML_CHILD_WITH_CALLBACK,
        failure_hint=(
            "Model.fit with a callback — the callback bridge is likely holding "
            "the GIL or swallowing the pending signal"
        ),
    )


# `qml.jacobian` (contract C-11): one call runs its rows block after block with
# the GIL released. The exact path has no planner, so the call itself checks
# for a pending Ctrl+C between blocks; the sampled path also has the planner's
# check between waves. 12 qubits with 72 parameters is 144 circuits per row, so
# the full call lasts far longer than the deadline.
_JACOBIAN_CHILD = r"""
import sys, time
import polypus
from polypus import qml

model = qml.Model(
    qml.Encoder(12).angle_encoder("ry"),
    qml.Ansatz(12).hardware_efficient(2),
    qml.Readout([qml.Z(0)]),
)
params = [0.1 * (i % 5) for i in range(model.num_params)]
x = [[0.1 * ((i + j) % 7) for j in range(12)] for i in range(5000)]

# Warm up the native path.
qml.jacobian(model, x[:2], params, exact=EXACT)

print("READY", flush=True)
start = time.time()
try:
    qml.jacobian(model, x, params, wrt="both", exact=EXACT)
    print("COMPLETED", flush=True)
except KeyboardInterrupt:
    print(f"KEYBOARDINTERRUPT {time.time() - start:.3f}", flush=True)
except BaseException as exc:  # e.g. a PanicException from a swallowed error
    print(f"OTHER {type(exc).__name__}", flush=True)
    sys.exit(1)
"""


# `qml.vjp` (#559) runs the same blocks: the same child, with the product
# instead of the Jacobian (exactly, one adjoint run per row as the Jacobian of
# this one-observable model takes; sampled, the same circuits).
_JACOBIAN_CALL = 'qml.jacobian(model, x, params, wrt="both", exact=EXACT)'
assert _JACOBIAN_CHILD.count(_JACOBIAN_CALL) == 1
_VJP_CHILD = _JACOBIAN_CHILD.replace(
    _JACOBIAN_CALL,
    'qml.vjp(model, x, params, [[1.0]] * len(x), wrt="both", exact=EXACT)',
)


@pytest.mark.parametrize("exact", [True, False], ids=["exact", "sampled"])
@pytest.mark.parametrize("primitive", ["jacobian", "vjp"])
def test_native_qml_jacobian_responds_to_sigint_promptly(primitive, exact):
    child = _JACOBIAN_CHILD if primitive == "jacobian" else _VJP_CHILD
    _assert_responds_to_sigint_promptly(
        child.replace("EXACT", str(exact)),
        failure_hint=(
            f"qml.{primitive}(exact={exact}) — the block loop is likely not "
            "checking the interrupt guard between blocks, or the GIL is held "
            "around it"
        ),
    )


# The exact `qml.jacobian` runs a block as adjoint differentiations on rayon's
# threads (#503), where a Ctrl+C cannot be seen; the calling thread watches for
# one while they run and stops them in flight. Here the very first block is a
# few 23-qubit rows, each an adjoint run of several seconds on its own, so only
# a stop *inside* the block can answer within the deadline: the check between
# blocks would come too late. The warm-up is a small model, so the native path
# is loaded without paying for one of these rows.
_ADJOINT_ONE_BLOCK_CHILD = r"""
import sys, time
import polypus
from polypus import qml

small = qml.Model(
    qml.Encoder(2).angle_encoder("ry"),
    qml.Ansatz(2).hardware_efficient(1),
    qml.Readout([qml.Z(0)]),
)
qml.jacobian(small, [[0.1, 0.2]], [0.1] * small.num_params, exact=True)

model = qml.Model(
    qml.Encoder(23).angle_encoder("ry"),
    qml.Ansatz(23).hardware_efficient(3),
    qml.Readout([qml.Z(0)]),
)
params = [0.1 * (i % 5) for i in range(model.num_params)]
x = [[0.1 * ((i + j) % 7) for j in range(23)] for i in range(64)]

print("READY", flush=True)
start = time.time()
try:
    qml.jacobian(model, x, params, exact=True)
    print("COMPLETED", flush=True)
except KeyboardInterrupt:
    print(f"KEYBOARDINTERRUPT {time.time() - start:.3f}", flush=True)
except BaseException as exc:
    print(f"OTHER {type(exc).__name__}", flush=True)
    sys.exit(1)
"""


_ADJOINT_CALL = "qml.jacobian(model, x, params, exact=True)"
assert _ADJOINT_ONE_BLOCK_CHILD.count(_ADJOINT_CALL) == 1


@pytest.mark.parametrize("primitive", ["jacobian", "vjp"])
def test_an_exact_adjoint_jacobian_stops_inside_a_block(primitive):
    child = _ADJOINT_ONE_BLOCK_CHILD
    if primitive == "vjp":
        child = child.replace(
            _ADJOINT_CALL, "qml.vjp(model, x, params, [[1.0]] * len(x), exact=True)"
        )
    _assert_responds_to_sigint_promptly(
        child,
        failure_hint=(
            f"qml.{primitive}(exact=True) with long adjoint runs — the calling "
            "thread is likely not watching for Ctrl+C while the block runs"
        ),
    )


# `qml.kernel_matrix` (contract C-11, "Quantum kernels"). Sampled, it runs its
# pairs block after block like `qml.jacobian`: 1200 rows of 12 qubits is
# 720,600 circuits. Exact, it is one call of inner products on rayon's threads
# with no block to check between, so the calling thread watches for Ctrl+C
# while they run: 1200 states of 16 qubits (1 MiB each) and their 720,600 inner
# products last far longer than the deadline. The exact child runs under a
# 256 MiB budget: the 1200 x 1200 matrix takes 11 MiB of it and the rest holds
# about 245 states, far fewer than the 1200 rows, so it works in tiles (the
# Ctrl+C is seen there too) and never holds more than 256 MiB of state, where
# the whole set would take 1.2 GiB. Tiles simulate the columns again for each
# tile, so the work lasts even longer. The warm-up is a tiny kernel.
_KERNEL_CHILD = r"""
import sys, time
import polypus
from polypus import qml

qml.kernel_matrix(qml.Encoder(2).iqp_encoder(), [[0.1, 0.2]], exact=EXACT)

WIDTH = 16 if EXACT else 12
encoder = qml.Encoder(WIDTH).iqp_encoder()
x = [[0.05 * ((i + j) % 11) for j in range(WIDTH)] for i in range(1200)]

print("READY", flush=True)
start = time.time()
try:
    qml.kernel_matrix(encoder, x, exact=EXACT)
    print("COMPLETED", flush=True)
except KeyboardInterrupt:
    print(f"KEYBOARDINTERRUPT {time.time() - start:.3f}", flush=True)
except BaseException as exc:
    print(f"OTHER {type(exc).__name__}", flush=True)
    sys.exit(1)
"""


@pytest.mark.parametrize("exact", [True, False], ids=["exact", "sampled"])
def test_native_qml_kernel_matrix_responds_to_sigint_promptly(exact):
    env = {**os.environ, "POLYPUS_MEM_BUDGET": "256MiB"} if exact else None
    _assert_responds_to_sigint_promptly(
        _KERNEL_CHILD.replace("EXACT", str(exact)),
        env=env,
        failure_hint=(
            f"qml.kernel_matrix(exact={exact}) — the block loop or the watcher "
            "of the exact inner products is likely not checking the interrupt "
            "guard, or the GIL is held around them"
        ),
    )


# After a minibatched run, the optimizer's `best_fitness` is re-scored on the
# whole training set (C-5): one full-set evaluation after the loop, the heaviest
# single step of such a run. It must run with the GIL released, like the rest of
# the run (docs/ENGINEERING.md §3). One native call cannot be measured by SIGINT
# latency, so this measures GIL freedom directly: a background thread stamps the
# time every 50 ms while the main thread runs the rescore; held, the GIL would
# freeze it for the whole rescore.
#
# Sizing: the minibatch loop is trivial (`batch_size=1`, one DE generation of 8
# candidates, milliseconds), while the rescore scores every one of `_SAMPLES`
# circuits, over a second. So a frozen thread's gap (≈ the
# rescore) and a live one's (≈ 50-100 ms) differ by more than an order of
# magnitude, and `_MAX_LIVE_GAP_S` sits between them. The child fails with a
# resize hint if the rescore ever gets too short to tell the two apart.
#
# The rescore runs on every core, so how long it takes depends on the machine:
# since #645 the exact path reads each circuit on the thread that simulates it,
# and 4000 12-qubit samples took 0.3 s on 32 cores (1.6 s before), too short to
# tell. Counting cores cannot size it: a dedicated core is about 1.5x a
# hyperthread, a cgroup quota leaves rayon fewer threads than the affinity
# shows, and more samples lengthen the live thread's gap (the per-sample
# Python work holds the GIL: 0.1 s at 6000 samples, 0.8 s at 51200). So the
# child keeps `_SAMPLES` at 1500 (a gap under 0.1 s) and widens the circuits
# instead, one qubit at a time from `_FIRST_QUBITS` until the rescore lasts
# `_MIN_RESCORE_S`: each qubit about doubles the simulation and adds no Python
# work. Measured with `taskset` on a 32-thread machine, hyperthread pairs and
# separate cores alike: 14 qubits on 2 to 7 cores (rescore 4.9 s to 1.1 s), 15
# on 8 to 32 (1.2 s to 2.0 s), a gap of at most 0.08 s, and the whole child
# 1.3 s to 5.2 s (2.8 s on 4 cores, as a CI runner). Only a rescore still too
# short at `_LAST_QUBITS` (hundreds of cores) reports the machine as unsized.
_SAMPLES = 1500
_FIRST_QUBITS = 14
_LAST_QUBITS = 20
_HEARTBEAT_INTERVAL_S = 0.05
_MAX_LIVE_GAP_S = 1.0
_MIN_RESCORE_S = 1.0
_RESCORE_CHILD_TIMEOUT_S = 120.0 * _TIME_SCALE

_MINIBATCH_RESCORE_CHILD = f"""
import sys, time, threading
import polypus
from polypus import qml


def model(qubits):
    return qml.Model(
        qml.Encoder(qubits).angle_encoder("ry"),
        qml.Ansatz(qubits).hardware_efficient(1),
        qml.Readout([qml.Z(0)], decision="sign"),
    )


def data(n, qubits):
    # Distinct rows so the encoder does real per-sample work; the labels only
    # need to be valid, since the rescore's timing is what is measured.
    x = [[0.3 + 0.0001 * i + 0.01 * j for j in range(qubits)] for i in range(n)]
    y = [1 if i % 2 else -1 for i in range(n)]
    return x, y


def fit(m, n, qubits, ident):
    x, y = data(n, qubits)
    m.fit(
        x, y,
        method=polypus.DE(generations=1, population_size=8, tolerance=1e-12),
        loss="hinge", id=ident, seed=7, exact=True, batch_size=1,
    )


def rescore(qubits):
    # The fit whose full-set rescore is timed, with a heartbeat thread alive
    # throughout: (duration, largest gap between beats).
    m = model(qubits)
    fit(m, 4, qubits, "warmup")
    stamps = []
    stop = []

    def heartbeat():
        while not stop:
            stamps.append(time.time())
            time.sleep({_HEARTBEAT_INTERVAL_S!r})

    beat = threading.Thread(target=heartbeat, daemon=True)
    beat.start()
    time.sleep(0.2)  # let the heartbeat establish its cadence first
    start = time.time()
    fit(m, {_SAMPLES!r}, qubits, "rescore_gil")
    duration = time.time() - start
    stop.append(True)
    beat.join()
    gaps = [b - a for a, b in zip(stamps, stamps[1:])]
    return duration, (max(gaps) if gaps else float("inf"))


qubits = {_FIRST_QUBITS!r}
while True:
    duration, max_gap = rescore(qubits)
    if duration >= {_MIN_RESCORE_S!r} or qubits >= {_LAST_QUBITS!r}:
        break
    qubits += 1

line = f"qubits={{qubits}} duration={{duration:.3f}} max_gap={{max_gap:.3f}}"
if duration < {_MIN_RESCORE_S!r}:
    print(f"UNSIZED {{line}}", flush=True)
    sys.exit(2)
if max_gap < {_MAX_LIVE_GAP_S!r}:
    print(f"PASS {{line}}", flush=True)
    sys.exit(0)
print(f"FAIL {{line}}", flush=True)
sys.exit(1)
"""


def test_minibatch_rescore_runs_gil_free():
    proc = subprocess.Popen(
        [sys.executable, "-c", _MINIBATCH_RESCORE_CHILD],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        out, err = proc.communicate(timeout=_RESCORE_CHILD_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        proc.kill()
        out, err = proc.communicate()
        pytest.fail(
            f"the rescore child did not finish within {_RESCORE_CHILD_TIMEOUT_S}s "
            f"(a held GIL would still finish, so this is a hang).\n"
            f"stdout:\n{out}\nstderr:\n{err}"
        )
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    if "UNSIZED" in out:
        pytest.fail(
            "the full-set rescore was too short on this machine to tell a frozen "
            "thread from a live one, even at _LAST_QUBITS: raise it."
            f"\nstdout:\n{out}\nstderr:\n{err}"
        )
    assert proc.returncode == 0 and "PASS" in out, (
        "a background Python thread froze during the full-set rescore: it ran "
        "with the GIL held (docs/ENGINEERING.md §3).\n"
        f"stdout:\n{out}\nstderr:\n{err}"
    )


# --------------------------------------------------------------------------- #
# run_quantum_circuit (issue #73)
# --------------------------------------------------------------------------- #

# Env pinning the native sim single-threaded in the SIGINT children (see module
# docstring and the `parallel` kernels in polypus-sim): makes each run's
# duration independent of the runner's core count. Inherit the rest of the
# environment so the child still finds the installed `polypus`/`polypus_python`.
_SINGLE_THREADED_ENV = {**os.environ, "RAYON_NUM_THREADS": "1"}

# Shared circuit builder used by every child below.
_MAKE_CIRCUIT_SRC = r"""
def make(n, reps):
    qc = polypus.Circuit(n)
    for q in range(n):
        qc = qc.h(q)
    for _ in range(reps):
        for q in range(n - 1):
            qc = qc.cx(q, q + 1)
        for q in range(n):
            qc = qc.rx(q, 0.3)
    return qc.measure_all()
"""

# Child template for the "responds" SIGINT tests, run with `_SINGLE_THREADED_ENV`.
# A cheap warm-up forces the lazy `polypus_python` import before the timed
# window; `READY` is printed only once that is done, so the measured elapsed
# reflects the native run itself. The circuit is sized (`_RESPONDS_REPS`) to
# complete in ~1.5s single-threaded: still running when SIGINT arrives
# `_DELAY_BEFORE_SIGINT_S` after READY, and done well inside
# `_INTERRUPT_DEADLINE_S` even if nothing stopped it mid-run. These two tests
# only check that the signal surfaces as a `KeyboardInterrupt` at all; that it
# stops the simulation in flight is the job of the "stops mid-wave" tests
# below. `__N_QPUS__` selects the variant: 1 -> AlgorithmSingleRun, >1 ->
# DistributeByShotsRun. The latter's single-evolution fast path evolves the
# shared circuit once (not once per QPU), so both variants use the same `reps`
# to keep the total run time comparable.
#
# n=18/reps=250 is the mid-wave tests' circuit below: 1.55s (single) and 1.53s
# (distributed) single-threaded, measured on a 16-core x86-64 node. It used to
# be reps=100, sized to ~1.3s with the dense kernels before #427; #427's
# kernels made the same run ~0.6s, close enough to the 0.5s SIGINT delay that
# a fast CI runner finished it first and the child printed COMPLETED. Since
# #438 the SIGINT stops the run in flight, so a longer circuit does not make a
# passing test slower.
_RESPONDS_REPS = 250

_RUN_CHILD_TEMPLATE = (
    r"""
import sys, time
import polypus
"""
    + _MAKE_CIRCUIT_SRC
    + r"""
# Cheap warm-up: pay the lazy import cost outside the timed window.
polypus.run_quantum_circuit(
    make(2, 1), shots=64, infrastructure="local",
    n_qpus=__N_QPUS__, backend="polypus",
)

qc = make(__N__, __REPS__)
print("READY", flush=True)
start = time.time()
try:
    polypus.run_quantum_circuit(
        qc, shots=4096, infrastructure="local",
        n_qpus=__N_QPUS__, backend="polypus",
    )
    print("COMPLETED", flush=True)
except KeyboardInterrupt:
    print(f"KEYBOARDINTERRUPT {time.time() - start:.3f}", flush=True)
except BaseException as exc:  # e.g. a PanicException from a swallowed signal
    print(f"OTHER {type(exc).__name__}", flush=True)
    sys.exit(1)
"""
)


def _run_child(*, n_qpus, n, reps):
    """Build a `run_quantum_circuit` SIGINT child source for the given variant.

    Uses token replacement rather than `str.format` because the template's
    f-string (`{time.time() ...}`) contains literal braces."""
    return (
        _RUN_CHILD_TEMPLATE.replace("__N_QPUS__", str(n_qpus))
        .replace("__N__", str(n))
        .replace("__REPS__", str(reps))
    )


def test_run_quantum_circuit_single_responds_to_sigint_promptly():
    # n_qpus == 1 -> AlgorithmSingleRun. ~1.5s single-threaded (`_RESPONDS_REPS`).
    _assert_responds_to_sigint_promptly(
        _run_child(n_qpus=1, n=18, reps=_RESPONDS_REPS),
        failure_hint=(
            "run_quantum_circuit (AlgorithmSingleRun) — the GIL is likely held "
            "for the whole run or the planner's interrupt guard never fires"
        ),
        env=_SINGLE_THREADED_ENV,
    )


def test_run_quantum_circuit_distributed_responds_to_sigint_promptly():
    # n_qpus > 1 -> DistributeByShotsRun. Its single-evolution fast path evolves
    # the shared circuit once (not once per QPU), so this uses the same
    # `_RESPONDS_REPS` as the single-run variant (~1.5s single-threaded) rather
    # than a per-QPU-scaled reps — otherwise the run finishes inside the SIGINT
    # window.
    _assert_responds_to_sigint_promptly(
        _run_child(n_qpus=4, n=18, reps=_RESPONDS_REPS),
        failure_hint=(
            "run_quantum_circuit (DistributeByShotsRun) — the GIL is likely "
            "held for the whole run or the planner's interrupt guard never fires"
        ),
        env=_SINGLE_THREADED_ENV,
    )


# Mid-wave interruption (issue #438): the SIGINT must stop the native
# simulation in flight, not merely be honored once the run's single wave ends.
# The planner runs the wave on a scoped thread, polls the interrupt guard from
# the calling (main) thread every 25 ms, and on a Ctrl+C calls the native
# backend's `cancel()`, which stops the gate loop at its next checkpoint; the
# planner then raises the consumed `KeyboardInterrupt` itself.
#
# Discriminating the same way as `test_statevector_responds_to_sigint_mid_simulation`
# below: the child times a *completed* run of the same circuit before READY
# (which doubles as the warm-up), and the parent asserts the interrupted run
# took under `_MID_WAVE_MAX_FRACTION` of it. Without the mid-wave watching the
# interrupt lands when the wave ends, so the ratio is ~1.0 less the SIGINT
# delay; with it, it is the delay plus about two 25 ms intervals over the full
# run. n=18/reps=250 takes ~1.5s single-threaded (measured with the #427
# kernels on a 16-core x86-64 node: 1.52-1.57s, both variants; interrupted
# after 0.30s, ratio 0.20), so the threshold sits ~0.45s above the measured
# ~0.3s and ~0.45s below the ~1.2s the run would otherwise take.
# The shot-distributing variant evolves the circuit once for all four replicas,
# in one `run_shots_distributed` wave.
_MID_WAVE_N = 18
_MID_WAVE_REPS = 250
_MID_WAVE_DELAY_BEFORE_SIGINT_S = 0.3
_MID_WAVE_MAX_FRACTION = 0.5

_RUN_MID_WAVE_CHILD_TEMPLATE = (
    r"""
import sys, time
import polypus
"""
    + _MAKE_CIRCUIT_SRC
    + r"""
qc = make(__N__, __REPS__)

# Time a full run of this very circuit: the warm-up and the baseline at once.
t0 = time.time()
polypus.run_quantum_circuit(
    qc, shots=4096, infrastructure="local", n_qpus=__N_QPUS__, backend="polypus",
)
completed = time.time() - t0

print(f"READY {completed:.3f}", flush=True)
start = time.time()
try:
    polypus.run_quantum_circuit(
        qc, shots=4096, infrastructure="local", n_qpus=__N_QPUS__, backend="polypus",
    )
    print("COMPLETED", flush=True)
except KeyboardInterrupt:
    print(f"KEYBOARDINTERRUPT {time.time() - start:.3f}", flush=True)
except BaseException as exc:  # e.g. a PanicException from a swallowed signal
    print(f"OTHER {type(exc).__name__}", flush=True)
    sys.exit(1)
"""
)


def _assert_run_stops_mid_wave(n_qpus, failure_hint):
    child = (
        _RUN_MID_WAVE_CHILD_TEMPLATE.replace("__N_QPUS__", str(n_qpus))
        .replace("__N__", str(_MID_WAVE_N))
        .replace("__REPS__", str(_MID_WAVE_REPS))
    )
    elapsed, ready_fields = _assert_responds_to_sigint_promptly(
        child,
        failure_hint=failure_hint,
        env=_SINGLE_THREADED_ENV,
        delay=_MID_WAVE_DELAY_BEFORE_SIGINT_S,
    )
    completed = float(ready_fields[0])
    assert elapsed < completed * _MID_WAVE_MAX_FRACTION, (
        f"the KeyboardInterrupt was raised after {elapsed:.2f}s, but a full run "
        f"of the same circuit takes {completed:.2f}s — the interrupt was honored "
        f"when the wave *finished*, not mid-wave: the planner is not watching "
        f"the native wave, or the backend's cancel() does not stop it"
    )


def test_run_quantum_circuit_single_stops_mid_wave():
    _assert_run_stops_mid_wave(1, "run_quantum_circuit (AlgorithmSingleRun), mid-wave")


def test_run_quantum_circuit_distributed_stops_mid_wave():
    _assert_run_stops_mid_wave(
        4, "run_quantum_circuit (DistributeByShotsRun), mid-wave"
    )


# `qml.expval` with shots on the native backend (contract C-11): its rows run
# in blocks through the planner, on the calling thread with the interrupt
# guard, so a Ctrl+C stops a long wave in flight there too. One row of an
# 18-qubit model with 170 hardware-efficient layers is one circuit, one wave of
# ~1.7s single-threaded (measured with the #427 kernels on a 16-core x86-64
# node: 1.69-1.83s, 150 layers took 1.49s, 50 took 0.54s; interrupted after
# 0.31s, ratio 0.18). Same comparison as above: the child times a completed
# call before READY, and the interrupted one must take under
# `_MID_WAVE_MAX_FRACTION` of it.
_QML_EXPVAL_MID_WAVE_CHILD = r"""
import sys, time
from polypus import qml

model = qml.Model(
    qml.Encoder(18).angle_encoder("ry"),
    qml.Ansatz(18).hardware_efficient(170),
    qml.Readout([qml.Z(0)]),
)
params = [0.1 * (i % 5) for i in range(model.num_params)]
x = [[0.1 * (j % 7) for j in range(18)]]

# Time a full call: the warm-up and the baseline at once.
t0 = time.time()
qml.expval(model, x, params, shots=1024, backend="polypus")
completed = time.time() - t0

print(f"READY {completed:.3f}", flush=True)
start = time.time()
try:
    qml.expval(model, x, params, shots=1024, backend="polypus")
    print("COMPLETED", flush=True)
except KeyboardInterrupt:
    print(f"KEYBOARDINTERRUPT {time.time() - start:.3f}", flush=True)
except BaseException as exc:  # e.g. a PanicException from a swallowed signal
    print(f"OTHER {type(exc).__name__}", flush=True)
    sys.exit(1)
"""


def test_qml_expval_with_shots_stops_mid_wave():
    elapsed, ready_fields = _assert_responds_to_sigint_promptly(
        _QML_EXPVAL_MID_WAVE_CHILD,
        failure_hint="qml.expval with shots on the native backend, mid-wave",
        env=_SINGLE_THREADED_ENV,
        delay=_MID_WAVE_DELAY_BEFORE_SIGINT_S,
    )
    completed = float(ready_fields[0])
    assert elapsed < completed * _MID_WAVE_MAX_FRACTION, (
        f"the KeyboardInterrupt was raised after {elapsed:.2f}s, but a full "
        f"qml.expval call takes {completed:.2f}s — the interrupt was honored "
        f"when the wave *finished*: the planner is not watching the native "
        f"wave, or the backend's cancel() does not stop it"
    )


# GIL-release proof: while a native `run_quantum_circuit` call is in flight, a
# background Python thread spins a tight counter loop. If the GIL were held for
# the whole run the thread is starved and advances only by the incidental amount
# the call's Python entry/exit stages allow (measured ~1.4e5); with the GIL
# released it keeps advancing at close to its free-running rate. Rather than a
# brittle absolute count, the child calibrates that free-running rate (via a
# time.sleep window, which releases the GIL) and reports the *ratio* of counts
# achieved during the native run to counts expected at the free rate over the
# same wall-clock. GIL released -> ratio near 1.0 (>=0.5 even under single-core
# contention with the native thread); GIL held -> ratio ~0. The threshold sits
# far below the released value and far above the held value, independent of the
# runner's CPU speed or the native run's duration.
#
# Two design points make this robust (see module docstring):
#   * A subprocess, not an in-process thread, so the measurement starts from a
#     clean interpreter with no rayon pool initialised by earlier tests.
#   * An 11-qubit circuit — below polypus-sim's `parallel_threshold` (12) — so
#     the run stays on a single thread and never engages the rayon pool. A
#     parallel (>=12q) run instead saturates every core with rayon workers and
#     starves the counter thread *even when the GIL is free*, which would make
#     the observation depend on spare cores the CI runner may not have. Depth
#     comes from `n_qpus` (sequential per-QPU circuits), not qubit count, so the
#     circuit stays cheap to build.
_MIN_GIL_RELEASE_RATIO = 0.2

_GIL_RELEASE_CHILD = (
    r"""
import threading
import polypus
"""
    + _MAKE_CIRCUIT_SRC
    + r"""
# Warm up the lazy import path outside the measured window.
polypus.run_quantum_circuit(
    make(2, 1), shots=64, infrastructure="local", n_qpus=1, backend="polypus"
)

qc = make(11, 1500)  # sub-parallel-threshold native run (~1.3-2.6s across 32..2 cores)
counter = 0
stop = threading.Event()

def spin():
    global counter
    while not stop.is_set():
        counter += 1

worker = threading.Thread(target=spin)
worker.start()
try:
    import time

    # Calibrate the worker's free-running spin rate: time.sleep releases the
    # GIL, so the worker runs unobstructed during this window. Comparing the
    # native run against this per-machine rate makes the test robust to CPU
    # speed and native-run duration -- an absolute count threshold was not,
    # and caused spurious CI failures on fast/loaded runners.
    c0 = counter
    time.sleep(0.2)
    free_rate = (counter - c0) / 0.2  # counts/sec with the GIL free

    # n_qpus=20 -> 20 sequential single-thread circuits (DistributeByShotsRun),
    # enough wall-clock for the counter to accumulate a decisive lead.
    before = counter
    t0 = time.perf_counter()
    polypus.run_quantum_circuit(
        qc, shots=4096, infrastructure="local", n_qpus=20, backend="polypus"
    )
    dt = time.perf_counter() - t0
    advanced = counter - before
finally:
    stop.set()
    worker.join()

# Fraction of its free-running rate the worker sustained *during* the native
# run. GIL released -> worker keeps running (ratio near 1.0, or ~0.5 under
# single-core contention with the native thread); GIL held -> worker starved
# (ratio ~0).
expected = free_rate * dt
ratio = (advanced / expected) if expected > 0 else 0.0
print(f"ADVANCED {advanced} RATE {free_rate:.0f} DT {dt:.4f} RATIO {ratio:.4f}", flush=True)
"""
)


def test_run_quantum_circuit_releases_gil_for_other_threads():
    proc = subprocess.run(
        [sys.executable, "-c", _GIL_RELEASE_CHILD],
        capture_output=True,
        text=True,
        timeout=_READY_TIMEOUT_S,
    )
    assert proc.returncode == 0 and "ADVANCED" in proc.stdout, (
        f"GIL-release child did not complete cleanly.\n"
        f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    fields = proc.stdout.split("ADVANCED", 1)[1].split()
    advanced = int(fields[0])
    ratio = float(fields[fields.index("RATIO") + 1])
    assert ratio > _MIN_GIL_RELEASE_RATIO, (
        f"background thread sustained only {ratio:.3f} of its free-running rate "
        f"during the native run (advanced {advanced} counts) — the GIL was "
        f"likely not released around run_quantum_circuit\nstdout:\n{proc.stdout}"
    )


# --------------------------------------------------------------------------- #
# statevector (issue #86)
# --------------------------------------------------------------------------- #

# `polypus.statevector` releases the GIL around the simulation only; parameter
# binding (O(gates)) and the amplitude conversion stay on the GIL side. Proven
# with the same calibrated-ratio design as the `run_quantum_circuit` child above.
#
# Sizing differs, though. `statevector` has no `shots`/`n_qpus` knob to buy
# wall-clock with, and circuit *construction* cost grows superlinearly with the
# gate count while simulation cost grows linearly, so a single
# sub-`parallel_threshold` circuit long enough to measure takes far longer to
# build than to simulate (42k gates: ~0.8s to build, ~0.07s to run). The child
# therefore simulates one 11-qubit circuit `_SV_REPEATS` times in sequence — the
# same "many sequential single-thread runs" trick the run_quantum_circuit child
# gets from `n_qpus=20` — for ~1.0s of native work in total, with the qubit count
# below polypus-sim's `parallel_threshold` (12) so the run never engages the
# rayon pool and leaves the other cores free for the counter thread (see the note
# above).
#
# Measured on the reference machine: ratio 0.97 with the GIL released, 0.05 with
# `detach` reverted (the residual comes from the interpreter's switch
# interval at each of the `_SV_REPEATS` call boundaries, so it shrinks as the
# per-call simulation grows — hence few, long calls rather than many short ones).
# `_MIN_GIL_RELEASE_RATIO` (0.2) sits ~4x above the regressed value.
_SV_REPEATS = 15

_SV_GIL_RELEASE_CHILD = (
    r"""
import threading
import time
import polypus
"""
    + _MAKE_CIRCUIT_SRC
    + r"""
# Warm up the import/build paths outside the measured window.
polypus.statevector(make(2, 1))

qc = make(11, 2000)  # sub-parallel-threshold; ~0.07s per simulation
counter = 0
stop = threading.Event()

def spin():
    global counter
    while not stop.is_set():
        counter += 1

worker = threading.Thread(target=spin)
worker.start()
try:
    # Calibrate the worker's free-running spin rate (time.sleep releases the
    # GIL), then compare against it — robust to CPU speed, as above.
    c0 = counter
    time.sleep(0.2)
    free_rate = (counter - c0) / 0.2

    before = counter
    t0 = time.perf_counter()
    for _ in range(__REPEATS__):
        polypus.statevector(qc)
    dt = time.perf_counter() - t0
    advanced = counter - before
finally:
    stop.set()
    worker.join()

expected = free_rate * dt
ratio = (advanced / expected) if expected > 0 else 0.0
print(f"ADVANCED {advanced} RATE {free_rate:.0f} DT {dt:.4f} RATIO {ratio:.4f}", flush=True)
""".replace("__REPEATS__", str(_SV_REPEATS))
)


def test_statevector_releases_gil_for_other_threads():
    proc = subprocess.run(
        [sys.executable, "-c", _SV_GIL_RELEASE_CHILD],
        capture_output=True,
        text=True,
        timeout=_READY_TIMEOUT_S,
    )
    assert proc.returncode == 0 and "ADVANCED" in proc.stdout, (
        f"GIL-release child did not complete cleanly.\n"
        f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    fields = proc.stdout.split("ADVANCED", 1)[1].split()
    advanced = int(fields[0])
    ratio = float(fields[fields.index("RATIO") + 1])
    assert ratio > _MIN_GIL_RELEASE_RATIO, (
        f"background thread sustained only {ratio:.3f} of its free-running rate "
        f"during {_SV_REPEATS} native simulations (advanced {advanced} counts) — "
        f"the GIL was likely not released around statevector\n"
        f"stdout:\n{proc.stdout}"
    )


# `statevector` also calls `py.check_signals()` the moment the GIL is reacquired,
# before handing the amplitudes to NumPy (see docs/ENGINEERING.md §3/§4), so a
# Ctrl+C that arrived while the GIL-free simulation was running surfaces as a
# `KeyboardInterrupt` out of the call itself — never swallowed into a
# `PanicException`, and never ignored so the call reports a completed run.
#
# This is the *post-run* boundary, and since #110 it is no longer the only one:
# the gate loop is polled mid-run too, which
# `test_statevector_responds_to_sigint_mid_simulation` below proves. The two
# tests are complementary rather than redundant, and this one's sizing is exactly
# why: at 27 qubits the run's cost is `Statevector::new`'s `2^n` allocation — a
# single `vec![]` with nowhere to put a checkpoint — so this child has *only* the
# post-run boundary to be caught by, and keeps guarding it.
#
# What this test can and cannot pin down. It used to size the child so that the
# *list* conversion dominated (26 qubits: ~3.8s completed, interrupt honored at
# ~1.5s with the check in place and ~3.3s without it) and put the deadline
# between those two numbers, which made the check's presence directly observable.
# That gap is gone now that the amplitudes cross the seam as a NumPy array: the
# Rust buffer is *moved* into the array rather than converted element by element,
# so there is no expensive post-check phase left. Re-measured on the reference
# machine (26q, full Hadamard layer): completed 1.52s, interrupt latency 1.52s —
# and, with `check_signals()` temporarily removed and the extension rebuilt,
# 1.52s again (CPython delivers the pending SIGINT at the very next bytecode
# after the call returns, which is indistinguishable in wall-clock). No timing
# threshold can separate the two cases any more, and neither can observing
# whether the statement after the call ran (checked: it does not, either way).
#
# So this now guards the same property as the `run_quantum_circuit` children
# above — a pending SIGINT is honored as a real `KeyboardInterrupt` when the run
# reaches the check boundary, i.e. when it completes — and the deadline is a hang
# guard sized above the full run, not a discriminator. The `check_signals()` call
# stays because it is the documented boundary and keeps the interrupt ahead of
# whatever result-building work may be added later; that part is enforced by
# review and by ENGINEERING.md §3, no longer by a wall-clock assertion. The
# discriminating-timing role this test lost is now carried by the mid-run test
# below, which recovers it by comparing against a completed run of its own
# circuit instead of against a fixed deadline.
#
# Sizing: 27 qubits with a *single* gate. The finding that motivated dropping the
# Hadamard layer is that near the ceiling the run's cost is `Statevector::new`'s
# `2^n` allocation, not the gates — so one gate is enough to make the call last
# ~0.85s (measured; 1.07s with RAYON_NUM_THREADS=1, i.e. essentially
# core-count independent, since first-touch of the 2 GiB buffer is single-threaded
# either way). That is comfortably longer than the 0.1s `delay`, so the SIGINT
# lands while the simulation is genuinely in flight, and ~5x under the module's
# `_INTERRUPT_DEADLINE_S` (5.0s) even on a slower runner — which is why, unlike
# the `run_quantum_circuit` children, this one needs neither a bespoke deadline
# nor `_SINGLE_THREADED_ENV`. A full Hadamard layer instead swings the run from
# 1.5s (32 cores) to 3.9s (single-threaded), for no added signal.
_SV_LARGE_N = 27
_SV_DELAY_BEFORE_SIGINT_S = 0.1

_SV_INTERRUPT_CHILD = r"""
import sys, time
import polypus

# Warm up the lazy import path outside the timed window.
polypus.statevector(polypus.Circuit(2).h(0))

qc = polypus.Circuit(__N__).h(0)
print("READY", flush=True)
start = time.time()
try:
    polypus.statevector(qc)
    print("COMPLETED", flush=True)
except KeyboardInterrupt:
    print(f"KEYBOARDINTERRUPT {time.time() - start:.3f}", flush=True)
except BaseException as exc:  # e.g. a PanicException from a swallowed signal
    print(f"OTHER {type(exc).__name__}", flush=True)
    sys.exit(1)
""".replace("__N__", str(_SV_LARGE_N))


def test_statevector_responds_to_sigint_promptly():
    _assert_responds_to_sigint_promptly(
        _SV_INTERRUPT_CHILD,
        failure_hint=(
            "statevector — the SIGINT was swallowed instead of surfacing as a "
            "KeyboardInterrupt (py.check_signals() after the GIL is reacquired "
            "is likely missing, or the GIL is never released)"
        ),
        delay=_SV_DELAY_BEFORE_SIGINT_S,
    )


# Mid-run interruption (issue #110): the SIGINT must cut the *gate loop* short,
# not merely be honored once the simulation finishes anyway. Since #110,
# `polypus-sim`'s loop polls a cancellation hook that `statevector` fills with a
# GIL-reacquiring `py.check_signals()`, and a cancelled run raises the pending
# `KeyboardInterrupt` verbatim (never the `ValueError` that mapping the new
# `SimError::Cancelled` through `PyValueError` would have produced, and never a
# `PanicException`).
#
# How this discriminates, where `test_statevector_responds_to_sigint_promptly`
# above no longer can: the child times a *completed* run of the same circuit
# before printing READY (which doubles as the warm-up), and the parent asserts
# the interrupted run came in under `_SV_MID_RUN_MAX_FRACTION` of it. Both
# numbers come from the same process on the same machine, so the comparison
# survives any CI speed — a slow runner scales both — where an absolute deadline
# would only prove the call returned before a hang guard. Without a mid-run
# checkpoint the ratio is ~1.0 (the interrupt lands when the run ends); with one
# it is the SIGINT delay plus one ~25ms checkpoint over the full run's duration
# (measured with the #427 kernels on a 16-core x86-64 node: 0.31s against 3.3s
# completed, ratio 0.095, i.e. ~5x inside the 0.5 threshold). The interrupted
# side is the fixed SIGINT delay, so a faster runner only shrinks the completed
# side: the test fails once a full run drops under ~0.63s, which is why the
# circuit is sized to seconds rather than to just above that.
#
# Sizing, the inverse of the test above: 20 qubits (`2^20` amplitudes = 16 MiB,
# so `Statevector::new`'s allocation is noise) with 3140 gates, which puts *all*
# the seconds of single-threaded run time in the gate loop — the one place a
# hook can live. `_SINGLE_THREADED_ENV` keeps that duration core-count
# independent, as for the run_quantum_circuit children; 20 qubits is above
# polypus-sim's `parallel_threshold`, so without it the run time would vary with
# the runner's core count. Building the circuit is free by comparison (<1ms
# measured), which is what makes the elapsed comparison a statement about
# simulation alone. The run time depends on which of the node's (hybrid) cores
# it lands on: 3.26s against 1.65s for reps=40 on the same cores, and reps=40
# took 1.13s on the fastest ones. It was reps=40 until #427 made the dense
# kernels faster and cut the margin to a ratio of 0.27 there, ~1.8x inside the
# threshold.
_SV_MID_RUN_N = 20
_SV_MID_RUN_REPS = 80
_SV_MID_RUN_DELAY_BEFORE_SIGINT_S = 0.3
_SV_MID_RUN_MAX_FRACTION = 0.5

_SV_MID_RUN_CHILD = (
    r"""
import sys, time
import polypus
"""
    + _MAKE_CIRCUIT_SRC
    + r"""
qc = make(__N__, __REPS__)

# Time a full run of this very circuit: it is both the warm-up (paying the lazy
# import cost outside the timed window) and the baseline the parent compares the
# interrupted run against.
t0 = time.time()
polypus.statevector(qc)
completed = time.time() - t0

print(f"READY {completed:.3f}", flush=True)
start = time.time()
try:
    polypus.statevector(qc)
    print("COMPLETED", flush=True)
except KeyboardInterrupt:
    print(f"KEYBOARDINTERRUPT {time.time() - start:.3f}", flush=True)
except BaseException as exc:  # e.g. a ValueError from a downgraded cancellation
    print(f"OTHER {type(exc).__name__}", flush=True)
    sys.exit(1)
""".replace("__N__", str(_SV_MID_RUN_N)).replace("__REPS__", str(_SV_MID_RUN_REPS))
)


def test_statevector_responds_to_sigint_mid_simulation():
    elapsed, ready_fields = _assert_responds_to_sigint_promptly(
        _SV_MID_RUN_CHILD,
        failure_hint=(
            "statevector — the simulation was not interrupted mid-run (the "
            "cancellation hook passed to polypus-sim's gate loop is likely "
            "missing, never polled, or its check_signals() never reacquires "
            "the GIL)"
        ),
        env=_SINGLE_THREADED_ENV,
        delay=_SV_MID_RUN_DELAY_BEFORE_SIGINT_S,
    )
    completed = float(ready_fields[0])
    assert elapsed < completed * _SV_MID_RUN_MAX_FRACTION, (
        f"the KeyboardInterrupt was raised after {elapsed:.2f}s, but a full run "
        f"of the same circuit takes {completed:.2f}s — the interrupt was honored "
        f"when the simulation *finished*, not mid-run: the gate loop's "
        f"cancellation hook is not stopping it"
    )

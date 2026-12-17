//! Mid-run cancellation (issue #110): the hook passed to
//! [`Simulator::run_cancellable`] stops the gate loop, is polled until it says
//! stop, is throttled far below the gate count, and leaves a run it does not
//! cancel byte-identical to [`Simulator::run`].
//!
//! **Timing-independent by construction.** Every long circuit here ends in a
//! rotation whose angle is `NaN`, which `Statevector::apply` rejects with
//! [`SimError::NonFiniteAmplitude`]. The returned *error variant alone* therefore
//! says whether the loop reached the end of the circuit — `Cancelled` proves it
//! stopped early, `NonFiniteAmplitude` proves it did not — so nothing here
//! assumes how long a run takes, which would be flaky on a loaded CI runner and
//! would have to be re-tuned for the ~40x gap between the debug and release
//! profiles (and more under coverage instrumentation). The one assertion that
//! involves the clock, the throttle bound, compares the hook calls with the
//! run's *measured* duration rather than with a fraction of the gate count, so
//! a slow run allows exactly as many more calls as the throttle would make; see
//! [`MIN_HOOK_INTERVAL`]. What the circuits *are* sized for is duration: long
//! enough that the throttle's checkpoints come due while the loop is still
//! running, with a wide enough margin to hold on a much faster machine (the
//! sizes below are ~10x and ~30x the checkpoint interval in release, ~40x that
//! in debug).

use polypus_circuit::{ConcreteCircuit, GateInstruction as G, GateParam::Fixed};
use polypus_sim::{AngleRef, SimError, Simulator, StatevectorSimulator, MAX_CLBITS, MAX_QUBITS};
use std::time::{Duration, Instant};

/// Qubits for the long circuits. High enough that a single gate is expensive
/// (16k amplitudes), so a modest gate count buys a run of a few hundred
/// milliseconds.
const N: usize = 14;

/// Gates for a circuit that must outlive several checkpoints (~0.8s in release,
/// far longer in debug — it is never run to completion).
const LONG: usize = 60_000;

/// Gates for a circuit that must outlive *at least one* checkpoint and then be
/// run to completion, so it is kept as short as that allows.
const SHORT: usize = 3_000;

/// The shortest wall-clock gap the simulator leaves between two hook calls:
/// `CANCELLATION_CHECK_INTERVAL` in `src/simulator.rs`, mirrored here because
/// it is private. A unit test there pins that constant to this value, so the
/// two cannot drift apart unnoticed. The throttle only ever *raises* the gap (for an expensive
/// hook), and times the first call from its first clock read, which is after
/// the run starts — so a run that lasted `elapsed` called the hook at most
/// `elapsed / MIN_HOOK_INTERVAL` times, however slow the machine.
const MIN_HOOK_INTERVAL: Duration = Duration::from_millis(25);

/// A simulator pinned to the sequential kernels (`parallel_threshold` above any
/// qubit count used here), so these tests take the same path — and last the same
/// time — whether or not the `parallel` feature is enabled, and regardless of
/// the runner's core count.
fn sequential_sim() -> StatevectorSimulator {
    StatevectorSimulator {
        max_qubits: MAX_QUBITS,
        parallel_threshold: MAX_QUBITS + 1,
        fusion: true,
    }
}

/// `gates` cheap rotations — each isolated behind a `Barrier` — then one rotation
/// by `NaN`. See the module docs for why the last gate is poisoned.
///
/// The barriers are load-bearing for *duration*, not correctness. Without them a
/// run of same-qubit `Rx` gates is collapsed by the dense-gate fusion (issue
/// #132) into one composed matrix per qubit — a handful of buffer passes total,
/// far too fast to outlive a checkpoint. A `Barrier` is a hard boundary that
/// flushes the open dense component, so each `Rx` again costs its own buffer
/// pass: exactly the "one pass per gate" cost model these duration-tuned sizes
/// assume. (The poisoned final `Rx` sits after the last barrier, so it is its own
/// component and is still reached last.)
fn nan_terminated_circuit(gates: usize) -> ConcreteCircuit {
    let mut instructions = Vec::with_capacity(2 * gates + 1);
    for i in 0..gates {
        instructions.push(G::Rx {
            qubit: i % N,
            theta: Fixed(0.1),
        });
        instructions.push(G::Barrier(Vec::new()));
    }
    instructions.push(G::Rx {
        qubit: 0,
        theta: Fixed(f64::NAN),
    });
    ConcreteCircuit::new_unchecked(N, instructions)
}

#[test]
fn a_hook_that_asks_to_stop_ends_the_run_early() {
    let circuit = nan_terminated_circuit(LONG);
    let mut calls = 0usize;
    let err = {
        let mut cancel = || {
            calls += 1;
            true
        };
        sequential_sim()
            .run_cancellable(&circuit, Some(&mut cancel))
            .unwrap_err()
    };
    // `Cancelled`, not `NonFiniteAmplitude`: the loop never reached the last
    // gate, i.e. the run really was abandoned mid-circuit.
    assert_eq!(err, SimError::Cancelled);
    // And it stopped at the *first* "yes" rather than polling on.
    assert_eq!(calls, 1);
}

#[test]
fn the_hook_is_polled_until_it_asks_to_stop() {
    let circuit = nan_terminated_circuit(LONG);
    let mut calls = 0usize;
    let err = {
        let mut cancel = || {
            calls += 1;
            calls >= 3
        };
        sequential_sim()
            .run_cancellable(&circuit, Some(&mut cancel))
            .unwrap_err()
    };
    assert_eq!(err, SimError::Cancelled);
    assert_eq!(calls, 3);
}

#[test]
fn a_hook_that_never_cancels_lets_the_run_finish() {
    let circuit = nan_terminated_circuit(SHORT);
    let mut calls = 0usize;
    let started = Instant::now();
    let err = {
        let mut never = || {
            calls += 1;
            false
        };
        sequential_sim()
            .run_cancellable(&circuit, Some(&mut never))
            .unwrap_err()
    };
    let elapsed = started.elapsed();
    // Reached the poisoned final gate: a hook answering "no" must not cut the
    // circuit short.
    assert_eq!(err, SimError::NonFiniteAmplitude);
    // The checkpoints did fire (otherwise the test above proves nothing) …
    assert!(calls >= 1, "the hook was never polled");
    // … but no more often than the interval allows: that is the throttle doing
    // its job, and the whole reason an expensive hook (the `polypus` crate's
    // reacquires the GIL) cannot slow a simulation down. The bound comes from
    // the measured duration, not the gate count, so it holds on a runner of any
    // speed — and it is exact, not padded: with the interval removed the hook
    // is called every few gates, ~30x over this bound in a debug build.
    let allowed = elapsed.as_nanos() / MIN_HOOK_INTERVAL.as_nanos();
    assert!(
        calls as u128 <= allowed,
        "hook polled {calls} times in {elapsed:?} for {SHORT} gates, at most \
         {allowed} allowed at one call per {MIN_HOOK_INTERVAL:?} — the throttle \
         is not working"
    );
}

#[test]
fn no_hook_is_exactly_run() {
    let circuit = ConcreteCircuit::new(
        3,
        vec![
            G::H(0),
            G::Cx(0, 1),
            G::Rx {
                qubit: 2,
                theta: Fixed(0.7),
            },
        ],
    );
    let sim = sequential_sim();
    let with_none = sim.run_cancellable(&circuit, None).unwrap();
    let plain = sim.run(&circuit).unwrap();
    // Bit-identical, not merely close: `run` is defined as `run_cancellable`
    // with no hook, so the two share one gate loop.
    assert_eq!(with_none.amplitudes(), plain.amplitudes());
}

// ── Adjoint differentiation (#503) ──────────────────────────────────────────
//
// `adjoint_gradient` polls the same throttled hook through its forward and its
// backward sweep (the backward one is covered on its own by the unit test
// `the_backward_sweep_is_cancellable` in `src/adjoint.rs`).

/// `z` on qubit 0, the observable of these runs.
fn z0(b: usize) -> f64 {
    if b & 1 == 0 {
        1.0
    } else {
        -1.0
    }
}

#[test]
fn adjoint_gradient_honours_a_request_to_stop() {
    let circuit = nan_terminated_circuit(LONG);
    let mut calls = 0usize;
    let err = {
        let mut cancel = || {
            calls += 1;
            true
        };
        sequential_sim()
            .adjoint_gradient(&circuit, &[AngleRef::new(0, 0)], z0, Some(&mut cancel))
            .unwrap_err()
    };
    // `Cancelled`, not `NonFiniteAmplitude`: the forward sweep never reached
    // the poisoned last gate.
    assert_eq!(err, SimError::Cancelled);
    assert_eq!(calls, 1);
}

#[test]
fn adjoint_gradient_with_a_hook_that_never_cancels_matches_no_hook() {
    // The poisoned gate dropped: this run must complete, both sweeps.
    let mut gates = nan_terminated_circuit(SHORT).gates().to_vec();
    gates.pop();
    let circuit = ConcreteCircuit::new_unchecked(N, gates);
    let wrt = [AngleRef::new(0, 0), AngleRef::new(2, 0)];
    let mut calls = 0usize;
    let with_hook = {
        let mut never = || {
            calls += 1;
            false
        };
        sequential_sim()
            .adjoint_gradient(&circuit, &wrt, z0, Some(&mut never))
            .unwrap()
    };
    assert!(calls >= 1, "the hook was never polled");
    let without = sequential_sim()
        .adjoint_gradient(&circuit, &wrt, z0, None)
        .unwrap();
    assert_eq!(with_hook, without);
}

// ── Sampled runs (#438) ─────────────────────────────────────────────────────
//
// `run_and_sample_cancellable` is `run_and_sample` with this hook on its
// simulation: the native backend's sampled calls stop through it.

#[test]
fn run_and_sample_cancellable_stops_when_asked() {
    let circuit = nan_terminated_circuit(LONG);
    let mut calls = 0usize;
    let err = {
        let mut cancel = || {
            calls += 1;
            true
        };
        sequential_sim()
            .run_and_sample_cancellable(&circuit, 100, 7, Some(&mut cancel))
            .unwrap_err()
    };
    // `Cancelled`, not `NonFiniteAmplitude`: the hook reached the simulation.
    assert_eq!(err, SimError::Cancelled);
    assert_eq!(calls, 1);
}

#[test]
fn run_and_sample_cancellable_refuses_a_wide_clbit_before_simulating() {
    // A long run the hook would cancel, then a measurement into a classical
    // bit the counts key cannot hold.
    let mut gates = nan_terminated_circuit(LONG).gates().to_vec();
    gates.push(G::Measure {
        qubit: 0,
        cbit: MAX_CLBITS,
    });
    let circuit = ConcreteCircuit::new_unchecked(N, gates);
    let mut calls = 0usize;
    let err = {
        let mut cancel = || {
            calls += 1;
            true
        };
        sequential_sim()
            .run_and_sample_cancellable(&circuit, 100, 7, Some(&mut cancel))
            .unwrap_err()
    };
    // The error `run_and_sample` gives, before simulating: had the check come
    // after, the run would have been cancelled first.
    assert_eq!(
        err,
        SimError::ClbitOutOfRange {
            cbit: MAX_CLBITS,
            max: MAX_CLBITS,
        }
    );
    assert_eq!(calls, 0, "the simulation started");
}

#[test]
fn run_and_sample_cancellable_with_a_hook_that_never_cancels_samples_the_state() {
    // Long enough for the hook to be polled; the poisoned gate dropped so the
    // run completes, and every qubit measured into its own bit.
    let mut gates = nan_terminated_circuit(SHORT).gates().to_vec();
    gates.pop();
    gates.push(G::MeasureAll);
    let circuit = ConcreteCircuit::new_unchecked(N, gates);
    let sim = sequential_sim();
    let mut calls = 0usize;
    let with_hook = {
        let mut never = || {
            calls += 1;
            false
        };
        sim.run_and_sample_cancellable(&circuit, 500, 11, Some(&mut never))
            .unwrap()
    };
    assert!(calls >= 1, "the hook was never polled");
    // The independent route: evolve, then sample with the same seed.
    let sv = sim.run(&circuit).unwrap();
    assert_eq!(
        with_hook,
        polypus_sim::sample_projected(&circuit, &sv, 500, 11).unwrap()
    );

    // And a circuit whose counts are known: X on qubit 0, measured into bit 1.
    let flip = ConcreteCircuit::new(1, vec![G::X(0), G::Measure { qubit: 0, cbit: 1 }]);
    let mut never = || false;
    let counts = sim
        .run_and_sample_cancellable(&flip, 64, 3, Some(&mut never))
        .unwrap();
    assert_eq!(counts, std::collections::HashMap::from([(0b10, 64)]));
}

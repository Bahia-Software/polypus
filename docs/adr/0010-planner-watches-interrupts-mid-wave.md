# ADR 0010 — The planner watches a wave in flight and stops it with `cancel()`

- **Status:** Proposed (2026-12)
- **Contracts:** [C-1 · Rust ↔ Python execution seam](../CONTRACTS.md), [C-5 · Optimizer ↔ oracle](../CONTRACTS.md), [C-11 · Native QML](../CONTRACTS.md#c-11--native-qml-polypus-qml-problem--oracle-and-polypusqmlmodel)
- **Supersedes:** —
- **Issue / PRs:** #438

## Context

The planner checks for a Ctrl+C between waves: the Polypus edge attaches an
`Interrupt` guard backed by `py.check_signals()` to the run's `CancelToken`,
and `SequentialPlanner` and `ShotDistributingPlanner` poll it after each
`run_circuits` / `run_shots_distributed` call. A wave itself was atomic, so a
Ctrl+C was honoured only when it ended: on the native backend, after the whole
simulation of a long circuit or of a large population; on QMIO, after the
reply, which may take up to the receive timeout (`QMIO_RECV_TIMEOUT_MS`, 300 s
by default). In exactly the long runs where it matters, Ctrl+C seemed to hang.

Two facts constrain the design:

- `check_signals` sees a signal only on Python's main thread (CPython runs
  signal handlers there only; elsewhere it is a no-op). The thread that called
  the planner is that thread in an interactive run, and while the wave's call
  runs that thread is blocked inside it (the native simulation on rayon's
  threads, QMIO's request in `block_on`). So the polling has to happen on the
  calling thread, and the call elsewhere.
- Every built-in backend already had an out-of-band `QuantumBackend::cancel()`
  (a no-op by default; the subprocess bridge implements it) and the scheduler
  has a watcher thread that calls it on a cooperative cancel, opted into with
  `wants_cancel_watcher()`. That watcher never sees a Ctrl+C (it does not poll
  the guard, and could not from its thread), sleeps 50 ms between checks and is
  joined when the run ends, so it can add up to 50 ms to every run.

## Decision

1. **The planner watches; the backend stops with `cancel()`.** A new trait
   method with a `false` default, `QuantumBackend::interrupts_mid_wave(tasks)`,
   lets a backend ask for it, **wave by wave**: the planner asks it once per
   wave, with that wave's tasks only, and only for a token carrying an
   `Interrupt` guard that can see an interrupt from the calling thread (2).
   When it answers `true`, the planner makes the wave's call on a scoped thread,
   and the calling thread polls the token every 25 ms: the cooperative flag
   (`is_cancelled`) and the guard (`poll_interrupt`).
   - On an interrupt it calls `backend.cancel()` once, waits for the call to
     return, and returns **the guard's error** (the `KeyboardInterrupt` it
     consumed): never `Cancelled`, never the backend's error, which is only
     logged at `warn`. The guard's error is returned even if the call
     succeeded meanwhile, since a consumed signal cannot be seen again.
   - On a cooperative cancel it calls `cancel()` and returns
     `InfrastructureError::Cancelled`, the result a cancel between waves gives.
   - The interrupt never sets the cooperative flag: a backend error seen while
     it is set is reported as `Cancelled`, which would hide the interrupt.
   - Both planners share one helper, so `execute`, `execute_replicas` and
     `evaluate` behave alike. The between-wave checks are unchanged.
2. **The guard says where it can see something.** A second trait method with a
   `true` default, `Interrupt::can_observe_on_current_thread()`, is asked on the
   calling thread before a wave. The edge's `SignalInterrupt` answers `true`
   only on Python's main thread, which the module records when it is
   initialised (`threading.main_thread()`, compared while attached); if it was
   initialised on another thread, the main thread is unknown and every thread
   is watched. A run on a worker or daemon thread therefore spawns no thread
   and makes no attach while a wave runs, exactly as before: polling there
   could never see a signal, and its fresh attaches would mask the shutdown
   regression `test_a_training_run_on_a_daemon_thread_survives_shutdown`
   (#269) exists to catch, which needs no attach before the first wave ends.
3. **Native** (`wants_cancel_watcher()` stays `false`). It asks for a wave to
   be watched when the wave is long enough for a thread to be negligible
   beside it (see "Cost" below): its work, estimated without simulating as
   Σ gates × (2ⁿ + 128) over the wave's native circuits, reaches 2²¹ per thread
   the wave keeps busy (its circuits, at most the pool's threads). An OpenQASM
   circuit, whose gates cannot be counted without parsing it, makes the wave
   watched. `cancel()` advances an epoch; each sampled call
   (`run_circuits`, `run_shots_distributed`) reads it as it starts, and its
   simulations' cancellation hook (`run_cancellable`, a hook the simulator
   calls between gates at most once per 25 ms) compares against it. A circuit
   not yet started is not started, no further memory window runs, and the call
   returns `BackendError::Aborted`. A call that starts after the `cancel()` is
   not affected (an epoch, not a latch). Results do not change: the sampled
   path is `polypus-sim`'s `run_and_sample_cancellable`, which is
   `run_and_sample` with the hook (classical-bit check, simulation,
   `sample_projected`, in the same order, with the same seeds).
   The exact paths (`run_circuits_exact*`) do not take part.
4. **QMIO** (asks for every wave: a request lasts far longer than a thread
   costs). `cancel()` advances an epoch and
   wakes a `tokio::sync::Notify`; it takes no lock. A request races its waits
   (the socket's mutex, then the attempts: backoff, connect, send, receive)
   against that wake-up, built from `std::future::poll_fn` and `std::pin::pin!`,
   with no new dependency or Tokio feature. A request cancelled before its send
   started is `BackendError::Aborted` saying it was **not sent**. Once the send
   has started, the request may have reached the QPU: the REQ socket is
   discarded (the next request reconnects), the request is **never resent**, and
   the error says it may have been delivered and executed. The cancellation is
   logged at `warn`. It is not a `QmioError` variant: that enum is public and
   not `#[non_exhaustive]`. In Python, Ctrl+C still raises `KeyboardInterrupt`
   (the guard's error) and a cooperative cancel still `Cancelled`.
5. **Not opted in:** Aer and CUNQA (their Python runs on the calling thread,
   where it processes signals; moving it to another thread would break that),
   and the subprocess bridge (its worker already gets the terminal's Ctrl+C
   through the process group).

### Guarantees on the thread's lifetime

- `std::thread::scope` (through `std::thread::Builder::spawn_scoped`), never a
  detached `std::thread::spawn` nor a rayon scope: the thread is always joined
  before the planner returns, whether the wave succeeded, failed or panicked.
- A thread only when the backend asks for it for that wave and the token
  carries a guard that can see an interrupt from the calling thread; otherwise
  the wave runs on the calling thread, as before.
- The worker unparks the calling thread as it ends, so a short wave does not
  wait for the 25 ms poll; the wait also ends when the worker's thread has
  finished, so a call that panicked cannot leave it waiting.
- A panic in the call is resumed on the calling thread
  (`std::panic::resume_unwind`), never turned into an error.
- If the OS refuses the thread, the wave runs on the calling thread, unwatched,
  with a `warn`, instead of failing the run.

## Alternatives considered

- **A. `*_cancellable(&CancelToken)` methods on the backends.** Each backend
  would poll the token inside its own loop: the same watching duplicated in
  every backend, and impossible where the work runs off the main thread
  (rayon, Tokio), where `check_signals` sees nothing.
- **C. A field on `RunParams`.** A breaking change: `RunParams` is a public
  struct without `#[non_exhaustive]`, built with a literal in 33 files.
- **Let the scheduler's `CancelWatcher` call `cancel()` for native.** It never
  polls the guard (so never sees Ctrl+C), and its 50 ms sleep and join would
  add up to 50 ms to every run.
- **Watch on every thread (no `can_observe_on_current_thread`).** Simpler, but
  a run on another thread would attach every 25 ms for nothing, and the #269
  regression test could no longer fail.
- **Watch every native wave, whatever its size.** The first version did: a
  4-qubit `run_quantum_circuit` went from 11.4 µs to 30.7 µs per call (see
  "Cost"). Every wave paid for a thread, and the small ones gain nothing from
  it: they end before the first poll.
- **A cheaper thread.** Measured with the planner and an instant backend
  (1000 waves, median of 15 runs): 21.4 µs per watched wave with a named
  thread, 21.3 µs unnamed, 20.7 µs unnamed with a 64 KiB stack, against 0.3 µs
  unwatched. Creating, waking and joining an OS thread is the cost; naming it
  or shrinking its stack changes nothing measurable, so the thread keeps its
  name (`polypus-wave`), which shows in panic messages.
- **A long-lived worker thread.** It would avoid creating one per wave, but the
  wave borrows non-`'static` data (the backend, the circuits), so handing it to
  a thread that outlives the call needs `unsafe`, and it would give up the
  scoped thread's guarantees.

## Consequences

- On the native backend, `run_quantum_circuit` (both planners), `train` and
  the native QML entry points with shots stop a long enough wave in flight on
  Ctrl+C, from the main thread, within about 25 ms of polling plus the
  simulation's next checkpoint. QMIO abandons a request instead of waiting up to the receive
  timeout.
- **Cost.** A watched wave costs about 21 µs more than an unwatched one (a
  thread created, woken and joined; measured as above, release build, on the
  reference machine). Watching every native wave made a 4-qubit, 64-shot
  `run_quantum_circuit` go from 11.4 µs to 30.7 µs per call (median of 21
  rounds of 2000 calls, from Python's main thread). The native threshold is
  calibrated from the native backend's measured throughput (release build,
  one thread): ~0.9·10⁹ amplitude updates per second from 12 qubits up, and a
  fixed ~170 ns per gate below, what ~150 updates take; 2²¹ updates are then
  ~2.3 ms, so a watched native wave pays about 1 % or less for the watching,
  and an unwatched one is short enough that Ctrl+C at its end is prompt.
  After the threshold, the same loop measured 11.40 µs on `main` and
  11.49–11.60 µs on this branch (medians; +0.8 % to +1.7 %, varying between
  sessions), the same with the thread check removed; the Rust bench of the
  full native path through the planner measures no difference (5.28–5.36 µs
  on `main`, 5.26–5.29 µs here). It is attributed to build-to-build variance;
  no instruction counter was available to confirm it.
- A `cancel()` that lands before a call has read its epoch (the first thing it
  does) is missed by that call, which then runs to its end; the planner still
  returns the interrupt's error once it does.
- `cancel()` acts on the backend instance, not on one run: the epoch is per
  backend, so a Ctrl+C in one run also aborts, with `BackendError::Aborted`, the
  calls in flight of any other run sharing that instance. The Python entry
  points create a backend per call, so they never share one; a Rust embedder
  that shares an `Arc` of the native or QMIO backend across concurrent runs
  gets this.
- A Ctrl+C now reaches the trace as a last `wave` line with `ok: false` when it
  stops a wave in flight; C-12 (h) is unchanged.
- Out of scope, listed as follow-ups: the exact native paths and the sampling
  itself are not cancellation points; `qml.rs`'s own watcher (`watched`) could
  share this helper; the conformance battery certifies `cancel()` only through
  `wants_cancel_watcher()`.

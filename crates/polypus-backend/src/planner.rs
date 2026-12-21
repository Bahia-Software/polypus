//! Execution planning — *how* a set of circuits is run on a backend.
//!
//! The oracle owns the *what* (bind candidates, reduce counts → fitness); the
//! [`Planner`] owns the *how*: split the work into waves capped by the backend's
//! concurrency, run each wave, honour cancellation and host interrupts between
//! waves, merge shot-split results, and preserve input order. Two consumers share
//! one trait: a circuit run calls [`Planner::execute_replicas`] (wants counts,
//! one map per shot-split replica) and the training oracle calls
//! [`Planner::execute_compact`] / [`Planner::evaluate`] (wants merged counts in
//! whichever form the backend has them, or one `f64` per circuit).
//! [`Planner::execute`] returns merged counts as bitstrings, which the oracle of a
//! native QML model still reads.
//!
//! Two concrete planners reproduce today's two execution paths exactly:
//! [`SequentialPlanner`] and [`ShotDistributingPlanner`].
//!
//! **pyo3-free interrupt discipline.** Between waves a planner runs the host's
//! interrupt check via the [`Interrupt`] guard optionally carried on the
//! [`CancelToken`]. The Polypus edge backs that guard with `py.check_signals()`
//! so a pending Ctrl+C aborts the run at the next wave boundary; a pure-Rust
//! caller uses a guard-less token and the check is a no-op. This is what lets the
//! planner live in a crate that never names PyO3.
//!
//! **Inside a wave.** When the backend can stop a call in flight and asks for
//! this wave to be watched ([`QuantumBackend::interrupts_mid_wave`]), and the
//! token carries a guard that can see an interrupt from the calling thread
//! ([`Interrupt::can_observe_on_current_thread`]), the planner runs the wave's
//! call on a scoped thread and keeps polling the token from the calling thread
//! every 25 ms. On an interrupt or a cooperative cancel it calls
//! [`QuantumBackend::cancel`], waits for the call to return, and ends the run
//! with the same error it would have given between waves. In every other case
//! the wave runs on the calling thread, as it always did. See
//! `docs/adr/0010-planner-watches-interrupts-mid-wave.md`.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use polypus_observable::{CostObservable, ObservableError, PackedCounts};

use crate::error::{BackendError, InfrastructureError};
use crate::{
    check_bitstring_keys, empty_counts, validate_batch_counts, BoundCircuit, QuantumBackend,
    RunParams,
};

/// Native measurement counts for one circuit: bitstring → count.
pub type Counts = HashMap<String, u64>;

/// The counts of a batch of circuits, one entry per circuit in input order, in
/// the form the backend had them: the answer of
/// [`QuantumBackend::run_circuits_compact`] and [`Planner::execute_compact`].
///
/// Both forms hold the same counts (contract C-3), and a batch is in one form
/// throughout.
#[derive(Debug, Clone, PartialEq)]
pub enum BatchCounts {
    /// Integer keys, in the order the reducers read them.
    Packed(Vec<PackedCounts>),
    /// Bitstring keys, as [`QuantumBackend::run_circuits`] returns them.
    Text(Vec<Counts>),
}

impl BatchCounts {
    /// Number of circuits the batch holds counts for.
    pub fn len(&self) -> usize {
        match self {
            BatchCounts::Packed(counts) => counts.len(),
            BatchCounts::Text(counts) => counts.len(),
        }
    }

    /// Whether the batch holds no circuit.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The batch as bitstring-keyed maps, converting integer keys.
    pub fn into_text(self) -> Vec<Counts> {
        match self {
            BatchCounts::Packed(counts) => counts.iter().map(PackedCounts::to_bitstrings).collect(),
            BatchCounts::Text(counts) => counts,
        }
    }

    /// `reducer`'s value for each circuit, through the method that reads this
    /// form: [`CostObservable::expectation_packed`] or
    /// [`CostObservable::expectation_batch`].
    pub fn expectations(&self, reducer: &dyn CostObservable) -> Result<Vec<f64>, ObservableError> {
        match self {
            BatchCounts::Packed(counts) => reducer.expectation_packed(counts),
            BatchCounts::Text(counts) => reducer.expectation_batch(counts),
        }
    }

    /// The waves of one batch as one batch: packed if every wave is, as text
    /// otherwise.
    fn join(waves: Vec<BatchCounts>) -> Self {
        let mut packed = Vec::new();
        let mut waves = waves.into_iter();
        while let Some(wave) = waves.next() {
            match wave {
                BatchCounts::Packed(counts) => packed.extend(counts),
                text => {
                    let mut all = BatchCounts::Packed(packed).into_text();
                    all.extend(text.into_text());
                    all.extend(waves.flat_map(BatchCounts::into_text));
                    return BatchCounts::Text(all);
                }
            }
        }
        BatchCounts::Packed(packed)
    }
}

/// The form the waves of a batch came back in, for the log.
fn form_of(waves: &[BatchCounts]) -> &'static str {
    let packed = waves
        .iter()
        .filter(|wave| matches!(wave, BatchCounts::Packed(_)))
        .count();
    match packed {
        n if n == waves.len() => "packed",
        0 => "text",
        _ => "mixed, joined as text",
    }
}

/// The C-3 merge: sum `replicas` key by key into one counts map. This is how
/// [`ShotDistributingPlanner`]'s [`execute`](Planner::execute) reduces the output
/// of its [`execute_replicas`](Planner::execute_replicas), exposed so a caller
/// holding the replicas of any planner can compute the same total without
/// re-running anything (for a planner that does not split shots, the single
/// replica merges to itself).
pub fn merge_counts(replicas: &[Counts]) -> Counts {
    let mut merged: Counts = HashMap::new();
    for counts in replicas {
        for (k, v) in counts {
            *merged.entry(k.clone()).or_insert(0) += v;
        }
    }
    merged
}

/// One unit of work: a bound circuit and the shots it needs. `shots` is the
/// single source of truth — a planner reads it here, never from `params`.
pub struct CircuitTask<'a> {
    /// The bound (parameter-free) circuit to run.
    pub circuit: &'a BoundCircuit,
    /// Shots for this circuit (`u32`, matching [`RunParams::shots`]).
    pub shots: u32,
}

/// A host-runtime interrupt check run at each wave boundary and, for a backend
/// that can stop a wave in flight, every 25 ms while a wave runs.
///
/// The Polypus FFI edge supplies an implementation backed by `py.check_signals()`
/// (so a pending Ctrl+C becomes an `Err` carrying the `KeyboardInterrupt`, boxed
/// in [`BackendError::External`] and re-raised verbatim at the edge). Pure-Rust
/// callers attach no guard, and the check is a no-op. This is the seam that keeps
/// the planner — and this whole crate — free of PyO3.
///
/// While a wave is watched, [`poll`](Self::poll) is called from the thread that
/// called the planner, never from the thread the wave runs on.
pub trait Interrupt: Send + Sync {
    /// Return `Err` to abort the run. An `Err` is final: the planner returns it,
    /// even when the wave in flight then finishes successfully, since a signal
    /// the check consumed cannot be seen again.
    fn poll(&self) -> Result<(), BackendError>;

    /// Whether [`poll`](Self::poll), called from the current thread, can ever
    /// return `Err`. The planner asks this on the thread that called it, before
    /// a wave, and watches the wave (one scoped thread and a poll every 25 ms)
    /// only when it is `true`: watching for an interrupt this thread can never
    /// see would cost a thread and the polls for nothing.
    ///
    /// The default is `true`. The Polypus edge's guard answers `false` on any
    /// thread but Python's main thread, where CPython never delivers a signal,
    /// so `check_signals` there is a no-op. The between-wave poll does not
    /// depend on this.
    fn can_observe_on_current_thread(&self) -> bool {
        true
    }
}

/// Cooperative cancellation shared between the caller and a planner, plus an
/// optional host [`Interrupt`] guard.
///
/// A set token stops the *next* wave from launching. It stops a wave already in
/// flight only when that wave is watched: the backend asks for it with
/// [`QuantumBackend::interrupts_mid_wave`] and the token carries a guard that
/// can see an interrupt from the calling thread
/// ([`Interrupt::can_observe_on_current_thread`]). The planner then calls
/// [`QuantumBackend::cancel`] and returns [`InfrastructureError::Cancelled`].
/// (A backend can also be aborted from outside the planner; see
/// [`QuantumBackend::wants_cancel_watcher`].) Cheap to clone: an
/// `Arc<AtomicBool>` and an `Option<Arc<dyn Interrupt>>`.
#[derive(Clone, Default)]
pub struct CancelToken {
    cancelled: Arc<AtomicBool>,
    interrupt: Option<Arc<dyn Interrupt>>,
}

impl CancelToken {
    /// A token with a host [`Interrupt`] guard attached (the Polypus edge passes a
    /// `py.check_signals()`-backed guard here). Cooperative cancellation starts
    /// un-requested.
    pub fn with_interrupt(interrupt: Arc<dyn Interrupt>) -> Self {
        Self {
            cancelled: Arc::new(AtomicBool::new(false)),
            interrupt: Some(interrupt),
        }
    }

    /// Request cancellation. Takes effect at the next wave boundary, or within
    /// about 25 ms in a watched wave (see the type's documentation).
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Relaxed);
    }

    /// Whether cancellation has been requested.
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Relaxed)
    }

    /// Run the host interrupt check (a no-op when no guard is attached). Planners
    /// call this at every wave boundary, after the cooperative-cancel check, and
    /// every 25 ms from the calling thread while a watched wave runs. A pending
    /// interrupt is mapped to [`InfrastructureError::Backend`] so its boxed
    /// original exception re-raises verbatim at the FFI edge.
    pub fn poll_interrupt(&self) -> Result<(), InfrastructureError> {
        if let Some(guard) = &self.interrupt {
            guard.poll().map_err(InfrastructureError::Backend)?;
        }
        Ok(())
    }

    /// Whether the wave of `tasks` on `backend` is watched from the calling
    /// thread: this token carries a guard that can see an interrupt from this
    /// thread, and the backend asks for that wave to be watched. Asked on the
    /// calling thread; the backend is asked only for a guarded token.
    fn watches_mid_wave(&self, backend: &dyn QuantumBackend, tasks: &[CircuitTask<'_>]) -> bool {
        self.interrupt
            .as_ref()
            .is_some_and(|guard| guard.can_observe_on_current_thread())
            && backend.interrupts_mid_wave(tasks)
    }
}

/// How often the calling thread polls the token while a watched wave runs: the
/// simulator's own floor between two calls of its cancellation hook, so an
/// interrupt is acted on within about a frame.
const WAVE_WATCH_INTERVAL: Duration = Duration::from_millis(25);

/// Make one wave's backend `call`, the wave of `tasks`, and map its error the
/// way every planner does: a backend error while the token is cancelled is the
/// cancellation, anything else is the backend's failure.
///
/// When the wave is watched ([`CancelToken::watches_mid_wave`]), `call` runs on a
/// scoped thread while this thread polls the token every
/// [`WAVE_WATCH_INTERVAL`]. On a cooperative cancel or an interrupt it calls
/// [`QuantumBackend::cancel`] once, waits for `call` to return, and returns
/// [`InfrastructureError::Cancelled`] or the guard's error; the backend's own
/// result, an error included, is then only logged. A guard's error is returned
/// even when `call` succeeded meanwhile: the signal it consumed cannot be seen
/// again. The thread is joined before this returns, whatever the outcome, and
/// a panic in `call` is resumed here unchanged.
fn run_wave<T: Send>(
    backend: &dyn QuantumBackend,
    tasks: &[CircuitTask<'_>],
    cancel: &CancelToken,
    call: &(dyn Fn() -> Result<T, BackendError> + Sync),
) -> Result<T, InfrastructureError> {
    let outcome = if cancel.watches_mid_wave(backend, tasks) {
        watch_wave(backend, cancel, call)?
    } else {
        call()
    };
    match outcome {
        Ok(value) => Ok(value),
        // A mid-wave cooperative cancel by someone else (the scheduler's watcher
        // fired `QuantumBackend::cancel`, aborting a blocked call) surfaces as the
        // backend erroring *while the token is set*. Report it as the
        // cancellation it is, not as a raw backend failure — but do not let the
        // original message vanish silently: log it, so a backend error that
        // merely *coincided* with a cancel is still diagnosable.
        Err(e) if cancel.is_cancelled() => {
            log::warn!("backend error during cancellation, reporting as Cancelled: {e}");
            Err(InfrastructureError::Cancelled)
        }
        Err(e) => Err(InfrastructureError::Backend(e)),
    }
}

/// The watched half of [`run_wave`]: `Ok` with `call`'s result when nothing
/// stopped the wave, `Err` with the reason when something did.
fn watch_wave<T: Send>(
    backend: &dyn QuantumBackend,
    cancel: &CancelToken,
    call: &(dyn Fn() -> Result<T, BackendError> + Sync),
) -> Result<Result<T, BackendError>, InfrastructureError> {
    let done = AtomicBool::new(false);
    let watcher = std::thread::current();
    let mut stop: Option<InfrastructureError> = None;
    let joined = std::thread::scope(|scope| {
        let worker = std::thread::Builder::new()
            .name("polypus-wave".to_string())
            .spawn_scoped(scope, || {
                let result = call();
                done.store(true, Ordering::Release);
                // Wake the watcher now rather than at its next poll, so a short
                // wave does not pay the interval.
                watcher.unpark();
                result
            });
        let worker = match worker {
            Ok(worker) => worker,
            // The OS refused a thread (resource exhaustion): run the wave
            // here, as an unwatched wave always runs, rather than fail the run.
            Err(e) => {
                log::warn!(
                    "could not start a thread to watch a wave from ({e}); running it unwatched, \
                     so an interrupt is seen only once it returns"
                );
                return Ok(call());
            }
        };
        // `done` is the worker's own signal; `is_finished` also ends the wait
        // when `call` panicked and never set it.
        let running = || !done.load(Ordering::Acquire) && !worker.is_finished();
        while running() {
            std::thread::park_timeout(WAVE_WATCH_INTERVAL);
            if stop.is_none() && running() {
                // Never set the cooperative flag on an interrupt: a backend error
                // seen while it is set is reported as `Cancelled`, which would
                // hide the interrupt's own error.
                stop = if cancel.is_cancelled() {
                    Some(InfrastructureError::Cancelled)
                } else {
                    cancel.poll_interrupt().err()
                };
                if stop.is_some() {
                    backend.cancel();
                }
            }
        }
        worker.join()
    });
    let result = match joined {
        Ok(result) => result,
        Err(panic) => std::panic::resume_unwind(panic),
    };
    match stop {
        None => Ok(result),
        Some(reason) => {
            if let Err(e) = &result {
                log::warn!("backend error after the wave was stopped, reporting the stop: {e}");
            }
            Err(reason)
        }
    }
}

/// What a backend can do, so a planner can size its waves.
#[derive(Debug)]
pub struct BackendCapabilities {
    /// Most circuits to run concurrently in one wave (native/local: a memory
    /// budget; CUNQA: `n_qpus`; QMIO: 1).
    pub max_concurrency: usize,
    /// Whether the backend can split one circuit's shots across replicas and
    /// merge them (contract C-3).
    pub supports_shot_distribution: bool,
}

/// What a planner needs of its backend, contrasted with [`BackendCapabilities`]
/// when the two are paired.
pub struct PlannerRequirements {
    /// The planner splits one circuit's shots across replicas.
    pub needs_shot_distribution: bool,
    /// The minimum `max_concurrency` the planner can operate with.
    pub min_concurrency: usize,
}

impl PlannerRequirements {
    /// Reject an incompatible pairing up front, so a bad combination fails at
    /// construction rather than deep in a run.
    pub fn check(&self, caps: &BackendCapabilities) -> Result<(), InfrastructureError> {
        if self.needs_shot_distribution && !caps.supports_shot_distribution {
            return Err(InfrastructureError::IncompatiblePlanner(
                "this planner distributes a circuit's shots across replicas, which the backend \
                 does not support"
                    .to_string(),
            ));
        }
        if caps.max_concurrency < self.min_concurrency {
            return Err(InfrastructureError::IncompatiblePlanner(format!(
                "this planner needs a concurrency of at least {}, but the backend offers {}",
                self.min_concurrency, caps.max_concurrency
            )));
        }
        Ok(())
    }
}

/// Plans *how* a batch of [`CircuitTask`]s runs on a backend. Object-safe
/// (`&self`, no generics) so it can be held as `Arc<dyn Planner>`.
///
/// `TracingPlanner` in `polypus_orchestration::trace` forwards every method of
/// this trait, so that a traced run makes the same calls as an untraced one: a
/// method added here must be forwarded there too, with its test, in the same
/// change (contract C-12(c)).
pub trait Planner: Send + Sync {
    /// What this planner needs of its backend.
    fn requirements(&self) -> PlannerRequirements;

    /// The number of replicas this planner splits one circuit's shots across, when
    /// that is a fixed property of the planner ([`ShotDistributingPlanner`] returns
    /// its `n_qpus`). `None` (the default) means the planner does not distribute
    /// shots across a fixed replica count.
    ///
    /// Paired with [`QuantumBackend::replica_count`] where a planner and backend are
    /// combined (`Resources::new`): if both report a
    /// fixed count and they disagree, the pairing is rejected, so a shot-distributing
    /// planner can never be silently mis-sized against the backend's allocation.
    fn required_replicas(&self) -> Option<u32> {
        None
    }

    /// Run every task and return merged counts, one per task, in input order.
    /// Owns the wave loop, the concurrency cap, the cancellation / interrupt
    /// check (between waves, and inside a watched wave) and, if shots are split,
    /// the C-3 merge.
    fn execute(
        &self,
        backend: &dyn QuantumBackend,
        tasks: &[CircuitTask<'_>],
        params: &RunParams,
        cancel: &CancelToken,
    ) -> Result<Vec<Counts>, InfrastructureError>;

    /// Like [`execute`](Self::execute), but *without* the C-3 merge: a planner that
    /// splits one circuit's shots across replicas returns one [`Counts`] per
    /// replica, in the order the shots were apportioned, so a caller can expose the
    /// per-replica breakdown. The default delegates to `execute` unchanged, which is
    /// exact for any planner that does not split shots (there, a task *is* its one
    /// replica). [`ShotDistributingPlanner`] overrides it.
    fn execute_replicas(
        &self,
        backend: &dyn QuantumBackend,
        tasks: &[CircuitTask<'_>],
        params: &RunParams,
        cancel: &CancelToken,
    ) -> Result<Vec<Counts>, InfrastructureError> {
        self.execute(backend, tasks, params, cancel)
    }

    /// Like [`execute`](Self::execute), but with the counts in whichever form the
    /// backend had them ([`BatchCounts`]), for a caller that reduces them in Rust
    /// rather than show them. The counts, the errors and the cancellation are
    /// `execute`'s.
    ///
    /// The default delegates to `execute`, so a planner that only implements
    /// that one keeps deciding how its batches run. [`SequentialPlanner`]
    /// overrides it to run each wave through
    /// [`QuantumBackend::run_circuits_compact`].
    fn execute_compact(
        &self,
        backend: &dyn QuantumBackend,
        tasks: &[CircuitTask<'_>],
        params: &RunParams,
        cancel: &CancelToken,
    ) -> Result<BatchCounts, InfrastructureError> {
        self.execute(backend, tasks, params, cancel)
            .map(BatchCounts::Text)
    }

    /// Run every task and reduce it to one `f64`. The default is
    /// [`execute_compact`](Self::execute_compact), then
    /// [`BatchCounts::expectations`]: the value does not depend on the form of
    /// the counts (see [`CostObservable::expectation_packed`]).
    fn evaluate(
        &self,
        backend: &dyn QuantumBackend,
        tasks: &[CircuitTask<'_>],
        reducer: &dyn CostObservable,
        params: &RunParams,
        cancel: &CancelToken,
    ) -> Result<Vec<f64>, InfrastructureError> {
        self.execute_compact(backend, tasks, params, cancel)?
            .expectations(reducer)
            .map_err(InfrastructureError::Observable)
    }
}

/// Runs the tasks in sequential waves of `≤ max_concurrency` circuits, one
/// `run_circuits` call per wave (`run_circuits_compact` from
/// [`execute_compact`](Planner::execute_compact)), merging in input order — the
/// default planner for every backend. A wave runs to its end unless it is watched (see
/// [`CancelToken`]), in which case an interrupt or a cancellation stops it.
pub struct SequentialPlanner;

/// The backend call [`SequentialPlanner`] makes for each wave.
type WaveCall<'a> =
    dyn Fn(&[BoundCircuit], &RunParams) -> Result<BatchCounts, BackendError> + Sync + 'a;

impl SequentialPlanner {
    /// The wave loop of [`execute`](Planner::execute) and
    /// [`execute_compact`](Planner::execute_compact), which differ only in the
    /// `call` that runs a wave. Returns the counts of each wave, in order.
    fn run_waves(
        backend: &dyn QuantumBackend,
        tasks: &[CircuitTask<'_>],
        params: &RunParams,
        cancel: &CancelToken,
        call: &WaveCall<'_>,
    ) -> Result<Vec<BatchCounts>, InfrastructureError> {
        // An empty batch yields zero `tasks.chunks(wave)` iterations, so the wave
        // loop below — including its `cancel.is_cancelled()` and between-wave
        // interrupt check — never runs. Check both explicitly here so the "check at
        // least once per `execute` call" guarantee holds regardless of batch size,
        // honouring a pending Ctrl+C/cancellation even when there is nothing to run.
        if tasks.is_empty() {
            if cancel.is_cancelled() {
                return Err(InfrastructureError::Cancelled);
            }
            cancel.poll_interrupt()?;
            return Ok(Vec::new());
        }
        // Size the wave with the *batch-aware* cap: native/local derive it from a
        // statevector memory budget scaled by this batch's widest circuit
        // (`capabilities_for`), so a high-qubit batch is split into several waves
        // instead of one. Sizing can read a circuit width through the provider SDK
        // (local's Qiskit `num_qubits`), so it is fallible: an interrupt raised
        // during that read propagates here verbatim, never swallowed.
        let wave = backend.capabilities_for(tasks)?.max_concurrency.max(1);
        let mut waves = Vec::new();
        for chunk in tasks.chunks(wave) {
            if cancel.is_cancelled() {
                return Err(InfrastructureError::Cancelled);
            }
            // Tasks are uniform-shots in this phase, so one `RunParams` carries the
            // whole wave. `shots` still comes from the task, the single source of
            // truth.
            let shots = chunk[0].shots;
            let circuits: Vec<BoundCircuit> = chunk.iter().map(|t| t.circuit.duplicate()).collect();
            let mut cfg = params.clone();
            cfg.shots = shots;
            let counts = run_wave(backend, chunk, cancel, &|| call(&circuits, &cfg))?;
            validate_batch_counts(&counts, chunk.len(), shots)
                .map_err(InfrastructureError::Backend)?;
            // Honour a pending interrupt/Ctrl+C after each wave's run.
            cancel.poll_interrupt()?;
            waves.push(counts);
        }
        Ok(waves)
    }
}

impl Planner for SequentialPlanner {
    fn requirements(&self) -> PlannerRequirements {
        PlannerRequirements {
            needs_shot_distribution: false,
            min_concurrency: 1,
        }
    }

    fn execute(
        &self,
        backend: &dyn QuantumBackend,
        tasks: &[CircuitTask<'_>],
        params: &RunParams,
        cancel: &CancelToken,
    ) -> Result<Vec<Counts>, InfrastructureError> {
        let waves = Self::run_waves(backend, tasks, params, cancel, &|circuits, cfg| {
            backend.run_circuits(circuits, cfg).map(BatchCounts::Text)
        })?;
        Ok(BatchCounts::join(waves).into_text())
    }

    fn execute_compact(
        &self,
        backend: &dyn QuantumBackend,
        tasks: &[CircuitTask<'_>],
        params: &RunParams,
        cancel: &CancelToken,
    ) -> Result<BatchCounts, InfrastructureError> {
        let waves = Self::run_waves(backend, tasks, params, cancel, &|circuits, cfg| {
            backend.run_circuits_compact(circuits, cfg)
        })?;
        log::debug!(
            "planner: counts of {} circuit(s) returned as {}",
            tasks.len(),
            form_of(&waves)
        );
        Ok(BatchCounts::join(waves))
    }
}

/// Runs *one* circuit by splitting its shots across `n_qpus` replicas and merging
/// them (contract C-3). [`execute`](Planner::execute) returns the merged total;
/// [`execute_replicas`](Planner::execute_replicas) returns the `n_qpus` replicas
/// unmerged (a replica apportioned zero shots, when `shots < n_qpus`, is an empty
/// map). The replicas run in waves of `≤ max_concurrency` (QMIO: 1,
/// CUNQA: `n_qpus`), with a between-wave interrupt check so a distributed-shots run
/// stays interruptible on slow/real hardware, and the same watching of a wave in
/// flight, just like [`SequentialPlanner`].
/// Opt-in; the `polypus` edge selects it for a single-circuit run with `n_qpus > 1`.
///
/// The replica count travels on the planner itself (`n_qpus`), not on the per-call
/// [`RunParams`] — it is a property of *how the run is distributed*, decided when
/// the planner is chosen, so the per-call parameter surface stays minimal.
pub struct ShotDistributingPlanner {
    /// Number of replicas to apportion the shots across.
    n_qpus: u32,
}

impl ShotDistributingPlanner {
    /// A planner that splits one circuit's shots across `n_qpus` replicas.
    pub fn new(n_qpus: u32) -> Self {
        Self { n_qpus }
    }
}

impl Planner for ShotDistributingPlanner {
    fn requirements(&self) -> PlannerRequirements {
        PlannerRequirements {
            needs_shot_distribution: true,
            min_concurrency: 1,
        }
    }

    fn required_replicas(&self) -> Option<u32> {
        Some(self.n_qpus)
    }

    fn execute(
        &self,
        backend: &dyn QuantumBackend,
        tasks: &[CircuitTask<'_>],
        params: &RunParams,
        cancel: &CancelToken,
    ) -> Result<Vec<Counts>, InfrastructureError> {
        // `execute_replicas` has already validated the replicas and their total, so
        // the merge here cannot break C-3.
        let replicas = self.execute_replicas(backend, tasks, params, cancel)?;
        Ok(vec![merge_counts(&replicas)])
    }

    fn execute_replicas(
        &self,
        backend: &dyn QuantumBackend,
        tasks: &[CircuitTask<'_>],
        params: &RunParams,
        cancel: &CancelToken,
    ) -> Result<Vec<Counts>, InfrastructureError> {
        // This planner distributes a single circuit's shots; reject any other
        // count with a typed error rather than panicking or silently dropping
        // circuits.
        if tasks.len() != 1 {
            return Err(InfrastructureError::Backend(
                BackendError::InvalidCircuitCount {
                    expected: 1,
                    got: tasks.len(),
                },
            ));
        }
        let task = &tasks[0];
        let shots = task.shots;
        let n_qpus = self.n_qpus;
        // Apportion the shots (base + one extra on the first `remainder` replicas),
        // conserving the total exactly (contract C-3); `n_qpus >= 1` and
        // `shots >= 1` are guaranteed by the Python boundary.
        let base = shots / n_qpus;
        let remainder = shots % n_qpus;
        let shot_batches: Vec<u32> = (0..n_qpus)
            .map(|i| if i < remainder { base + 1 } else { base })
            .collect();
        // Cap the in-flight replicas at the backend's concurrency (QMIO: 1,
        // CUNQA: `n_qpus`; unbounded backends run the whole array in one chunk),
        // running the interrupt check after every chunk so a slow/real-hardware run
        // stays interruptible between waves. The replicas are collected in
        // apportionment order across chunks. On the native backend chunking is
        // numerically transparent (each replica's seed comes from a per-backend
        // contiguous block); on a backend that seeds per call, each chunk is a
        // call with its own seed (C-7, "The seed across the calls of one run").
        let wave = backend.capabilities().max_concurrency.max(1);
        let mut replicas: Vec<Counts> = Vec::with_capacity(shot_batches.len());
        for chunk in shot_batches.chunks(wave) {
            if cancel.is_cancelled() {
                return Err(InfrastructureError::Cancelled);
            }
            // The same wave call as SequentialPlanner's: watched when the backend
            // and the token allow it, with the same error mapping either way.
            let counts_vec = run_wave(backend, tasks, cancel, &|| {
                backend.run_shots_distributed(task.circuit, chunk, params)
            })?;
            // One map per replica is what makes the result a per-replica breakdown;
            // a backend returning any other number would silently misalign it.
            if counts_vec.len() != chunk.len() {
                return Err(InfrastructureError::Backend(BackendError::InvalidResults(
                    format!(
                        "expected one counts map per replica ({}), got {}",
                        chunk.len(),
                        counts_vec.len()
                    ),
                )));
            }
            replicas.extend(counts_vec);
            // Honour a pending interrupt/Ctrl+C after each chunk's run.
            cancel.poll_interrupt()?;
        }
        // Each replica must hold exactly the shots apportioned to it, so the
        // exposed breakdown is itself shot-conserving (C-3), not just its total.
        for (i, (replica, &want)) in replicas.iter().zip(&shot_batches).enumerate() {
            let got: u64 = replica.values().sum();
            if got != u64::from(want) {
                return Err(InfrastructureError::Backend(BackendError::InvalidResults(
                    format!(
                        "counts for replica {i} sum to {got} shot(s) but {want} were apportioned \
                         to it (contract C-3 shot conservation)"
                    ),
                )));
            }
        }
        // The total must hold C-3 as well: some outcome, the shots of the circuit
        // and well-formed bitstring keys. It is checked on the replicas, so that
        // only the caller that wants their merge pays for it. Its sum needs no
        // check of its own: each replica holds the shots apportioned to it, and
        // those add up to `shots`.
        if replicas.iter().all(Counts::is_empty) {
            return Err(InfrastructureError::Backend(empty_counts(0, shots)));
        }
        for replica in &replicas {
            // Circuit 0: the replicas are one circuit's.
            check_bitstring_keys(0, replica).map_err(InfrastructureError::Backend)?;
        }
        Ok(replicas)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::OptLevel;
    use std::sync::Mutex;

    /// A backend that records the length of every `shot_batches` slice
    /// `ShotDistributingPlanner` hands it (via `run_shots_distributed`), so a test
    /// can prove how many checkpoints a run was split into and that each respects
    /// the concurrency cap. Its `max_concurrency` is configurable, and it can
    /// optionally cancel a shared `CancelToken` on its first call to model a Ctrl+C
    /// arriving mid-run.
    struct RecordingBackend {
        max_concurrency: usize,
        call_sizes: Mutex<Vec<usize>>,
        cancel_on_first_call: Option<CancelToken>,
    }

    impl RecordingBackend {
        fn new(max_concurrency: usize) -> Self {
            Self {
                max_concurrency,
                call_sizes: Mutex::new(Vec::new()),
                cancel_on_first_call: None,
            }
        }

        fn cancelling(max_concurrency: usize, token: CancelToken) -> Self {
            Self {
                max_concurrency,
                call_sizes: Mutex::new(Vec::new()),
                cancel_on_first_call: Some(token),
            }
        }

        fn call_sizes(&self) -> Vec<usize> {
            self.call_sizes
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .clone()
        }
    }

    impl QuantumBackend for RecordingBackend {
        fn run_circuits(
            &self,
            qcs: &[BoundCircuit],
            params: &RunParams,
        ) -> Result<Vec<Counts>, BackendError> {
            Ok(qcs
                .iter()
                .map(|_| HashMap::from([("0".to_string(), u64::from(params.shots))]))
                .collect())
        }

        fn run_shots_distributed(
            &self,
            _qc: &BoundCircuit,
            shot_batches: &[u32],
            _params: &RunParams,
        ) -> Result<Vec<Counts>, BackendError> {
            let mut sizes = self.call_sizes.lock().unwrap_or_else(|p| p.into_inner());
            let first_call = sizes.is_empty();
            sizes.push(shot_batches.len());
            drop(sizes);
            if first_call {
                if let Some(token) = &self.cancel_on_first_call {
                    token.cancel();
                }
            }
            Ok(shot_batches
                .iter()
                .map(|&s| HashMap::from([("0".to_string(), u64::from(s))]))
                .collect())
        }

        fn capabilities(&self) -> BackendCapabilities {
            BackendCapabilities {
                max_concurrency: self.max_concurrency,
                supports_shot_distribution: true,
            }
        }
    }

    fn params(shots: u32) -> RunParams {
        RunParams {
            id: "shot-dist-test".to_string(),
            shots,
            seed: Some(7),
            opt_level: OptLevel::default(),
        }
    }

    fn one_task(circuit: &BoundCircuit, shots: u32) -> Vec<CircuitTask<'_>> {
        vec![CircuitTask { circuit, shots }]
    }

    #[test]
    fn small_cap_splits_into_multiple_checkpoints() {
        let backend = RecordingBackend::new(1); // QMIO-shaped cap.
        let circuit = BoundCircuit::Qasm2(String::new());
        let (shots, n_qpus) = (100u32, 4u32);
        let out = ShotDistributingPlanner::new(n_qpus)
            .execute(
                &backend,
                &one_task(&circuit, shots),
                &params(shots),
                &CancelToken::default(),
            )
            .expect("execute succeeds");

        assert_eq!(out.len(), 1);
        assert_eq!(out[0].values().sum::<u64>(), u64::from(shots));

        let sizes = backend.call_sizes();
        assert!(
            sizes.len() > 1,
            "expected multiple checkpoints, got {sizes:?}"
        );
        assert!(
            sizes.iter().all(|&s| s <= 1),
            "each chunk must respect max_concurrency = 1: {sizes:?}"
        );
        assert_eq!(sizes.iter().sum::<usize>(), n_qpus as usize);
    }

    #[test]
    fn cancellation_between_checkpoints_stops_before_the_next_chunk() {
        let cancel = CancelToken::default();
        let backend = RecordingBackend::cancelling(1, cancel.clone());
        let circuit = BoundCircuit::Qasm2(String::new());
        let (shots, n_qpus) = (100u32, 4u32);

        let err = ShotDistributingPlanner::new(n_qpus)
            .execute(
                &backend,
                &one_task(&circuit, shots),
                &params(shots),
                &cancel,
            )
            .expect_err("a cancellation between chunks must abort the run");
        assert!(matches!(err, InfrastructureError::Cancelled));
        assert_eq!(backend.call_sizes().len(), 1);
    }

    #[test]
    fn unbounded_cap_runs_in_a_single_call() {
        let backend = RecordingBackend::new(usize::MAX);
        let circuit = BoundCircuit::Qasm2(String::new());
        let (shots, n_qpus) = (100u32, 4u32);
        let out = ShotDistributingPlanner::new(n_qpus)
            .execute(
                &backend,
                &one_task(&circuit, shots),
                &params(shots),
                &CancelToken::default(),
            )
            .expect("execute succeeds");
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].values().sum::<u64>(), u64::from(shots));
        assert_eq!(backend.call_sizes(), vec![n_qpus as usize]);
    }

    #[test]
    fn cap_equal_to_n_qpus_runs_in_a_single_call() {
        let n_qpus = 4u32;
        let backend = RecordingBackend::new(n_qpus as usize); // CUNQA: cap == n_qpus.
        let circuit = BoundCircuit::Qasm2(String::new());
        let shots = 100u32;
        let out = ShotDistributingPlanner::new(n_qpus)
            .execute(
                &backend,
                &one_task(&circuit, shots),
                &params(shots),
                &CancelToken::default(),
            )
            .expect("execute succeeds");
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].values().sum::<u64>(), u64::from(shots));
        assert_eq!(backend.call_sizes(), vec![n_qpus as usize]);
    }

    #[test]
    fn execute_replicas_returns_one_unmerged_map_per_replica_in_order() {
        // 10 shots over 4 replicas apportion as [3, 3, 2, 2]. A cap of 1 forces one
        // backend call per replica, so this also proves the order survives chunking.
        let backend = RecordingBackend::new(1);
        let circuit = BoundCircuit::Qasm2(String::new());
        let replicas = ShotDistributingPlanner::new(4)
            .execute_replicas(
                &backend,
                &one_task(&circuit, 10),
                &params(10),
                &CancelToken::default(),
            )
            .expect("execute_replicas succeeds");
        let sums: Vec<u64> = replicas.iter().map(|r| r.values().sum()).collect();
        assert_eq!(sums, vec![3, 3, 2, 2]);
        assert_eq!(backend.call_sizes(), vec![1, 1, 1, 1]);
    }

    #[test]
    fn execute_returns_the_merge_of_execute_replicas() {
        let circuit = BoundCircuit::Qasm2(String::new());
        let planner = ShotDistributingPlanner::new(4);
        let replicas = planner
            .execute_replicas(
                &RecordingBackend::new(usize::MAX),
                &one_task(&circuit, 10),
                &params(10),
                &CancelToken::default(),
            )
            .expect("execute_replicas succeeds");
        let merged = planner
            .execute(
                &RecordingBackend::new(usize::MAX),
                &one_task(&circuit, 10),
                &params(10),
                &CancelToken::default(),
            )
            .expect("execute succeeds");
        assert_eq!(replicas.len(), 4);
        assert_eq!(merged, vec![merge_counts(&replicas)]);
        assert_eq!(merged[0], HashMap::from([("0".to_string(), 10)]));
    }

    #[test]
    fn execute_replicas_keeps_zero_shot_replicas_as_empty_maps() {
        // 2 shots over 4 replicas apportion as [1, 1, 0, 0]. The default
        // `run_shots_distributed` (StubBackend does not override it) yields an empty
        // map for a zero-shot replica; it must stay in the list so its length is
        // still `n_qpus`.
        let circuit = BoundCircuit::Qasm2(String::new());
        let replicas = ShotDistributingPlanner::new(4)
            .execute_replicas(
                &StubBackend,
                &one_task(&circuit, 2),
                &params(2),
                &CancelToken::default(),
            )
            .expect("execute_replicas succeeds");
        let one = HashMap::from([("0".to_string(), 1)]);
        assert_eq!(
            replicas,
            vec![one.clone(), one, HashMap::new(), HashMap::new()]
        );
    }

    #[test]
    fn sequential_execute_replicas_is_execute() {
        let circuit = BoundCircuit::Qasm2(String::new());
        let tasks = vec![
            CircuitTask {
                circuit: &circuit,
                shots: 8,
            },
            CircuitTask {
                circuit: &circuit,
                shots: 8,
            },
        ];
        let token = CancelToken::default();
        let replicas = SequentialPlanner
            .execute_replicas(&StubBackend, &tasks, &params(8), &token)
            .expect("execute_replicas succeeds");
        let merged = SequentialPlanner
            .execute(&StubBackend, &tasks, &params(8), &token)
            .expect("execute succeeds");
        assert_eq!(replicas, merged);
        assert_eq!(replicas.len(), 2);
    }

    #[test]
    fn merge_counts_sums_key_by_key() {
        let a = HashMap::from([("00".to_string(), 3), ("11".to_string(), 2)]);
        let b = HashMap::from([("11".to_string(), 4), ("01".to_string(), 1)]);
        let merged = merge_counts(&[a, b, HashMap::new()]);
        assert_eq!(
            merged,
            HashMap::from([
                ("00".to_string(), 3),
                ("01".to_string(), 1),
                ("11".to_string(), 6),
            ])
        );
        assert!(merge_counts(&[]).is_empty());
    }

    /// The errors of the total of a shot-distributed run, checked without
    /// merging the replicas: one irregular key in any replica, and a run of no
    /// shots at all.
    #[test]
    fn replicas_keep_the_errors_of_their_total() {
        let circuit = BoundCircuit::Qasm2(String::new());
        let error = |backend: &dyn QuantumBackend, shots: u32| {
            let run = |merge: bool| {
                let planner = ShotDistributingPlanner::new(2);
                let (tasks, params) = (one_task(&circuit, shots), params(shots));
                let token = CancelToken::default();
                let result = if merge {
                    planner.execute(backend, &tasks, &params, &token)
                } else {
                    planner.execute_replicas(backend, &tasks, &params, &token)
                };
                match result {
                    Err(InfrastructureError::Backend(BackendError::InvalidResults(m))) => m,
                    other => panic!("expected InvalidResults, got {other:?}"),
                }
            };
            let message = run(false);
            assert_eq!(run(true), message);
            message
        };
        let irregular = FixedReplicas(vec![
            HashMap::from([("00".to_string(), 3)]),
            HashMap::from([("01".to_string(), 2), ("x1".to_string(), 1)]),
        ]);
        assert_eq!(
            error(&irregular, 6),
            "counts for circuit 0 contain a non-bitstring key \"x1\" (expected a string of 0/1 \
             outcomes)"
        );
        // The default `run_shots_distributed` answers a zero-shot replica with an
        // empty map, so the whole run has no outcome.
        assert_eq!(
            error(&StubBackend, 0),
            "empty counts map for circuit 0 (0 shot(s) requested); an empty result has no \
             measurement outcomes and cannot be reduced to a fitness"
        );
    }

    /// A backend whose `run_shots_distributed` returns a fixed, deliberately
    /// malformed replica list, so the planner's replica validation can be probed.
    struct FixedReplicas(Vec<Counts>);
    impl QuantumBackend for FixedReplicas {
        fn run_circuits(
            &self,
            _qcs: &[BoundCircuit],
            _params: &RunParams,
        ) -> Result<Vec<Counts>, BackendError> {
            panic!("the shot-distributing planner calls run_shots_distributed only");
        }
        fn run_shots_distributed(
            &self,
            _qc: &BoundCircuit,
            _shot_batches: &[u32],
            _params: &RunParams,
        ) -> Result<Vec<Counts>, BackendError> {
            Ok(self.0.clone())
        }
    }

    #[test]
    fn execute_replicas_rejects_a_wrong_replica_count() {
        // Three maps for four replicas: the total is conserved, but the breakdown
        // would be misaligned, so it must be rejected.
        let backend = FixedReplicas(vec![
            HashMap::from([("0".to_string(), 4)]),
            HashMap::from([("0".to_string(), 3)]),
            HashMap::from([("0".to_string(), 3)]),
        ]);
        let circuit = BoundCircuit::Qasm2(String::new());
        let err = ShotDistributingPlanner::new(4)
            .execute_replicas(
                &backend,
                &one_task(&circuit, 10),
                &params(10),
                &CancelToken::default(),
            )
            .unwrap_err();
        assert!(
            matches!(
                &err,
                InfrastructureError::Backend(BackendError::InvalidResults(m)) if m.contains("per replica")
            ),
            "got {err:?}"
        );
    }

    #[test]
    fn execute_replicas_rejects_a_replica_that_breaks_its_own_shot_count() {
        // [4, 2] instead of the apportioned [3, 3]: the total (6) is conserved, but
        // neither replica holds its own shots, which the breakdown promises (C-3).
        let backend = FixedReplicas(vec![
            HashMap::from([("0".to_string(), 4)]),
            HashMap::from([("0".to_string(), 2)]),
        ]);
        let circuit = BoundCircuit::Qasm2(String::new());
        let err = ShotDistributingPlanner::new(2)
            .execute(
                &backend,
                &one_task(&circuit, 6),
                &params(6),
                &CancelToken::default(),
            )
            .unwrap_err();
        assert!(
            matches!(
                &err,
                InfrastructureError::Backend(BackendError::InvalidResults(m)) if m.contains("replica 0")
            ),
            "got {err:?}"
        );
    }

    #[test]
    fn execute_replicas_rejects_a_malformed_key_in_the_total() {
        let backend = FixedReplicas(vec![
            HashMap::from([("0".to_string(), 3)]),
            HashMap::from([("0 1".to_string(), 3)]),
        ]);
        let circuit = BoundCircuit::Qasm2(String::new());
        let err = ShotDistributingPlanner::new(2)
            .execute_replicas(
                &backend,
                &one_task(&circuit, 6),
                &params(6),
                &CancelToken::default(),
            )
            .unwrap_err();
        assert!(
            matches!(
                &err,
                InfrastructureError::Backend(BackendError::InvalidResults(m)) if m.contains("non-bitstring")
            ),
            "got {err:?}"
        );
    }

    #[test]
    fn requirements_reject_shot_distribution_when_unsupported() {
        let caps = BackendCapabilities {
            max_concurrency: 8,
            supports_shot_distribution: false,
        };
        let err = ShotDistributingPlanner::new(4)
            .requirements()
            .check(&caps)
            .unwrap_err();
        assert!(matches!(err, InfrastructureError::IncompatiblePlanner(_)));
    }

    #[test]
    fn requirements_accept_shot_distribution_when_supported() {
        let caps = BackendCapabilities {
            max_concurrency: 8,
            supports_shot_distribution: true,
        };
        assert!(ShotDistributingPlanner::new(4)
            .requirements()
            .check(&caps)
            .is_ok());
        assert!(SequentialPlanner.requirements().check(&caps).is_ok());
    }

    #[test]
    fn requirements_need_at_least_the_minimum_concurrency() {
        let needs_two = PlannerRequirements {
            needs_shot_distribution: false,
            min_concurrency: 2,
        };
        let caps = |max_concurrency| BackendCapabilities {
            max_concurrency,
            supports_shot_distribution: false,
        };
        let err = needs_two.check(&caps(1)).unwrap_err();
        assert!(
            matches!(&err, InfrastructureError::IncompatiblePlanner(m)
                if m.contains("at least 2") && m.contains("offers 1")),
            "got {err:?}"
        );
        assert!(
            needs_two.check(&caps(2)).is_ok(),
            "the minimum itself is enough"
        );
        assert!(needs_two.check(&caps(3)).is_ok());
    }

    #[test]
    fn only_the_shot_distributing_planner_fixes_a_replica_count() {
        assert_eq!(SequentialPlanner.required_replicas(), None);
        assert_eq!(ShotDistributingPlanner::new(4).required_replicas(), Some(4));
        assert_eq!(ShotDistributingPlanner::new(7).required_replicas(), Some(7));
    }

    #[test]
    fn evaluate_reduces_the_executed_counts_in_task_order() {
        use polypus_observable::QuboObservable;
        // f(x) = 0.5 + 2·x0, and a backend that measures every shot as the bit
        // its (stand-in) circuit text names: the value of each task tells
        // which counts it was reduced from.
        struct BitFromText;
        impl QuantumBackend for BitFromText {
            fn run_circuits(
                &self,
                qcs: &[BoundCircuit],
                params: &RunParams,
            ) -> Result<Vec<Counts>, BackendError> {
                Ok(qcs
                    .iter()
                    .map(|qc| match qc {
                        BoundCircuit::Qasm2(bit) => {
                            HashMap::from([(bit.clone(), u64::from(params.shots))])
                        }
                        _ => unreachable!("the test submits OpenQASM text only"),
                    })
                    .collect())
            }
        }
        let reducer = QuboObservable::new(1, vec![(0, 2.0)], vec![], 0.5, 1.0).unwrap();
        let (one, zero) = (
            BoundCircuit::Qasm2("1".to_string()),
            BoundCircuit::Qasm2("0".to_string()),
        );
        let tasks = [
            CircuitTask {
                circuit: &one,
                shots: 4,
            },
            CircuitTask {
                circuit: &zero,
                shots: 4,
            },
            CircuitTask {
                circuit: &one,
                shots: 4,
            },
        ];
        let values = SequentialPlanner
            .evaluate(
                &BitFromText,
                &tasks,
                &reducer,
                &params(4),
                &CancelToken::default(),
            )
            .unwrap();
        assert_eq!(values, vec![2.5, 0.5, 2.5]);
    }

    /// A backend whose every call fails with a provider error, optionally
    /// cancelling `token` first (a blocked call the watcher aborted).
    struct Failing {
        cancel_first: Option<CancelToken>,
    }

    impl Failing {
        fn fail(&self) -> BackendError {
            if let Some(token) = &self.cancel_first {
                token.cancel();
            }
            BackendError::Cunqa("provider failure".to_string())
        }
    }

    impl QuantumBackend for Failing {
        fn run_circuits(
            &self,
            _qcs: &[BoundCircuit],
            _params: &RunParams,
        ) -> Result<Vec<Counts>, BackendError> {
            Err(self.fail())
        }
        fn run_shots_distributed(
            &self,
            _qc: &BoundCircuit,
            _shot_batches: &[u32],
            _params: &RunParams,
        ) -> Result<Vec<Counts>, BackendError> {
            Err(self.fail())
        }
    }

    #[test]
    fn a_backend_error_without_cancellation_is_reported_as_itself() {
        let circuit = BoundCircuit::Qasm2(String::new());
        let tasks = one_task(&circuit, 8);
        let backend = Failing { cancel_first: None };
        let token = CancelToken::default();
        let sequential = SequentialPlanner
            .execute(&backend, &tasks, &params(8), &token)
            .unwrap_err();
        let distributed = ShotDistributingPlanner::new(2)
            .execute_replicas(&backend, &tasks, &params(8), &token)
            .unwrap_err();
        for err in [sequential, distributed] {
            assert!(
                matches!(&err, InfrastructureError::Backend(BackendError::Cunqa(m))
                    if m == "provider failure"),
                "got {err:?}"
            );
        }
    }

    #[test]
    fn a_shot_distributed_backend_error_while_cancelled_is_reported_as_cancelled() {
        let circuit = BoundCircuit::Qasm2(String::new());
        let token = CancelToken::default();
        let backend = Failing {
            cancel_first: Some(token.clone()),
        };
        let err = ShotDistributingPlanner::new(2)
            .execute_replicas(&backend, &one_task(&circuit, 8), &params(8), &token)
            .unwrap_err();
        assert!(matches!(err, InfrastructureError::Cancelled), "got {err:?}");
    }

    /// An empty batch must still honour the cancellation checkpoint (issue #162):
    /// `tasks.chunks(wave)` yields no iterations, so without the explicit early
    /// check `execute` would return `Ok(vec![])` without looking at the token.
    #[test]
    fn empty_batch_still_honours_cancellation() {
        let cancel = CancelToken::default();
        cancel.cancel();
        let err = SequentialPlanner
            .execute(&StubBackend, &[], &params(8), &cancel)
            .expect_err("a pre-cancelled empty batch must return Cancelled");
        assert!(matches!(err, InfrastructureError::Cancelled));
    }

    /// The between-wave interrupt guard fires: a token whose guard errors aborts
    /// `execute`, and the error re-surfaces as `Backend(External(..))` (the shape
    /// the FFI edge downcasts to re-raise a `KeyboardInterrupt` verbatim).
    #[test]
    fn interrupt_guard_aborts_between_waves() {
        struct BoomGuard;
        impl Interrupt for BoomGuard {
            fn poll(&self) -> Result<(), BackendError> {
                Err(BackendError::External("simulated Ctrl+C".into()))
            }
        }
        let cancel = CancelToken::with_interrupt(Arc::new(BoomGuard));
        let circuit = BoundCircuit::Qasm2(String::new());
        let tasks = one_task(&circuit, 8);
        let err = SequentialPlanner
            .execute(&StubBackend, &tasks, &params(8), &cancel)
            .expect_err("the interrupt guard must abort the run");
        assert!(matches!(
            err,
            InfrastructureError::Backend(BackendError::External(_))
        ));
    }

    /// A backend that errors *while the token is cancelled* (the shape produced when
    /// the mid-wave watcher fires `cancel()` and the blocked call aborts) is reported
    /// as `Cancelled`, not as the raw backend error — so a cooperative cancel of a
    /// blocking backend surfaces cleanly.
    #[test]
    fn a_backend_error_while_cancelled_is_reported_as_cancelled() {
        struct AbortsWhenCancelled {
            cancel: CancelToken,
        }
        impl QuantumBackend for AbortsWhenCancelled {
            fn run_circuits(
                &self,
                _qcs: &[BoundCircuit],
                _params: &RunParams,
            ) -> Result<Vec<Counts>, BackendError> {
                // Model a blocked call the watcher just aborted: the token is set,
                // and the call returns an error (as the subprocess bridge does on
                // an `aborted` reply).
                self.cancel.cancel();
                Err(BackendError::External("aborted by signal".into()))
            }
        }
        let cancel = CancelToken::default();
        let backend = AbortsWhenCancelled {
            cancel: cancel.clone(),
        };
        let circuit = BoundCircuit::Qasm2(String::new());
        let tasks = one_task(&circuit, 8);
        let err = SequentialPlanner
            .execute(&backend, &tasks, &params(8), &cancel)
            .expect_err("an abort-while-cancelled run must not return Ok");
        assert!(
            matches!(err, InfrastructureError::Cancelled),
            "a backend error while cancelled must surface as Cancelled, got {err:?}"
        );
    }

    /// A backend whose `capabilities_for` fails must have that error propagate out
    /// of `execute`, not be swallowed. `run_circuits` is never reached.
    #[test]
    fn execute_propagates_a_capabilities_for_error() {
        struct CapsFail;
        impl QuantumBackend for CapsFail {
            fn run_circuits(
                &self,
                _qcs: &[BoundCircuit],
                _params: &RunParams,
            ) -> Result<Vec<Counts>, BackendError> {
                panic!("run_circuits must not be reached when capabilities_for fails");
            }
            fn capabilities_for(
                &self,
                _tasks: &[CircuitTask<'_>],
            ) -> Result<BackendCapabilities, InfrastructureError> {
                Err(InfrastructureError::Backend(BackendError::External(
                    "width read interrupted".into(),
                )))
            }
        }
        let circuit = BoundCircuit::Qasm2(String::new());
        let tasks = one_task(&circuit, 8);
        let err = SequentialPlanner
            .execute(&CapsFail, &tasks, &params(8), &CancelToken::default())
            .unwrap_err();
        assert!(matches!(
            err,
            InfrastructureError::Backend(BackendError::External(_))
        ));
    }

    // ----------------------------------------------------------------------
    // Watching a wave in flight (issue #438)
    // ----------------------------------------------------------------------

    /// How long [`MidWave`] blocks at most before giving up on its own, so a
    /// planner that never calls `cancel()` makes a test fail instead of hang.
    const BLOCK_CAP: Duration = Duration::from_secs(10);

    /// What [`MidWave`]'s calls do.
    #[derive(Clone, Copy)]
    enum Behaviour {
        /// Block until `cancel()` (then `Aborted`) or [`BLOCK_CAP`] (then a
        /// provider error).
        BlockUntilCancelled,
        /// Sleep this long, then succeed.
        SucceedAfter(Duration),
        /// Succeed at once.
        Instant,
        /// Panic.
        Panic,
    }

    /// A backend that opts into mid-wave watching (or not), counts its
    /// `cancel()` calls and records the thread every call ran on.
    struct MidWave {
        opt_in: bool,
        behaviour: Behaviour,
        cancelled: std::sync::Mutex<bool>,
        wake: std::sync::Condvar,
        cancel_calls: std::sync::atomic::AtomicUsize,
        threads: Mutex<Vec<std::thread::ThreadId>>,
    }

    impl MidWave {
        fn new(opt_in: bool, behaviour: Behaviour) -> Self {
            Self {
                opt_in,
                behaviour,
                cancelled: std::sync::Mutex::new(false),
                wake: std::sync::Condvar::new(),
                cancel_calls: std::sync::atomic::AtomicUsize::new(0),
                threads: Mutex::new(Vec::new()),
            }
        }

        fn cancel_calls(&self) -> usize {
            self.cancel_calls.load(Ordering::SeqCst)
        }

        fn threads(&self) -> Vec<std::thread::ThreadId> {
            self.threads
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .clone()
        }

        fn call(
            &self,
            maps: usize,
            shots: impl Fn(usize) -> u32,
        ) -> Result<Vec<Counts>, BackendError> {
            self.threads
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .push(std::thread::current().id());
            match self.behaviour {
                Behaviour::BlockUntilCancelled => {
                    let guard = self.cancelled.lock().unwrap_or_else(|p| p.into_inner());
                    let (guard, _) = self
                        .wake
                        .wait_timeout_while(guard, BLOCK_CAP, |cancelled| !*cancelled)
                        .unwrap_or_else(|p| p.into_inner());
                    return Err(if *guard {
                        BackendError::Aborted("cancelled mid-call".to_string())
                    } else {
                        BackendError::Cunqa("never cancelled".to_string())
                    });
                }
                Behaviour::SucceedAfter(pause) => std::thread::sleep(pause),
                Behaviour::Instant => {}
                Behaviour::Panic => panic!("the backend panicked mid-wave"),
            }
            Ok((0..maps)
                .map(|i| HashMap::from([("0".to_string(), u64::from(shots(i)))]))
                .collect())
        }
    }

    impl QuantumBackend for MidWave {
        fn run_circuits(
            &self,
            qcs: &[BoundCircuit],
            params: &RunParams,
        ) -> Result<Vec<Counts>, BackendError> {
            self.call(qcs.len(), |_| params.shots)
        }

        fn run_shots_distributed(
            &self,
            _qc: &BoundCircuit,
            shot_batches: &[u32],
            _params: &RunParams,
        ) -> Result<Vec<Counts>, BackendError> {
            self.call(shot_batches.len(), |i| shot_batches[i])
        }

        fn cancel(&self) {
            self.cancel_calls.fetch_add(1, Ordering::SeqCst);
            *self.cancelled.lock().unwrap_or_else(|p| p.into_inner()) = true;
            self.wake.notify_all();
        }

        fn interrupts_mid_wave(&self, _tasks: &[CircuitTask<'_>]) -> bool {
            self.opt_in
        }

        fn capabilities(&self) -> BackendCapabilities {
            // One circuit per wave, so a batch of n tasks is n waves.
            BackendCapabilities {
                max_concurrency: 1,
                supports_shot_distribution: true,
            }
        }
    }

    /// The error a [`Signal`] guard returns, recognisable by downcast.
    #[derive(Debug)]
    struct Marker;
    impl std::fmt::Display for Marker {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("simulated Ctrl+C")
        }
    }
    impl std::error::Error for Marker {}

    /// An interrupt guard. `fires` decides whether a poll reports a pending
    /// signal; a fired signal is consumed, as CPython consumes one, so only the
    /// first poll that fires returns `Err`. `observable` answers
    /// `can_observe_on_current_thread`.
    struct Signal {
        fires: bool,
        observable: bool,
        consumed: AtomicBool,
    }

    impl Signal {
        fn token(fires: bool, observable: bool) -> CancelToken {
            CancelToken::with_interrupt(Arc::new(Signal {
                fires,
                observable,
                consumed: AtomicBool::new(false),
            }))
        }
    }

    impl Interrupt for Signal {
        fn poll(&self) -> Result<(), BackendError> {
            if self.fires && !self.consumed.swap(true, Ordering::SeqCst) {
                Err(BackendError::External(Box::new(Marker)))
            } else {
                Ok(())
            }
        }

        fn can_observe_on_current_thread(&self) -> bool {
            self.observable
        }
    }

    fn is_the_signal(err: &InfrastructureError) -> bool {
        matches!(err, InfrastructureError::Backend(BackendError::External(boxed))
            if boxed.downcast_ref::<Marker>().is_some())
    }

    /// Criterion 1: a guard that fires while an opted-in wave is in flight makes
    /// the planner call `cancel()` once, wait for the call and return the
    /// guard's own error — not `Cancelled`, not the backend's `Aborted`. Without
    /// the watching, the call blocks until its 10 s cap and the planner returns
    /// the backend's error.
    #[test]
    fn an_interrupt_mid_wave_cancels_the_backend_and_returns_the_guards_error() {
        let circuit = BoundCircuit::Qasm2(String::new());
        let backend = MidWave::new(true, Behaviour::BlockUntilCancelled);
        let started = std::time::Instant::now();
        let err = SequentialPlanner
            .execute(
                &backend,
                &one_task(&circuit, 8),
                &params(8),
                &Signal::token(true, true),
            )
            .unwrap_err();
        assert!(started.elapsed() < Duration::from_secs(2), "{err:?}");
        assert!(is_the_signal(&err), "got {err:?}");
        assert_eq!(backend.cancel_calls(), 1);
    }

    /// Criterion 1 on the shot-distributing planner's waves.
    #[test]
    fn an_interrupt_mid_wave_stops_a_shot_distributed_wave_too() {
        let circuit = BoundCircuit::Qasm2(String::new());
        let backend = MidWave::new(true, Behaviour::BlockUntilCancelled);
        let started = std::time::Instant::now();
        let err = ShotDistributingPlanner::new(4)
            .execute_replicas(
                &backend,
                &one_task(&circuit, 8),
                &params(8),
                &Signal::token(true, true),
            )
            .unwrap_err();
        assert!(started.elapsed() < Duration::from_secs(2), "{err:?}");
        assert!(is_the_signal(&err), "got {err:?}");
        assert_eq!(backend.cancel_calls(), 1);
    }

    /// Criterion 2: the signal a mid-wave poll consumed is returned even when the
    /// wave then finishes successfully — the guard will not report it again.
    /// The wave takes ~500 ms, so the first poll (~25 ms) fires inside it even
    /// on a loaded runner.
    ///
    /// Its first assertion does not discriminate against the code before #438,
    /// which polled only after the wave and so returned the signal too (only
    /// the `cancel()` count tells them apart); it pins criterion 2 against a
    /// watcher that would drop a consumed signal when the wave succeeds (the
    /// between-wave poll would then find nothing and the run would succeed).
    #[test]
    fn a_consumed_signal_wins_even_if_the_wave_then_succeeds() {
        let circuit = BoundCircuit::Qasm2(String::new());
        let backend = MidWave::new(true, Behaviour::SucceedAfter(Duration::from_millis(500)));
        let err = SequentialPlanner
            .execute(
                &backend,
                &one_task(&circuit, 8),
                &params(8),
                &Signal::token(true, true),
            )
            .unwrap_err();
        assert!(is_the_signal(&err), "got {err:?}");
        assert_eq!(backend.cancel_calls(), 1);
    }

    /// A cooperative cancel from another thread while an opted-in wave is in
    /// flight calls `cancel()` and ends the run as `Cancelled`, promptly. The
    /// token's guard never fires; it is there because only a guarded token is
    /// watched. Without the watching the call blocks until its 10 s cap.
    #[test]
    fn a_cooperative_cancel_mid_wave_cancels_the_backend() {
        let circuit = BoundCircuit::Qasm2(String::new());
        let backend = MidWave::new(true, Behaviour::BlockUntilCancelled);
        let token = Signal::token(false, true);
        let canceller = {
            let token = token.clone();
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(100));
                token.cancel();
            })
        };
        let started = std::time::Instant::now();
        let err = SequentialPlanner
            .execute(&backend, &one_task(&circuit, 8), &params(8), &token)
            .unwrap_err();
        let elapsed = started.elapsed();
        canceller.join().unwrap();
        assert!(
            elapsed < Duration::from_secs(2),
            "{err:?} after {elapsed:?}"
        );
        assert!(matches!(err, InfrastructureError::Cancelled), "got {err:?}");
        assert_eq!(backend.cancel_calls(), 1);
    }

    /// Criterion 5: a wave leaves the calling thread only when the backend opts
    /// in, the token has a guard and the guard can see an interrupt from the
    /// calling thread; otherwise it runs on the calling thread, as before.
    #[test]
    fn a_wave_runs_on_its_own_thread_only_when_it_is_watched() {
        let circuit = BoundCircuit::Qasm2(String::new());
        let caller = std::thread::current().id();
        let wave_thread = |opt_in: bool, token: CancelToken| {
            let backend = MidWave::new(opt_in, Behaviour::Instant);
            SequentialPlanner
                .execute(&backend, &one_task(&circuit, 8), &params(8), &token)
                .expect("an instant wave succeeds");
            ShotDistributingPlanner::new(2)
                .execute(&backend, &one_task(&circuit, 8), &params(8), &token)
                .expect("an instant wave succeeds");
            let threads = backend.threads();
            assert_eq!(threads.len(), 3, "one sequential wave, two replica waves");
            threads
        };
        assert!(wave_thread(true, Signal::token(false, true))
            .iter()
            .all(|&t| t != caller));
        // The backend does not opt in.
        assert!(wave_thread(false, Signal::token(false, true))
            .iter()
            .all(|&t| t == caller));
        // A token without a guard.
        assert!(wave_thread(true, CancelToken::default())
            .iter()
            .all(|&t| t == caller));
        // A guard that cannot see an interrupt from this thread.
        assert!(wave_thread(true, Signal::token(false, false))
            .iter()
            .all(|&t| t == caller));
    }

    /// The backend decides per wave, from that wave's tasks: asked once per
    /// wave with exactly its tasks, a wave it asks for runs on its own thread
    /// and one it does not runs on the calling thread. A guard-less token never
    /// asks it.
    #[test]
    fn the_backend_decides_per_wave_from_that_waves_tasks() {
        /// Asks to be watched for waves of two tasks or more; waves of two.
        struct BigWavesOnly {
            asked: Mutex<Vec<usize>>,
            ran_on: Mutex<Vec<(usize, std::thread::ThreadId)>>,
        }
        impl QuantumBackend for BigWavesOnly {
            fn run_circuits(
                &self,
                qcs: &[BoundCircuit],
                params: &RunParams,
            ) -> Result<Vec<Counts>, BackendError> {
                self.ran_on
                    .lock()
                    .unwrap()
                    .push((qcs.len(), std::thread::current().id()));
                Ok(qcs
                    .iter()
                    .map(|_| HashMap::from([("0".to_string(), u64::from(params.shots))]))
                    .collect())
            }
            fn interrupts_mid_wave(&self, tasks: &[CircuitTask<'_>]) -> bool {
                self.asked.lock().unwrap().push(tasks.len());
                tasks.len() >= 2
            }
            fn capabilities(&self) -> BackendCapabilities {
                BackendCapabilities {
                    max_concurrency: 2,
                    supports_shot_distribution: true,
                }
            }
        }
        let circuit = BoundCircuit::Qasm2(String::new());
        let tasks: Vec<CircuitTask<'_>> = (0..5)
            .map(|_| CircuitTask {
                circuit: &circuit,
                shots: 8,
            })
            .collect();
        let caller = std::thread::current().id();
        let backend = BigWavesOnly {
            asked: Mutex::new(Vec::new()),
            ran_on: Mutex::new(Vec::new()),
        };
        SequentialPlanner
            .execute(&backend, &tasks, &params(8), &Signal::token(false, true))
            .unwrap();
        assert_eq!(*backend.asked.lock().unwrap(), vec![2, 2, 1]);
        let ran_on = backend.ran_on.lock().unwrap().clone();
        assert_eq!(ran_on.len(), 3);
        assert!(ran_on[..2].iter().all(|&(n, t)| n == 2 && t != caller));
        assert_eq!(ran_on[2], (1, caller));

        // Without a guard there is nothing to watch for: never asked.
        let unguarded = BigWavesOnly {
            asked: Mutex::new(Vec::new()),
            ran_on: Mutex::new(Vec::new()),
        };
        SequentialPlanner
            .execute(&unguarded, &tasks, &params(8), &CancelToken::default())
            .unwrap();
        assert!(unguarded.asked.lock().unwrap().is_empty());
        assert!(unguarded
            .ran_on
            .lock()
            .unwrap()
            .iter()
            .all(|&(_, t)| t == caller));
    }

    /// Criterion 6: the worker wakes the calling thread as it ends, so a short
    /// watched wave does not wait out the 25 ms poll interval. Twenty instant
    /// waves (one task each) take well under 20 × 25 ms = 500 ms.
    ///
    /// The code before #438 has no thread and passes this trivially; it is a
    /// test of the watcher's wake-up, which fails if the worker's `unpark` is
    /// removed.
    #[test]
    fn short_watched_waves_do_not_wait_for_the_poll_interval() {
        let circuit = BoundCircuit::Qasm2(String::new());
        let tasks: Vec<CircuitTask<'_>> = (0..20)
            .map(|_| CircuitTask {
                circuit: &circuit,
                shots: 8,
            })
            .collect();
        let backend = MidWave::new(true, Behaviour::Instant);
        let started = std::time::Instant::now();
        let out = SequentialPlanner
            .execute(&backend, &tasks, &params(8), &Signal::token(false, true))
            .expect("twenty instant waves succeed");
        let elapsed = started.elapsed();
        assert_eq!(out.len(), 20);
        assert_eq!(backend.threads().len(), 20, "one wave per task");
        assert!(
            elapsed < Duration::from_millis(250),
            "20 short watched waves took {elapsed:?}"
        );
    }

    /// Criterion 6: a panic in a watched wave reaches the caller as the same
    /// panic — not as an `Err`, not as a hang — with its own payload. The run
    /// is made on a thread of its own so that a hang fails the test after 10 s
    /// instead of hanging it.
    #[test]
    fn a_panic_in_a_watched_wave_propagates_to_the_caller() {
        let backend = Arc::new(MidWave::new(true, Behaviour::Panic));
        let (sender, receiver) = std::sync::mpsc::channel();
        let caller = {
            let backend = Arc::clone(&backend);
            std::thread::spawn(move || {
                let circuit = BoundCircuit::Qasm2(String::new());
                let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    SequentialPlanner.execute(
                        backend.as_ref(),
                        &one_task(&circuit, 8),
                        &params(8),
                        &Signal::token(false, true),
                    )
                }));
                let caller = std::thread::current().id();
                let _ = sender.send((
                    outcome
                        .map_err(|payload| payload.downcast_ref::<&str>().map(|m| m.to_string())),
                    caller,
                ));
            })
        };
        let (outcome, caller_id) = receiver
            .recv_timeout(BLOCK_CAP)
            .expect("a panicking watched wave must not hang its caller");
        caller
            .join()
            .expect("the panic was caught on the calling thread");
        match outcome {
            Err(message) => {
                assert_eq!(message.as_deref(), Some("the backend panicked mid-wave"))
            }
            Ok(result) => panic!("expected a panic, got {result:?}"),
        }
        assert!(
            backend.threads().iter().all(|&t| t != caller_id),
            "the wave must have run on its own thread"
        );
    }

    /// A minimal backend for the tests that only need `execute` to reach (or skip)
    /// a wave: it returns one shot-conserving counts map per circuit.
    struct StubBackend;
    impl QuantumBackend for StubBackend {
        fn run_circuits(
            &self,
            qcs: &[BoundCircuit],
            params: &RunParams,
        ) -> Result<Vec<Counts>, BackendError> {
            Ok(qcs
                .iter()
                .map(|_| HashMap::from([("0".to_string(), u64::from(params.shots))]))
                .collect())
        }
    }

    // ── Counts with integer keys (#429) ─────────────────────────────────────

    /// How a [`Forms`] backend answers one compact call.
    #[derive(Clone, Copy)]
    enum Form {
        Packed,
        Text,
        /// Packed counts one shot short.
        Short,
        /// Packed counts without an outcome.
        Empty,
        /// No counts for the last circuit.
        Missing,
        /// A bitstring with a character that is not a bit.
        Irregular,
    }

    /// Answers the `i`-th compact call in the `i`-th form, with every shot of
    /// circuit `"k"` on outcome `k` of two bits, and records which method ran.
    struct Forms {
        forms: Vec<Form>,
        per_wave: usize,
        calls: Mutex<Vec<&'static str>>,
    }

    impl Forms {
        fn new(forms: &[Form], per_wave: usize) -> Self {
            Self {
                forms: forms.to_vec(),
                per_wave,
                calls: Mutex::new(Vec::new()),
            }
        }

        fn calls(&self) -> Vec<&'static str> {
            self.calls.lock().unwrap_or_else(|p| p.into_inner()).clone()
        }

        fn outcome(qc: &BoundCircuit) -> u64 {
            match qc {
                BoundCircuit::Qasm2(text) => text.parse().expect("a circuit names its outcome"),
                _ => unreachable!("the tests submit OpenQASM text only"),
            }
        }

        fn text(qcs: &[BoundCircuit], shots: u64) -> Vec<Counts> {
            qcs.iter()
                .map(|qc| HashMap::from([(format!("{:02b}", Self::outcome(qc)), shots)]))
                .collect()
        }
    }

    impl QuantumBackend for Forms {
        fn run_circuits(
            &self,
            qcs: &[BoundCircuit],
            params: &RunParams,
        ) -> Result<Vec<Counts>, BackendError> {
            self.calls
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .push("run_circuits");
            Ok(Self::text(qcs, u64::from(params.shots)))
        }

        fn run_circuits_compact(
            &self,
            qcs: &[BoundCircuit],
            params: &RunParams,
        ) -> Result<BatchCounts, BackendError> {
            let mut calls = self.calls.lock().unwrap_or_else(|p| p.into_inner());
            let form = self.forms[calls.len()];
            calls.push("run_circuits_compact");
            drop(calls);
            let shots = u64::from(params.shots);
            let packed = |qcs: &[BoundCircuit], shots: u64| {
                BatchCounts::Packed(
                    qcs.iter()
                        .map(|qc| PackedCounts::new(2, vec![(Self::outcome(qc), shots)]).unwrap())
                        .collect(),
                )
            };
            Ok(match form {
                Form::Packed => packed(qcs, shots),
                Form::Text => BatchCounts::Text(Self::text(qcs, shots)),
                Form::Short => packed(qcs, shots - 1),
                Form::Empty => BatchCounts::Packed(
                    qcs.iter()
                        .map(|_| PackedCounts::new(2, vec![]).unwrap())
                        .collect(),
                ),
                Form::Missing => packed(&qcs[1..], shots),
                Form::Irregular => {
                    BatchCounts::Text(vec![HashMap::from([("0x".to_string(), shots)]); qcs.len()])
                }
            })
        }

        fn capabilities(&self) -> BackendCapabilities {
            BackendCapabilities {
                max_concurrency: self.per_wave,
                supports_shot_distribution: true,
            }
        }
    }

    fn outcomes(n: u64) -> Vec<BoundCircuit> {
        (0..n).map(|k| BoundCircuit::Qasm2(k.to_string())).collect()
    }

    fn tasks(circuits: &[BoundCircuit], shots: u32) -> Vec<CircuitTask<'_>> {
        circuits
            .iter()
            .map(|circuit| CircuitTask { circuit, shots })
            .collect()
    }

    /// f(x) = 0.1 + 0.2·x0 + 0.7·x1, which tells the four outcomes apart.
    fn reducer() -> polypus_observable::QuboObservable {
        polypus_observable::QuboObservable::new(2, vec![(0, 0.2), (1, 0.7)], vec![], 0.1, 1.0)
            .unwrap()
    }

    #[test]
    fn evaluate_asks_for_the_backends_own_form_and_execute_for_bitstrings() {
        let circuits = outcomes(4);
        let token = CancelToken::default();
        let one_shot = [0.1, 0.1 + 0.2, 0.1 + 0.7, 0.1 + 0.2 + 0.7];

        let backend = Forms::new(&[Form::Packed, Form::Packed], 2);
        let values = SequentialPlanner
            .evaluate(
                &backend,
                &tasks(&circuits, 1),
                &reducer(),
                &params(1),
                &token,
            )
            .unwrap();
        assert_eq!(values, one_shot);
        assert_eq!(backend.calls(), ["run_circuits_compact"; 2]);

        let backend = Forms::new(&[], 2);
        let text = SequentialPlanner
            .execute(&backend, &tasks(&circuits, 5), &params(5), &token)
            .unwrap();
        assert_eq!(text, Forms::text(&circuits, 5));
        assert_eq!(backend.calls(), ["run_circuits"; 2]);
    }

    #[test]
    fn execute_compact_joins_its_waves_in_order_whatever_their_forms() {
        use Form::{Packed, Text};
        let circuits = outcomes(4);
        let run = |forms: &[Form]| {
            SequentialPlanner
                .execute_compact(
                    &Forms::new(forms, 1),
                    &tasks(&circuits, 5),
                    &params(5),
                    &CancelToken::default(),
                )
                .unwrap()
        };
        let text = Forms::text(&circuits, 5);
        match run(&[Packed; 4]) {
            BatchCounts::Packed(counts) => {
                let keys: Vec<_> = counts.iter().map(|c| c.entries().to_vec()).collect();
                assert_eq!(keys, [[(0, 5)], [(1, 5)], [(2, 5)], [(3, 5)]]);
            }
            other => panic!("every wave was packed, got {other:?}"),
        }
        for mixed in [
            [Text; 4],
            [Text, Packed, Packed, Packed],
            [Packed, Packed, Text, Packed],
            [Packed, Text, Packed, Text],
        ] {
            assert_eq!(run(&mixed), BatchCounts::Text(text.clone()));
        }
    }

    #[test]
    fn a_batch_counts_its_circuits_in_either_form() {
        let one = PackedCounts::new(1, vec![(0, 4)]).unwrap();
        for n in [0, 1, 3] {
            let packed = BatchCounts::Packed(vec![one.clone(); n]);
            let text = BatchCounts::Text(vec![one.to_bitstrings(); n]);
            for batch in [packed, text] {
                assert_eq!(batch.len(), n);
                assert_eq!(batch.is_empty(), n == 0);
            }
        }
    }

    #[test]
    fn a_backend_with_only_run_circuits_answers_with_its_bitstrings() {
        let circuit = BoundCircuit::Qasm2(String::new());
        let batch = [
            CircuitTask {
                circuit: &circuit,
                shots: 4,
            },
            CircuitTask {
                circuit: &circuit,
                shots: 4,
            },
        ];
        let token = CancelToken::default();
        let compact = SequentialPlanner
            .execute_compact(&StubBackend, &batch, &params(4), &token)
            .unwrap();
        let four = HashMap::from([("0".to_string(), 4)]);
        assert_eq!(compact, BatchCounts::Text(vec![four.clone(), four]));
    }

    /// A planner that only implements `execute` decides how its batches run
    /// through `evaluate` and `execute_compact` too.
    #[test]
    fn a_planner_with_only_execute_keeps_its_say() {
        struct Doubled;
        impl Planner for Doubled {
            fn requirements(&self) -> PlannerRequirements {
                SequentialPlanner.requirements()
            }
            fn execute(
                &self,
                _backend: &dyn QuantumBackend,
                tasks: &[CircuitTask<'_>],
                _params: &RunParams,
                _cancel: &CancelToken,
            ) -> Result<Vec<Counts>, InfrastructureError> {
                Ok(vec![HashMap::from([("11".to_string(), 2)]); tasks.len()])
            }
        }
        let circuits = outcomes(1);
        // No form for any call: the backend must not be asked.
        let backend = Forms::new(&[], 1);
        let (tasks, token) = (tasks(&circuits, 1), CancelToken::default());
        assert_eq!(
            Doubled
                .execute_compact(&backend, &tasks, &params(1), &token)
                .unwrap(),
            BatchCounts::Text(vec![HashMap::from([("11".to_string(), 2)])])
        );
        let value = Doubled
            .evaluate(&backend, &tasks, &reducer(), &params(1), &token)
            .unwrap();
        assert_eq!(value, [(0.1 + 0.2 + 0.7) * 2.0 / 2.0]);
        assert!(backend.calls().is_empty());
    }

    #[test]
    fn a_malformed_compact_answer_is_rejected_with_the_messages_of_bitstrings() {
        let circuits = outcomes(2);
        for (form, message) in [
            (
                Form::Missing,
                "expected one counts map per circuit (2), got 1",
            ),
            (
                Form::Empty,
                "empty counts map for circuit 0 (5 shot(s) requested); an empty result has no \
                 measurement outcomes and cannot be reduced to a fitness",
            ),
            (
                Form::Short,
                "counts for circuit 0 sum to 4 shot(s) but 5 were requested (contract C-3 shot \
                 conservation)",
            ),
            (
                Form::Irregular,
                "counts for circuit 0 contain a non-bitstring key \"0x\" (expected a string of \
                 0/1 outcomes)",
            ),
        ] {
            let result = SequentialPlanner.evaluate(
                &Forms::new(&[form], 2),
                &tasks(&circuits, 5),
                &reducer(),
                &params(5),
                &CancelToken::default(),
            );
            match result {
                Err(InfrastructureError::Backend(BackendError::InvalidResults(got))) => {
                    assert_eq!(got, message)
                }
                other => panic!("expected InvalidResults({message:?}), got {other:?}"),
            }
        }
    }

    thread_local! {
        /// The planner's log lines of the current thread's test.
        static LINES: std::cell::RefCell<Vec<String>> = const { std::cell::RefCell::new(Vec::new()) };
    }

    /// Keeps the planner's lines per thread, so parallel tests do not mix.
    struct Lines;
    impl log::Log for Lines {
        fn enabled(&self, _: &log::Metadata<'_>) -> bool {
            true
        }
        fn log(&self, record: &log::Record<'_>) {
            if record.target() == module_path!().trim_end_matches("::tests") {
                LINES.with(|lines| {
                    lines
                        .borrow_mut()
                        .push(format!("{} {}", record.level(), record.args()))
                });
            }
        }
        fn flush(&self) {}
    }

    /// One debug line per `execute_compact`, whatever its waves: how many
    /// circuits, and the form of their counts.
    #[test]
    fn execute_compact_logs_the_form_of_its_counts_once() {
        use Form::{Packed, Text};
        static INSTALL: std::sync::Once = std::sync::Once::new();
        INSTALL.call_once(|| {
            log::set_logger(&Lines).expect("the only logger of these unit tests");
            log::set_max_level(log::LevelFilter::Debug);
        });
        let circuits = outcomes(2);
        let token = CancelToken::default();
        for (forms, form) in [
            ([Packed, Packed], "packed"),
            ([Text, Text], "text"),
            ([Text, Packed], "mixed, joined as text"),
        ] {
            LINES.with(|lines| lines.borrow_mut().clear());
            SequentialPlanner
                .execute_compact(
                    &Forms::new(&forms, 1),
                    &tasks(&circuits, 5),
                    &params(5),
                    &token,
                )
                .unwrap();
            assert_eq!(
                LINES.with(|lines| lines.borrow().clone()),
                [format!(
                    "DEBUG planner: counts of 2 circuit(s) returned as {form}"
                )]
            );
        }
        LINES.with(|lines| lines.borrow_mut().clear());
        SequentialPlanner
            .execute(
                &Forms::new(&[], 2),
                &tasks(&circuits, 5),
                &params(5),
                &token,
            )
            .unwrap();
        assert!(LINES.with(|lines| lines.borrow().is_empty()));
    }
}

//! # polypus-backend
//!
//! The **pyo3-free execution-backend contract** for Polypus. A third party can
//! implement a quantum backend against this crate alone — no PyO3, no Qiskit, no
//! Polypus runtime — and have it usable by every algorithm in Polypus.
//!
//! What lives here (and *only* here, so the dependency tree stays minimal):
//!
//! - [`QuantumBackend`] — the trait a backend implements.
//! - [`BoundCircuit`] / [`ForeignCircuit`] — the circuit representations a backend
//!   receives (native, OpenQASM 2.0, or an opaque provider object).
//! - [`RunParams`] — the per-call execution parameters a backend reads.
//! - [`BackendError`] / [`InfrastructureError`] — the error types, carrying any
//!   provider/Python failure type-erased in [`BackendError::External`].
//! - [`BackendCapabilities`], [`CircuitTask`], [`Counts`], the
//!   [`Transpiler`]/[`OptLevel`]/[`TranspileOptions`] seam, the statevector memory
//!   budget ([`max_statevector_concurrency`] to throttle, [`check_statevector_fits`]
//!   to refuse what cannot fit), and the [`Planner`].
//!
//! What deliberately does **not** live here: the concrete Polypus backends
//! (native/Aer/CUNQA/QMIO), the `Infrastructure` factory and the Qiskit/ZeroMQ
//! machinery — those stay in `polypus-infrastructure`, which re-exports this
//! crate's API so existing intra-workspace import paths keep resolving.
//!
//! See `docs/backends.md` for the "how to write your own backend" guide and the
//! stability commitment.

#![warn(missing_docs)]

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

pub mod circuit;
pub mod error;
pub mod mem_budget;
pub mod params;
pub mod planner;
pub mod registry;
pub mod seed;
pub mod transpiler;

pub use circuit::{BoundCircuit, ForeignCircuit};
pub use error::{BackendError, InfrastructureError};
pub use mem_budget::{
    active_budget, check_fallback_ceiling, check_fits, check_statevector_against,
    check_statevector_fits, fallback_ceiling_hint, max_statevector_concurrency, qubit_ceiling,
    BudgetSource, FallbackCeiling, InsufficientMemory, InsufficientMemoryForResult, MemBudget,
    StatevectorRefusal, FALLBACK_MAX_QUBITS,
};
pub use params::RunParams;
pub use planner::{
    merge_counts, BackendCapabilities, BatchCounts, CancelToken, CircuitTask, Counts, Interrupt,
    Planner, PlannerRequirements, SequentialPlanner, ShotDistributingPlanner,
};
/// Re-exported from `polypus-observable`, where the reducers that read them are
/// defined: the integer-keyed counts of [`BatchCounts::Packed`] and the error of
/// their constructor, so a backend needs no other dependency to answer with them.
pub use polypus_observable::{ObservableError, PackedCounts};
pub use registry::{
    create_registered_backend, is_registered, register_backend, registered_names,
    BackendBuildContext, BackendFactory, OptionValue,
};
pub use seed::{stream_seed, CallSeeds};
pub use transpiler::{IdentityTranspiler, OptLevel, TranspileOptions, Transpiler};

/// Groups consecutive replicas of `shot_batches` that request the same shot
/// count, as `(first replica index, shots, replica count)`, in order. A
/// backend that submits one batch per group, such as the default
/// [`run_shots_distributed`](QuantumBackend::run_shots_distributed), makes one
/// call per group; the first index is the group's offset within the replicas,
/// which CUNQA uses as its QPU and seed offset (contract C-7). A group of zero
/// shots is listed like any other: whether to submit it is the caller's call.
pub fn shot_groups(shot_batches: &[u32]) -> Vec<(usize, u32, usize)> {
    let mut groups = Vec::new();
    let mut i = 0;
    while i < shot_batches.len() {
        let shots = shot_batches[i];
        let mut j = i + 1;
        while j < shot_batches.len() && shot_batches[j] == shots {
            j += 1;
        }
        groups.push((i, shots, j - i));
        i = j;
    }
    groups
}

/// Wave size a memory-budgeted backend (native/local) should report from
/// [`capabilities_for`](QuantumBackend::capabilities_for) for a batch of
/// `batch_len` circuits whose widest is `widest_qubits`, running on `cores`
/// threads.
///
/// The rule: split the batch into planner-visible waves **only when the whole
/// batch cannot be held in the statevector memory budget at once** — i.e. the
/// backend would otherwise process it as several *sequential memory windows*
/// inside one uninterruptible `run_circuits` call. When the batch fits, report
/// [`usize::MAX`] so it stays a single wave (the backend still parallelises
/// internally up to its own cap), preserving the single-call contract that keeps
/// Aer efficient.
///
/// The "does it fit" test uses the **pure memory limit**
/// `max_statevector_concurrency(widest, usize::MAX, statevectors_per_circuit)` —
/// how many circuits the budget holds, with the thread count removed — **not**
/// the thread-capped cap.
/// That is what makes the decision independent of `cores`: a thread-based gate
/// (`cap >= cores`) degenerates when `cores == 1`, where the cap always equals
/// `cores` regardless of qubit count and would wrongly report a single wave for a
/// memory-heavy batch. When a split *is* needed, the reported cap is the ordinary
/// thread-and-budget bound
/// `max_statevector_concurrency(widest, cores, statevectors_per_circuit)`.
///
/// Every circuit of the batch is counted as `statevectors_per_circuit`
/// statevectors of the widest width: 1 for terminal circuits, more for dynamic
/// ones (see [`max_statevector_concurrency`]).
pub fn wave_concurrency(
    widest_qubits: usize,
    cores: usize,
    batch_len: usize,
    statevectors_per_circuit: usize,
) -> usize {
    wave_concurrency_for(
        mem_budget::active_budget().bytes,
        widest_qubits,
        cores,
        batch_len,
        statevectors_per_circuit,
    )
}

/// Pure arithmetic behind [`wave_concurrency`] for an explicit `budget_bytes`, so
/// the rule is testable independently of the host's detected memory.
fn wave_concurrency_for(
    budget_bytes: u64,
    widest_qubits: usize,
    cores: usize,
    batch_len: usize,
    statevectors_per_circuit: usize,
) -> usize {
    // Pure memory limit: how many circuits of `widest_qubits` the budget holds,
    // independent of the core count (pass `usize::MAX` as the thread bound).
    let budget_concurrency = mem_budget::concurrency_for(
        budget_bytes,
        widest_qubits,
        usize::MAX,
        statevectors_per_circuit,
    );
    if budget_concurrency >= batch_len {
        // The whole batch fits under the budget at once — one wave.
        usize::MAX
    } else {
        // The batch cannot all be held at once: expose the real cap so those
        // windows become interruptible planner waves.
        mem_budget::concurrency_for(budget_bytes, widest_qubits, cores, statevectors_per_circuit)
    }
}

/// Contract for quantum circuit execution backends.
///
/// A backend is completely agnostic to the algorithm calling it; it only knows how
/// to execute a batch of bound (parameter-free) circuits and return counts.
/// Implementing this trait for a new provider (IBM, IQM, a subprocess bridge, …)
/// is sufficient to make it available to every algorithm in Polypus without
/// touching any algorithm code.
///
/// `TracingBackend` in `polypus_orchestration::trace` forwards every method of
/// this trait, so that a traced run makes the same calls as an untraced one: a
/// method added here must be forwarded there too, with its test, in the same
/// change (contract C-12(c)).
pub trait QuantumBackend: Send + Sync {
    /// Execute a slice of bound circuits.
    ///
    /// Returns native measurement counts — one map per circuit. Keeping the return
    /// type native (rather than a Python object) means non-Python backends never
    /// have to touch a GIL, which is essential for HPC-scale distribution.
    ///
    /// A failure is returned as a [`BackendError`] (never a panic): a provider or
    /// Python exception is carried type-erased in [`BackendError::External`] so the
    /// FFI edge can re-raise it with its original class (except an exception of
    /// the circuit SDK behind the Python backends, which contract C-1 maps into
    /// the `polypus` hierarchy), and a backend that stopped responding mid-call
    /// is [`BackendError::Unresponsive`].
    fn run_circuits(
        &self,
        qcs: &[BoundCircuit],
        params: &RunParams,
    ) -> Result<Vec<HashMap<String, u64>>, BackendError>;

    /// [`run_circuits`](Self::run_circuits), free to answer with integer keys
    /// instead of bitstrings ([`BatchCounts::Packed`]): the same batch, the same
    /// shots and seeds, the same counts, in the form that costs less to build and
    /// to reduce. [`SequentialPlanner`] calls this one from `execute_compact` and
    /// `evaluate`, for a batch that Rust reduces to a cost, and `run_circuits` from
    /// `execute`, whose caller wants bitstrings.
    ///
    /// The answer says which form it is, so nothing has to be declared
    /// beforehand, and it may differ from call to call. The **default** answers
    /// with `run_circuits`' bitstrings, which every reducer reads, so a backend
    /// that has no integers at hand needs nothing. A backend that overrides it
    /// answers with bitstrings whenever [`PackedCounts`] cannot hold an outcome
    /// (a classical register wider than 64 bits).
    ///
    /// The errors, and how [`cancel`](Self::cancel) and
    /// [`interrupts_mid_wave`](Self::interrupts_mid_wave) apply, are those of
    /// `run_circuits`.
    fn run_circuits_compact(
        &self,
        qcs: &[BoundCircuit],
        params: &RunParams,
    ) -> Result<BatchCounts, BackendError> {
        self.run_circuits(qcs, params).map(BatchCounts::Text)
    }

    /// Run a single circuit `qc` under a per-replica shot distribution, returning
    /// one counts map per entry of `shot_batches` (replica `i` runs
    /// `shot_batches[i]` shots). The caller has already apportioned the shots so
    /// the summed counts conserve the total exactly (contract C-3).
    ///
    /// The method exists so a backend that can *reuse* one circuit evolution across
    /// many shot batches can override it. This **default** reproduces the historical
    /// behaviour for backends that cannot: it replicates `qc` and forwards it to
    /// [`run_circuits`](Self::run_circuits), grouping consecutive replicas that
    /// request the same shot count into one uniform-shots batch (contract C-7). A
    /// zero-shot entry submits nothing and yields an empty map.
    fn run_shots_distributed(
        &self,
        qc: &BoundCircuit,
        shot_batches: &[u32],
        params: &RunParams,
    ) -> Result<Vec<HashMap<String, u64>>, BackendError> {
        let mut out: Vec<HashMap<String, u64>> = Vec::with_capacity(shot_batches.len());
        for (_, shots, len) in shot_groups(shot_batches) {
            if shots > 0 {
                let qcs: Vec<BoundCircuit> = (0..len).map(|_| qc.duplicate()).collect();
                let mut cfg = params.clone();
                cfg.shots = shots;
                out.extend(self.run_circuits(&qcs, &cfg)?);
            } else {
                out.extend((0..len).map(|_| HashMap::new()));
            }
        }
        Ok(out)
    }

    /// Release any held resources (SLURM jobs, cloud sessions, QPU reservations, …).
    fn close(&self) {}

    /// **Asynchronously abort the in-flight [`run_circuits`](Self::run_circuits),
    /// [`run_circuits_compact`](Self::run_circuits_compact) and
    /// [`run_shots_distributed`](Self::run_shots_distributed) calls**, invoked
    /// from *another thread* while a call runs or is blocked.
    ///
    /// Once a call has started, nothing inside it can poll a [`CancelToken`]: the
    /// thread is computing or blocked and never reaches a poll point; hence this
    /// out-of-band hook. An override makes the calls in flight return soon,
    /// typically with [`BackendError::Aborted`]: for example by stopping a
    /// simulation at its next checkpoint, abandoning a network request, or
    /// signalling a worker process. A call that starts after `cancel` returns
    /// is not affected. It acts on every call in flight on this instance,
    /// whichever run made it.
    ///
    /// Two callers exist, each enabled by its own opt-in:
    /// - the **planner**, when it watches a wave
    ///   ([`interrupts_mid_wave`](Self::interrupts_mid_wave)), on an interrupt
    ///   (Ctrl+C at the Polypus edge) or a cooperative cancel of the run's token;
    /// - the watcher thread of `polypus-orchestration`'s
    ///   `Scheduler::run_cancellable`
    ///   ([`wants_cancel_watcher`](Self::wants_cancel_watcher)), on a cooperative
    ///   cancel only.
    ///
    /// The default is a no-op — correct for every backend whose calls are
    /// self-terminating and short.
    fn cancel(&self) {}

    /// Whether a run driving this backend should spawn the scheduler's
    /// **watcher thread** that calls [`cancel`](Self::cancel) when the run's
    /// [`CancelToken`] is cancelled.
    ///
    /// The default is `false`. The watcher is a thread for the whole run that
    /// checks the token every 50 ms and is joined when the run ends, so the run
    /// can take up to 50 ms longer; it never polls the token's [`Interrupt`]
    /// guard, so it never sees a Ctrl+C. A backend that blocks for a long
    /// time on an external resource and is interrupted by other means — the
    /// subprocess bridge, whose worker gets the terminal's Ctrl+C through its
    /// process group — overrides this to `true`, and only then does
    /// `Scheduler::run_cancellable` spawn the watcher for it. A backend that
    /// wants Ctrl+C to stop a wave in flight opts into
    /// [`interrupts_mid_wave`](Self::interrupts_mid_wave) instead.
    fn wants_cancel_watcher(&self) -> bool {
        false
    }

    /// Whether a [`Planner`] should **watch the wave of `tasks` from the calling
    /// thread** and call [`cancel`](Self::cancel) if the run is interrupted or
    /// cancelled while that wave is in flight. Asked once per wave, on the
    /// calling thread, with the tasks of that wave only.
    ///
    /// When `true` and the run's [`CancelToken`] carries an
    /// [`Interrupt`] guard that can see an interrupt from the calling thread, the
    /// planner makes the wave's call on a scoped thread and polls the token
    /// from the calling thread every 25 ms — the thread where the Polypus edge's
    /// Ctrl+C check works. On an interrupt it calls `cancel` once, waits for the
    /// call to return and ends the run with the interrupt's error; on a
    /// cooperative cancel, with [`InfrastructureError::Cancelled`]. The thread is
    /// created for the wave and joined before the planner moves on, and the
    /// worker wakes the calling thread as it ends, so a short wave does not wait
    /// for a poll.
    ///
    /// Watching has a fixed cost per wave (a thread created and joined; ADR 0010
    /// has the measurement), so a backend whose waves can be very short
    /// answers `true` only for the waves long enough to be worth it, for
    /// instance from an estimate of the work they do.
    ///
    /// The default is `false`: the wave runs on the calling thread and an
    /// interrupt is seen when it ends. Override it only together with a `cancel`
    /// that stops a call in flight, and only if `run_circuits`,
    /// `run_circuits_compact` and `run_shots_distributed` may run on a thread
    /// other than the caller's
    /// (a backend whose calls must run Python on the caller's thread must not).
    /// That thread is a new one with the default stack size, and it does not
    /// inherit the caller's thread-local context: a call made inside a
    /// `rayon::ThreadPool::install` scope, for instance, sends the rayon work of
    /// a watched wave to rayon's global pool instead of that pool.
    fn interrupts_mid_wave(&self, tasks: &[CircuitTask<'_>]) -> bool {
        let _ = tasks;
        false
    }

    /// What this backend can do, so a [`Planner`] can size its execution waves.
    ///
    /// The default is unbounded concurrency with shot distribution supported. A
    /// backend overrides this to cap concurrency: CUNQA at `n_qpus`, QMIO at 1.
    ///
    /// This **batch-agnostic** form is the one paired against a planner's
    /// requirements up front (`Resources::new`) and the one mocks override, so its
    /// signature and behaviour are frozen. A backend whose real cap depends on the
    /// batch does **not** express it here — it overrides
    /// [`capabilities_for`](Self::capabilities_for) instead.
    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities {
            max_concurrency: usize::MAX,
            supports_shot_distribution: true,
        }
    }

    /// Batch-aware capabilities: what this backend can do *for this specific batch
    /// of tasks*, so a [`Planner`] can size its execution waves against a cap that
    /// may depend on the batch itself.
    ///
    /// The default **ignores the batch and delegates to
    /// [`capabilities`](Self::capabilities)**, which is exactly correct for every
    /// backend whose cap is static, and for every mock. Only the native and local
    /// backends override it, capping concurrency by a statevector memory budget
    /// scaled by the batch's widest circuit — a cap unknowable without the batch.
    ///
    /// **Fallible on purpose.** Sizing a wave can require reading a circuit's width
    /// through a provider SDK (local reads a Qiskit `num_qubits`), and that read can
    /// be aborted by a host interrupt (a pending Ctrl+C). Returning a `Result` lets
    /// that interrupt propagate (as an [`InfrastructureError`]) instead of being
    /// swallowed into a silent "width unknown". The default and the GIL-free
    /// backends never error, so they simply return `Ok`.
    fn capabilities_for(
        &self,
        tasks: &[CircuitTask<'_>],
    ) -> Result<BackendCapabilities, InfrastructureError> {
        let _ = tasks;
        Ok(self.capabilities())
    }

    /// The sensible default planner for this backend: the wave-by-wave
    /// [`SequentialPlanner`], used by every backend. The `polypus` edge opts into
    /// the [`ShotDistributingPlanner`] for single-circuit shot distribution.
    fn default_planner(&self) -> Arc<dyn Planner> {
        Arc::new(SequentialPlanner)
    }

    /// The number of parallel execution units (QPUs) this backend has allocated,
    /// when that is a fixed property of the backend — CUNQA returns its `n_qpus`.
    /// `None` means "not applicable / unbounded" (native, local, QMIO).
    ///
    /// This exists so a [`ShotDistributingPlanner`], which splits one circuit's
    /// shots across a caller-chosen replica count ([`Planner::required_replicas`]),
    /// can be **validated against the backend it is paired with** where the two are
    /// combined (`Resources::new` in `polypus-orchestration`): a planner that would
    /// split into a different number of replicas than the backend allocated is a
    /// configuration mistake (idle or over-subscribed QPUs) and is rejected up front
    /// rather than silently mis-sized. Defaulting to `None` keeps the check a no-op
    /// for every backend whose replica count is not a fixed integer, so the valid
    /// "QMIO with `n_qpus > 1` replicas run sequentially" case is unaffected.
    fn replica_count(&self) -> Option<u32> {
        None
    }

    /// The wall-clock lifetime of the allocation this backend runs on, when it has
    /// one — CUNQA returns the SLURM walltime its QPUs were raised with, after which
    /// they are released mid-run. `None` (the default: native, local, QMIO) means
    /// the backend does not expire.
    ///
    /// A training flow in `polypus-orchestration` reads it to warn, once, when the
    /// first generation's duration projects past it; it is not enforced.
    fn walltime(&self) -> Option<Duration> {
        None
    }
}

/// Centrally validate the measurement-count maps a backend returned for a batch,
/// before anything downstream consumes them.
///
/// Checks, in order: exactly one map per submitted circuit; every map non-empty;
/// every map's counts summing to `expected_shots` (contract C-3 shot
/// conservation); every key a non-empty bitstring (`0`/`1` only). Any violation is
/// a backend/contract bug, returned as [`BackendError::InvalidResults`].
///
/// `expected_shots` is the per-map shot count: `params.shots` for a normal batch,
/// or the total for a merged shot-distributed result.
pub fn validate_run_results(
    counts: &[HashMap<String, u64>],
    expected_circuits: usize,
    expected_shots: u32,
) -> Result<(), BackendError> {
    check_circuit_count(counts.len(), expected_circuits)?;
    for (i, map) in counts.iter().enumerate() {
        check_outcomes(
            i,
            map.is_empty(),
            || map.values().copied().sum(),
            expected_shots,
        )?;
        check_bitstring_keys(i, map)?;
    }
    Ok(())
}

/// [`validate_run_results`] for the answer of
/// [`run_circuits_compact`](QuantumBackend::run_circuits_compact), in either
/// form: the same checks in the same order, with the same messages. A
/// [`PackedCounts`] has no key to check, its constructor having done it.
pub fn validate_batch_counts(
    counts: &BatchCounts,
    expected_circuits: usize,
    expected_shots: u32,
) -> Result<(), BackendError> {
    match counts {
        BatchCounts::Text(counts) => {
            validate_run_results(counts, expected_circuits, expected_shots)
        }
        BatchCounts::Packed(counts) => {
            check_circuit_count(counts.len(), expected_circuits)?;
            for (i, packed) in counts.iter().enumerate() {
                check_outcomes(i, packed.is_empty(), || packed.total(), expected_shots)?;
            }
            Ok(())
        }
    }
}

/// One counts map per submitted circuit.
fn check_circuit_count(got: usize, expected: usize) -> Result<(), BackendError> {
    if got != expected {
        return Err(BackendError::InvalidResults(format!(
            "expected one counts map per circuit ({expected}), got {got}"
        )));
    }
    Ok(())
}

/// Circuit `i`'s counts are not `empty` and their `total`, read only if they
/// are not, is the shots requested.
fn check_outcomes(
    i: usize,
    empty: bool,
    total: impl FnOnce() -> u64,
    expected_shots: u32,
) -> Result<(), BackendError> {
    if empty {
        return Err(empty_counts(i, expected_shots));
    }
    let total = total();
    if total != u64::from(expected_shots) {
        return Err(BackendError::InvalidResults(format!(
            "counts for circuit {i} sum to {total} shot(s) but {expected_shots} were requested \
             (contract C-3 shot conservation)"
        )));
    }
    Ok(())
}

/// The error of a circuit without a single outcome.
fn empty_counts(i: usize, expected_shots: u32) -> BackendError {
    BackendError::InvalidResults(format!(
        "empty counts map for circuit {i} ({expected_shots} shot(s) requested); an empty result \
         has no measurement outcomes and cannot be reduced to a fitness"
    ))
}

/// Every key of circuit `i`'s counts is a non-empty string of `0` and `1`.
fn check_bitstring_keys(i: usize, map: &HashMap<String, u64>) -> Result<(), BackendError> {
    if let Some(bad) = map
        .keys()
        .find(|k| k.is_empty() || !k.bytes().all(|b| b == b'0' || b == b'1'))
    {
        return Err(BackendError::InvalidResults(format!(
            "counts for circuit {i} contain a non-bitstring key {bad:?} (expected a string of \
             0/1 outcomes)"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod result_validation_tests {
    use super::*;

    fn counts(pairs: &[(&str, u64)]) -> HashMap<String, u64> {
        pairs.iter().map(|(k, v)| (k.to_string(), *v)).collect()
    }

    #[test]
    fn accepts_a_well_formed_batch() {
        let batch = vec![counts(&[("00", 5), ("11", 5)]), counts(&[("01", 10)])];
        assert!(validate_run_results(&batch, 2, 10).is_ok());
    }

    #[test]
    fn rejects_wrong_result_count() {
        let batch = vec![counts(&[("0", 4)])];
        let err = validate_run_results(&batch, 2, 4).unwrap_err();
        assert!(matches!(err, BackendError::InvalidResults(_)));
        assert!(err.to_string().contains("one counts map per circuit"));
    }

    #[test]
    fn rejects_empty_map() {
        let err = validate_run_results(&[HashMap::new()], 1, 8).unwrap_err();
        assert!(err.to_string().contains("empty counts map"));
    }

    #[test]
    fn rejects_shot_non_conservation() {
        let batch = vec![counts(&[("0", 3), ("1", 4)])];
        let err = validate_run_results(&batch, 1, 8).unwrap_err();
        assert!(err.to_string().contains("C-3"));
    }

    #[test]
    fn rejects_non_bitstring_key() {
        let batch = vec![counts(&[("0x2", 8)])];
        let err = validate_run_results(&batch, 1, 8).unwrap_err();
        assert!(err.to_string().contains("non-bitstring"));
    }

    fn packed(entries: &[(u64, u64)]) -> PackedCounts {
        PackedCounts::new(2, entries.to_vec()).unwrap()
    }

    /// The checks of packed counts are those of bitstrings, message included;
    /// each batch here has a later fault too, which must not be the one named.
    #[test]
    fn packed_counts_are_rejected_as_their_bitstrings_are() {
        let empty = packed(&[]);
        let short = packed(&[(0, 3), (3, 4)]);
        let good = packed(&[(0, 5), (3, 3)]);
        let cases = [
            (
                vec![empty.clone()],
                "expected one counts map per circuit (2), got 1",
            ),
            (
                vec![good.clone(), empty],
                "empty counts map for circuit 1 (8 shot(s) requested); an empty result has no \
                 measurement outcomes and cannot be reduced to a fitness",
            ),
            (
                vec![good.clone(), short],
                "counts for circuit 1 sum to 7 shot(s) but 8 were requested (contract C-3 shot \
                 conservation)",
            ),
        ];
        for (batch, message) in cases {
            let text = BatchCounts::Packed(batch.clone()).into_text();
            for batch in [BatchCounts::Packed(batch), BatchCounts::Text(text)] {
                match validate_batch_counts(&batch, 2, 8) {
                    Err(BackendError::InvalidResults(got)) => assert_eq!(got, message),
                    other => panic!("expected InvalidResults({message:?}), got {other:?}"),
                }
            }
        }
        let batch = BatchCounts::Packed(vec![good.clone(), good]);
        assert!(validate_batch_counts(&batch, 2, 8).is_ok());
    }

    #[test]
    fn text_batches_keep_the_check_of_their_keys() {
        let batch = BatchCounts::Text(vec![counts(&[("0x2", 8)])]);
        match validate_batch_counts(&batch, 1, 8) {
            Err(BackendError::InvalidResults(got)) => assert_eq!(
                got,
                "counts for circuit 0 contain a non-bitstring key \"0x2\" (expected a string of \
                 0/1 outcomes)"
            ),
            other => panic!("expected InvalidResults, got {other:?}"),
        }
    }
}

#[cfg(test)]
mod wave_concurrency_tests {
    use super::*;

    // These pin the wave-sizing rule shared by native/local `capabilities_for`,
    // deterministically — the core count and the budget (16 GiB, the historical
    // default these cases were written against) are explicit parameters, so the
    // host's detected memory and `POLYPUS_MEM_BUDGET` cannot change the outcome.
    use crate::mem_budget::DEFAULT_MEM_BUDGET_BYTES as BUDGET;

    #[test]
    fn single_core_high_qubit_batch_reports_a_finite_cap_not_unbounded() {
        assert_eq!(wave_concurrency_for(BUDGET, 30, 1, 4, 1), 1);
        assert_eq!(wave_concurrency_for(BUDGET, 30, 32, 4, 1), 1);
    }

    #[test]
    fn a_batch_that_fits_the_budget_stays_a_single_wave_on_any_core_count() {
        assert_eq!(wave_concurrency_for(BUDGET, 2, 1, 200, 1), usize::MAX);
        assert_eq!(wave_concurrency_for(BUDGET, 2, 32, 200, 1), usize::MAX);
        assert_eq!(wave_concurrency_for(BUDGET, 30, 1, 1, 1), usize::MAX);
        assert_eq!(wave_concurrency_for(BUDGET, 30, 32, 1, 1), usize::MAX);
    }

    #[test]
    fn split_reports_the_thread_and_budget_bound() {
        assert_eq!(wave_concurrency_for(BUDGET, 30, 8, 4, 1), 1);
        assert_eq!(wave_concurrency_for(BUDGET, 28, 8, 10, 1), 4);
        assert_eq!(wave_concurrency_for(BUDGET, 28, 2, 10, 1), 2);
    }

    #[test]
    fn a_larger_budget_keeps_a_high_qubit_batch_in_one_wave() {
        // 128 GiB holds 32 four-GiB (28-qubit) vectors: a 10-circuit batch fits.
        assert_eq!(wave_concurrency_for(8 * BUDGET, 28, 8, 10, 1), usize::MAX);
        assert_eq!(wave_concurrency_for(8 * BUDGET, 28, 8, 40, 1), 8);
    }

    #[test]
    fn the_factor_counts_each_circuit_as_several_statevectors() {
        // 16 GiB holds 16 one-GiB (26-qubit) statevectors: a batch of 2
        // terminal circuits is one wave, 2 dynamic circuits of 12 are not.
        assert_eq!(wave_concurrency_for(BUDGET, 26, 8, 2, 1), usize::MAX);
        assert_eq!(wave_concurrency_for(BUDGET, 26, 8, 2, 12), 1);
        // 4 GiB-sized circuits of 4: 4 at once, then the thread bound.
        assert_eq!(wave_concurrency_for(BUDGET, 26, 8, 5, 4), 4);
        assert_eq!(wave_concurrency_for(BUDGET, 26, 2, 5, 4), 2);
        assert_eq!(wave_concurrency_for(BUDGET, 26, 8, 4, 4), usize::MAX);
    }

    #[test]
    fn wave_concurrency_applies_the_active_budget() {
        // The real budget of the test run (read, never set: see the wrapper tests
        // in `mem_budget`). Any real budget holds two 1-qubit statevectors, so
        // that batch is one wave; no budget holds a 200-qubit one, so that batch
        // is split one circuit at a time.
        let bytes = mem_budget::active_budget().bytes;
        for (qubits, cores, batch) in [(1, 4, 2), (200, 4, 3), (20, 2, 1 << 20)] {
            assert_eq!(
                wave_concurrency(qubits, cores, batch, 1),
                wave_concurrency_for(bytes, qubits, cores, batch, 1),
                "{qubits} qubits, {cores} cores, {batch} circuits"
            );
        }
        assert_eq!(wave_concurrency(1, 4, 2, 1), usize::MAX);
        assert_eq!(wave_concurrency(200, 4, 3, 1), 1);
    }
}

#[cfg(test)]
mod default_method_tests {
    use super::*;
    use std::sync::Mutex;

    /// A backend that implements only `run_circuits`, recording the size and
    /// the shots of every call, so the trait's defaults are what is tested.
    #[derive(Default)]
    struct MinimalBackend {
        calls: Mutex<Vec<(usize, u32)>>,
    }

    impl QuantumBackend for MinimalBackend {
        fn run_circuits(
            &self,
            qcs: &[BoundCircuit],
            params: &RunParams,
        ) -> Result<Vec<HashMap<String, u64>>, BackendError> {
            self.calls
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .push((qcs.len(), params.shots));
            Ok(qcs
                .iter()
                .map(|_| HashMap::from([("0".to_string(), u64::from(params.shots))]))
                .collect())
        }
    }

    fn params() -> RunParams {
        RunParams {
            id: "defaults".to_string(),
            shots: 1,
            seed: None,
            opt_level: OptLevel::default(),
        }
    }

    #[test]
    fn run_shots_distributed_groups_equal_consecutive_shot_counts() {
        let backend = MinimalBackend::default();
        let circuit = BoundCircuit::Qasm2(String::new());
        let out = backend
            .run_shots_distributed(&circuit, &[3, 3, 0, 0, 5, 5, 5, 3], &params())
            .unwrap();
        // One call per run of equal shot counts; the zero-shot run submits
        // nothing. The repeat of 3 after the 5s is a run of its own.
        assert_eq!(*backend.calls.lock().unwrap(), vec![(2, 3), (3, 5), (1, 3)]);
        let sums: Vec<u64> = out.iter().map(|c| c.values().sum()).collect();
        assert_eq!(sums, vec![3, 3, 0, 0, 5, 5, 5, 3]);
        assert!(out[2].is_empty() && out[3].is_empty());
        // Nothing to run, nothing called.
        let idle = MinimalBackend::default();
        assert!(idle
            .run_shots_distributed(&circuit, &[], &params())
            .unwrap()
            .is_empty());
        assert!(idle.calls.lock().unwrap().is_empty());
    }

    /// Zeros between equal shot counts split them into groups of their own:
    /// each zero group submits nothing and yields empty maps in its place.
    #[test]
    fn run_shots_distributed_keeps_interleaved_zeros_in_place() {
        let backend = MinimalBackend::default();
        let circuit = BoundCircuit::Qasm2(String::new());
        let out = backend
            .run_shots_distributed(&circuit, &[0, 2, 0, 2, 2, 0], &params())
            .unwrap();
        assert_eq!(*backend.calls.lock().unwrap(), vec![(1, 2), (2, 2)]);
        let sums: Vec<u64> = out.iter().map(|c| c.values().sum()).collect();
        assert_eq!(sums, vec![0, 2, 0, 2, 2, 0]);
        assert!(out[0].is_empty() && out[2].is_empty() && out[5].is_empty());
    }

    /// A backend that only has bitstrings answers with them, after one
    /// `run_circuits` call; its error is the same error.
    #[test]
    fn run_circuits_compact_defaults_to_the_bitstrings_of_run_circuits() {
        let backend = MinimalBackend::default();
        let circuits = [
            BoundCircuit::Qasm2(String::new()),
            BoundCircuit::Qasm2(String::new()),
        ];
        let one = HashMap::from([("0".to_string(), 1)]);
        assert_eq!(
            backend.run_circuits_compact(&circuits, &params()).unwrap(),
            BatchCounts::Text(vec![one.clone(), one])
        );
        assert_eq!(*backend.calls.lock().unwrap(), vec![(2, 1)]);
    }

    #[test]
    fn the_optional_hooks_default_to_off() {
        let backend = MinimalBackend::default();
        assert!(!backend.wants_cancel_watcher());
        assert!(!backend.interrupts_mid_wave(&[]));
        assert_eq!(backend.replica_count(), None);
        assert_eq!(backend.walltime(), None);
        let caps = backend.capabilities();
        assert_eq!(caps.max_concurrency, usize::MAX);
        assert!(caps.supports_shot_distribution);
    }
}

#[cfg(test)]
mod shot_groups_tests {
    use super::shot_groups;

    #[test]
    fn shot_groups_give_each_batch_size_its_first_replica_index() {
        assert_eq!(shot_groups(&[4, 3, 3]), vec![(0, 4, 1), (1, 3, 2)]);
        assert_eq!(shot_groups(&[1, 1, 0]), vec![(0, 1, 2), (2, 0, 1)]);
        assert_eq!(shot_groups(&[5, 5]), vec![(0, 5, 2)]);
        assert!(shot_groups(&[]).is_empty());
    }

    /// A shot count that comes back after another starts a group of its own.
    #[test]
    fn shot_groups_split_a_repeated_count_by_what_lies_between() {
        assert_eq!(
            shot_groups(&[0, 2, 0, 2, 2, 0]),
            vec![(0, 0, 1), (1, 2, 1), (2, 0, 1), (3, 2, 2), (5, 0, 1)]
        );
    }
}

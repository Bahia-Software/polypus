//! Native statevector backend: runs circuits in pure Rust via `polypus-sim`,
//! without ever touching the Python interpreter or Qiskit.
//!
//! This is the local counterpart to [`LocalBackend`](crate::LocalBackend)
//! (Qiskit Aer). It is selected with `backend="polypus"` and consumes a
//! [`BoundCircuit::Native`] directly — no OpenQASM round-trip, no GIL — which is
//! what makes the native circuit path pay off end-to-end. An OpenQASM 2.0
//! string is also accepted (parsed in Rust); a Qiskit `QuantumCircuit` is not,
//! since reading its gates would require the interpreter.

use crate::error::BackendError;
use crate::transpiler::{IdentityTranspiler, TranspileOptions, Transpiler};
use crate::{
    max_statevector_concurrency, BackendCapabilities, BatchCounts, BoundCircuit, BudgetSource,
    CircuitTask, InfrastructureError, InsufficientMemoryForResult, MemBudget, PackedCounts,
    QuantumBackend, RunParams,
};
use polypus_backend::mem_budget::{active_budget, check_fallback_ceiling, check_fits};
use polypus_circuit::{CircuitError, ConcreteCircuit, GateInstruction, ParameterizedCircuit};
use polypus_sim::{
    sample_projected_runs, AngleRef, SimError, Simulator, Statevector, StatevectorSimulator, C64,
    MAX_CLBITS,
};
use rayon::prelude::*;
use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, PoisonError};

/// Seed for the circuit at global position `index` of a backend seeded with
/// `base_seed` ([`polypus_backend::stream_seed`], contract C-7).
fn circuit_seed(base_seed: u64, index: u64) -> u64 {
    polypus_backend::stream_seed(base_seed, index)
}

/// Local, noiseless statevector backend backed by `polypus-sim`.
///
/// Sampling is seeded from an explicit base seed and a per-circuit counter,
/// mixed with SplitMix64 (circuit `k` takes output `k` of a SplitMix64 stream
/// started at the mixed base seed), so two backends built with the same seed
/// reproduce the same counts while distinct circuits in a batch, and backends
/// with neighbouring seeds, get independent shot noise. The seed is
/// supplied by the caller (`ExecutionConfig::seed`, resolved at the
/// Python-facing boundary from a user value or an OS-entropy draw) and is
/// **fully decoupled from the run `id`**: an omitted seed yields genuine,
/// independent noise across runs instead of the `id`-derived repetition that was
/// previously mistaken for shot noise.
///
/// The backend *composes* a [`Transpiler`] (the rewriting *strategy*) and runs
/// it on every native circuit before simulating, passing the per-run
/// [`TranspileOptions`] (the *tuning*) derived from the [`RunParams`].
/// It defaults to the no-op [`IdentityTranspiler`]; inject another strategy with
/// [`with_transpiler`](Self::with_transpiler).
pub struct NativeStatevectorBackend {
    simulator: StatevectorSimulator,
    transpiler: Box<dyn Transpiler>,
    base_seed: u64,
    counter: AtomicU64,
    /// Whether this backend has logged that an adjoint gradient fell back to
    /// the parameter shift ([`adjoint_fits`](Self::adjoint_fits)): it says so
    /// once, not on every gradient of a long fit.
    shift_fallback_logged: AtomicBool,
    /// The same for a fidelity matrix that fell back to one compute-uncompute
    /// circuit per entry ([`fidelity_matrix`](Self::fidelity_matrix)).
    fidelity_fallback_logged: AtomicBool,
    /// Advanced by every [`cancel`](QuantumBackend::cancel). A sampled call
    /// ([`run_circuits`](QuantumBackend::run_circuits),
    /// [`run_shots_distributed`](QuantumBackend::run_shots_distributed))
    /// reads it as it starts and stops its simulations once it has moved on,
    /// so a `cancel` stops the calls in flight and none that starts after it.
    cancel_epoch: AtomicU64,
}

impl NativeStatevectorBackend {
    /// Create a backend whose sampling stream starts from `seed`, using the
    /// no-op [`IdentityTranspiler`] (behavior identical to having no transpiler).
    pub fn new(seed: u64) -> Self {
        Self::with_transpiler(seed, Box::new(IdentityTranspiler))
    }

    /// Create a backend with a custom transpilation *strategy* injected by
    /// composition. The sampling stream starts from `seed`.
    ///
    /// This is the extension point for hardware-aware rewriting: pass any
    /// `Box<dyn Transpiler>` without changing the backend or any algorithm code.
    pub fn with_transpiler(seed: u64, transpiler: Box<dyn Transpiler>) -> Self {
        NativeStatevectorBackend {
            simulator: StatevectorSimulator::new(),
            transpiler,
            base_seed: seed,
            counter: AtomicU64::new(0),
            shift_fallback_logged: AtomicBool::new(false),
            fidelity_fallback_logged: AtomicBool::new(false),
            cancel_epoch: AtomicU64::new(0),
        }
    }

    /// Check, without simulating anything, that this backend can execute
    /// `circuit`: the steps [`run_circuits`](QuantumBackend::run_circuits) takes
    /// first, with the error it would fail with — an OpenQASM 2.0 program the
    /// importer rejects (a syntax error, an `if` other than `== 1` on a one-bit
    /// register) is [`BackendError::NativeCircuit`], a Qiskit circuit is
    /// [`BackendError::UnsupportedCircuit`]. A dynamic native circuit or
    /// OpenQASM program (a reset, an `IfBit` or a gate after a measurement;
    /// ADR 0011) passes: the sampling paths run it on the branch engine.
    /// GIL-free and side-effect free:
    /// unlike execution, it writes no log record for a rejected circuit.
    ///
    /// Structural only: the qubit ceiling and the memory budget, which depend on
    /// the host, are not checked; [`check_resources`](Self::check_resources)
    /// does. Neither is an injected transpiler, which this associated function
    /// does not see.
    pub fn check_circuit(circuit: &BoundCircuit) -> Result<(), BackendError> {
        native_source(circuit).map(|_| ())
    }

    /// Check, without allocating anything, that this backend can hold
    /// `circuit`'s statevector, with the error a run fails with: a circuit wider
    /// than the qubit ceiling ([`polypus_sim::MAX_QUBITS`], every backend's, or
    /// 30 qubits when no memory limit is known, issue #428) is
    /// [`BackendError::NativeCircuit`], one whose statevector does not fit in
    /// the memory budget (issue #215, read from `POLYPUS_MEM_BUDGET` or the host
    /// at each call) is [`BackendError::InsufficientMemory`]. A circuit
    /// [`check_circuit`](Self::check_circuit) rejects fails with that error
    /// instead. GIL-free, and silent like `check_circuit`.
    pub fn check_resources(circuit: &BoundCircuit) -> Result<(), BackendError> {
        let num_qubits = native_source(circuit)?.circuit.num_qubits();
        let max = polypus_sim::MAX_QUBITS;
        if num_qubits > max {
            return Err(simulation_failed(&SimError::TooManyQubits {
                requested: num_qubits,
                max,
            }));
        }
        let budget = active_budget();
        if let Some(err) = fallback_ceiling_error(num_qubits, max, budget) {
            return Err(err);
        }
        check_fits(num_qubits, budget).map_err(BackendError::from)
    }

    /// Override the injected [`StatevectorSimulator::fusion`] flag (`true` by
    /// default, matching [`StatevectorSimulator::default`]). Backs
    /// [`BackendConfig::LocalNative`](crate::BackendConfig::LocalNative)'s
    /// `fusion` field, which lets a Python caller opt out of gate fusion for a
    /// strictly gate-by-gate simulation of exactly the circuit as written.
    pub fn with_fusion(mut self, fusion: bool) -> Self {
        self.simulator.fusion = fusion;
        self
    }

    /// Derive the executable [`ConcreteCircuit`] from a [`BoundCircuit`] and
    /// apply the injected transpiler — all GIL-free. Shared by
    /// [`simulate_one`](Self::simulate_one) and
    /// [`run_shots_distributed`](Self::run_shots_distributed) so both paths
    /// handle the `Native`/`Qasm2`/`Foreign` variants and transpile identically.
    ///
    /// Returns a borrow of `circuit` whenever possible instead of an owned
    /// clone: the `Native` variant borrows directly, and when the transpiler
    /// is a guaranteed no-op ([`Transpiler::is_identity`]) that borrow is
    /// returned as-is, skipping the trait-dispatch clone entirely (the default
    /// hot path). Only the `Qasm2` variant (which must be parsed into a local)
    /// and a non-identity transpiler (which must produce a new circuit) force
    /// an owned result. The declared classical width travels alongside, so both
    /// paths key their counts identically (contract C-3).
    fn concrete_circuit<'a>(
        &self,
        circuit: &'a BoundCircuit,
        opts: &TranspileOptions,
    ) -> Result<NativeSource<'a>, BackendError> {
        self.transpile_source(native_source(circuit), opts)
    }

    /// The second half of [`concrete_circuit`](Self::concrete_circuit), for a
    /// circuit already read: log a rejection, which the pre-check
    /// (`check_circuit`), sharing `native_source`, must not, since it is only
    /// an error when it stops a run; and apply the injected transpiler.
    fn transpile_source<'a>(
        &self,
        source: Result<NativeSource<'a>, BackendError>,
        opts: &TranspileOptions,
    ) -> Result<NativeSource<'a>, BackendError> {
        let source = source.inspect_err(|e| {
            if let BackendError::NativeCircuit(message) = e {
                log::error!("{message}");
            }
        })?;

        // Transpile the native circuit (GIL-free) before simulating. When the
        // transpiler is a guaranteed no-op, keep the borrow and skip the
        // trait-dispatch clone entirely.
        if self.transpiler.is_identity() {
            Ok(source)
        } else {
            // Review Focus 5 (ADR 0011): a transpiler that does not declare it
            // keeps dynamic instructions could drop a condition and run its
            // gate unconditionally, so it is never handed a dynamic circuit.
            if source.circuit.is_dynamic() && !self.transpiler.preserves_dynamic_instructions() {
                let err = BackendError::NativeCircuit(TRANSPILER_DROPS_DYNAMIC.to_string());
                log::error!("native backend refused a circuit: {err}");
                return Err(err);
            }
            let transpiled = self.transpiler.transpile(&source.circuit, opts);
            // The batch was checked at its input width. A transpiler that adds
            // qubits (none in this repository does) would skip that check, which
            // the simulator's 30-qubit ceiling used to back up; now that it is
            // 40 (issue #428), check the wider circuit here, before allocating.
            // Only when it widened, so the common path reads no budget per circuit.
            let width = transpiled.num_qubits();
            if width > source.circuit.num_qubits() {
                self.check_memory(width, 1)?;
            }
            Ok(NativeSource {
                circuit: Cow::Owned(transpiled),
                declared_clbits: source.declared_clbits,
            })
        }
    }

    /// Contract C-4 (ADR 0011) for the paths that need one final state:
    /// refuse a dynamic native circuit in `qcs` before the memory budget is
    /// consulted or the transpiler is called, so one too wide to fit is still
    /// refused as dynamic. A transpiler that does not declare it keeps dynamic
    /// instructions gets its own reason ([`TRANSPILER_DROPS_DYNAMIC`]);
    /// otherwise the error is the simulator's. An OpenQASM program is parsed
    /// for the check; one that does not parse fails later with its parse error.
    fn reject_dynamic_natives(&self, qcs: &[BoundCircuit]) -> Result<(), BackendError> {
        self.refuse_dynamic_to_transpiler(qcs)?;
        for qc in qcs {
            let Some(cc) = planned_circuit(qc) else {
                continue;
            };
            polypus_sim::reject_dynamic(&cc).map_err(|e| {
                log::error!("native backend refused a circuit: {e}");
                simulation_failed(&e)
            })?;
        }
        Ok(())
    }

    /// Review Focus 5 (ADR 0011), on the sampling paths, which run dynamic
    /// circuits: refuse one with [`TRANSPILER_DROPS_DYNAMIC`] when the
    /// injected transpiler does not declare it keeps dynamic instructions,
    /// before the memory budget is consulted or the transpiler is called.
    fn refuse_dynamic_to_transpiler(&self, qcs: &[BoundCircuit]) -> Result<(), BackendError> {
        refuse_dynamic_to_transpiler(self.transpiler.as_ref(), qcs).inspect_err(|e| {
            log::error!("native backend refused a circuit: {e}");
        })
    }

    /// The cancellation epoch now: a sampled call reads it as it starts.
    fn cancel_epoch(&self) -> u64 {
        self.cancel_epoch.load(Ordering::Relaxed)
    }

    /// Whether [`cancel`](QuantumBackend::cancel) has been called since a call
    /// that read `epoch` started: the cancellation hook of its simulations.
    fn cancelled_since(&self, epoch: u64) -> bool {
        self.cancel_epoch() != epoch
    }

    /// Run one bound circuit, read by [`native_source`], and return
    /// Aer-compatible bitstring counts.
    ///
    /// The bitstring width and bit order match Qiskit's: little-endian qubit
    /// indexing with the highest classical bit on the left, so the counts are
    /// interchangeable with those from the Aer backend.
    ///
    /// `max_live` caps the statevectors a dynamic circuit keeps alive (see
    /// [`engine_max_live`]); a terminal circuit ignores it.
    ///
    /// `epoch` is the one the call read as it started: once
    /// [`cancel`](QuantumBackend::cancel) moves it on, the circuit is not
    /// started, or its simulation stops at its next checkpoint, with
    /// [`BackendError::Aborted`].
    fn simulate_one(
        &self,
        source: Result<NativeSource<'_>, BackendError>,
        shots: u32,
        seed: u64,
        opts: &TranspileOptions,
        parallel_threshold: usize,
        max_live: usize,
        epoch: u64,
    ) -> Result<HashMap<String, u64>, BackendError> {
        self.simulate_runs(
            source,
            shots,
            seed,
            opts,
            parallel_threshold,
            max_live,
            epoch,
        )
        .map(SampledRuns::into_text)
    }

    /// [`simulate_one`](Self::simulate_one) with integer-keyed counts, or with
    /// its bitstrings for a circuit whose outcomes [`PackedCounts`] cannot hold.
    fn simulate_one_compact(
        &self,
        source: Result<NativeSource<'_>, BackendError>,
        shots: u32,
        seed: u64,
        opts: &TranspileOptions,
        parallel_threshold: usize,
        max_live: usize,
        epoch: u64,
    ) -> Result<CompactCounts, BackendError> {
        self.simulate_runs(
            source,
            shots,
            seed,
            opts,
            parallel_threshold,
            max_live,
            epoch,
        )
        .map(SampledRuns::into_compact)
    }

    /// The run behind [`simulate_one`](Self::simulate_one) and
    /// [`simulate_one_compact`](Self::simulate_one_compact), which differ only in
    /// the form they give the sampled outcomes.
    fn simulate_runs(
        &self,
        source: Result<NativeSource<'_>, BackendError>,
        shots: u32,
        seed: u64,
        opts: &TranspileOptions,
        parallel_threshold: usize,
        max_live: usize,
        epoch: u64,
    ) -> Result<SampledRuns, BackendError> {
        if self.cancelled_since(epoch) {
            return Err(native_run_cancelled());
        }
        let source = self.transpile_source(source, opts)?;
        // Simulate with the gate-parallel threshold the caller picked: `run_circuits` raises it to
        // `usize::MAX` (gate kernels off) for a population batch whose across-circuit `par_iter`
        // already owns the cores, and keeps the default for a lone circuit. Gate-parallel is
        // numerically identical to sequential, so this trades only speed, never results.
        let simulator = StatevectorSimulator {
            max_qubits: self.simulator.max_qubits,
            parallel_threshold,
            fusion: self.simulator.fusion,
        };
        // `run_and_sample_runs`, with a cancellation hook on the simulation and,
        // for a dynamic circuit, at most `max_live` statevectors alive.
        let mut hook = || self.cancelled_since(epoch);
        let runs = simulator
            .run_and_sample_runs_within(
                &source.circuit,
                shots as usize,
                seed,
                Some(&mut hook),
                max_live,
            )
            .map_err(|e| match e {
                SimError::Cancelled => native_run_cancelled(),
                e => {
                    log::error!("native statevector simulation failed: {e}");
                    simulation_failed(&e)
                }
            })?;
        Ok(SampledRuns {
            width: counts_width(&source.circuit, source.declared_clbits),
            runs,
        })
    }

    /// Refuse, before anything is allocated, a circuit whose statevector cannot
    /// fit in the memory budget (issue #215): a run that would otherwise be killed
    /// by the OOM-killer fails with [`BackendError::InsufficientMemory`] instead.
    ///
    /// A width above the simulator's qubit ceiling is left to the simulator, so
    /// such a circuit keeps failing with the ceiling error it always did. Under
    /// the blind fallback budget (no limit detected) the ceiling is 30 qubits
    /// (issue #428): a wider circuit fails here with that same ceiling error,
    /// naming `POLYPUS_MEM_BUDGET` as the way to lift it.
    ///
    /// Each circuit may hold up to `statevectors_per_circuit` statevectors at
    /// once (more than 1 for a dynamic circuit, ADR 0011). Only one has to fit
    /// (the factor of [`check_fits`] is 1): a dynamic circuit whose tree does
    /// not fit recomputes branches instead. Returns how many statevectors one
    /// circuit may hold under the budget ([`live_allowance`]).
    fn check_memory(
        &self,
        num_qubits: usize,
        statevectors_per_circuit: usize,
    ) -> Result<usize, BackendError> {
        let budget = active_budget();
        self.check_memory_against(num_qubits, budget)?;
        Ok(live_allowance(budget, num_qubits, statevectors_per_circuit))
    }

    /// [`check_memory`](Self::check_memory) against an explicit `budget`, so the
    /// decision is testable without touching the process environment.
    fn check_memory_against(
        &self,
        num_qubits: usize,
        budget: MemBudget,
    ) -> Result<(), BackendError> {
        if num_qubits > self.simulator.max_qubits {
            return Ok(());
        }
        if let Some(err) = fallback_ceiling_error(num_qubits, self.simulator.max_qubits, budget) {
            log::error!("native backend refused a circuit: {err}");
            return Err(err);
        }
        check_fits(num_qubits, budget).map_err(|e| {
            log::error!("native backend refused a circuit: {e}");
            BackendError::from(e)
        })
    }

    /// [`run_shots_distributed`](QuantumBackend::run_shots_distributed) for a
    /// dynamic circuit: one branch tree per batch, seeded as `run_circuits`
    /// would seed it, one at a time, each keeping at most as many statevectors
    /// alive as the budget allows ([`engine_max_live`]).
    fn run_dynamic_batches(
        &self,
        source: &NativeSource<'_>,
        shot_batches: &[u32],
        epoch: u64,
    ) -> Result<Vec<HashMap<String, u64>>, BackendError> {
        let concrete = source.circuit.as_ref();
        let most = shot_batches.iter().copied().max().unwrap_or(0);
        let factor = polypus_sim::statevectors_per_circuit(concrete, most as usize);
        let max_live = engine_max_live(self.check_memory(concrete.num_qubits(), factor)?);
        let start = self
            .counter
            .fetch_add(shot_batches.len() as u64, Ordering::Relaxed);
        shot_batches
            .iter()
            .enumerate()
            .map(|(i, &shots)| {
                if self.cancelled_since(epoch) {
                    return Err(native_run_cancelled());
                }
                let seed = circuit_seed(self.base_seed, start.wrapping_add(i as u64));
                let mut hook = || self.cancelled_since(epoch);
                let runs = self
                    .simulator
                    .run_and_sample_runs_within(
                        concrete,
                        shots as usize,
                        seed,
                        Some(&mut hook),
                        max_live,
                    )
                    .map_err(|e| match e {
                        SimError::Cancelled => native_run_cancelled(),
                        e => {
                            log::error!("native statevector simulation failed: {e}");
                            simulation_failed(&e)
                        }
                    })?;
                Ok(format_counts(concrete, source.declared_clbits, runs))
            })
            .collect()
    }

    /// Run `qcs` while holding at most `cap` statevectors in memory at once.
    ///
    /// This is a pure resource bound: the per-circuit seed index is reserved as
    /// one contiguous block up front (`circuit_seed(base_seed, block_start + i)`), so a
    /// circuit's seed — and therefore its counts — is independent of how the batch
    /// is chunked, and gate-vs-circuit parallelism is numerically identical. The
    /// result is byte-for-byte the historical single unbounded `par_iter` for
    /// every `cap`; only peak memory and speed change.
    ///
    /// `sources` are the batch's circuits as [`native_source`] reads them, so
    /// an OpenQASM program the caller already parsed is not parsed again.
    ///
    /// `simulate` runs one circuit and gives its counts their form. The seeds, the
    /// windows and the cancellation do not depend on it, so every form holds the
    /// same counts.
    fn run_batch_as<T: Send>(
        &self,
        sources: Vec<Result<NativeSource<'_>, BackendError>>,
        config: &RunParams,
        cap: usize,
        max_live: usize,
        epoch: u64,
        simulate: SimulateCircuit<T>,
    ) -> Result<Vec<T>, BackendError> {
        // Tuning travels as an argument; the strategy is the injected field.
        let opts = TranspileOptions {
            level: config.opt_level,
        };
        // Reserve a contiguous block of seeds for the whole batch, so each circuit
        // is sampled independently and deterministically regardless of order OR of
        // which window runs it.
        let len = sources.len();
        let start = self.counter.fetch_add(len as u64, Ordering::Relaxed);
        let threads = rayon::current_num_threads();
        let cap = cap.max(1);

        // Fast path: when the budget permits the full pool-wide concurrency
        // (`cap >= threads`, i.e. `threads` statevectors fit) or the batch is a
        // single window, evaluate the whole batch in one `par_iter` — byte-for-byte
        // the previous behaviour (rayon already bounds in-flight tasks to the pool).
        if cap >= threads || cap >= len {
            let pt = self.gate_parallel_threshold(len, threads);
            return self.simulate_window(
                sources,
                config.shots,
                &opts,
                start,
                pt,
                max_live,
                epoch,
                simulate,
            );
        }

        // Budget-throttled path: process the batch in windows of `cap` so at most
        // `cap` statevectors are alive at once. Windows run in input order and each
        // window's seed offset keeps the global seed block contiguous; an `Err`
        // short-circuits at the first failing window (the lowest-index failure, as
        // one `par_iter` over the whole batch would also surface first).
        let mut out = Vec::with_capacity(len);
        let mut sources = sources.into_iter();
        let mut offset = 0usize;
        while offset < len {
            // A cancelled call starts no further window.
            if self.cancelled_since(epoch) {
                return Err(native_run_cancelled());
            }
            let end = (offset + cap).min(len);
            let pt = self.gate_parallel_threshold(end - offset, threads);
            let block = self.simulate_window(
                sources.by_ref().take(end - offset).collect(),
                config.shots,
                &opts,
                start + offset as u64,
                pt,
                max_live,
                epoch,
                simulate,
            )?;
            out.extend(block);
            offset = end;
        }
        Ok(out)
    }

    /// Simulate one window in parallel ACROSS circuits, seeding circuit `i` of the
    /// window with `circuit_seed(base_seed, global_start + i)`. A DE generation submits its
    /// whole population this way — the embarrassingly-parallel population axis.
    /// `simulate` is pure Rust (no GIL) and `&self`-only; rayon's indexed
    /// `collect` preserves order and short-circuits on the first `Err`.
    fn simulate_window<T: Send>(
        &self,
        window: Vec<Result<NativeSource<'_>, BackendError>>,
        shots: u32,
        opts: &TranspileOptions,
        global_start: u64,
        parallel_threshold: usize,
        max_live: usize,
        epoch: u64,
        simulate: SimulateCircuit<T>,
    ) -> Result<Vec<T>, BackendError> {
        window
            .into_par_iter()
            .enumerate()
            .map(|(i, source)| {
                let seed = circuit_seed(self.base_seed, global_start.wrapping_add(i as u64));
                simulate(
                    self,
                    source,
                    shots,
                    seed,
                    opts,
                    parallel_threshold,
                    max_live,
                    epoch,
                )
            })
            .collect()
    }

    /// Gate-vs-circuit auto-parallel threshold (native.rs' historical rule): gate
    /// kernels compete with the across-circuit `par_iter` on the same rayon pool,
    /// so once a window has at least as many circuits as pool threads, evolve each
    /// circuit's gates SEQUENTIALLY (`usize::MAX`) to avoid nested-rayon
    /// contention; a smaller window keeps the default threshold and lets rayon's
    /// nesting fill idle cores. Numerically identical either way — speed only.
    fn gate_parallel_threshold(&self, window_len: usize, threads: usize) -> usize {
        if window_len >= threads {
            usize::MAX
        } else {
            self.simulator.parallel_threshold
        }
    }

    /// Run a batch of bound circuits and return the **exact** basis-state
    /// probabilities of each (`|amplitude|²`), one map per circuit in submission
    /// order, keyed like [`run_circuits`](QuantumBackend::run_circuits)'s counts
    /// (contract C-3).
    ///
    /// The exact counterpart of `run_circuits`, deliberately an **inherent**
    /// method and not part of [`QuantumBackend`]: "exact" has no meaning for a
    /// noisy simulator or real hardware, only for this noiseless statevector
    /// backend. It is what the native QML exact mode runs.
    ///
    /// - **No sampling.** `config.shots` is ignored and no seed is drawn: the
    ///   result is a pure function of the circuits, bit for bit, and the
    ///   backend's sampling stream is left untouched. States of probability
    ///   exactly zero are omitted, as an unobserved bitstring is from counts;
    ///   the values sum to 1 up to rounding.
    /// - **Full-register read-out only.** A circuit with no measurement is read
    ///   on every qubit, and one that ends in `measure_all` on every classical
    ///   bit, at the width `run_circuits` keys its counts. A circuit that
    ///   measures individual qubits is [`BackendError::UnsupportedCircuit`]:
    ///   its distribution would have to be marginalised over the unmeasured
    ///   qubits.
    /// - **Bounded memory** (issues #215, #628). A widest circuit whose
    ///   statevector cannot fit even alone is refused
    ///   ([`BackendError::InsufficientMemory`]) before anything runs, and the
    ///   batch runs in windows of at most as many circuits as fit at once. Each
    ///   result map holds up to `2^n` entries, so the output, unlike counts,
    ///   grows with the width of the circuits rather than with the shots: the
    ///   maps of the whole batch (the hash table and its keys' buffers) count
    ///   against the budget beside the statevectors in flight. A circuit's map
    ///   is sized from its non-zero states before it is built, and one that
    ///   would not fit is [`BackendError::InsufficientMemoryForResult`] instead
    ///   of being allocated; before refusing, the batch drops to one circuit
    ///   at a time, so a refusal means the maps and one statevector exceed the
    ///   budget, on any number of threads. A sparse output (a GHZ state has two
    ///   entries) is cheap at any width. Under the blind fallback budget (no
    ///   limit detected) no map is refused, as no statevector is.
    pub fn run_circuits_exact(
        &self,
        qcs: &[BoundCircuit],
        config: &RunParams,
    ) -> Result<Vec<HashMap<String, f64>>, BackendError> {
        self.run_circuits_exact_against(qcs, config, active_budget())
    }

    /// [`run_circuits_exact`](Self::run_circuits_exact) against an explicit
    /// `budget`, so the refusals are testable without touching the process
    /// environment.
    fn run_circuits_exact_against(
        &self,
        qcs: &[BoundCircuit],
        config: &RunParams,
        budget: MemBudget,
    ) -> Result<Vec<HashMap<String, f64>>, BackendError> {
        self.run_exact_reading(qcs, config, budget, MapLife::Kept, &Ok::<_, BackendError>)
    }

    /// [`run_circuits_exact`](Self::run_circuits_exact), handing each
    /// circuit's map to `read` as soon as it is built, on the thread that
    /// simulated it, and keeping only what `read` returns: the map is dropped
    /// right after (issue #645). A caller that reduces each circuit to a few
    /// numbers (the expectations a QML gradient combines) thus holds no map
    /// beyond the circuits in flight, instead of one per circuit of the call.
    ///
    /// The values `read` sees are those `run_circuits_exact` returns, bit for
    /// bit, and its results come back in submission order. On a failure, an
    /// error of the first window that fails is returned (any one of that
    /// window's errors, from the backend or from `read`: the circuits of a
    /// window run in parallel); the rest of the window then stops as
    /// `run_circuits_exact` does, and no later window runs.
    ///
    /// Memory (issue #628): a map counts against the budget, beside the
    /// statevectors in flight, only while it is built and read, so a refusal
    /// ([`BackendError::InsufficientMemoryForResult`], after dropping to one
    /// circuit at a time) means one circuit's map and statevector exceed the
    /// budget. What `read` returns is not counted: keep it small.
    ///
    /// # Errors
    ///
    /// The backend's errors as for `run_circuits_exact`, converted with
    /// `E::from`, and whatever `read` returns.
    pub fn run_circuits_exact_with<T, E, F>(
        &self,
        qcs: &[BoundCircuit],
        config: &RunParams,
        read: F,
    ) -> Result<Vec<T>, E>
    where
        T: Send,
        E: From<BackendError> + Send,
        F: Fn(HashMap<String, f64>) -> Result<T, E> + Sync,
    {
        self.run_exact_reading(qcs, config, active_budget(), MapLife::Read, &read)
    }

    /// The memory check and windowing shared by
    /// [`run_circuits_exact`](Self::run_circuits_exact) (`life` =
    /// [`MapLife::Kept`]) and
    /// [`run_circuits_exact_with`](Self::run_circuits_exact_with)
    /// ([`MapLife::Read`]), against an explicit `budget`.
    fn run_exact_reading<T, E, F>(
        &self,
        qcs: &[BoundCircuit],
        config: &RunParams,
        budget: MemBudget,
        life: MapLife,
        read: &F,
    ) -> Result<Vec<T>, E>
    where
        T: Send,
        E: From<BackendError> + Send,
        F: Fn(HashMap<String, f64>) -> Result<T, E> + Sync,
    {
        let plan = self.exact_plan(qcs, budget, true, life == MapLife::Read)?;
        self.run_exact_with_cap(qcs, config, plan, &|qc, opts, pt, allowance| {
            let (map, reserved) = self
                .simulate_one_exact(qc, opts, pt, allowance)
                .map_err(Stop::from_backend)?;
            let value = read(map).map_err(Stop::Other);
            if let (MapLife::Read, Some(allowance)) = (life, allowance) {
                allowance.release(reserved);
            }
            value
        })
        .map(|(values, _)| values)
    }

    /// [`run_circuits_exact_with`](Self::run_circuits_exact_with) without
    /// the maps (issue #628): `read` gets each circuit's amplitudes and the
    /// width its counts are keyed at, as soon as it is simulated, on the
    /// thread that simulated it, and only what it returns is kept. The map
    /// `run_circuits_exact` would build from the same amplitudes holds each
    /// state's `|amplitude|²` (`norm_sqr`) under its `width`-bit key, the
    /// zero ones left out; `polypus_qml::ExactState` reads the amplitudes as
    /// that map, bit for bit. Nothing beyond the statevectors in flight is
    /// held, so this path needs only the statevector budget: what the exact
    /// QML gradients and primitives run.
    ///
    /// Order and errors as for `run_circuits_exact_with`.
    ///
    /// # Errors
    ///
    /// The backend's errors as for `run_circuits_exact`, converted with
    /// `E::from`, and whatever `read` returns.
    pub fn run_circuits_exact_on_states<T, E, F>(
        &self,
        qcs: &[BoundCircuit],
        config: &RunParams,
        read: F,
    ) -> Result<Vec<T>, E>
    where
        T: Send,
        E: From<BackendError> + Send,
        F: Fn(&[C64], usize) -> Result<T, E> + Sync,
    {
        self.run_states_against(qcs, config, active_budget(), &read)
    }

    /// [`run_circuits_exact_on_states`](Self::run_circuits_exact_on_states)
    /// against an explicit `budget`.
    fn run_states_against<T, E, F>(
        &self,
        qcs: &[BoundCircuit],
        config: &RunParams,
        budget: MemBudget,
        read: &F,
    ) -> Result<Vec<T>, E>
    where
        T: Send,
        E: From<BackendError> + Send,
        F: Fn(&[C64], usize) -> Result<T, E> + Sync,
    {
        let plan = self.exact_plan(qcs, budget, false, false)?;
        self.run_exact_with_cap(qcs, config, plan, &|qc, opts, pt, _| {
            let (state, width) = self
                .simulate_one_state(qc, opts, pt)
                .map_err(Stop::from_backend)?;
            read(state.amplitudes(), width).map_err(Stop::Other)
        })
        .map(|(values, _)| values)
    }

    /// The statevector check of an exact batch, then how it runs: as many
    /// statevectors of its widest width at once as `budget` holds, and, when
    /// it builds `maps` under a known budget, an allowance for them, counting
    /// each map on its own when they are read one by one (`per_circuit`).
    fn exact_plan(
        &self,
        qcs: &[BoundCircuit],
        budget: MemBudget,
        maps: bool,
        per_circuit: bool,
    ) -> Result<ExactPlan, BackendError> {
        self.reject_dynamic_natives(qcs)?;
        let widest = representative_qubits(qcs);
        self.check_memory_against(widest, budget)?;
        Ok(ExactPlan {
            cap: concurrency_under(budget, widest, rayon::current_num_threads()),
            widest,
            budget,
            maps,
            per_circuit,
        })
    }

    /// [`run_exact_reading`](Self::run_exact_reading) holding at most
    /// `plan.cap` statevectors of `plan.widest` qubits at once: the windowing
    /// of [`run_batch_as`](Self::run_batch_as) without the seeds.
    /// A pure resource bound, so a result is the same for every cap. Also
    /// says whether the batch had to drop to one circuit at a time.
    ///
    /// The result maps count against `plan.budget` beside the statevectors in
    /// flight (see [`ResultAllowance`]): until the batch returns when they are
    /// [`MapLife::Kept`], only while each is built and read when
    /// [`MapLife::Read`]. Room taken by statevectors is room the maps lack, so
    /// the circuits of a window whose maps did not fit beside its statevectors
    /// are run again one at a time (the others' results are kept), and so is
    /// the rest of the batch. A batch is therefore refused exactly when its
    /// maps (the kept ones, or the largest read one) and one statevector
    /// exceed the budget, on any number of threads. Any other error is the one
    /// of the earliest circuit that failed, so a batch reports the same error
    /// whatever the scheduling.
    fn run_exact_with_cap<T, E, G>(
        &self,
        qcs: &[BoundCircuit],
        config: &RunParams,
        plan: ExactPlan,
        one: &G,
    ) -> Result<(Vec<T>, bool), E>
    where
        T: Send,
        E: From<BackendError> + Send,
        G: Fn(
                &BoundCircuit,
                &TranspileOptions,
                usize,
                Option<&ResultAllowance>,
            ) -> Result<T, Stop<E>>
            + Sync,
    {
        let opts = TranspileOptions {
            level: config.opt_level,
        };
        let threads = rayon::current_num_threads();
        let mut cap = plan.cap.max(1);
        let mut throttled = false;
        let allowance = (plan.maps && plan.budget.source != BudgetSource::Fallback)
            .then(|| ResultAllowance::new(qcs.len(), plan.widest, plan.budget, plan.per_circuit));
        let mut out = Vec::with_capacity(qcs.len());
        let mut offset = 0;
        while offset < qcs.len() {
            // Same fast path as the sampled batch: when every thread's
            // statevector fits, rayon already bounds the circuits in flight.
            let window = if cap >= threads {
                qcs.len() - offset
            } else {
                cap
            };
            let chunk = &qcs[offset..(offset + window).min(qcs.len())];
            let in_flight = chunk.len().min(threads).max(1);
            if let Some(allowance) = allowance.as_ref() {
                allowance.begin_window(in_flight);
            }
            let pt = self.gate_parallel_threshold(chunk.len(), threads);
            let results: Vec<Result<T, Stop<E>>> = chunk
                .par_iter()
                .map(|qc| one(qc, &opts, pt, allowance.as_ref()))
                .collect();
            let mut values = Vec::with_capacity(results.len());
            let mut refused = Vec::new();
            for (index, result) in results.into_iter().enumerate() {
                match result {
                    Ok(value) => values.push(Some(value)),
                    Err(Stop::Other(err)) => return Err(err),
                    Err(Stop::Refused(err)) if in_flight == 1 => {
                        log::error!("native backend refused an exact result: {err}");
                        return Err(E::from(err));
                    }
                    Err(Stop::Refused(_)) => {
                        // A refusal reserves nothing: run it again below.
                        refused.push(index);
                        values.push(None);
                    }
                }
            }
            if !refused.is_empty() {
                log::warn!(
                    "exact probabilities of {} circuits do not fit beside {in_flight} \
                     statevectors in the memory budget; running them one at a time",
                    qcs.len()
                );
                throttled = true;
                cap = 1;
                if let Some(allowance) = allowance.as_ref() {
                    allowance.begin_window(1);
                }
                let pt = self.gate_parallel_threshold(1, threads);
                for index in refused {
                    match one(&chunk[index], &opts, pt, allowance.as_ref()) {
                        Ok(value) => values[index] = Some(value),
                        Err(Stop::Other(err)) => return Err(err),
                        Err(Stop::Refused(err)) => {
                            log::error!("native backend refused an exact result: {err}");
                            return Err(E::from(err));
                        }
                    }
                }
            }
            offset += chunk.len();
            out.extend(values.into_iter().flatten());
        }
        Ok((out, throttled))
    }

    /// Exact probabilities of one bound circuit, keyed as its counts would be,
    /// with what `allowance` (when given) reserved for its map. The map is
    /// built straight from the amplitudes, with no `2^n` probabilities vector
    /// beside the statevector, and sized from the non-zero states first, so
    /// `allowance` refuses it before it is allocated.
    fn simulate_one_exact(
        &self,
        circuit: &BoundCircuit,
        opts: &TranspileOptions,
        parallel_threshold: usize,
        allowance: Option<&ResultAllowance>,
    ) -> Result<(HashMap<String, f64>, Reservation), BackendError> {
        let (sv, width) = self.simulate_one_state(circuit, opts, parallel_threshold)?;
        // `norm_sqr` is what `Statevector::probabilities` computes, so the
        // values are the same bit for bit; reading the amplitudes twice costs
        // no allocation.
        let amplitudes = sv.amplitudes();
        let entries = amplitudes.iter().filter(|a| a.norm_sqr() != 0.0).count();
        let reserved = match allowance {
            Some(allowance) => allowance.reserve(entries, width)?,
            None => Reservation::default(),
        };
        let mut map = HashMap::with_capacity(entries);
        for (state, amplitude) in amplitudes.iter().enumerate() {
            let p = amplitude.norm_sqr();
            if p != 0.0 {
                map.insert(bitstring(state, width), p);
            }
        }
        Ok((map, reserved))
    }

    /// The statevector of one bound circuit for the exact path, and the width
    /// its counts are keyed at. Only a full-register read-out is accepted.
    fn simulate_one_state(
        &self,
        circuit: &BoundCircuit,
        opts: &TranspileOptions,
        parallel_threshold: usize,
    ) -> Result<(Statevector, usize), BackendError> {
        let source = self.concrete_circuit(circuit, opts)?;
        let concrete = source.circuit.as_ref();
        if concrete
            .gates()
            .iter()
            .any(|gate| matches!(gate, GateInstruction::Measure { .. }))
        {
            return Err(BackendError::UnsupportedCircuit(
                "exact probabilities need a full-register read-out (measure_all, or no \
                 measurement); this circuit measures individual qubits"
                    .to_string(),
            ));
        }
        let simulator = StatevectorSimulator {
            max_qubits: self.simulator.max_qubits,
            parallel_threshold,
            fusion: self.simulator.fusion,
        };
        let sv = simulator.run(concrete).map_err(|e| {
            log::error!("native statevector simulation failed: {e}");
            BackendError::NativeCircuit(format!("native statevector simulation failed: {e}"))
        })?;
        let width = counts_width(concrete, source.declared_clbits);
        Ok((sv, width))
    }

    /// Whether an adjoint gradient of `num_qubits`-qubit circuits fits in the
    /// memory budget (issue #503): `Ok(true)` when the two statevectors one run
    /// holds ([`polypus_sim::ADJOINT_STATEVECTORS`]) fit, `Ok(false)` when one
    /// fits but not two — the caller then takes the parameter shift, which
    /// needs a single statevector (unless the model has no shift rule: a model
    /// only the adjoint differentiates fails instead, issue #561), and this logs
    /// that at `info` level the first time it happens on this backend (never
    /// silently, and not again on every gradient of a long fit) — and
    /// [`BackendError::InsufficientMemory`] when not even one fits, the error
    /// [`run_circuits_exact`](Self::run_circuits_exact) refuses the same circuits
    /// with. So the adjoint never refuses a width the exact path runs.
    ///
    /// A width above the qubit ceiling is `Ok(true)`, left to the simulator's
    /// ceiling error as `check_memory` leaves it. A budget with no known limit
    /// refuses nothing for lack of memory, as there, but keeps the 30-qubit
    /// ceiling (issue #428): a wider circuit is that ceiling error.
    pub fn adjoint_fits(&self, num_qubits: usize) -> Result<bool, BackendError> {
        self.adjoint_fits_against(num_qubits, active_budget())
    }

    /// [`adjoint_fits`](Self::adjoint_fits) against an explicit `budget`, so the
    /// decision is testable without touching the process environment.
    fn adjoint_fits_against(
        &self,
        num_qubits: usize,
        budget: MemBudget,
    ) -> Result<bool, BackendError> {
        self.check_memory_against(num_qubits, budget)?;
        if num_qubits > self.simulator.max_qubits
            || check_fits(adjoint_width(num_qubits), budget).is_ok()
        {
            return Ok(true);
        }
        if !self.shift_fallback_logged.swap(true, Ordering::Relaxed) {
            log::info!(
                "the exact gradient of a {num_qubits}-qubit circuit falls back to the parameter-shift \
                 rule where the model has one (a model only the adjoint differentiates fails \
                 instead): the adjoint gradient needs {} statevectors at once and the memory \
                 budget holds one",
                polypus_sim::ADJOINT_STATEVECTORS
            );
        }
        Ok(false)
    }

    /// The fidelities `|⟨a_i|b_j⟩|²` of the states the circuits prepare from
    /// `|0…0⟩` (`|a_i⟩ = rows[i]|0…0⟩`, `|b_j⟩ = columns[j]|0…0⟩`), as the
    /// `rows × columns` matrix, row-major: the exact quantum kernel, by inner
    /// products of statevectors rather than one compute-uncompute circuit per
    /// entry. With `columns` `None` the matrix is `rows` against themselves:
    /// only the upper triangle, diagonal included, is computed, and the lower
    /// one is its mirror, the same `f64` bit for bit.
    ///
    /// An **inherent** method like [`run_circuits_exact`](Self::run_circuits_exact),
    /// not part of [`QuantumBackend`]: inner products of states exist only for
    /// this noiseless statevector backend.
    ///
    /// - **As written.** The circuits are simulated as given (no transpiler).
    ///   All must be as wide, and unitary as [`ConcreteCircuit::inverse`]
    ///   inverts them: a circuit that measures (`measure`, `measure_all`) or
    ///   calls a declared gate, or one of another width, is
    ///   [`BackendError::UnsupportedCircuit`], whatever the budget.
    /// - **Each state simulated once** when every distinct one (`rows +
    ///   columns`, or `rows` alone) fits in the memory budget at once, beside
    ///   the result. Otherwise in tiles: a tile of rows is held while the
    ///   columns stream past it in windows, so the columns (and, for the
    ///   symmetric matrix, the rows past the tile) are simulated again for each
    ///   tile.
    /// - **One statevector, when two do not fit.** When the budget holds the
    ///   matrix and one statevector but not two, each entry is instead the
    ///   probability of `0…0` after `rows[i]` and then the inverse of
    ///   `columns[j]` (`|⟨0|U_j†·U_i|0⟩|²`, the same fidelity to rounding), one
    ///   such circuit at a time, which this logs at `info` level the first time
    ///   it happens on this backend.
    /// - **Bounded memory, result included.** The `rows × columns` matrix
    ///   (8 bytes an entry) counts against the memory budget on both routes,
    ///   and the statevectors share what it leaves: at most as many are alive
    ///   at once as fit there. When the budget does not hold one statevector at
    ///   all, the error is [`BackendError::InsufficientMemory`], the exact path's
    ///   own refusal; when it holds one but not beside the matrix,
    ///   [`BackendError::InsufficientMemoryForResult`] naming both — compute
    ///   fewer rows at a time, each call's rows being those rows of the whole
    ///   matrix. Both are refused before anything is allocated or simulated, and
    ///   only against a known budget (a blind fallback refuses nothing for lack
    ///   of memory, as [`check_fits`] does not, and takes the inner products;
    ///   it keeps the 30-qubit ceiling, issue #428).
    /// - **Bit for bit, whatever the tiling.** By inner products, each entry is
    ///   one inner product summed sequentially in basis-state order, `|⟨a|b⟩|²`
    ///   clamped to at most `1` (rounding can take it a few ulps past), so the
    ///   result is the same for every budget that holds two statevectors beside
    ///   the matrix, and for every tile, window and thread count. With one, it is
    ///   the same to rounding.
    /// - **Cancellable.** `should_cancel` is polled inside every simulation, on
    ///   the simulator's throttled cadence, between the rows of a tile and
    ///   between the entries computed one at a time; `true` abandons the
    ///   computation with [`BackendError::Aborted`]. It must be cheap and
    ///   callable from any thread.
    ///
    /// A matrix whose entries do not fit in memory's address space is
    /// [`BackendError::UnsupportedCircuit`], before anything runs.
    pub fn fidelity_matrix(
        &self,
        rows: &[ConcreteCircuit],
        columns: Option<&[ConcreteCircuit]>,
        should_cancel: Option<&(dyn Fn() -> bool + Sync)>,
    ) -> Result<Vec<f64>, BackendError> {
        self.fidelity_matrix_against(rows, columns, should_cancel, active_budget())
    }

    /// [`fidelity_matrix`](Self::fidelity_matrix) against an explicit
    /// `budget`, which refuses, picks the route and sizes the tiles, so a test
    /// controls all three without touching the process environment.
    fn fidelity_matrix_against(
        &self,
        rows: &[ConcreteCircuit],
        columns: Option<&[ConcreteCircuit]>,
        should_cancel: Option<&(dyn Fn() -> bool + Sync)>,
        budget: MemBudget,
    ) -> Result<Vec<f64>, BackendError> {
        let width = fidelity_width(rows, columns)?;
        let (n1, n2) = (rows.len(), columns.map_or(rows.len(), <[_]>::len));
        let entries = fidelity_entries(n1, n2)?;
        // A width above the qubit ceiling is left to the simulator's error, as
        // `check_memory` leaves it.
        let cap = if width <= self.simulator.max_qubits {
            if let Some(err) = fallback_ceiling_error(width, self.simulator.max_qubits, budget) {
                log::error!("native backend refused a fidelity matrix: {err}");
                return Err(err);
            }
            check_fits(width, budget).map_err(|e| {
                log::error!("native backend refused a fidelity matrix: {e}");
                BackendError::from(e)
            })?;
            fidelity_cap(width, n1, n2, entries, budget).inspect_err(|e| {
                log::error!("native backend refused a fidelity matrix: {e}");
            })?
        } else {
            2
        };
        if cap < 2 {
            if !self.fidelity_fallback_logged.swap(true, Ordering::Relaxed) {
                log::info!(
                    "the exact kernel of {width}-qubit states falls back to one compute-uncompute \
                     circuit per entry: the memory budget holds the {n1} x {n2} matrix and one \
                     statevector, and an inner product needs two"
                );
            }
            return self.fidelity_by_uncompute(rows, columns, should_cancel);
        }
        self.fidelity_with_cap(rows, columns, should_cancel, cap)
    }

    /// [`fidelity_matrix`](Self::fidelity_matrix) holding one statevector at a
    /// time: each entry the probability of `0…0` after `rows[i]` and then the
    /// inverse of `columns[j]`, one entry after the other in row-major order,
    /// the symmetric matrix's upper triangle (diagonal included) mirrored, the
    /// same `f64` bit for bit.
    fn fidelity_by_uncompute(
        &self,
        rows: &[ConcreteCircuit],
        columns: Option<&[ConcreteCircuit]>,
        should_cancel: Option<&(dyn Fn() -> bool + Sync)>,
    ) -> Result<Vec<f64>, BackendError> {
        fidelity_width(rows, columns)?;
        let symmetric = columns.is_none();
        let columns = columns.unwrap_or(rows);
        let (n1, n2) = (rows.len(), columns.len());
        let entries = fidelity_entries(n1, n2)?;
        let mut matrix = Vec::new();
        matrix
            .try_reserve_exact(entries)
            .map_err(|_| matrix_too_large(n1, n2))?;
        matrix.resize(entries, 0.0);
        let unsupported =
            |e: CircuitError| BackendError::UnsupportedCircuit(format!("{FIDELITY_UNITARY}: {e}"));
        let uncompute = columns
            .iter()
            .map(ConcreteCircuit::inverse)
            .collect::<Result<Vec<_>, _>>()
            .map_err(unsupported)?;
        for (i, row) in rows.iter().enumerate() {
            for (j, inverse) in uncompute
                .iter()
                .enumerate()
                .skip(if symmetric { i } else { 0 })
            {
                if should_cancel.is_some_and(|cancel| cancel()) {
                    return Err(BackendError::Aborted(
                        "the fidelity matrix was cancelled".to_string(),
                    ));
                }
                let mut gates = Vec::with_capacity(row.gates().len() + inverse.gates().len());
                gates.extend_from_slice(row.gates());
                gates.extend_from_slice(inverse.gates());
                let circuit = row.try_with_gates(gates).map_err(unsupported)?;
                let state = self.simulate_states(std::slice::from_ref(&circuit), should_cancel)?;
                let value = state
                    .first()
                    .and_then(|state| state.amplitudes().first())
                    .map_or(0.0, |zero| zero.norm_sqr().min(1.0));
                matrix[i * n2 + j] = value;
                if symmetric {
                    matrix[j * n2 + i] = value;
                }
            }
        }
        Ok(matrix)
    }

    /// [`fidelity_matrix`](Self::fidelity_matrix) holding at most `cap`
    /// statevectors at once (at least two). A pure resource bound: the result
    /// is the same for every `cap`.
    fn fidelity_with_cap(
        &self,
        rows: &[ConcreteCircuit],
        columns: Option<&[ConcreteCircuit]>,
        should_cancel: Option<&(dyn Fn() -> bool + Sync)>,
        cap: usize,
    ) -> Result<Vec<f64>, BackendError> {
        fidelity_width(rows, columns)?;
        let symmetric = columns.is_none();
        let columns = columns.unwrap_or(rows);
        let (n1, n2) = (rows.len(), columns.len());
        let entries = fidelity_entries(n1, n2)?;
        let mut matrix = Vec::new();
        matrix
            .try_reserve_exact(entries)
            .map_err(|_| matrix_too_large(n1, n2))?;
        matrix.resize(entries, 0.0);
        if entries == 0 {
            return Ok(matrix);
        }
        let cap = cap.max(2);
        let cancelled = || should_cancel.is_some_and(|cancel| cancel());
        let distinct = if symmetric { n1 } else { n1.saturating_add(n2) };
        if distinct <= cap {
            let held = self.simulate_states(rows, should_cancel)?;
            let others = if symmetric {
                None
            } else {
                Some(self.simulate_states(columns, should_cancel)?)
            };
            let others = others.as_deref().unwrap_or(&held);
            fill_fidelities(&mut matrix, n2, 0, &held, 0, others, symmetric, &cancelled)?;
        } else {
            // A tile of rows is held while the columns stream past in windows;
            // the two together never exceed `cap`.
            let window = (cap / 2).min(rayon::current_num_threads()).max(1);
            let tile = cap - window;
            let mut r0 = 0;
            while r0 < n1 {
                let r1 = r0.saturating_add(tile).min(n1);
                let held = self.simulate_states(&rows[r0..r1], should_cancel)?;
                // The symmetric matrix's pairs inside the tile use the held
                // states; its columns start at the tile.
                let mut c0 = if symmetric {
                    fill_fidelities(&mut matrix, n2, r0, &held, r0, &held, true, &cancelled)?;
                    r1
                } else {
                    0
                };
                while c0 < n2 {
                    let c1 = c0.saturating_add(window).min(n2);
                    let streamed = self.simulate_states(&columns[c0..c1], should_cancel)?;
                    fill_fidelities(
                        &mut matrix,
                        n2,
                        r0,
                        &held,
                        c0,
                        &streamed,
                        symmetric,
                        &cancelled,
                    )?;
                    c0 = c1;
                }
                r0 = r1;
            }
        }
        if symmetric {
            for i in 1..n1 {
                for j in 0..i {
                    matrix[i * n2 + j] = matrix[j * n2 + i];
                }
            }
        }
        Ok(matrix)
    }

    /// The final states of `circuits`, in parallel across them (the exact
    /// path's gate-parallel threshold), each run with `should_cancel` as its
    /// cancellation hook.
    fn simulate_states(
        &self,
        circuits: &[ConcreteCircuit],
        should_cancel: Option<&(dyn Fn() -> bool + Sync)>,
    ) -> Result<Vec<Statevector>, BackendError> {
        let simulator = StatevectorSimulator {
            max_qubits: self.simulator.max_qubits,
            parallel_threshold: self
                .gate_parallel_threshold(circuits.len(), rayon::current_num_threads()),
            fusion: self.simulator.fusion,
        };
        circuits
            .par_iter()
            .map(|circuit| {
                let mut hook = || should_cancel.is_some_and(|cancel| cancel());
                let hook: Option<&mut dyn FnMut() -> bool> = match should_cancel {
                    Some(_) => Some(&mut hook),
                    None => None,
                };
                simulator
                    .run_cancellable(circuit, hook)
                    .map_err(|e| match e {
                        SimError::Cancelled => {
                            BackendError::Aborted("the fidelity matrix was cancelled".to_string())
                        }
                        e => {
                            log::error!("native statevector simulation failed: {e}");
                            simulation_failed(&e)
                        }
                    })
            })
            .collect()
    }

    /// Run adjoint differentiations: for each task, the derivatives of
    /// `⟨ψ|O|ψ⟩` (`O|b⟩ = weight(b)|b⟩`, `|ψ⟩` the final state of its circuit)
    /// with respect to each gate angle named in its `wrt`, one row per task in
    /// submission order. See
    /// [`StatevectorSimulator::adjoint_gradient`] for what is differentiated.
    ///
    /// The exact path's counterpart for gradients, an **inherent** method like
    /// [`run_circuits_exact`](Self::run_circuits_exact) and not part of
    /// [`QuantumBackend`]. Differences from it:
    ///
    /// - **As written.** The circuits are neither transpiled nor fused: `wrt`
    ///   holds positions in them. The injected transpiler does not run.
    /// - **Two statevectors per task.** The budget is counted at
    ///   [`ADJOINT_STATEVECTORS`](polypus_sim::ADJOINT_STATEVECTORS) per task in
    ///   flight: a widest task whose two statevectors cannot fit is refused
    ///   before anything runs ([`BackendError::InsufficientMemory`], for the
    ///   `(n + 1)`-qubit statevector that takes the memory of two `n`-qubit
    ///   ones; check [`adjoint_fits`](Self::adjoint_fits) first), and the batch
    ///   runs in windows of as many tasks as fit at once, the exact path's
    ///   windowing. A pure resource bound: the result is the same for every
    ///   window size.
    /// - **Gate kernels.** A window of two or more tasks runs every task on the
    ///   sequential gate kernels, whatever the pool's size; only a lone task
    ///   takes the parallel ones, from the simulator's threshold up (issue
    ///   #560: on a shared pool, forking every short pass of a run costs more
    ///   than it saves). Speed only: the bits are the same.
    /// - **Cancellable.** `should_cancel` is polled inside every run, on the
    ///   simulator's throttled cadence; `true` abandons the batch with
    ///   [`BackendError::Aborted`]. It must be cheap and callable from any
    ///   thread.
    pub fn run_adjoint<W>(
        &self,
        tasks: &[AdjointTask<'_, W>],
        should_cancel: Option<&(dyn Fn() -> bool + Sync)>,
    ) -> Result<Vec<Vec<f64>>, BackendError>
    where
        W: Fn(usize) -> f64 + Sync,
    {
        // Contract C-4 (ADR 0011): a dynamic circuit has no single final state
        // to differentiate, so it is refused before the memory budget is
        // consulted, with the error `adjoint_gradient` gives.
        if tasks.iter().any(|task| task.circuit.is_dynamic()) {
            let e = SimError::DynamicCircuit {
                operation: "the adjoint gradient",
            };
            log::error!("native adjoint gradient failed: {e}");
            return Err(BackendError::NativeCircuit(format!(
                "native adjoint gradient failed: {e}"
            )));
        }
        let widest = tasks
            .iter()
            .map(|task| task.circuit.num_qubits())
            .max()
            .unwrap_or(0);
        if widest <= self.simulator.max_qubits {
            let budget = active_budget();
            if let Some(err) = fallback_ceiling_error(widest, self.simulator.max_qubits, budget) {
                log::error!("native backend refused an adjoint gradient: {err}");
                return Err(err);
            }
            check_fits(adjoint_width(widest), budget).map_err(|e| {
                log::error!("native backend refused an adjoint gradient: {e}");
                BackendError::from(e)
            })?;
        }
        let cap =
            max_statevector_concurrency(adjoint_width(widest), rayon::current_num_threads(), 1);
        self.run_adjoint_with_cap(tasks, should_cancel, cap)
    }

    /// [`run_adjoint`](Self::run_adjoint) holding at most `cap` tasks (`2 · cap`
    /// statevectors) at once: the windowing of
    /// [`run_exact_with_cap`](Self::run_exact_with_cap).
    fn run_adjoint_with_cap<W>(
        &self,
        tasks: &[AdjointTask<'_, W>],
        should_cancel: Option<&(dyn Fn() -> bool + Sync)>,
        cap: usize,
    ) -> Result<Vec<Vec<f64>>, BackendError>
    where
        W: Fn(usize) -> f64 + Sync,
    {
        let threads = rayon::current_num_threads();
        let cap = cap.max(1);
        let window = if cap >= threads {
            tasks.len().max(1)
        } else {
            cap
        };
        let mut out = Vec::with_capacity(tasks.len());
        for chunk in tasks.chunks(window) {
            let simulator = self.adjoint_window_simulator(chunk.len());
            let block: Vec<Vec<f64>> = chunk
                .par_iter()
                .map(|task| {
                    let mut hook = || should_cancel.is_some_and(|cancel| cancel());
                    let hook: Option<&mut dyn FnMut() -> bool> = match should_cancel {
                        Some(_) => Some(&mut hook),
                        None => None,
                    };
                    simulator
                        .adjoint_gradient(task.circuit, task.wrt, &task.weight, hook)
                        .map(|gradient| gradient.derivatives)
                        .map_err(|e| match e {
                            SimError::Cancelled => BackendError::Aborted(
                                "the adjoint gradient was cancelled".to_string(),
                            ),
                            e => {
                                log::error!("native adjoint gradient failed: {e}");
                                BackendError::NativeCircuit(format!(
                                    "native adjoint gradient failed: {e}"
                                ))
                            }
                        })
                })
                .collect::<Result<_, _>>()?;
            out.extend(block);
        }
        Ok(out)
    }

    /// The simulator a window of `window_len` adjoint runs runs on: this
    /// backend's qubit ceiling and fusion flag, and
    /// [`adjoint_parallel_threshold`]'s gate kernels.
    fn adjoint_window_simulator(&self, window_len: usize) -> StatevectorSimulator {
        StatevectorSimulator {
            max_qubits: self.simulator.max_qubits,
            parallel_threshold: adjoint_parallel_threshold(
                window_len,
                self.simulator.parallel_threshold,
            ),
            fusion: self.simulator.fusion,
        }
    }
}

/// Why a fidelity matrix refuses a circuit [`ConcreteCircuit::inverse`] does
/// not invert.
const FIDELITY_UNITARY: &str =
    "a fidelity matrix needs unitary circuits it can invert, whatever the route";

/// The common width of the circuits of a fidelity matrix (`0` for none), or
/// [`BackendError::UnsupportedCircuit`] for one of another width or one that
/// [`ConcreteCircuit::inverse`] does not invert (a measurement, `measure` or
/// `measure_all`, or a call of a declared gate): the one-statevector route
/// uncomputes the columns, so the circuits accepted do not depend on the
/// budget, and are those the kernel's shots route inverts too.
fn fidelity_width(
    rows: &[ConcreteCircuit],
    columns: Option<&[ConcreteCircuit]>,
) -> Result<usize, BackendError> {
    let mut circuits = rows.iter().chain(columns.unwrap_or_default());
    let Some(first) = circuits.next() else {
        return Ok(0);
    };
    let width = first.num_qubits();
    let mut scratch = Vec::new();
    for circuit in std::iter::once(first).chain(circuits) {
        if circuit.num_qubits() != width {
            return Err(BackendError::UnsupportedCircuit(format!(
                "the states of a fidelity matrix must be equally wide; got {width} and {} qubits",
                circuit.num_qubits()
            )));
        }
        // The inverse table itself, one instruction at a time into one
        // buffer, rather than a whole inverse circuit per circuit.
        for (position, gate) in circuit.gates().iter().enumerate() {
            scratch.clear();
            gate.push_inverse(position, &mut scratch).map_err(|e| {
                BackendError::UnsupportedCircuit(format!("{FIDELITY_UNITARY}: {e}"))
            })?;
        }
    }
    Ok(width)
}

/// A fidelity matrix of `n1 × n2` entries that cannot be held at all.
fn matrix_too_large(n1: usize, n2: usize) -> BackendError {
    BackendError::UnsupportedCircuit(format!(
        "a {n1} x {n2} fidelity matrix does not fit in memory"
    ))
}

/// The entries of an `n1 × n2` fidelity matrix, once they are known to be
/// addressable (`n1 · n2` f64s, at most `isize::MAX` bytes), or the
/// [`matrix_too_large`] error. Pure, so the overflow is testable without the
/// `2^33` circuits it would take to reach it through a run.
fn fidelity_entries(n1: usize, n2: usize) -> Result<usize, BackendError> {
    n1.checked_mul(n2)
        .filter(|&n| {
            n.checked_mul(std::mem::size_of::<f64>())
                .is_some_and(|bytes| bytes <= isize::MAX as usize)
        })
        .ok_or_else(|| matrix_too_large(n1, n2))
}

/// How many `width`-qubit statevectors a fidelity matrix of `entries` f64s
/// (`n1 × n2`) may hold at once under `budget`: the budget minus the matrix's
/// bytes, over one statevector's (`16 · 2^width`). One means the
/// one-statevector route; the blind [`BudgetSource::Fallback`], which never
/// refuses, gives at least two. When a known budget does not leave room for
/// one beside the matrix, [`BackendError::InsufficientMemoryForResult`] naming
/// the matrix, the statevector and the budget. Pure and saturating: no width
/// or entry count overflows it.
fn fidelity_cap(
    width: usize,
    n1: usize,
    n2: usize,
    entries: usize,
    budget: MemBudget,
) -> Result<usize, BackendError> {
    let matrix_bytes = u64::try_from(entries)
        .ok()
        .and_then(|entries| entries.checked_mul(std::mem::size_of::<f64>() as u64))
        .unwrap_or(u64::MAX);
    let statevector_bytes = u32::try_from(width)
        .ok()
        .and_then(|width| 1u64.checked_shl(width))
        .and_then(|amplitudes| amplitudes.checked_mul(16))
        .unwrap_or(u64::MAX);
    let fit = usize::try_from(budget.bytes.saturating_sub(matrix_bytes) / statevector_bytes)
        .unwrap_or(usize::MAX);
    if budget.source == BudgetSource::Fallback {
        return Ok(fit.max(2));
    }
    if fit < 1 {
        return Err(BackendError::InsufficientMemoryForResult(
            InsufficientMemoryForResult {
                result: format!("a {n1} x {n2} fidelity matrix"),
                result_bytes: matrix_bytes,
                num_qubits: width,
                statevectors: 1,
                statevector_bytes,
                budget_bytes: budget.bytes,
                source: budget.source,
            },
        ));
    }
    Ok(fit)
}

/// How many `num_qubits`-qubit statevectors may be simulated at once under
/// `budget` on `threads` threads: `max(1, min(threads, budget / (16 · 2^n)))`,
/// what [`max_statevector_concurrency`] computes for the active budget.
fn concurrency_under(budget: MemBudget, num_qubits: usize, threads: usize) -> usize {
    let statevector = statevector_bytes(num_qubits);
    let by_budget = usize::try_from((budget.bytes / statevector).max(1)).unwrap_or(usize::MAX);
    threads.max(1).min(by_budget)
}

/// Statevectors one circuit may hold at once under `budget`: as many
/// `num_qubits`-qubit statevectors as it holds, at most
/// `statevectors_per_circuit` and at least 1.
///
/// When the batch's concurrency was sized with the same factor, this is the
/// share of each circuit: either all `statevectors_per_circuit` fit beside
/// the others, or the batch runs one circuit at a time and it gets the
/// whole budget.
fn live_allowance(budget: MemBudget, num_qubits: usize, statevectors_per_circuit: usize) -> usize {
    let held = usize::try_from(budget.bytes / statevector_bytes(num_qubits)).unwrap_or(usize::MAX);
    held.min(statevectors_per_circuit).max(1)
}

/// The `max_live` a dynamic circuit runs with when `allowance` statevectors
/// are its share ([`live_allowance`]): one less, the room left for the
/// transient half statevector of storing or restoring a branch (see
/// [`polypus_sim::live_statevectors`]), and at least 1. With 1 nothing is
/// stored, so there is no transient.
fn engine_max_live(allowance: usize) -> usize {
    allowance.saturating_sub(1).max(1)
}

/// The native circuit `circuit` runs as, for the checks made before a run:
/// a native circuit borrowed, an OpenQASM program parsed. `None` for a
/// program that does not parse and for a foreign circuit, which fail at
/// execution.
fn planned_circuit(circuit: &BoundCircuit) -> Option<Cow<'_, ConcreteCircuit>> {
    match circuit {
        BoundCircuit::Native(cc) => Some(Cow::Borrowed(cc)),
        BoundCircuit::Qasm2(qasm) => parse_qasm2(qasm)
            .and_then(|pc| pc.assign_parameters(&[]))
            .ok()
            .map(Cow::Owned),
        BoundCircuit::Foreign(_) => None,
    }
}

/// The widest circuit of a batch and the statevectors each of its circuits is
/// planned with, from `(circuit, shots)` pairs, parsing each OpenQASM program
/// once. The factor is the largest [`polypus_sim::statevectors_per_circuit`]:
/// 1 for a terminal circuit, more for a dynamic one, native or OpenQASM.
/// A circuit [`planned_circuit`] cannot read counts as neither; it fails at
/// execution. `(0, 1)` for an empty batch.
fn batch_plan<'c>(circuits: impl IntoIterator<Item = (&'c BoundCircuit, u32)>) -> (usize, usize) {
    circuits
        .into_iter()
        .filter_map(|(qc, shots)| {
            let cc = planned_circuit(qc)?;
            Some((
                cc.num_qubits(),
                polypus_sim::statevectors_per_circuit(&cc, shots as usize),
            ))
        })
        .fold((0, 1), |(widest, factor), (width, statevectors)| {
            (widest.max(width), factor.max(statevectors))
        })
}

/// Bytes of one `num_qubits`-qubit statevector (`16 · 2^n`), saturated to
/// `u64::MAX`.
fn statevector_bytes(num_qubits: usize) -> u64 {
    u32::try_from(num_qubits)
        .ok()
        .and_then(|n| 1u64.checked_shl(n))
        .and_then(|amplitudes| amplitudes.checked_mul(16))
        .unwrap_or(u64::MAX)
}

/// Control bytes a hash table allocates beyond one per bucket: one group (16
/// with SSE2 on x86-64, 8 with NEON on aarch64 or the portable group; the
/// larger is counted).
const EXACT_MAP_GROUP_BYTES: u64 = 16;

/// What the allocator adds to a block it hands out (glibc's chunk header, and
/// its rounding to 16): counted once for the table, and per key.
const ALLOCATOR_OVERHEAD_BYTES: u64 = 16;

/// Bytes the exact path counts for one result map of `entries` keys of
/// `width` characters, as [`simulate_one_exact`] builds it with
/// `HashMap::with_capacity(entries)` (issue #628). An upper bound on the bytes
/// requested from the allocator, with glibc's small-chunk rounding; a table
/// large enough to be mapped directly is rounded to whole pages on top, a few
/// KiB at most, negligible beside the table:
///
/// - the table: a power of two of buckets, at least 8 and at least `8/7` of
///   `entries` (the load factor), each a `(String, f64)` plus a control byte,
///   one group of control bytes, and the allocator's overhead;
/// - each key's heap buffer: `width` bytes rounded up to 16, plus the
///   allocator's overhead, and never under 32 (glibc's smallest chunk).
///
/// For 2^16 dense entries of 16-character keys that is about 6.1 MiB beside
/// the statevector's 1 MiB. Saturates to `u64::MAX`.
///
/// [`simulate_one_exact`]: NativeStatevectorBackend::simulate_one_exact
fn exact_map_bytes(entries: u64, width: usize) -> u64 {
    if entries == 0 {
        return 0;
    }
    let buckets = entries
        .saturating_mul(8)
        .div_ceil(7)
        .max(8)
        .checked_next_power_of_two()
        .unwrap_or(u64::MAX);
    let bucket = std::mem::size_of::<(String, f64)>() as u64 + 1;
    let table = buckets
        .saturating_mul(bucket)
        .saturating_add(EXACT_MAP_GROUP_BYTES)
        .saturating_add(ALLOCATOR_OVERHEAD_BYTES);
    let key = u64::try_from(width)
        .unwrap_or(u64::MAX)
        .div_ceil(16)
        .saturating_mul(16)
        .saturating_add(ALLOCATOR_OVERHEAD_BYTES)
        .max(32);
    table.saturating_add(entries.saturating_mul(key))
}

/// How long a result map of an exact batch lives, and so how long it counts
/// against the memory budget: until the batch returns (`run_circuits_exact`
/// returns the maps), or only while it is built and read
/// (`run_circuits_exact_with` keeps what its reader returns, issue #645).
#[derive(Clone, Copy, PartialEq, Eq)]
enum MapLife {
    Kept,
    Read,
}

/// How an exact batch runs: at most `cap` statevectors of `widest` qubits
/// at once, under `budget`, building a map per circuit or not (`maps`), and
/// whether a refusal concerns one circuit's map (`per_circuit`: the maps are
/// read one by one) or the batch's.
#[derive(Clone, Copy)]
struct ExactPlan {
    cap: usize,
    widest: usize,
    budget: MemBudget,
    maps: bool,
    per_circuit: bool,
}

/// Why one circuit of an exact window stopped: its map did not fit (the
/// window may then run again one circuit at a time), or anything else.
enum Stop<E> {
    Refused(BackendError),
    Other(E),
}

impl<E: From<BackendError>> Stop<E> {
    fn from_backend(err: BackendError) -> Self {
        match err {
            BackendError::InsufficientMemoryForResult(_) => Stop::Refused(err),
            other => Stop::Other(E::from(other)),
        }
    }
}

/// The memory the result maps of one exact batch may take (issue #628): what
/// the budget leaves beside the statevectors in flight. Every circuit reserves
/// its map's [`exact_map_bytes`] before building it, and a map that would not
/// fit is refused instead, reserving nothing. A kept map's reservation stays
/// until the batch returns; a read one's is [`release`](Self::release)d once
/// it is read. Kept reservations only grow, so whether a batch of kept maps is
/// refused does not depend on the order its circuits finish in.
struct ResultAllowance {
    /// What is reserved now, and the statevectors of the current window. A
    /// lock rather than atomics: it is taken twice per circuit at most, and
    /// the fields move together.
    state: Mutex<Reserved>,
    circuits: usize,
    num_qubits: usize,
    statevector_bytes: u64,
    budget: MemBudget,
    /// The maps are read one by one, so a refusal concerns one circuit's.
    per_circuit: bool,
}

/// The bytes and map entries reserved now, and how many statevectors the
/// current window holds at once.
#[derive(Clone, Copy)]
struct Reserved {
    bytes: u64,
    entries: u64,
    statevectors: usize,
}

/// What one map reserved, to [`release`](ResultAllowance::release) once it is
/// read.
#[derive(Clone, Copy, Debug, Default)]
struct Reservation {
    bytes: u64,
    entries: u64,
}

impl ResultAllowance {
    /// The allowance of a batch of `circuits` whose widest is `num_qubits`
    /// qubits, under a known (non-fallback) `budget`; `per_circuit` when the
    /// maps are read one by one rather than kept.
    fn new(circuits: usize, num_qubits: usize, budget: MemBudget, per_circuit: bool) -> Self {
        Self {
            state: Mutex::new(Reserved {
                bytes: 0,
                entries: 0,
                statevectors: 1,
            }),
            circuits,
            num_qubits,
            statevector_bytes: statevector_bytes(num_qubits),
            budget,
            per_circuit,
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Reserved> {
        // A panic elsewhere cannot leave the fields half-updated.
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Start a window holding `statevectors` statevectors at once.
    fn begin_window(&self, statevectors: usize) {
        self.lock().statevectors = statevectors;
    }

    /// Release a map's `reservation` once it is read and dropped.
    fn release(&self, reservation: Reservation) {
        let mut state = self.lock();
        state.bytes = state.bytes.saturating_sub(reservation.bytes);
        state.entries = state.entries.saturating_sub(reservation.entries);
    }

    /// Reserve a map of `entries` keys of `width` characters, or refuse it
    /// with [`BackendError::InsufficientMemoryForResult`], reserving nothing,
    /// when it would not fit beside what is reserved and the window's
    /// statevectors.
    fn reserve(&self, entries: usize, width: usize) -> Result<Reservation, BackendError> {
        let entries = u64::try_from(entries).unwrap_or(u64::MAX);
        let bytes = exact_map_bytes(entries, width);
        let mut state = self.lock();
        let total = state.bytes.saturating_add(bytes);
        let held = (state.statevectors as u64).saturating_mul(self.statevector_bytes);
        if total <= self.budget.bytes.saturating_sub(held) {
            state.bytes = total;
            state.entries = state.entries.saturating_add(entries);
            return Ok(Reservation { bytes, entries });
        }
        let states = state.entries.saturating_add(entries);
        let statevectors = state.statevectors;
        drop(state);
        let result = if self.per_circuit {
            format!("the exact probabilities of a circuit ({entries} basis states)")
        } else if self.circuits == 1 {
            format!("the exact probabilities of a circuit ({states} basis states)")
        } else {
            format!(
                "the exact probabilities of a {}-circuit batch (at least {states} basis states)",
                self.circuits
            )
        };
        Err(BackendError::InsufficientMemoryForResult(
            InsufficientMemoryForResult {
                result,
                result_bytes: total,
                num_qubits: self.num_qubits,
                statevectors,
                statevector_bytes: self.statevector_bytes,
                budget_bytes: self.budget.bytes,
                source: self.budget.source,
            },
        ))
    }
}

/// `|⟨a|b⟩|²`, the inner product summed sequentially in basis-state order (so
/// the same two states always give the same `f64`), clamped to at most `1`.
fn fidelity(a: &Statevector, b: &Statevector) -> f64 {
    let overlap = a
        .amplitudes()
        .iter()
        .zip(b.amplitudes())
        .fold(C64::new(0.0, 0.0), |sum, (x, y)| sum + x.conj() * y);
    overlap.norm_sqr().min(1.0)
}

/// Write `fidelity(held[i], others[j])` at row `row0 + i`, column `col0 + j`
/// of the `width`-column `matrix`, the rows in parallel; with `upper`, only
/// where the column is at least the row. `cancelled` is polled before each
/// row; once it says so, the rows not yet started are skipped and the result
/// is [`BackendError::Aborted`]. A flag rather than rayon's `try_for_each`,
/// which the oldest rayon the manifest allows (1.0) does not offer here.
fn fill_fidelities(
    matrix: &mut [f64],
    width: usize,
    row0: usize,
    held: &[Statevector],
    col0: usize,
    others: &[Statevector],
    upper: bool,
    cancelled: &(dyn Fn() -> bool + Sync),
) -> Result<(), BackendError> {
    let aborted = AtomicBool::new(false);
    let rows = &mut matrix[row0 * width..(row0 + held.len()) * width];
    rows.par_chunks_mut(width)
        .zip(held.par_iter())
        .enumerate()
        .for_each(|(i, (row, a))| {
            if aborted.load(Ordering::Relaxed) {
                return;
            }
            if cancelled() {
                aborted.store(true, Ordering::Relaxed);
                return;
            }
            for (j, b) in others.iter().enumerate() {
                let column = col0 + j;
                if !upper || column >= row0 + i {
                    row[column] = fidelity(a, b);
                }
            }
        });
    if aborted.load(Ordering::Relaxed) {
        return Err(BackendError::Aborted(
            "the fidelity matrix was cancelled".to_string(),
        ));
    }
    Ok(())
}

/// One adjoint differentiation for
/// [`NativeStatevectorBackend::run_adjoint`]: a circuit, the gate angles to
/// differentiate, and the diagonal observable as a weight per basis state
/// (qubit `q` is bit `q`).
#[derive(Debug, Clone)]
pub struct AdjointTask<'a, W> {
    /// The circuit, simulated exactly as written.
    pub circuit: &'a ConcreteCircuit,
    /// The angles to differentiate: a position in `circuit.gates()` and one of
    /// that gate's angles each.
    pub wrt: &'a [AngleRef],
    /// `O|b⟩ = weight(b)|b⟩`; pure and callable from any thread.
    pub weight: W,
}

/// The gate-parallel threshold of a window of `window_len` adjoint runs (issue
/// #560): `usize::MAX` (the sequential gate kernels) for two runs or more, and
/// `threshold`, the simulator's, for a lone run.
///
/// Not [`gate_parallel_threshold`](NativeStatevectorBackend::gate_parallel_threshold)'s
/// "fewer tasks than threads" rule. An adjoint run is about a thousand short
/// buffer passes, and the parallel kernels fork and join each one on the pool
/// the window's own `par_iter` already runs on. Measured on 16 threads (#560):
/// with 2 to 32 tasks in the window and 10 to 16 qubits, the parallel kernels
/// were never faster and up to 12× slower. With two tasks they win again from
/// about 18–22 qubits up: up to ~1.4× (measured in #560: 22 qubits, 12
/// threads), where a lone run was only about 2× faster on the parallel
/// kernels. That figure holds for the 12–16 threads measured, not as a bound:
/// on a wider pool a lone run gains more from the parallel kernels, so a
/// window smaller than the pool (a small batch, or the windows the memory
/// budget cuts a wide batch into) can lose more. Issue #593 calibrates this
/// per window size. With four tasks or more the sequential kernels won at
/// every point measured, up to 22 qubits. So each task keeps its passes on
/// its own thread, and the window's `par_iter` alone spreads the tasks. The
/// bits are the same either way: the kernels and the reductions give the same
/// result on both paths.
fn adjoint_parallel_threshold(window_len: usize, threshold: usize) -> usize {
    if window_len > 1 {
        usize::MAX
    } else {
        threshold
    }
}

/// The width whose single statevector takes the memory of an adjoint run's two
/// `num_qubits`-qubit ones: `2 · 16 · 2^n = 16 · 2^(n+1)` bytes. Saturates, as
/// the budget arithmetic does for absurd widths.
fn adjoint_width(num_qubits: usize) -> usize {
    num_qubits.saturating_add(1)
}

// `adjoint_width` doubles the memory of one statevector by adding a qubit: it is
// only right while an adjoint run holds exactly two.
const _: () = assert!(polypus_sim::ADJOINT_STATEVECTORS == 2);

/// What the native backend runs for one [`BoundCircuit`]: the circuit, and the
/// classical width its OpenQASM program declares (the sum of its `creg`s),
/// taken before any transpiler runs, so a transpiler that builds a new
/// [`ConcreteCircuit`] cannot drop it. See [`format_counts`].
struct NativeSource<'a> {
    circuit: Cow<'a, ConcreteCircuit>,
    declared_clbits: Option<usize>,
}

/// Why a native backend with a non-identity [`Transpiler`] refuses a dynamic
/// circuit: see [`Transpiler::preserves_dynamic_instructions`].
const TRANSPILER_DROPS_DYNAMIC: &str =
    "the native backend's transpiler does not declare that it preserves dynamic instructions \
     (Transpiler::preserves_dynamic_instructions), so it is not given this dynamic circuit (a \
     mid-circuit measurement, reset or IfBit; see docs/adr/0011-dynamic-circuits.md)";

/// The check behind [`NativeStatevectorBackend`]'s refusal of a dynamic native
/// circuit for a `transpiler` that does not declare it preserves dynamic
/// instructions, shared with the Aer backend, which hands native circuits to
/// the same transpiler. [`TRANSPILER_DROPS_DYNAMIC`] is the error.
pub(crate) fn refuse_dynamic_to_transpiler(
    transpiler: &dyn Transpiler,
    qcs: &[BoundCircuit],
) -> Result<(), BackendError> {
    if transpiler.preserves_dynamic_instructions() {
        return Ok(());
    }
    let dynamic = qcs
        .iter()
        .any(|qc| matches!(qc, BoundCircuit::Native(cc) if cc.is_dynamic()));
    if dynamic {
        return Err(BackendError::NativeCircuit(
            TRANSPILER_DROPS_DYNAMIC.to_string(),
        ));
    }
    Ok(())
}

/// The error a simulation failure `e` reaches the caller as.
fn simulation_failed(e: &SimError) -> BackendError {
    BackendError::NativeCircuit(format!("native statevector simulation failed: {e}"))
}

/// The work, in amplitude updates, below which a wave is not watched, per
/// thread it keeps busy ([`QuantumBackend::interrupts_mid_wave`]): enough
/// single-thread simulation that the fixed cost of a watched wave (a thread
/// created and joined) stays near 1 % of it, at the throughput one thread
/// sustains from 12 qubits up. ADR 0010 records the measurements it was
/// calibrated from.
const WATCH_WORK_PER_THREAD: u64 = 1 << 21;

/// A gate's fixed cost, in amplitude updates, added to its `2ⁿ` in the work
/// estimate: at a few qubits a gate costs about the same whatever its width,
/// and that floor is worth about this many updates (calibrated with the
/// measurements in ADR 0010).
const GATE_OVERHEAD_UNITS: u64 = 128;

/// The error of a sampled call [`cancel`](QuantumBackend::cancel) stopped.
fn native_run_cancelled() -> BackendError {
    BackendError::Aborted("the native simulation was cancelled".to_string())
}

/// The ceiling error for a `num_qubits`-qubit statevector that the simulator
/// (ceiling `hard_max`) would allocate but [`check_fallback_ceiling`] refuses:
/// under the blind fallback budget (no memory limit detected) statevectors stop
/// at 30 qubits (issue #428). It is the simulator's
/// [`SimError::TooManyQubits`] error, as before the ceiling was raised, plus
/// the hint naming `POLYPUS_MEM_BUDGET`. `None` when the width is allowed, or
/// above `hard_max` (the simulator's own error then).
fn fallback_ceiling_error(
    num_qubits: usize,
    hard_max: usize,
    budget: MemBudget,
) -> Option<BackendError> {
    let refused = check_fallback_ceiling(num_qubits, hard_max, budget).err()?;
    let ceiling = SimError::TooManyQubits {
        requested: refused.num_qubits,
        max: refused.max,
    };
    Some(BackendError::NativeCircuit(format!(
        "native statevector simulation failed: {ceiling}; {}",
        refused.hint()
    )))
}

/// The [`ConcreteCircuit`] a [`BoundCircuit`] stands for, obtained without
/// touching Python: a `Native` circuit is borrowed, a `Qasm2` program is parsed
/// by the OpenQASM importer (keeping the classical width it declares), and a
/// Qiskit `Foreign` circuit is rejected. Shared by execution
/// ([`NativeStatevectorBackend::concrete_circuit`]) and the structural
/// pre-check ([`NativeStatevectorBackend::check_circuit`]), so both accept and
/// reject exactly the same circuits with the same message. It logs nothing:
/// execution logs a rejection, the pre-check does not.
fn native_source(circuit: &BoundCircuit) -> Result<NativeSource<'_>, BackendError> {
    read_circuit(circuit).source
}

/// A circuit of a batch as this backend reads it, once (#430): its width,
/// which sizes the memory budget, and what [`native_source`] makes of it.
struct ReadCircuit<'a> {
    /// The qubit width, as [`BoundCircuit::native_qubit_width`] reads it:
    /// `None` for a program that does not parse and for a Qiskit circuit.
    width: Option<usize>,
    /// The circuit to simulate, or the error that stops it.
    source: Result<NativeSource<'a>, BackendError>,
}

/// Read `circuit` ([`ReadCircuit`]), parsing an OpenQASM program once.
fn read_circuit(circuit: &BoundCircuit) -> ReadCircuit<'_> {
    let not_parsed = |e: CircuitError| {
        BackendError::NativeCircuit(format!("native backend could not parse OpenQASM 2.0: {e}"))
    };
    let (width, source) = match circuit {
        BoundCircuit::Native(cc) => (
            Some(cc.num_qubits()),
            Ok(NativeSource {
                circuit: Cow::Borrowed(cc),
                declared_clbits: cc.declared_clbits(),
            }),
        ),
        BoundCircuit::Qasm2(qasm) => match parse_qasm2(qasm) {
            Ok(pc) => (
                Some(pc.num_qubits()),
                pc.assign_parameters(&[])
                    .map(|cc| NativeSource {
                        circuit: Cow::Owned(cc),
                        declared_clbits: pc.declared_clbits(),
                    })
                    .map_err(not_parsed),
            ),
            Err(e) => (None, Err(not_parsed(e))),
        },
        BoundCircuit::Foreign(_) => (
            None,
            Err(BackendError::UnsupportedCircuit(
                "the native statevector backend cannot execute a Qiskit QuantumCircuit; \
                 pass a polypus.Circuit or an OpenQASM 2.0 string, or select backend=\"aer\""
                    .to_string(),
            )),
        ),
    };
    let source = source.and_then(|source| {
        check_counts_width(&source)?;
        Ok(source)
    });
    ReadCircuit { width, source }
}

/// The qubit width of `circuit`, as [`read_circuit`] reads it, parsing an
/// OpenQASM program (through [`parse_qasm2`]) without binding it.
fn qubit_width(circuit: &BoundCircuit) -> Option<usize> {
    match circuit {
        BoundCircuit::Native(cc) => Some(cc.num_qubits()),
        BoundCircuit::Qasm2(qasm) => parse_qasm2(qasm).ok().map(|pc| pc.num_qubits()),
        BoundCircuit::Foreign(_) => None,
    }
}

/// Parse an OpenQASM 2.0 program: the only place this backend does, so a
/// test can count how often a run parses one (#430).
fn parse_qasm2(qasm: &str) -> Result<ParameterizedCircuit, CircuitError> {
    #[cfg(test)]
    parse_count::record(qasm);
    ParameterizedCircuit::from_qasm2(qasm)
}

/// How often [`parse_qasm2`] parsed a program, for the programs a test marks
/// as counted: tests run in parallel, and on rayon's threads, so each counts
/// its own program, which carries a mark no other test's does.
#[cfg(test)]
mod parse_count {
    use std::collections::HashMap;
    use std::sync::Mutex;

    /// The comment that marks a program as counted.
    pub(super) const MARK: &str = "// parse-count:";

    static COUNTS: Mutex<Option<HashMap<String, usize>>> = Mutex::new(None);

    pub(super) fn record(qasm: &str) {
        if qasm.contains(MARK) {
            let mut counts = COUNTS.lock().unwrap_or_else(|p| p.into_inner());
            *counts
                .get_or_insert_with(HashMap::new)
                .entry(qasm.to_string())
                .or_default() += 1;
        }
    }

    /// How many times `qasm` was parsed.
    pub(super) fn of(qasm: &str) -> usize {
        let counts = COUNTS.lock().unwrap_or_else(|p| p.into_inner());
        counts
            .as_ref()
            .and_then(|c| c.get(qasm))
            .copied()
            .unwrap_or(0)
    }
}

/// Refuse, before anything is simulated, a measured circuit whose counts would
/// be wider than [`MAX_CLBITS`] bits (issue #346): the simulator keys outcomes
/// by a `usize`, and every distinct outcome becomes a `width`-byte bitstring,
/// so a wide declared register (`creg c[65535];`) would otherwise cost memory
/// in proportion to it. A measurement-free circuit is `num_qubits` wide, which
/// the qubit ceiling already bounds.
fn check_counts_width(source: &NativeSource<'_>) -> Result<(), BackendError> {
    let circuit = source.circuit.as_ref();
    if !measures_anything(circuit) {
        return Ok(());
    }
    match counts_width(circuit, source.declared_clbits) {
        width if width > MAX_CLBITS => Err(BackendError::NativeCircuit(format!(
            "the native statevector backend supports classical registers of at most \
             {MAX_CLBITS} bits, but this circuit's is {width} bits wide; \
             select backend=\"aer\" for a wider register"
        ))),
        _ => Ok(()),
    }
}

/// The widest circuit in a batch, used to size the memory budget (plan §4.5):
/// the native backend budgets for its largest statevector. Each circuit's width
/// comes from the rule of the shared, GIL-free
/// [`BoundCircuit::native_qubit_width`] ([`qubit_width`]) — `Native` circuits
/// expose it directly, a `Qasm2` program is parsed for it, and a `Qiskit`
/// circuit (which this backend rejects at execution) contributes nothing. An
/// empty or all-unsupported batch yields 0 — a one-amplitude budget that keeps
/// full thread concurrency and lets `simulate_one` surface the real per-circuit
/// error.
fn representative_qubits(qcs: &[BoundCircuit]) -> usize {
    qcs.iter().filter_map(qubit_width).max().unwrap_or(0)
}

/// [`representative_qubits`] of a batch already read, from the widths
/// [`read_circuit`] read, so nothing is parsed again.
fn widest_read(circuits: &[ReadCircuit<'_>]) -> usize {
    circuits
        .iter()
        .filter_map(|circuit| circuit.width)
        .max()
        .unwrap_or(0)
}

/// The statevectors each circuit of a batch already read is planned with, as
/// [`batch_plan`] gives them, so nothing is parsed again. A circuit that could
/// not be read counts as neither; it fails at execution.
fn factor_read(circuits: &[ReadCircuit<'_>], shots: u32) -> usize {
    circuits
        .iter()
        .filter_map(|circuit| circuit.source.as_ref().ok())
        .map(|source| polypus_sim::statevectors_per_circuit(&source.circuit, shots as usize))
        .max()
        .unwrap_or(1)
}

/// Format raw basis-state counts as Aer-compatible bitstrings: little-endian
/// qubit indexing with the highest classical bit on the left (contract C-3).
///
/// The width is the qubit count for a measurement-free circuit (a
/// full-register read-out). Otherwise it is the classical bits the OpenQASM
/// program declared (`declared_clbits`, the sum of its `creg`s), as on Aer,
/// or the implicit register size `num_clbits()` for a circuit without declared
/// registers — whichever is larger; the bits no measurement writes read 0.
///
/// `num_clbits()` is 0 exactly when the circuit has no `Measure`/`MeasureAll`
/// instruction: it is derived from those instructions, never from declared
/// registers. So a `creg` declared but unmeasured does not change the width —
/// pinned by `unmeasured_circuit_is_num_qubits_wide_whatever_its_cregs`.
fn format_counts(
    concrete: &ConcreteCircuit,
    declared_clbits: Option<usize>,
    raw: impl IntoIterator<Item = (usize, u64)>,
) -> HashMap<String, u64> {
    text_counts(counts_width(concrete, declared_clbits), raw)
}

/// Sampled outcomes as bitstrings of `width` characters.
fn text_counts(width: usize, raw: impl IntoIterator<Item = (usize, u64)>) -> HashMap<String, u64> {
    raw.into_iter()
        .map(|(state, count)| (bitstring(state, width), count))
        .collect()
}

/// The width [`format_counts`] keys a circuit's counts at.
///
/// A circuit with no `Measure` or `MeasureAll` is read out in full, at
/// `num_qubits`, even when an `IfBit` reads a bit or a `Reset` is present
/// (ruling R10: neither is a measurement; contract C-3).
fn counts_width(concrete: &ConcreteCircuit, declared_clbits: Option<usize>) -> usize {
    if !measures_anything(concrete) {
        return concrete.num_qubits();
    }
    let c = concrete.num_clbits();
    declared_clbits.map_or(c, |declared| declared.max(c))
}

/// Whether `concrete` holds a `Measure` or `MeasureAll` (the predicate the
/// native simulator's dynamic engine uses too).
fn measures_anything(concrete: &ConcreteCircuit) -> bool {
    polypus_circuit::measures_anything(concrete.gates())
}

/// `state` as a `width`-character bitstring, most significant bit first. Built
/// by hand rather than with `format!("{:0w$b}")`, whose width is limited to
/// `u16::MAX`: bits above the key's own width read 0, at any `width`.
fn bitstring(state: usize, width: usize) -> String {
    (0..width)
        .rev()
        .map(|i| {
            if i < MAX_CLBITS && (state >> i) & 1 == 1 {
                '1'
            } else {
                '0'
            }
        })
        .collect()
}

/// How a batch runs one of its circuits: [`NativeStatevectorBackend::simulate_one`]
/// or [`NativeStatevectorBackend::simulate_one_compact`].
type SimulateCircuit<T> = for<'a, 'b> fn(
    &'a NativeStatevectorBackend,
    Result<NativeSource<'b>, BackendError>,
    u32,
    u64,
    &'a TranspileOptions,
    usize,
    usize,
    u64,
) -> Result<T, BackendError>;

/// One circuit's counts with integer keys, or with bitstrings (`Err`) when
/// [`PackedCounts`] cannot hold them. Not an error: the other form.
type CompactCounts = Result<PackedCounts, HashMap<String, u64>>;

/// One circuit's sampled outcomes, before they take either form of counts.
struct SampledRuns {
    /// The width its counts are keyed at ([`counts_width`]).
    width: usize,
    /// Each outcome once with its count, in ascending order.
    runs: Vec<(usize, u64)>,
}

impl SampledRuns {
    fn into_text(self) -> HashMap<String, u64> {
        text_counts(self.width, self.runs)
    }

    /// The integers as they were sampled. Bitstrings only for a circuit of no
    /// width (no qubit to measure): [`check_counts_width`] and the qubit ceiling
    /// keep every other within 64 bits.
    fn into_compact(self) -> CompactCounts {
        let entries = self
            .runs
            .iter()
            .map(|&(outcome, count)| (outcome as u64, count))
            .collect();
        PackedCounts::new(self.width, entries).map_err(|_| self.into_text())
    }
}

/// A batch's counts in one form: packed if every circuit's are, as text
/// otherwise.
fn one_form(circuits: Vec<CompactCounts>) -> BatchCounts {
    if circuits.iter().all(Result::is_ok) {
        BatchCounts::Packed(circuits.into_iter().flatten().collect())
    } else {
        BatchCounts::Text(
            circuits
                .into_iter()
                .map(|counts| counts.map_or_else(|text| text, |packed| packed.to_bitstrings()))
                .collect(),
        )
    }
}

impl NativeStatevectorBackend {
    /// The batch of [`run_circuits`](QuantumBackend::run_circuits) and
    /// [`run_circuits_compact`](QuantumBackend::run_circuits_compact), each
    /// circuit run by `simulate`.
    fn run_circuits_as<T: Send>(
        &self,
        qcs: &[BoundCircuit],
        config: &RunParams,
        simulate: SimulateCircuit<T>,
    ) -> Result<Vec<T>, BackendError> {
        // Read the cancellation epoch first, so a `cancel` from here on stops
        // this call.
        let epoch = self.cancel_epoch();
        // Each circuit is read once, for both the memory budget below and its
        // simulation, so an OpenQASM program is parsed once per call (#430).
        let circuits: Vec<ReadCircuit<'_>> = qcs.iter().map(read_circuit).collect();
        // Bound the peak memory to a statevector budget (plan §4.5, P1-memory):
        // the real cost of a population batch is the concurrent statevectors
        // (`2^n * 16` bytes each), not the cheap `BoundCircuit` list, so cap how
        // many run at once by the batch's widest circuit. This is a pure resource
        // bound — counts are unchanged (see `run_batch_as`). A widest circuit
        // that cannot fit even alone is refused before any window starts.
        //
        // A dynamic circuit (ADR 0011) holds up to `statevectors_per_circuit`
        // statevectors, so every circuit of a batch with one counts as that
        // many. When even one circuit's tree does not fit, the engine keeps
        // what does and recomputes the rest: same counts, more time.
        self.refuse_dynamic_to_transpiler(qcs)?;
        let widest = widest_read(&circuits);
        let factor = factor_read(&circuits, config.shots);
        let allowance = self.check_memory(widest, factor)?;
        let cap = max_statevector_concurrency(widest, rayon::current_num_threads(), factor);
        let sources = circuits.into_iter().map(|circuit| circuit.source).collect();
        self.run_batch_as(
            sources,
            config,
            cap,
            engine_max_live(allowance),
            epoch,
            simulate,
        )
    }
}

impl QuantumBackend for NativeStatevectorBackend {
    fn run_circuits(
        &self,
        qcs: &[BoundCircuit],
        config: &RunParams,
    ) -> Result<Vec<HashMap<String, u64>>, BackendError> {
        self.run_circuits_as(qcs, config, Self::simulate_one)
    }

    /// The same batch as [`run_circuits`](Self::run_circuits), from the same
    /// block of seeds, with the outcomes left as the integers they are sampled
    /// as. As bitstrings only if a circuit has no qubits, whose empty outcome no
    /// integer key stands for.
    fn run_circuits_compact(
        &self,
        qcs: &[BoundCircuit],
        config: &RunParams,
    ) -> Result<BatchCounts, BackendError> {
        self.run_circuits_as(qcs, config, Self::simulate_one_compact)
            .map(one_form)
    }

    /// Report the wave size the planner should use for this batch, derived from
    /// the same statevector memory budget [`run_circuits`](Self::run_circuits)
    /// enforces internally — the batch's widest circuit fed to
    /// [`max_statevector_concurrency`] against `rayon::current_num_threads()`,
    /// read off the task slice without cloning any circuit. Every circuit
    /// counts as the largest factor of the batch: 1 for a terminal circuit,
    /// [`polypus_sim::statevectors_per_circuit`] at the task's shots for a
    /// dynamic one (ADR 0011), so a batch of dynamic circuits is split into
    /// waves sooner. GIL-free:
    /// `Native`/`Qasm2` widths need no interpreter, and a `Qiskit` circuit
    /// (rejected at execution) is ignored.
    ///
    /// The wave size is capped **only when the whole batch cannot be held in the
    /// memory budget at once** (the high-qubit regime): there `run_circuits` would
    /// otherwise process the batch as several sequential memory windows inside
    /// *one* call, so exposing the cap lets the planner run those windows as waves
    /// with a `py.check_signals()` between them (issue #147). When the batch fits,
    /// the cap is reported as unbounded so it stays a single wave — matching
    /// `run_batch_as`'s fast path; the backend still parallelises internally
    /// up to the thread count. See `wave_concurrency`
    /// for why the fit test uses the pure memory limit rather than a thread-count
    /// gate (which would degenerate on a single-core host, issue #147's 1-thread
    /// case).
    ///
    /// A batch of one circuit is one wave whatever its width, so its width is
    /// not read: an OpenQASM program, which `run_circuits` parses anyway, is
    /// not parsed for it (#430).
    ///
    /// Always `Ok`: this backend reads widths GIL-free (from the `Native` struct
    /// or by parsing `Qasm2`), so unlike [`LocalBackend`](crate::LocalBackend) it can never be
    /// interrupted mid-read. The `Result` exists only to satisfy the trait.
    fn capabilities_for(
        &self,
        tasks: &[CircuitTask<'_>],
    ) -> Result<BackendCapabilities, InfrastructureError> {
        if tasks.len() <= 1 {
            return Ok(BackendCapabilities {
                max_concurrency: usize::MAX,
                supports_shot_distribution: true,
            });
        }
        // One parse per OpenQASM program gives its width and its factor.
        let (widest, factor) = batch_plan(tasks.iter().map(|t| (t.circuit, t.shots)));
        Ok(BackendCapabilities {
            max_concurrency: crate::wave_concurrency(
                widest,
                rayon::current_num_threads(),
                tasks.len(),
                factor,
            ),
            supports_shot_distribution: true,
        })
    }

    /// Single-evolution fast path: `polypus-sim` separates evolution from
    /// sampling, so the shared circuit is evolved **once** and every shot batch
    /// samples from that same statevector — instead of re-running the identical
    /// evolution once per replica as the default (via `run_circuits`) would.
    ///
    /// Reproducibility is preserved exactly (contract C-7): the per-batch seeds
    /// come from the *same* contiguous-block scheme `run_circuits` uses
    /// (`counter.fetch_add` + the SplitMix64 per-circuit seed), and
    /// [`sample_projected_runs`] with a given seed yields byte-identical counts
    /// to a full `run_and_sample_runs`. Shot conservation is preserved too (contract
    /// C-3): a zero-shot batch samples nothing and returns an empty map.
    ///
    /// A dynamic circuit (ADR 0011) has no single final state to share: each
    /// batch runs its own branch tree with the batch's seed, exactly what
    /// `run_circuits` would run for it, one tree at a time.
    fn run_shots_distributed(
        &self,
        qc: &BoundCircuit,
        shot_batches: &[u32],
        config: &RunParams,
    ) -> Result<Vec<HashMap<String, u64>>, BackendError> {
        let epoch = self.cancel_epoch();
        let opts = TranspileOptions {
            level: config.opt_level,
        };
        // Evolve the shared circuit exactly once; the statevector is reused for
        // every batch's sampling. The evolution stops at its next checkpoint
        // once `cancel` is called; the sampling is not a checkpoint.
        self.refuse_dynamic_to_transpiler(std::slice::from_ref(qc))?;
        let source = self.concrete_circuit(qc, &opts)?;
        let concrete = source.circuit.as_ref();
        if concrete.is_dynamic() {
            return self.run_dynamic_batches(&source, shot_batches, epoch);
        }
        self.check_memory(concrete.num_qubits(), 1)?;
        let mut hook = || self.cancelled_since(epoch);
        let sv = self
            .simulator
            .run_cancellable(concrete, Some(&mut hook))
            .map_err(|e| match e {
                SimError::Cancelled => native_run_cancelled(),
                e => {
                    log::error!("native statevector simulation failed: {e}");
                    simulation_failed(&e)
                }
            })?;
        // Reserve a contiguous seed block, one seed per batch, from the same
        // scheme `run_circuits` uses so a given base seed reproduces identical
        // counts regardless of which path ran the batches.
        let start = self
            .counter
            .fetch_add(shot_batches.len() as u64, Ordering::Relaxed);
        shot_batches
            .iter()
            .enumerate()
            .map(|(i, &shots)| {
                let seed = circuit_seed(self.base_seed, start.wrapping_add(i as u64));
                let raw =
                    sample_projected_runs(concrete, &sv, shots as usize, seed).map_err(|e| {
                        log::error!("native statevector sampling failed: {e}");
                        BackendError::NativeCircuit(format!(
                            "native statevector sampling failed: {e}"
                        ))
                    })?;
                Ok(format_counts(concrete, source.declared_clbits, raw))
            })
            .collect()
    }

    /// Stop the sampled calls in flight ([`run_circuits`](Self::run_circuits),
    /// [`run_circuits_compact`](Self::run_circuits_compact),
    /// [`run_shots_distributed`](Self::run_shots_distributed)): each simulation
    /// stops at its next checkpoint (the simulator checks between gates, at
    /// most once per 25 ms, so a short one finishes first), circuits not yet
    /// started are not started, no
    /// further memory window runs, and the call returns
    /// [`BackendError::Aborted`]. A call that starts after this returns is not
    /// affected, and neither are the exact paths (`run_circuits_exact` and its
    /// siblings), which take no part in it.
    ///
    /// A call that has not yet read its epoch when this runs (it is read first
    /// thing) misses it and runs to its end.
    fn cancel(&self) {
        self.cancel_epoch.fetch_add(1, Ordering::Relaxed);
    }

    /// Asks the planner to watch a wave whose simulations are long enough to
    /// be worth a thread, so a Ctrl+C stops them in flight through
    /// [`cancel`](Self::cancel) instead of waiting for the wave to end. Every
    /// call here is pure Rust, so it can run on the planner's scoped thread.
    ///
    /// The wave's work is estimated without simulating anything, as
    /// Σ gates × (2ⁿ + 128) over its circuits, and the wave is watched from
    /// 2²¹ units (about 2.3 ms of simulation) per thread it can keep
    /// busy (its circuits, at most the pool's threads) up. A circuit whose gates
    /// cannot be counted without parsing it (OpenQASM text) makes the wave
    /// watched, as does one that is not native (it fails at once anyway) and a
    /// dynamic one (ADR 0011), whose branch tree its gate count does not bound.
    fn interrupts_mid_wave(&self, tasks: &[CircuitTask<'_>]) -> bool {
        let busy_threads = rayon::current_num_threads().min(tasks.len()).max(1);
        let threshold = WATCH_WORK_PER_THREAD.saturating_mul(busy_threads as u64);
        let mut work = 0u64;
        for task in tasks {
            let BoundCircuit::Native(circuit) = task.circuit else {
                return true;
            };
            // A dynamic circuit's gate count does not bound the work of its
            // branch tree: always watched.
            if circuit.is_dynamic() {
                return true;
            }
            let amplitudes = u32::try_from(circuit.num_qubits())
                .ok()
                .and_then(|n| 1u64.checked_shl(n))
                .unwrap_or(u64::MAX);
            let gates = circuit.gates().len() as u64;
            work = work.saturating_add(
                gates.saturating_mul(amplitudes.saturating_add(GATE_OVERHEAD_UNITS)),
            );
            if work >= threshold {
                return true;
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ExecutionConfig, OptLevel};
    use polypus_circuit::{GateInstruction, ParameterizedCircuit};
    use std::sync::atomic::AtomicU8;
    use std::sync::Arc;

    fn bell() -> ConcreteCircuit {
        ParameterizedCircuit::new(2)
            .h(0)
            .cx(0, 1)
            .measure_all()
            .assign_parameters(&[])
            .unwrap()
    }

    fn config_with(opt_level: OptLevel) -> ExecutionConfig {
        ExecutionConfig {
            id: "abc".to_string(),
            shots: 500,
            n_qpus: 1,
            infrastructure: "local".to_string(),
            backend_config: crate::BackendConfig::LocalNative { fusion: true },
            opt_level,
            // No explicit seed: exercises the OS-entropy fallback path in
            // `Infrastructure::create_backend`. Tests that build the backend
            // directly pass their seed to `new`/`with_transpiler`, so this field
            // is unused by them.
            seed: None,
        }
    }

    /// 3-qubit uniform superposition (H on every qubit) with a full read-out.
    /// Its counts spread over eight bitstrings, so two independent samplings
    /// differ with overwhelming probability — the circuit used to assert that
    /// distinct/omitted seeds produce distinct counts without statistical
    /// flakiness (a 2-outcome Bell state would collide far too often).
    fn uniform3() -> ConcreteCircuit {
        ParameterizedCircuit::new(3)
            .h(0)
            .h(1)
            .h(2)
            .measure_all()
            .assign_parameters(&[])
            .unwrap()
    }

    /// Records the last [`OptLevel`] it was asked to honor, proving the level set
    /// on [`ExecutionConfig`] reaches `transpile` as an argument.
    struct RecordingTranspiler {
        seen: Arc<AtomicU8>,
    }
    impl Transpiler for RecordingTranspiler {
        fn transpile(&self, circuit: &ConcreteCircuit, opts: &TranspileOptions) -> ConcreteCircuit {
            self.seen.store(opts.level as u8, Ordering::SeqCst);
            circuit.clone()
        }
    }

    /// Rewrites the circuit by appending a `barrier` (a simulation no-op),
    /// demonstrating the composition injection point works end-to-end through
    /// `run_circuits` without altering measurement outcomes.
    struct BarrierTranspiler;
    impl Transpiler for BarrierTranspiler {
        fn transpile(
            &self,
            circuit: &ConcreteCircuit,
            _opts: &TranspileOptions,
        ) -> ConcreteCircuit {
            let mut gates = circuit.gates().to_vec();
            gates.push(GateInstruction::Barrier(Vec::new()));
            circuit
                .try_with_gates(gates)
                .expect("a trailing barrier keeps the circuit valid")
        }
    }

    /// Whether the system refuses an allocation far beyond RAM + swap up
    /// front: Linux's overcommit modes 0 (heuristic) and 2 (strict) do; mode 1
    /// grants it, and writing it would get the process killed. `false` where
    /// the mode cannot be read (not Linux), as in `test_memory_budget.py`.
    fn overcommit_refuses_impossible_allocations() -> bool {
        std::fs::read_to_string("/proc/sys/vm/overcommit_memory")
            .is_ok_and(|mode| matches!(mode.trim(), "0" | "2"))
    }

    /// A transpiler that moves the circuit onto a register of `width` qubits
    /// (a layout pass onto a larger device would): the gates are kept.
    struct WideningTranspiler {
        width: usize,
    }
    impl Transpiler for WideningTranspiler {
        fn transpile(
            &self,
            circuit: &ConcreteCircuit,
            _opts: &TranspileOptions,
        ) -> ConcreteCircuit {
            ConcreteCircuit::new(self.width, circuit.gates().to_vec())
        }
    }

    /// Issue #428: the batch is checked at its input width, so a transpiler
    /// that widens a circuit must not skip the memory gate now that the
    /// simulator's own ceiling (40) no longer backs it up at 30. 40 qubits
    /// (16 TiB) fits no detected budget and exceeds the fallback's 30-qubit
    /// ceiling, so either way the run is refused before anything is allocated.
    ///
    /// Skipped unless Linux overcommit is in mode 0 or 2, as its Python
    /// counterpart in `tests/python/test_memory_budget.py` is: if the width
    /// check ever regressed, those modes refuse the 16 TiB allocation and the
    /// test fails cleanly, while mode 1 (or a system without that refusal)
    /// would grant it and the run would try to write it.
    #[test]
    fn a_transpiler_that_widens_the_circuit_is_checked_at_the_new_width() {
        if !overcommit_refuses_impossible_allocations() {
            eprintln!("skipped: needs Linux overcommit mode 0 or 2 to refuse a 16 TiB allocation");
            return;
        }
        let backend = NativeStatevectorBackend::with_transpiler(
            0,
            Box::new(WideningTranspiler {
                width: polypus_sim::MAX_QUBITS,
            }),
        );
        let narrow = || {
            BoundCircuit::Native(
                ParameterizedCircuit::new(2)
                    .h(0)
                    .measure_all()
                    .assign_parameters(&[])
                    .unwrap(),
            )
        };
        let params = RunParams {
            id: "widened".to_string(),
            shots: 8,
            seed: Some(1),
            opt_level: OptLevel::default(),
        };
        let start = std::time::Instant::now();
        let shots = backend.run_circuits(&[narrow()], &params).unwrap_err();
        let exact = backend
            .run_circuits_exact(&[narrow()], &params)
            .unwrap_err();
        for err in [shots, exact] {
            assert!(
                matches!(&err, BackendError::InsufficientMemory(e) if e.num_qubits == 40)
                    || matches!(&err, BackendError::NativeCircuit(m)
                        if m.contains("requests 40 qubits") && m.contains("POLYPUS_MEM_BUDGET")),
                "the widened circuit must be refused at its new width: {err:?}"
            );
        }
        assert!(start.elapsed().as_secs() < 5, "refused before allocating");
    }

    #[test]
    fn with_fusion_toggles_the_simulator_flag() {
        assert!(NativeStatevectorBackend::new(0).simulator.fusion);
        assert!(
            !NativeStatevectorBackend::new(0)
                .with_fusion(false)
                .simulator
                .fusion
        );
        assert!(
            NativeStatevectorBackend::new(0)
                .with_fusion(true)
                .simulator
                .fusion
        );
    }

    /// End-to-end: `create_backend` threads `BackendConfig::LocalNative`'s
    /// `fusion` field all the way to the simulator it constructs, for both
    /// values — not just the default. A same-seed, same-circuit comparison
    /// against the fusion-enabled backend must still agree (fusion changes
    /// performance, never the result), proving `fusion: false` reached a
    /// working (not just a differently-configured) simulator.
    #[test]
    fn create_backend_threads_fusion_through_local_native() {
        use crate::Infrastructure;

        let mut cfg = config_with(OptLevel::default());
        // Pinned so the only variable between the two branches is `fusion` --
        // `config_with`'s default `seed: None` would draw independent
        // OS-entropy seeds per `create_backend` call, which would make the
        // two branches' counts differ for a reason unrelated to fusion.
        cfg.seed = Some(2024);
        cfg.backend_config = crate::BackendConfig::LocalNative { fusion: true };
        let fused = Infrastructure::create_backend(&cfg)
            .unwrap()
            .run_circuits(&[BoundCircuit::Native(bell())], &cfg.run_params())
            .unwrap();

        cfg.backend_config = crate::BackendConfig::LocalNative { fusion: false };
        let unfused = Infrastructure::create_backend(&cfg)
            .unwrap()
            .run_circuits(&[BoundCircuit::Native(bell())], &cfg.run_params())
            .unwrap();

        assert_eq!(fused, unfused);
    }

    #[test]
    fn bell_counts_only_correlated_outcomes() {
        let backend = NativeStatevectorBackend::new(0);
        let counts = backend
            .simulate_one(
                native_source(&BoundCircuit::Native(bell())),
                2000,
                7,
                &TranspileOptions::default(),
                backend.simulator.parallel_threshold,
                usize::MAX,
                backend.cancel_epoch(),
            )
            .unwrap();
        let total: u64 = counts.values().sum();
        assert_eq!(total, 2000);
        for key in counts.keys() {
            assert!(key == "00" || key == "11", "unexpected outcome {key}");
        }
    }

    /// Non-regression: the default backend (identity transpiler, default opt
    /// level) produces exactly the same counts as one built with an explicit
    /// [`IdentityTranspiler`] — introducing the transpiler changes nothing.
    #[test]
    fn identity_default_matches_explicit_identity() {
        let opts = TranspileOptions::default();
        let default_backend = NativeStatevectorBackend::new(0);
        let explicit_backend =
            NativeStatevectorBackend::with_transpiler(0, Box::new(IdentityTranspiler));
        let circuit = BoundCircuit::Native(bell());
        assert_eq!(
            default_backend
                .simulate_one(
                    native_source(&circuit),
                    1000,
                    42,
                    &opts,
                    default_backend.simulator.parallel_threshold,
                    usize::MAX,
                    default_backend.cancel_epoch(),
                )
                .unwrap(),
            explicit_backend
                .simulate_one(
                    native_source(&circuit),
                    1000,
                    42,
                    &opts,
                    explicit_backend.simulator.parallel_threshold,
                    usize::MAX,
                    explicit_backend.cancel_epoch(),
                )
                .unwrap(),
        );
    }

    #[test]
    fn accepts_qasm2_strings() {
        let qasm = ParameterizedCircuit::new(1)
            .x(0)
            .measure_all()
            .assign_parameters(&[])
            .unwrap()
            .try_to_qasm2()
            .unwrap();
        let backend = NativeStatevectorBackend::new(0);
        let counts = backend
            .simulate_one(
                native_source(&BoundCircuit::Qasm2(qasm)),
                128,
                1,
                &TranspileOptions::default(),
                backend.simulator.parallel_threshold,
                usize::MAX,
                backend.cancel_epoch(),
            )
            .unwrap();
        // X|0> = |1>: every shot reads "1".
        assert_eq!(counts.get("1"), Some(&128));
    }

    /// The Qasm2 path (parsed in Rust) and the Native path yield identical counts
    /// for the same circuit and seed under the identity transpiler.
    #[test]
    fn qasm2_path_matches_native_path() {
        let backend = NativeStatevectorBackend::new(0);
        let opts = TranspileOptions::default();
        let native = backend
            .simulate_one(
                native_source(&BoundCircuit::Native(bell())),
                1000,
                5,
                &opts,
                backend.simulator.parallel_threshold,
                usize::MAX,
                backend.cancel_epoch(),
            )
            .unwrap();
        let qasm = backend
            .simulate_one(
                native_source(&BoundCircuit::Qasm2(bell().try_to_qasm2().unwrap())),
                1000,
                5,
                &opts,
                backend.simulator.parallel_threshold,
                usize::MAX,
                backend.cancel_epoch(),
            )
            .unwrap();
        assert_eq!(native, qasm);
    }

    /// Regression (issue #83): under the identity transpiler, the `Qasm2` path
    /// of `transpiled` returns the *exact input bytes* without parsing and
    /// re-serializing. The input carries a comment (dropped on parse) and
    /// non-canonical spacing, so a parse + re-emit round trip provably changes
    /// the bytes — asserting byte-identity therefore proves the parse was
    /// skipped, not merely that the QASM happens to be stable.
    #[test]
    fn qasm2_identity_path_returns_input_bytes_without_reserializing() {
        let original = "OPENQASM 2.0;\n\
             include \"qelib1.inc\";\n\
             // this comment is dropped when the QASM is parsed\n\
             qreg q[2];\n\
             h q[0];\n\
             cx q[0], q[1];\n"
            .to_string();

        // Premise check: a naive parse + re-emit really would change the bytes,
        // so the byte-identity assertion below is meaningful.
        let reserialized = ParameterizedCircuit::from_qasm2(&original)
            .and_then(|pc| pc.assign_parameters(&[]))
            .unwrap()
            .try_to_qasm2()
            .unwrap();
        assert_ne!(
            reserialized, original,
            "test premise: this QASM must not round-trip byte-identically"
        );

        let out = BoundCircuit::Qasm2(original.clone())
            .transpiled(&IdentityTranspiler, &TranspileOptions::default());
        match out {
            BoundCircuit::Qasm2(text) => assert_eq!(text, original),
            _ => panic!("expected the original Qasm2 variant to be preserved"),
        }
    }

    /// An unparseable / unsupported QASM string is passed through untouched by
    /// the transpile helper instead of panicking (best-effort contract).
    #[test]
    fn unparseable_qasm_passes_through_without_panic() {
        let original = "this is definitely not valid openqasm".to_string();
        let out = BoundCircuit::Qasm2(original.clone())
            .transpiled(&IdentityTranspiler, &TranspileOptions::default());
        match out {
            BoundCircuit::Qasm2(text) => assert_eq!(text, original),
            _ => panic!("expected the original Qasm2 variant to be preserved"),
        }
    }

    /// End-to-end: the `opt_level` set in [`ExecutionConfig`] reaches the
    /// injected transpiler's `transpile` as a [`TranspileOptions`] argument.
    #[test]
    fn opt_level_reaches_transpiler() {
        let seen = Arc::new(AtomicU8::new(0xFF));
        let backend = NativeStatevectorBackend::with_transpiler(
            0,
            Box::new(RecordingTranspiler {
                seen: Arc::clone(&seen),
            }),
        );
        let cfg = config_with(OptLevel::Heavy);
        backend
            .run_circuits(&[BoundCircuit::Native(bell())], &cfg.run_params())
            .unwrap();
        assert_eq!(seen.load(Ordering::SeqCst), OptLevel::Heavy as u8);
    }

    /// End-to-end: an injected non-identity strategy is actually applied inside
    /// `run_circuits`. The appended `barrier` is a simulation no-op, so the
    /// counts remain the correlated Bell outcomes — the rewrite is exercised via
    /// the injection point, not observed as wrong results.
    #[test]
    fn injected_strategy_runs_through_run_circuits() {
        let backend = NativeStatevectorBackend::with_transpiler(0, Box::new(BarrierTranspiler));
        let cfg = config_with(OptLevel::default());
        let counts = backend
            .run_circuits(&[BoundCircuit::Native(bell())], &cfg.run_params())
            .unwrap();
        assert_eq!(counts.len(), 1);
        let total: u64 = counts[0].values().sum();
        assert_eq!(total, u64::from(cfg.shots));
        for key in counts[0].keys() {
            assert!(key == "00" || key == "11", "unexpected outcome {key}");
        }
    }

    /// P1-memory (plan §4.5): capping concurrent statevectors must be a pure
    /// resource bound — the counts are byte-identical to the single unbounded
    /// `par_iter` for *every* cap, because the per-circuit seed is fixed up front
    /// (`circuit_seed(base_seed, block_start + i)`) and gate-vs-circuit parallelism is
    /// numerically identical. The batch is sized past the thread pool so the full
    /// path takes the `usize::MAX` gate-threshold branch while the small-cap
    /// windows take the default branch, pinning that this threshold flip changes
    /// nothing. Each backend gets a fresh seed block, so all runs start at 0.
    #[test]
    fn capped_batches_match_the_full_batch_byte_for_byte() {
        let cfg = config_with(OptLevel::default());
        let n = rayon::current_num_threads() + 3;
        // Identical circuits, but each index draws its own seed, so the output
        // vector is order- and seed-sensitive: a mis-seeded or reordered window
        // would change it.
        let batch: Vec<BoundCircuit> = (0..n).map(|_| BoundCircuit::Native(uniform3())).collect();

        // Reference: whole batch in one window (cap >= len => fast path).
        let full = NativeStatevectorBackend::new(2024)
            .run_batch_with_cap(
                sources(&batch),
                &cfg.run_params(),
                usize::MAX,
                usize::MAX,
                0,
            )
            .unwrap();
        assert_eq!(full.len(), n);

        for cap in [1usize, 2, 3, n - 1, n, n + 100] {
            let capped = NativeStatevectorBackend::new(2024)
                .run_batch_with_cap(sources(&batch), &cfg.run_params(), cap, usize::MAX, 0)
                .unwrap();
            assert_eq!(
                capped, full,
                "cap={cap} must yield byte-identical counts to the full batch"
            );
        }
    }

    /// A dynamic circuit's share of the budget: as many statevectors as fit,
    /// at most its factor, at least 1; the engine keeps one free for the
    /// transient of storing or restoring a branch.
    #[test]
    fn live_allowance_and_engine_max_live() {
        use polypus_backend::BudgetSource;
        let mib = MemBudget {
            bytes: 1 << 20,
            source: BudgetSource::Explicit,
        };
        // 14 qubits = 256 KiB: four fit in 1 MiB.
        assert_eq!(live_allowance(mib, 14, 12), 4);
        assert_eq!(live_allowance(mib, 14, 3), 3);
        assert_eq!(live_allowance(mib, 14, 1), 1);
        // One fits exactly, or none: still one, recomputing every branch.
        assert_eq!(live_allowance(mib, 16, 12), 1);
        assert_eq!(live_allowance(mib, 20, 12), 1);
        assert_eq!(live_allowance(mib, 200, 12), 1);
        assert_eq!(live_allowance(mib, 14, 0), 1);
        assert_eq!(engine_max_live(12), 11);
        assert_eq!(engine_max_live(4), 3);
        assert_eq!(engine_max_live(2), 1);
        assert_eq!(engine_max_live(1), 1);
        // A terminal batch plans with 1, a dynamic one with live + 1.
        let batch_statevectors =
            |qcs: &[BoundCircuit], shots| batch_plan(qcs.iter().map(|qc| (qc, shots))).1;
        let feedforward = |shots| {
            batch_statevectors(
                &[
                    BoundCircuit::Native(bell()),
                    BoundCircuit::Native(
                        ParameterizedCircuit::new(2)
                            .h(0)
                            .measure(0, 0)
                            .if_bit(0, GateInstruction::X(1))
                            .measure(1, 1)
                            .assign_parameters(&[])
                            .unwrap(),
                    ),
                ],
                shots,
            )
        };
        assert_eq!(batch_statevectors(&[BoundCircuit::Native(bell())], 1024), 1);
        assert_eq!(batch_statevectors(&[], 1024), 1);
        // One split: live_statevectors(1024, 1) = 2, planned as 3.
        assert_eq!(feedforward(1024), 3);
        assert_eq!(feedforward(1), 2);
    }

    /// Contract C-7 for dynamic circuits: the `max_live` a batch runs with
    /// (from the memory budget, through `live_allowance` and
    /// `engine_max_live`) changes how many branches are stored and how many
    /// are recomputed, never the counts. With 1 nothing is stored; with 2 one
    /// sibling at a time; `usize::MAX` stores every pending branch.
    /// `run_circuits`, which derives its own `max_live` from the active
    /// budget, gives the same counts.
    #[test]
    fn dynamic_counts_do_not_depend_on_max_live() {
        let mut pc = ParameterizedCircuit::new(3);
        for k in 0..4 {
            pc = pc
                .ry(0, 0.3 + 0.4 * k as f64)
                .measure(0, k)
                .if_bit(k, GateInstruction::X(1))
                .h(2)
                .cx(2, 1)
                .measure(1, 4 + k)
                .reset(1);
        }
        let dynamic = pc.measure(2, 8).assign_parameters(&[]).unwrap();
        assert!(dynamic.is_dynamic());
        let batch = vec![
            BoundCircuit::Native(dynamic.clone()),
            BoundCircuit::Native(bell()),
            BoundCircuit::Native(dynamic),
        ];
        let params = RunParams {
            id: "max-live".to_string(),
            shots: 1024,
            seed: Some(11),
            opt_level: OptLevel::default(),
        };
        let reference = NativeStatevectorBackend::new(11)
            .run_batch_with_cap(sources(&batch), &params, usize::MAX, usize::MAX, 0)
            .unwrap();
        for max_live in [1, 2] {
            let counts = NativeStatevectorBackend::new(11)
                .run_batch_with_cap(sources(&batch), &params, usize::MAX, max_live, 0)
                .unwrap();
            assert_eq!(counts, reference, "max_live {max_live}");
        }
        let run = NativeStatevectorBackend::new(11)
            .run_circuits(&batch, &params)
            .unwrap();
        assert_eq!(run, reference);
    }

    /// Issue #215: a circuit whose statevector does not fit in a *known* budget is
    /// refused with `InsufficientMemory` (never started), a fallback budget never
    /// refuses, and a width above the qubit ceiling is left to the simulator's own
    /// ceiling error. The budget is passed explicitly, so this is independent of
    /// the host and of `POLYPUS_MEM_BUDGET`.
    #[test]
    fn check_memory_refuses_only_what_a_known_budget_cannot_hold() {
        use polypus_backend::BudgetSource;
        let backend = NativeStatevectorBackend::new(0);
        let one_mib = |source| MemBudget {
            bytes: 1 << 20,
            source,
        };
        for source in [BudgetSource::Explicit, BudgetSource::Detected] {
            let err = backend
                .check_memory_against(20, one_mib(source))
                .unwrap_err();
            assert!(
                matches!(&err, BackendError::InsufficientMemory(e)
                    if e.num_qubits == 20 && e.required_bytes == 16 << 20 && e.source == source),
                "expected InsufficientMemory, got {err:?}"
            );
            // 16 qubits = 1 MiB: fits exactly.
            assert!(backend.check_memory_against(16, one_mib(source)).is_ok());
            // Above the ceiling: the simulator's TooManyQubits stays the error.
            assert!(backend
                .check_memory_against(polypus_sim::MAX_QUBITS + 1, one_mib(source))
                .is_ok());
        }
        assert!(backend
            .check_memory_against(30, one_mib(BudgetSource::Fallback))
            .is_ok());
    }

    /// Issue #428: above 30 qubits a known budget decides (refused before
    /// allocating when the statevector does not fit, let through when it
    /// does), while the blind fallback keeps 30 as the ceiling, with the
    /// simulator's ceiling error plus the `POLYPUS_MEM_BUDGET` hint. Above the
    /// simulator's own ceiling its error stays the one a run fails with.
    #[test]
    fn above_30_qubits_a_known_budget_decides_and_the_fallback_keeps_30_428() {
        use polypus_backend::mem_budget::FALLBACK_MAX_QUBITS;
        use polypus_backend::BudgetSource;
        let backend = NativeStatevectorBackend::new(0);
        let wide = FALLBACK_MAX_QUBITS + 4; // 34 qubits: 256 GiB
        let budget = |bytes, source| MemBudget { bytes, source };
        for source in [BudgetSource::Explicit, BudgetSource::Detected] {
            // 1 TiB holds it: no longer refused by a fixed constant.
            assert!(backend
                .check_memory_against(wide, budget(1 << 40, source))
                .is_ok());
            // 64 GiB does not: InsufficientMemory, before anything is allocated.
            let refused = backend
                .check_memory_against(wide, budget(64 << 30, source))
                .unwrap_err();
            assert!(
                matches!(&refused, BackendError::InsufficientMemory(e)
                    if e.num_qubits == wide && e.source == source),
                "{refused:?}"
            );
        }
        // The fallback (no limit detected): 30 still runs, 31 is the ceiling
        // error it always was, now naming the opt-in.
        let fallback = budget(16 << 30, BudgetSource::Fallback);
        assert!(backend
            .check_memory_against(FALLBACK_MAX_QUBITS, fallback)
            .is_ok());
        for n in [FALLBACK_MAX_QUBITS + 1, wide, polypus_sim::MAX_QUBITS] {
            let refused = backend.check_memory_against(n, fallback).unwrap_err();
            let BackendError::NativeCircuit(message) = &refused else {
                panic!("expected the ceiling error, got {refused:?}");
            };
            assert!(
                message.contains(&format!("requests {n} qubits")),
                "{message}"
            );
            assert!(message.contains("at most 30"), "{message}");
            assert!(message.contains("POLYPUS_MEM_BUDGET"), "{message}");
            // The adjoint gradient goes through the same gate.
            assert!(backend.adjoint_fits_against(n, fallback).is_err());
        }
        // Above the simulator's ceiling, its own error (from the run) stays.
        assert!(backend
            .check_memory_against(polypus_sim::MAX_QUBITS + 1, fallback)
            .is_ok());
        // An exact kernel of states wider than 30 is refused the same way.
        let rows = vec![ParameterizedCircuit::new(FALLBACK_MAX_QUBITS + 1)
            .h(0)
            .assign_parameters(&[])
            .unwrap()];
        let refused = backend
            .fidelity_matrix_against(&rows, None, None, fallback)
            .unwrap_err();
        assert!(
            matches!(&refused, BackendError::NativeCircuit(m) if m.contains("POLYPUS_MEM_BUDGET")),
            "{refused:?}"
        );
    }

    /// The ceiling error is still what a circuit above `MAX_QUBITS` gets from
    /// `run_circuits` (the memory check does not pre-empt it).
    #[test]
    fn run_circuits_above_the_ceiling_keeps_the_ceiling_error() {
        let backend = NativeStatevectorBackend::new(0);
        let too_wide = BoundCircuit::Native(
            ParameterizedCircuit::new(polypus_sim::MAX_QUBITS + 1)
                .measure_all()
                .assign_parameters(&[])
                .unwrap(),
        );
        let err = backend
            .run_circuits(
                &[too_wide],
                &RunParams {
                    id: "ceiling".to_string(),
                    shots: 8,
                    seed: Some(1),
                    opt_level: OptLevel::default(),
                },
            )
            .unwrap_err();
        assert!(
            matches!(&err, BackendError::NativeCircuit(m) if m.contains("qubits")),
            "expected the ceiling error, got {err:?}"
        );
    }

    /// `check_resources` reports the ceiling error a run fails with, and lets a
    /// circuit within the ceiling and the budget through.
    #[test]
    fn check_resources_reports_the_ceiling_error_of_a_run() {
        let backend = NativeStatevectorBackend::new(0);
        let too_wide = BoundCircuit::Native(
            ParameterizedCircuit::new(polypus_sim::MAX_QUBITS + 1)
                .measure_all()
                .assign_parameters(&[])
                .unwrap(),
        );
        let checked = NativeStatevectorBackend::check_resources(&too_wide).unwrap_err();
        let run = backend
            .run_circuits(
                &[too_wide],
                &RunParams {
                    id: "ceiling".to_string(),
                    shots: 8,
                    seed: Some(1),
                    opt_level: OptLevel::default(),
                },
            )
            .unwrap_err();
        assert!(matches!(&checked, BackendError::NativeCircuit(_)));
        assert_eq!(checked.to_string(), run.to_string());
        NativeStatevectorBackend::check_resources(&BoundCircuit::Native(bell())).unwrap();
    }

    /// Issue #147: a high-qubit batch that cannot fit in the memory budget is
    /// reported with the memory cap `run_circuits` enforces internally, so the
    /// planner can split it into memory-safe waves. A 40-qubit statevector is
    /// 16 TiB — beyond any budget this test can meet, detected or explicit (issue
    /// #215 made the default host-dependent, so the historical 30 qubits vs. a
    /// fixed 16 GiB no longer pins the outcome) — so only one fits at a time, and a
    /// 4-circuit batch cannot be held at once ⇒ cap 1 — **regardless of the host
    /// core count** (this is the single-core regression from issue #147, so the
    /// test deliberately does not guard on the thread count). The arithmetic for an
    /// explicit budget is pinned by `polypus-backend`'s `wave_concurrency_tests`.
    /// The circuit is zero-gate and never simulated, so this costs nothing. Crucially the
    /// batch-agnostic `capabilities()` is left at its unbounded default, proving
    /// the change is purely additive.
    #[test]
    fn capabilities_for_exposes_the_memory_cap_leaving_capabilities_unchanged() {
        let wide = BoundCircuit::Native(
            ParameterizedCircuit::new(40)
                .assign_parameters(&[])
                .unwrap(),
        );
        let tasks: Vec<CircuitTask> = (0..4)
            .map(|_| CircuitTask {
                circuit: &wide,
                shots: 8,
            })
            .collect();
        let backend = NativeStatevectorBackend::new(0);

        let cap = backend.capabilities_for(&tasks).unwrap().max_concurrency;
        assert_eq!(
            cap, 1,
            "a 40-qubit statevector (16 TiB) admits one at a time under any budget"
        );
        assert!(
            cap < tasks.len(),
            "the cap must force more than one wave for this batch"
        );

        // The frozen, batch-agnostic seam is untouched.
        assert_eq!(backend.capabilities().max_concurrency, usize::MAX);
        assert!(backend.capabilities().supports_shot_distribution);
    }

    /// A low-qubit batch fits comfortably in the memory budget, so it is reported
    /// as a **single unbounded wave** — the planner hands the whole batch to the
    /// backend in one call (which parallelises internally), with no per-wave
    /// chunking overhead — regardless of the host core count.
    #[test]
    fn capabilities_for_keeps_a_single_wave_at_low_qubits() {
        let small =
            BoundCircuit::Native(ParameterizedCircuit::new(4).assign_parameters(&[]).unwrap());
        let tasks: Vec<CircuitTask> = (0..8)
            .map(|_| CircuitTask {
                circuit: &small,
                shots: 8,
            })
            .collect();
        let cap = NativeStatevectorBackend::new(0)
            .capabilities_for(&tasks)
            .unwrap()
            .max_concurrency;
        assert_eq!(cap, usize::MAX);
    }

    /// Native counterpart of local.rs's `widest_qubits_picks_the_largest_circuit`:
    /// `representative_qubits` budgets for the largest statevector in a mixed batch.
    /// The `Native`/`Qasm2` widths are read GIL-free; a `Qiskit` circuit — which
    /// this backend rejects at execution — contributes nothing, so it must not raise
    /// the budget; an empty batch yields 0.
    #[test]
    fn representative_qubits_picks_the_largest_circuit() {
        use pyo3::prelude::*;

        let small = ParameterizedCircuit::new(2)
            .h(0)
            .measure_all()
            .assign_parameters(&[])
            .unwrap();
        let big = ParameterizedCircuit::new(7)
            .h(0)
            .measure_all()
            .assign_parameters(&[])
            .unwrap();

        // Include a Qiskit variant: the native backend cannot read it, so despite
        // standing in for an arbitrarily wide circuit it contributes nothing.
        pyo3::Python::initialize();
        Python::attach(|py| {
            let batch = vec![
                BoundCircuit::Native(small),
                BoundCircuit::Qasm2(big.try_to_qasm2().unwrap()),
                crate::QiskitCircuit::into_bound(py.None()),
            ];
            assert_eq!(representative_qubits(&batch), 7);
            let read: Vec<ReadCircuit<'_>> = batch.iter().map(read_circuit).collect();
            assert_eq!(widest_read(&read), 7);
        });
        assert_eq!(representative_qubits(&[]), 0);
        assert_eq!(widest_read(&[]), 0);
    }

    /// Acceptance criterion (defect #1), positive half: the *same explicit
    /// seed* reproduces byte-identical counts across two independent backends,
    /// regardless of the run `id` (which no longer feeds the RNG).
    #[test]
    fn same_seed_reproduces_counts() {
        let cfg = config_with(OptLevel::default());
        let a = NativeStatevectorBackend::new(2024);
        let b = NativeStatevectorBackend::new(2024);
        let batch = vec![BoundCircuit::Native(bell())];
        assert_eq!(
            a.run_circuits(&batch, &cfg.run_params()).unwrap(),
            b.run_circuits(&batch, &cfg.run_params()).unwrap()
        );
    }

    /// Contract C-7 (#411): every call of a run gets its own stream. Two calls of
    /// one backend with the same batch sample differently, and a fresh backend
    /// with the same seed replays the sequence.
    #[test]
    fn consecutive_calls_get_their_own_streams() {
        let cfg = config_with(OptLevel::default());
        let batch = vec![BoundCircuit::Native(uniform3())];
        let run = |backend: &NativeStatevectorBackend| {
            backend.run_circuits(&batch, &cfg.run_params()).unwrap()
        };
        let a = NativeStatevectorBackend::new(2024);
        let (first, second) = (run(&a), run(&a));
        assert_ne!(first, second);
        let b = NativeStatevectorBackend::new(2024);
        assert_eq!((run(&b), run(&b)), (first, second));
    }

    /// Issue #348: neighbouring base seeds must not share sampling streams
    /// shifted by one circuit. With the former `base_seed + index` scheme,
    /// circuit `k` of seed `s` replayed circuit `k-1` of seed `s+1`.
    #[test]
    fn neighbouring_seeds_do_not_share_shifted_streams() {
        for s in [0u64, 1, 42, 2024, u64::MAX - 1] {
            for k in 1..64u64 {
                assert_ne!(circuit_seed(s, k), circuit_seed(s.wrapping_add(1), k - 1));
            }
        }

        let cfg = config_with(OptLevel::default());
        let batch: Vec<BoundCircuit> = (0..4).map(|_| BoundCircuit::Native(uniform3())).collect();
        let a = NativeStatevectorBackend::new(42)
            .run_circuits(&batch, &cfg.run_params())
            .unwrap();
        let b = NativeStatevectorBackend::new(43)
            .run_circuits(&batch, &cfg.run_params())
            .unwrap();
        for k in 1..batch.len() {
            assert_ne!(
                a[k],
                b[k - 1],
                "circuit {k} of seed 42 == circuit {} of seed 43",
                k - 1
            );
        }
    }

    /// The per-circuit seed map is pinned: a change would silently move every
    /// count for a fixed seed (C-7), so it must be deliberate.
    #[test]
    fn circuit_seed_is_pinned() {
        // SplitMix64 seeded with state 0: first output (reference value).
        assert_eq!(circuit_seed(0, 0), 0xE220_A839_7B1D_CDAF);
        let seeds: std::collections::HashSet<u64> = (0..1000).map(|k| circuit_seed(7, k)).collect();
        assert_eq!(seeds.len(), 1000);
    }

    /// Distinct seeds produce distinct counts: the seed genuinely drives the
    /// sampling stream (guards against the seed being ignored).
    #[test]
    fn distinct_seeds_produce_distinct_counts() {
        let cfg = config_with(OptLevel::default());
        let a = NativeStatevectorBackend::new(1);
        let b = NativeStatevectorBackend::new(2);
        let batch = vec![BoundCircuit::Native(uniform3())];
        assert_ne!(
            a.run_circuits(&batch, &cfg.run_params()).unwrap(),
            b.run_circuits(&batch, &cfg.run_params()).unwrap()
        );
    }

    /// Acceptance criterion (defect #1), negative half: with **no explicit
    /// seed**, two runs sharing the *same `id`* must NOT reproduce each other —
    /// the shot noise is real noise, not an artefact of hashing the `id`.
    /// `create_backend` draws a fresh OS-entropy seed for each `LocalNative`
    /// backend when `config.seed` is `None`. Asserting inequality of the full
    /// eight-outcome counts dict (not a single statistic) keeps this
    /// non-flaky. This is the exact inversion of the removed
    /// `seeding_is_reproducible_per_id`, which encoded the bug.
    /// Fast path (defect #3): `run_shots_distributed` conserves the total shots
    /// across batches (C-3) and is deterministic for a fixed base seed (C-7).
    #[test]
    fn run_shots_distributed_conserves_shots_and_is_deterministic() {
        let cfg = config_with(OptLevel::default());
        let batches = [3u32, 3, 2]; // 8 shots over 3 "QPUs", uneven split.
        let out = NativeStatevectorBackend::new(2024)
            .run_shots_distributed(&BoundCircuit::Native(bell()), &batches, &cfg.run_params())
            .unwrap();
        assert_eq!(out.len(), batches.len());
        let total: u64 = out.iter().flat_map(|m| m.values()).sum();
        assert_eq!(total, u64::from(batches.iter().sum::<u32>()));
        // Same base seed reproduces byte-identical batches.
        let again = NativeStatevectorBackend::new(2024)
            .run_shots_distributed(&BoundCircuit::Native(bell()), &batches, &cfg.run_params())
            .unwrap();
        assert_eq!(out, again);
        for m in &out {
            for k in m.keys() {
                assert!(k == "00" || k == "11", "unexpected outcome {k}");
            }
        }
    }

    /// Fast path equivalence (C-7): the single-evolution path yields
    /// byte-identical counts to sampling each batch through `run_circuits` with
    /// the same contiguous seed block (batch `i` uses seed index `i`). The
    /// optimisation changes performance, never results.
    #[test]
    fn run_shots_distributed_matches_run_circuits_per_batch() {
        let batches = [5u32, 5, 4];
        let fast = NativeStatevectorBackend::new(99)
            .run_shots_distributed(
                &BoundCircuit::Native(bell()),
                &batches,
                &config_with(OptLevel::default()).run_params(),
            )
            .unwrap();

        // Reference: one backend seeded 99, one single-circuit `run_circuits`
        // call per batch, so call `i` draws seed index `i` — the exact seed the
        // fast path reserves for replica `i`.
        let reference_backend = NativeStatevectorBackend::new(99);
        let reference: Vec<_> = batches
            .iter()
            .map(|&shots| {
                let mut cfg = config_with(OptLevel::default());
                cfg.shots = shots;
                reference_backend
                    .run_circuits(&[BoundCircuit::Native(bell())], &cfg.run_params())
                    .unwrap()
                    .remove(0)
            })
            .collect();

        assert_eq!(fast, reference);
    }

    /// A zero-shot batch samples nothing (empty map), so shots stay conserved
    /// even when `shots < n_qpus` (some replicas get `base = 0`).
    #[test]
    fn run_shots_distributed_zero_batch_is_empty() {
        let cfg = config_with(OptLevel::default());
        let out = NativeStatevectorBackend::new(1)
            .run_shots_distributed(
                &BoundCircuit::Native(bell()),
                &[1u32, 0, 0],
                &cfg.run_params(),
            )
            .unwrap();
        assert_eq!(out.len(), 3);
        assert!(out[1].is_empty() && out[2].is_empty());
        let total: u64 = out.iter().flat_map(|m| m.values()).sum();
        assert_eq!(total, 1);
    }

    /// Regression (issue #218, C-3): a circuit with no measurement instruction
    /// is read out on the full quantum register, `num_qubits` wide, whatever
    /// classical registers it declares — narrower, as wide or wider than the
    /// quantum one — on both the batch and the shot-distributed paths.
    #[test]
    fn unmeasured_circuit_is_num_qubits_wide_whatever_its_cregs() {
        let header = "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[3];\n";
        let cfg = config_with(OptLevel::default());
        for cregs in [
            "",
            "creg c[1];\n",
            "creg c[3];\n",
            "creg c[5];\n",
            "creg a[2];\ncreg b[4];\n",
        ] {
            let qasm = format!("{header}{cregs}x q[0];\nx q[2];\n");
            let circuit = BoundCircuit::Qasm2(qasm);
            let backend = NativeStatevectorBackend::new(3);
            let batch = backend
                .run_circuits(std::slice::from_ref(&circuit), &cfg.run_params())
                .unwrap();
            assert_eq!(
                batch,
                vec![HashMap::from([("101".to_string(), 500)])],
                "{cregs:?}"
            );
            let distributed = backend
                .run_shots_distributed(&circuit, &[7, 5], &cfg.run_params())
                .unwrap();
            assert_eq!(
                distributed,
                vec![
                    HashMap::from([("101".to_string(), 7)]),
                    HashMap::from([("101".to_string(), 5)]),
                ],
                "{cregs:?}"
            );
        }
    }

    /// `format_counts` itself: the width follows the measurement instructions,
    /// so the same raw state formats `num_qubits` wide without them and
    /// `num_clbits` wide with them.
    #[test]
    fn format_counts_width_follows_measurement_instructions() {
        let unmeasured = ParameterizedCircuit::new(3)
            .x(0)
            .assign_parameters(&[])
            .unwrap();
        let raw = HashMap::from([(1usize, 4u64)]);
        assert_eq!(
            format_counts(&unmeasured, None, raw.clone()),
            HashMap::from([("001".to_string(), 4)])
        );
        let measured = ParameterizedCircuit::new(3)
            .x(0)
            .measure(0, 4)
            .assign_parameters(&[])
            .unwrap();
        assert_eq!(
            format_counts(&measured, None, raw),
            HashMap::from([("00001".to_string(), 4)])
        );
    }

    /// Ruling R10: an `IfBit` or a `Reset` is not a measurement, so a circuit
    /// with only those is read out in full, `num_qubits` wide.
    #[test]
    fn dynamic_circuit_without_a_measurement_is_num_qubits_wide() {
        let conditioned = ParameterizedCircuit::new(2)
            .x(0)
            .if_bit(0, GateInstruction::X(1))
            .assign_parameters(&[])
            .unwrap();
        let raw = HashMap::from([(1usize, 4u64)]);
        assert_eq!(
            format_counts(&conditioned, None, raw.clone()),
            HashMap::from([("01".to_string(), 4)])
        );
        assert_eq!(
            format_counts(&conditioned, Some(5), raw),
            HashMap::from([("01".to_string(), 4)])
        );
    }

    /// Regression (issue #251, C-3): a measured circuit's width is the declared
    /// classical width when there is one and it is larger than `num_clbits`;
    /// an equal one changes nothing, and a measurement-free circuit stays
    /// `num_qubits` wide whatever it declares.
    #[test]
    fn format_counts_width_follows_the_declared_clbits() {
        let raw = HashMap::from([(1usize, 4u64)]);
        let measured = ParameterizedCircuit::new(3)
            .x(0)
            .measure(0, 4)
            .assign_parameters(&[])
            .unwrap();
        assert_eq!(
            format_counts(&measured, Some(7), raw.clone()),
            HashMap::from([("0000001".to_string(), 4)])
        );
        assert_eq!(
            format_counts(&measured, Some(5), raw.clone()),
            HashMap::from([("00001".to_string(), 4)])
        );
        let unmeasured = ParameterizedCircuit::new(3)
            .x(0)
            .assign_parameters(&[])
            .unwrap();
        assert_eq!(
            format_counts(&unmeasured, Some(7), raw),
            HashMap::from([("001".to_string(), 4)])
        );
    }

    /// Regression (issue #251, C-3): an OpenQASM program with measurements is
    /// keyed at the classical width it declares (the sum of its `creg`s), as on
    /// Aer, not at `max(cbit) + 1` — on the batch and the shot-distributed
    /// paths alike, including a program the importer collapses to `MeasureAll`.
    #[test]
    fn measured_qasm_is_keyed_at_its_declared_clbit_width() {
        let header = "OPENQASM 2.0;\ninclude \"qelib1.inc\";\n";
        let cfg = config_with(OptLevel::default());
        let cases = [
            (
                "qreg q[2];\ncreg c[3];\nx q[0];\nmeasure q[0] -> c[1];\n",
                "010",
            ),
            (
                "qreg q[2];\ncreg c[3];\nx q[0];\nmeasure q[0] -> c[0];\n",
                "001",
            ),
            (
                "qreg q[2];\ncreg a[2];\ncreg b[3];\nx q[1];\nmeasure q[1] -> a[1];\n",
                "00010",
            ),
            (
                "qreg q[2];\ncreg c[4];\nx q[1];\nmeasure q[0] -> c[0];\nmeasure q[1] -> c[1];\n",
                "0010",
            ),
        ];
        for (body, key) in cases {
            let qasm = format!("{header}{body}");
            let circuit = BoundCircuit::Qasm2(qasm);
            let backend = NativeStatevectorBackend::new(5);
            let batch = backend
                .run_circuits(std::slice::from_ref(&circuit), &cfg.run_params())
                .unwrap();
            assert_eq!(
                batch,
                vec![HashMap::from([(key.to_string(), 500)])],
                "{body:?}"
            );
            let distributed = backend
                .run_shots_distributed(&circuit, &[7, 5], &cfg.run_params())
                .unwrap();
            assert_eq!(
                distributed,
                vec![
                    HashMap::from([(key.to_string(), 7)]),
                    HashMap::from([(key.to_string(), 5)]),
                ],
                "{body:?}"
            );
        }
        // The last case really is the collapsed `MeasureAll` shape.
        let collapsed =
            ParameterizedCircuit::from_qasm2(&format!("{header}{}", cases[3].0)).unwrap();
        assert_eq!(collapsed.gates().last(), Some(&GateInstruction::MeasureAll));
    }

    /// A `Native` circuit has no declared registers: its counts keep the
    /// implicit `max(cbit) + 1` width on both paths (issue #251 changes only
    /// OpenQASM input).
    #[test]
    fn native_circuit_keeps_the_implicit_clbit_width() {
        let cfg = config_with(OptLevel::default());
        let circuit = BoundCircuit::Native(
            ParameterizedCircuit::new(2)
                .x(0)
                .measure(0, 1)
                .assign_parameters(&[])
                .unwrap(),
        );
        let backend = NativeStatevectorBackend::new(5);
        let batch = backend
            .run_circuits(std::slice::from_ref(&circuit), &cfg.run_params())
            .unwrap();
        assert_eq!(batch, vec![HashMap::from([("10".to_string(), 500)])]);
        let distributed = backend
            .run_shots_distributed(&circuit, &[7, 5], &cfg.run_params())
            .unwrap();
        assert_eq!(
            distributed,
            vec![
                HashMap::from([("10".to_string(), 7)]),
                HashMap::from([("10".to_string(), 5)]),
            ]
        );
    }

    /// An imported circuit keeps the width its source declares through
    /// binding, even through a transpiler that rebuilds it without that width.
    #[test]
    fn imported_native_circuit_keeps_its_declared_clbit_width() {
        struct RebuildingTranspiler;
        impl Transpiler for RebuildingTranspiler {
            fn transpile(
                &self,
                circuit: &ConcreteCircuit,
                _: &TranspileOptions,
            ) -> ConcreteCircuit {
                ConcreteCircuit::new(circuit.num_qubits(), circuit.gates().to_vec())
            }
        }
        let qasm = "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[2];\ncreg c[3];\nx q[0];\nmeasure q[0] -> c[1];\n";
        let circuit = BoundCircuit::Native(
            ParameterizedCircuit::from_qasm2(qasm)
                .unwrap()
                .assign_parameters(&[])
                .unwrap(),
        );
        let cfg = config_with(OptLevel::default());
        for backend in [
            NativeStatevectorBackend::new(5),
            NativeStatevectorBackend::with_transpiler(5, Box::new(RebuildingTranspiler)),
        ] {
            let batch = backend
                .run_circuits(std::slice::from_ref(&circuit), &cfg.run_params())
                .unwrap();
            assert_eq!(batch, vec![HashMap::from([("010".to_string(), 500)])]);
            let distributed = backend
                .run_shots_distributed(&circuit, &[3], &cfg.run_params())
                .unwrap();
            assert_eq!(distributed, vec![HashMap::from([("010".to_string(), 3)])]);
        }
    }

    /// A non-identity transpiler rebuilds the circuit; the declared width must
    /// survive it, so the injected strategy cannot change the keys.
    #[test]
    fn declared_clbit_width_survives_a_transpiler() {
        let qasm = "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[2];\ncreg c[3];\nx q[0];\nmeasure q[0] -> c[1];\n";
        let circuit = BoundCircuit::Qasm2(qasm.to_string());
        let cfg = config_with(OptLevel::default());
        let backend = NativeStatevectorBackend::with_transpiler(5, Box::new(BarrierTranspiler));
        let batch = backend
            .run_circuits(std::slice::from_ref(&circuit), &cfg.run_params())
            .unwrap();
        assert_eq!(batch, vec![HashMap::from([("010".to_string(), 500)])]);
        let distributed = backend
            .run_shots_distributed(&circuit, &[3], &cfg.run_params())
            .unwrap();
        assert_eq!(distributed, vec![HashMap::from([("010".to_string(), 3)])]);
    }

    /// `check_circuit` accepts and rejects exactly what execution does, with the
    /// same error, and simulates nothing.
    /// The native backend's verdict on `circuit` on all three paths — the
    /// pre-check, the batch and the shot-distributed one — which must agree.
    fn native_rejection(circuit: &BoundCircuit) -> String {
        let cfg = config_with(OptLevel::default());
        let backend = NativeStatevectorBackend::new(0);
        let checked = NativeStatevectorBackend::check_circuit(circuit);
        let run = backend.run_circuits(std::slice::from_ref(circuit), &cfg.run_params());
        let distributed = backend.run_shots_distributed(circuit, &[7, 5], &cfg.run_params());
        let messages: Vec<String> = [checked, run.map(|_| ()), distributed.map(|_| ())]
            .into_iter()
            .map(|result| match result {
                Err(BackendError::NativeCircuit(m)) => m,
                other => panic!("expected a NativeCircuit error, got {other:?}"),
            })
            .collect();
        assert!(messages.iter().all(|m| *m == messages[0]), "{messages:?}");
        messages[0].clone()
    }

    /// Issues #345 (b) and #346: a valid program measuring into `c[70]` used
    /// to shift the bit out of the `usize` key (wrong counts without overflow
    /// checks, a panic with them), and one declaring `creg c[65536]` panicked
    /// formatting its counts. Both are typed errors now, before simulating.
    #[test]
    fn a_classical_register_wider_than_the_counts_key_is_a_typed_error() {
        let header = "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[1];\n";
        let cases = [
            (
                format!("{header}creg c[71];\nx q[0];\nmeasure q[0] -> c[70];\n"),
                71,
            ),
            (
                format!("{header}creg c[65536];\nx q[0];\nmeasure q[0] -> c[0];\n"),
                65536,
            ),
        ];
        for (qasm, width) in cases {
            let message = native_rejection(&BoundCircuit::Qasm2(qasm));
            assert!(
                message.contains(&format!("is {width} bits wide")),
                "{message}"
            );
            assert!(
                message.contains(&format!("at most {MAX_CLBITS} bits")),
                "{message}"
            );
        }
        // A native circuit, with no declared register, the same.
        let native = ParameterizedCircuit::new(1)
            .x(0)
            .measure(0, 70)
            .assign_parameters(&[])
            .unwrap();
        let message = native_rejection(&BoundCircuit::Native(native));
        assert!(message.contains("is 71 bits wide"), "{message}");
    }

    /// The widest register the counts key holds runs, with the measured bit in
    /// its own place.
    #[test]
    fn a_classical_register_as_wide_as_the_counts_key_is_sampled_in_place() {
        let qasm = format!(
            "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[1];\ncreg c[{MAX_CLBITS}];\n\
             x q[0];\nmeasure q[0] -> c[{}];\n",
            MAX_CLBITS - 1
        );
        let cfg = config_with(OptLevel::default());
        let counts = NativeStatevectorBackend::new(0)
            .run_circuits(&[BoundCircuit::Qasm2(qasm)], &cfg.run_params())
            .unwrap();
        let key = format!("1{}", "0".repeat(MAX_CLBITS - 1));
        assert_eq!(counts[0].len(), 1);
        assert_eq!(counts[0].get(&key).copied(), Some(u64::from(cfg.shots)));
    }

    /// `bitstring` never panics on a width `format!` would refuse (`u16::MAX`
    /// and above), and bits beyond the key read 0.
    #[test]
    fn bitstring_pads_any_width_without_panicking() {
        assert_eq!(bitstring(0b101, 5), "00101");
        assert_eq!(bitstring(usize::MAX, 2), "11");
        let wide = bitstring(usize::MAX, 70_000);
        assert_eq!(wide.len(), 70_000);
        assert_eq!(wide.matches('1').count(), MAX_CLBITS);
        assert!(wide.ends_with('1') && wide.starts_with('0'));
    }

    #[test]
    fn check_circuit_matches_execution() {
        let header = "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[2];\ncreg c[2];\n";
        let cfg = config_with(OptLevel::default());
        let backend = NativeStatevectorBackend::new(0);
        let cases = [
            (format!("{header}h q[0];\nmeasure q -> c;\n"), None),
            // Dynamic programs import and run (ADR 0011).
            (format!("{header}reset q[0];\nmeasure q -> c;\n"), None),
            (format!("{header}measure q[0] -> c[0];\nx q[0];\n"), None),
            (
                format!("{header}if(c==1) x q[0];\n"),
                Some("this 'if' form is not supported"),
            ),
            (
                "not openqasm".to_string(),
                Some("could not parse OpenQASM 2.0"),
            ),
        ];
        for (qasm, rejection) in cases {
            let circuit = BoundCircuit::Qasm2(qasm);
            let checked = NativeStatevectorBackend::check_circuit(&circuit);
            let run = backend.run_circuits(std::slice::from_ref(&circuit), &cfg.run_params());
            match rejection {
                None => {
                    assert!(checked.is_ok());
                    assert!(run.is_ok());
                }
                Some(fragment) => {
                    let checked = checked.expect_err("rejected by the check").to_string();
                    let run = run.expect_err("rejected by execution").to_string();
                    assert!(checked.contains(fragment), "{checked}");
                    assert_eq!(checked, run);
                }
            }
        }
        // A dynamic native circuit (the builder makes one from Python): the
        // check accepts it, as the run does (ADR 0011).
        let dynamic = BoundCircuit::Native(
            ParameterizedCircuit::new(1)
                .measure(0, 0)
                .x(0)
                .assign_parameters(&[])
                .unwrap(),
        );
        assert!(NativeStatevectorBackend::check_circuit(&dynamic).is_ok());
        assert!(backend
            .run_circuits(std::slice::from_ref(&dynamic), &cfg.run_params())
            .is_ok());
        pyo3::Python::initialize();
        let foreign = pyo3::Python::attach(|py| crate::QiskitCircuit::into_bound(py.None()));
        assert!(matches!(
            NativeStatevectorBackend::check_circuit(&foreign),
            Err(BackendError::UnsupportedCircuit(_))
        ));
    }

    #[test]
    fn omitted_seed_differs_across_calls_for_same_id() {
        use crate::Infrastructure;
        let cfg = config_with(OptLevel::default()); // id "abc", seed: None
        let batch = vec![BoundCircuit::Native(uniform3())];
        let a = Infrastructure::create_backend(&cfg)
            .unwrap()
            .run_circuits(&batch, &cfg.run_params())
            .unwrap();
        let b = Infrastructure::create_backend(&cfg)
            .unwrap()
            .run_circuits(&batch, &cfg.run_params())
            .unwrap();
        assert_ne!(
            a, b,
            "no-seed runs with the same id must produce independent noise"
        );
    }

    /// Micro-benchmark (perf evidence for issue #83, not a correctness check —
    /// hence `#[ignore]`d and assertion-free). It isolates the exact cost the
    /// identity-transpiler fix eliminates, side by side within one binary, so
    /// there is no build-to-build noise and no reliance on the pre-fix code
    /// still existing on disk.
    ///
    /// The full-training benchmarks (`bench_native_vs_qiskit.py`,
    /// `bench_batching.py`) can't detect this fix: at 4–8 qubits through a DE
    /// loop, GIL crossings, Aer/Qiskit overhead and optimizer bookkeeping dwarf
    /// one or two `ConcreteCircuit` clones. This benchmark never calls the
    /// simulator (qubit count stays at 8); gate *count* — which drives clone and
    /// QASM cost — is what we scale.
    ///
    /// Run with:
    /// ```text
    /// LD_LIBRARY_PATH=~/miniconda3/lib cargo test -p polypus --lib \
    ///   infrastructure::native::tests::bench_identity_path_avoids_clone_and_qasm_roundtrip \
    ///   -- --ignored --nocapture
    /// ```
    #[test]
    #[ignore = "perf micro-benchmark: prints timings, run explicitly with --ignored --nocapture"]
    fn bench_identity_path_avoids_clone_and_qasm_roundtrip() {
        use std::borrow::Cow;
        use std::hint::black_box;
        use std::time::Instant;

        /// Gate *count* (not qubit count) drives clone/QASM cost, so we keep
        /// qubits small and pile on gates.
        fn big_circuit(n_gates: usize) -> ConcreteCircuit {
            let mut pc = ParameterizedCircuit::new(8);
            for i in 0..n_gates {
                pc = pc.h(i % 8).cx(i % 8, (i + 1) % 8).rz(i % 8, 0.123);
            }
            pc.assign_parameters(&[]).unwrap()
        }

        const N: usize = 500;
        const N_GATES: usize = 20_000;
        let opts = TranspileOptions::default();
        let circuit = big_circuit(N_GATES);
        let qasm = circuit.try_to_qasm2().unwrap();

        // --- Native path: two clones (old) vs. borrow (new) ---
        let t0 = Instant::now();
        for _ in 0..N {
            // Exactly what `simulate_one` used to do: clone up front, then the
            // IdentityTranspiler clones again inside `transpile`.
            let a = circuit.clone();
            let b = IdentityTranspiler.transpile(&a, &opts);
            black_box(&b);
        }
        let native_old_us = t0.elapsed().as_secs_f64() * 1e6 / N as f64;

        let t0 = Instant::now();
        for _ in 0..N {
            // The `is_identity()` branch: borrow, zero clones.
            let c: Cow<'_, ConcreteCircuit> = if IdentityTranspiler.is_identity() {
                Cow::Borrowed(&circuit)
            } else {
                Cow::Owned(IdentityTranspiler.transpile(&circuit, &opts))
            };
            black_box(c.as_ref());
        }
        let native_new_us = t0.elapsed().as_secs_f64() * 1e6 / N as f64;

        // --- Qasm2 path: parse+transpile+re-emit (old) vs. String clone (new) ---
        let t0 = Instant::now();
        for _ in 0..N {
            // Exactly what `BoundCircuit::transpiled` used to do for Qasm2.
            let parsed = ParameterizedCircuit::from_qasm2(&qasm)
                .and_then(|pc| pc.assign_parameters(&[]))
                .unwrap();
            let out = IdentityTranspiler
                .transpile(&parsed, &opts)
                .try_to_qasm2()
                .unwrap();
            black_box(&out);
        }
        let qasm_old_us = t0.elapsed().as_secs_f64() * 1e6 / N as f64;

        let t0 = Instant::now();
        for _ in 0..N {
            // The `is_identity()` short-circuit: a cheap String clone.
            let out = qasm.clone();
            black_box(&out);
        }
        let qasm_new_us = t0.elapsed().as_secs_f64() * 1e6 / N as f64;

        // Extrapolation to the training scale used by bench_native_vs_qiskit.py
        // (pop=20, gens=10 => 200 candidate submissions per run).
        const SUBMISSIONS_PER_RUN: f64 = 200.0;
        let native_saved_ms = (native_old_us - native_new_us) * SUBMISSIONS_PER_RUN / 1e3;
        let qasm_saved_ms = (qasm_old_us - qasm_new_us) * SUBMISSIONS_PER_RUN / 1e3;

        println!(
            "\nissue #83 identity-path micro-benchmark \
             ({N_GATES} gates, 8 qubits, mean over {N} calls):"
        );
        println!(
            "  native clone+transpile (old): {native_old_us:8.2} us/call\n\
             native borrow          (new): {native_new_us:8.2} us/call\n\
             speedup                     : {:8.1}x",
            native_old_us / native_new_us
        );
        println!(
            "  qasm parse+transpile+emit (old): {qasm_old_us:8.2} us/call\n\
             qasm String clone         (new): {qasm_new_us:8.2} us/call\n\
             speedup                        : {:8.1}x",
            qasm_old_us / qasm_new_us
        );
        println!(
            "  extrapolated saved per training run ({} submissions): \
             native {native_saved_ms:.2} ms, qasm {qasm_saved_ms:.2} ms",
            SUBMISSIONS_PER_RUN as u64
        );
    }

    // ── Exact probabilities (run_circuits_exact) ──────────────────────────────

    fn exact(qcs: &[BoundCircuit]) -> Vec<HashMap<String, f64>> {
        NativeStatevectorBackend::new(0)
            .run_circuits_exact(qcs, &config_with(OptLevel::default()).run_params())
            .unwrap()
    }

    #[test]
    fn exact_bell_probabilities() {
        let probs = exact(&[BoundCircuit::Native(bell())]);
        assert_eq!(probs.len(), 1);
        assert_eq!(probs[0].len(), 2, "{:?}", probs[0]);
        assert!((probs[0]["00"] - 0.5).abs() < 1e-12);
        assert!((probs[0]["11"] - 0.5).abs() < 1e-12);
    }

    /// A circuit whose eight outcomes all have different, non-trivial weights.
    fn skewed3() -> ConcreteCircuit {
        ParameterizedCircuit::new(3)
            .ry(0, 0.3)
            .ry(1, 1.1)
            .cx(0, 2)
            .ry(2, 2.2)
            .rz(1, 0.7)
            .h(1)
            .measure_all()
            .assign_parameters(&[])
            .unwrap()
    }

    #[test]
    fn exact_probabilities_sum_to_one_and_match_sampled_frequencies() {
        let circuit = BoundCircuit::Native(skewed3());
        let probs = exact(std::slice::from_ref(&circuit)).remove(0);
        assert!((probs.values().sum::<f64>() - 1.0).abs() < 1e-12);
        let shots = 400_000;
        let backend = NativeStatevectorBackend::new(11);
        let counts = backend
            .simulate_one(
                native_source(&circuit),
                shots,
                5,
                &TranspileOptions::default(),
                backend.simulator.parallel_threshold,
                usize::MAX,
                backend.cancel_epoch(),
            )
            .unwrap();
        // Same keys as the counts (C-3), and frequencies within a few standard
        // deviations (σ ≤ 1/(2·√shots) ≈ 8e-4).
        for (key, &count) in &counts {
            let p = probs[key];
            assert!((count as f64 / shots as f64 - p).abs() < 5e-3, "{key}: {p}");
        }
        assert!(probs.keys().all(|key| key.len() == 3));
    }

    #[test]
    fn exact_results_are_deterministic_and_leave_the_seed_stream_alone() {
        let batch = vec![
            BoundCircuit::Native(skewed3()),
            BoundCircuit::Native(bell()),
        ];
        let params = config_with(OptLevel::default()).run_params();
        let backend = NativeStatevectorBackend::new(3);
        let first = backend.run_circuits_exact(&batch, &params).unwrap();
        let again = NativeStatevectorBackend::new(99)
            .run_circuits_exact(&batch, &params)
            .unwrap();
        assert_eq!(first, again);
        // Sampling after an exact run gives what it gives on a fresh backend.
        let sampled = backend.run_circuits(&batch, &params).unwrap();
        let fresh = NativeStatevectorBackend::new(3)
            .run_circuits(&batch, &params)
            .unwrap();
        assert_eq!(sampled, fresh);
    }

    #[test]
    fn exact_windows_do_not_change_the_result() {
        let batch: Vec<BoundCircuit> = (0..5)
            .map(|i| {
                BoundCircuit::Native(
                    ParameterizedCircuit::new(3)
                        .ry(0, 0.2 * i as f64)
                        .cx(0, 1)
                        .ry(2, 0.5)
                        .measure_all()
                        .assign_parameters(&[])
                        .unwrap(),
                )
            })
            .collect();
        let backend = NativeStatevectorBackend::new(0);
        let params = config_with(OptLevel::default()).run_params();
        // A known budget, so the result maps are reserved on every route.
        let budget = MemBudget {
            bytes: 1 << 30,
            source: BudgetSource::Explicit,
        };
        let unbounded = kept_with_cap(&backend, &batch, &params, usize::MAX, 3, budget).unwrap();
        for cap in [1, 2, 3] {
            assert_eq!(
                kept_with_cap(&backend, &batch, &params, cap, 3, budget).unwrap(),
                unbounded,
                "cap {cap}"
            );
        }
    }

    #[test]
    fn exact_with_reads_each_map_in_submission_order() {
        let batch = vec![
            BoundCircuit::Native(skewed3()),
            BoundCircuit::Native(bell()),
            BoundCircuit::Native(skewed3()),
        ];
        let backend = NativeStatevectorBackend::new(0);
        let params = config_with(OptLevel::default()).run_params();
        let maps = backend.run_circuits_exact(&batch, &params).unwrap();
        // What `read` sees is what `run_circuits_exact` returns, bit for bit.
        let seen = backend
            .run_circuits_exact_with(&batch, &params, |map| {
                let mut entries: Vec<(String, u64)> =
                    map.into_iter().map(|(k, p)| (k, p.to_bits())).collect();
                entries.sort();
                Ok::<_, BackendError>(entries)
            })
            .unwrap();
        assert_eq!(seen.len(), maps.len());
        for (entries, map) in seen.iter().zip(&maps) {
            assert_eq!(entries.len(), map.len());
            for (key, bits) in entries {
                assert_eq!(map[key].to_bits(), *bits, "{key}");
            }
        }
        // Only what `read` returns is kept, in submission order.
        let sizes = backend
            .run_circuits_exact_with(&batch, &params, |map| Ok::<_, BackendError>(map.len()))
            .unwrap();
        assert_eq!(sizes, vec![8, 2, 8]);
    }

    #[test]
    fn exact_with_returns_the_error_read_gives() {
        #[derive(Debug, PartialEq)]
        enum ReadError {
            Backend(String),
            Refused(usize),
        }
        impl From<BackendError> for ReadError {
            fn from(e: BackendError) -> Self {
                ReadError::Backend(e.to_string())
            }
        }
        let batch = vec![
            BoundCircuit::Native(bell()),
            BoundCircuit::Native(skewed3()),
        ];
        let backend = NativeStatevectorBackend::new(0);
        let params = config_with(OptLevel::default()).run_params();
        let result = backend.run_circuits_exact_with(&batch, &params, |map| {
            if map.len() == 8 {
                Err(ReadError::Refused(map.len()))
            } else {
                Ok(map.len())
            }
        });
        assert_eq!(result, Err(ReadError::Refused(8)));
        // A backend error reaches the caller through `E::from`.
        let measured = ParameterizedCircuit::new(2)
            .h(0)
            .measure(0, 0)
            .assign_parameters(&[])
            .unwrap();
        let result =
            backend.run_circuits_exact_with(&[BoundCircuit::Native(measured)], &params, |map| {
                Ok::<_, ReadError>(map.len())
            });
        assert!(
            matches!(&result, Err(ReadError::Backend(m)) if m.contains("full-register")),
            "{result:?}"
        );
    }

    // ── Exact probabilities: the result maps' memory (issue #628) ─────────────

    /// `n` qubits in uniform superposition: all `2^n` states are non-zero.
    fn dense(n: usize) -> BoundCircuit {
        let circuit = (0..n).fold(ParameterizedCircuit::new(n), |c, q| c.h(q));
        BoundCircuit::Native(circuit.measure_all().assign_parameters(&[]).unwrap())
    }

    /// An `n`-qubit GHZ state: two non-zero states at any width.
    fn ghz(n: usize) -> BoundCircuit {
        let circuit = (1..n).fold(ParameterizedCircuit::new(n).h(0), |c, q| c.cx(q - 1, q));
        BoundCircuit::Native(circuit.measure_all().assign_parameters(&[]).unwrap())
    }

    fn explicit(bytes: u64) -> MemBudget {
        MemBudget {
            bytes,
            source: BudgetSource::Explicit,
        }
    }

    /// `run_circuits_exact`'s windowing with an explicit `cap`, `widest`
    /// width and `budget`, the maps kept, and whether it dropped to one
    /// circuit at a time.
    fn kept_throttled(
        backend: &NativeStatevectorBackend,
        qcs: &[BoundCircuit],
        params: &RunParams,
        cap: usize,
        widest: usize,
        budget: MemBudget,
    ) -> Result<(Vec<HashMap<String, f64>>, bool), BackendError> {
        let plan = ExactPlan {
            cap,
            widest,
            budget,
            maps: true,
            per_circuit: false,
        };
        backend.run_exact_with_cap(qcs, params, plan, &|qc, opts, pt, allowance| {
            let (map, _) = backend
                .simulate_one_exact(qc, opts, pt, allowance)
                .map_err(Stop::from_backend)?;
            Ok(map)
        })
    }

    /// [`kept_throttled`] without the flag.
    fn kept_with_cap(
        backend: &NativeStatevectorBackend,
        qcs: &[BoundCircuit],
        params: &RunParams,
        cap: usize,
        widest: usize,
        budget: MemBudget,
    ) -> Result<Vec<HashMap<String, f64>>, BackendError> {
        kept_throttled(backend, qcs, params, cap, widest, budget).map(|(maps, _)| maps)
    }

    /// `run_circuits_exact_with` against an explicit `budget`, each map read
    /// into its size.
    fn read_against(qcs: &[BoundCircuit], budget: MemBudget) -> Result<Vec<usize>, BackendError> {
        NativeStatevectorBackend::new(0).run_exact_reading(
            qcs,
            &config_with(OptLevel::default()).run_params(),
            budget,
            MapLife::Read,
            &|map: HashMap<String, f64>| Ok::<_, BackendError>(map.len()),
        )
    }

    fn exact_against(
        qcs: &[BoundCircuit],
        budget: MemBudget,
    ) -> Result<Vec<HashMap<String, f64>>, BackendError> {
        NativeStatevectorBackend::new(0).run_circuits_exact_against(
            qcs,
            &config_with(OptLevel::default()).run_params(),
            budget,
        )
    }

    /// The buckets of a std `HashMap` (hashbrown) of usable `capacity`: one
    /// less than the buckets below 8, 7/8 of them from 8 up.
    fn buckets_of(capacity: usize) -> u64 {
        let buckets = if capacity < 7 {
            capacity + 1
        } else {
            capacity * 8 / 7
        };
        buckets.next_power_of_two() as u64
    }

    #[test]
    fn exact_map_bytes_bound_the_maps_the_exact_path_builds() {
        for width in [1, 3, 16, 40] {
            for entries in [1usize, 2, 3, 7, 8, 100, 1 << 12, 1 << 16] {
                if width < 20 && entries > 1 << width {
                    continue; // more entries than `width` bits can key
                }
                // Built as `simulate_one_exact` builds it.
                let mut map = HashMap::with_capacity(entries);
                for state in 0..entries {
                    map.insert(bitstring(state, width), 0.5);
                }
                assert_eq!(map.len(), entries);
                let table = buckets_of(map.capacity())
                    * (std::mem::size_of::<(String, f64)>() as u64 + 1)
                    + EXACT_MAP_GROUP_BYTES;
                let keys: u64 = map.keys().map(|key| key.capacity() as u64).sum();
                let held = table + keys;
                let model = exact_map_bytes(map.len() as u64, width);
                assert!(model >= held, "{entries} x {width}: {model} < {held}");
                // Conservative, not wildly so, where it can refuse anything: a
                // map of a few entries is a few hundred bytes either way.
                if entries >= 100 {
                    assert!(
                        model <= 2 * held,
                        "{entries} x {width}: {model} > 2 x {held}"
                    );
                }
                // Each key holds `width` bytes, or a `Vec`'s minimum of 8 for a
                // shorter key: no growth beyond what the model rounds up to.
                assert!(map.keys().all(|key| key.capacity() == width.max(8)));
            }
        }
        assert_eq!(exact_map_bytes(0, 16), 0);
        assert_eq!(exact_map_bytes(u64::MAX, 16), u64::MAX);
    }

    #[test]
    fn exact_values_are_the_statevector_probabilities_bit_for_bit() {
        let circuit = skewed3();
        let sv = StatevectorSimulator::default().run(&circuit).unwrap();
        let expected: HashMap<String, f64> = sv
            .probabilities()
            .into_iter()
            .enumerate()
            .filter(|&(_, p)| p != 0.0)
            .map(|(state, p)| (bitstring(state, 3), p))
            .collect();
        let got = exact_against(&[BoundCircuit::Native(circuit)], explicit(1 << 30)).unwrap();
        assert_eq!(got[0].len(), expected.len());
        for (key, p) in &expected {
            assert_eq!(got[0][key].to_bits(), p.to_bits(), "{key}");
        }
    }

    #[test]
    fn exact_dense_result_that_does_not_fit_is_refused_and_one_that_fits_runs() {
        let statevector = 16u64 << 16;
        let map = exact_map_bytes(1 << 16, 16);
        // The statevector fits, the map beside it does not: before #628 this
        // passed the check and was left to the OOM-killer.
        match exact_against(&[dense(16)], explicit(statevector + map - 1)) {
            Err(BackendError::InsufficientMemoryForResult(e)) => {
                assert_eq!(e.result_bytes, map);
                assert_eq!((e.num_qubits, e.statevectors), (16, 1));
                assert_eq!(e.statevector_bytes, statevector);
                assert!(e.result.contains("65536 basis states"), "{}", e.result);
            }
            other => panic!("expected InsufficientMemoryForResult, got {other:?}"),
        }
        // Exactly enough runs, with every state.
        let probs = exact_against(&[dense(16)], explicit(statevector + map)).unwrap();
        assert_eq!(probs[0].len(), 1 << 16);
    }

    #[test]
    fn exact_sparse_result_is_cheap_at_the_same_width() {
        let budget = explicit((16u64 << 16) + exact_map_bytes(2, 16));
        let probs = exact_against(&[ghz(16)], budget).unwrap();
        assert_eq!(probs[0].len(), 2);
        assert!(exact_against(&[dense(16)], budget).is_err());
    }

    #[test]
    fn exact_maps_of_a_batch_count_together() {
        let statevector = 16u64 << 12;
        let map = exact_map_bytes(1 << 12, 12);
        let batch = [dense(12), dense(12)];
        // Either map fits beside a statevector alone; both together do not, on
        // any number of threads (the batch drops to one circuit at a time
        // before it is refused).
        let budget = explicit(statevector + 2 * map - 1);
        assert!(exact_against(&batch[..1], budget).is_ok());
        match exact_against(&batch, budget) {
            Err(BackendError::InsufficientMemoryForResult(e)) => {
                assert_eq!(e.result_bytes, 2 * map);
                assert_eq!(e.statevectors, 1);
                assert!(e.result.contains("2-circuit batch"), "{}", e.result);
            }
            other => panic!("expected InsufficientMemoryForResult, got {other:?}"),
        }
        let probs = exact_against(&batch, explicit(statevector + 2 * map)).unwrap();
        assert_eq!(probs.len(), 2);
    }

    #[test]
    fn exact_batch_runs_one_at_a_time_when_its_statevectors_leave_no_room() {
        // A budget that is an exact multiple of the statevector (as 32G or 64G
        // are at 30 qubits) packs two statevectors and leaves the maps nothing;
        // the batch must still run, holding one statevector at a time, and
        // give what it gives with room to spare.
        let statevector = 16u64 << 16;
        let batch: Vec<BoundCircuit> = (0..5).map(|_| ghz(16)).collect();
        let tight = exact_against(&batch, explicit(2 * statevector)).unwrap();
        let roomy = exact_against(&batch, explicit(1 << 30)).unwrap();
        assert_eq!(tight, roomy);
        assert!(tight.iter().all(|probs| probs.len() == 2));
    }

    #[test]
    fn a_window_reserves_its_maps_beside_all_of_its_statevectors() {
        let statevector = 16u64 << 10;
        let map = exact_map_bytes(1 << 10, 10);
        // Room for both maps beside one statevector, not beside two (a dense
        // 10-qubit map is larger than its statevector, so one map fits either way).
        let allowance = ResultAllowance::new(3, 10, explicit(statevector + 2 * map), false);
        // Two statevectors in flight: one map fits beside them, a second does
        // not, and its refusal reserves nothing.
        allowance.begin_window(2);
        allowance.reserve(1 << 10, 10).unwrap();
        match allowance.reserve(1 << 10, 10) {
            Err(BackendError::InsufficientMemoryForResult(e)) => {
                assert_eq!((e.statevectors, e.result_bytes), (2, 2 * map));
                assert!(e.result.contains("3-circuit batch"), "{}", e.result);
            }
            other => panic!("expected InsufficientMemoryForResult, got {other:?}"),
        }
        // One statevector at a time, the refused map fits beside the first.
        allowance.begin_window(1);
        allowance.reserve(1 << 10, 10).unwrap();
        // Read one by one, a refusal names one circuit's map.
        let read = ResultAllowance::new(3, 10, explicit(statevector), true);
        match read.reserve(1 << 10, 10) {
            Err(BackendError::InsufficientMemoryForResult(e)) => {
                assert!(
                    e.result.contains("of a circuit (1024 basis states)"),
                    "{}",
                    e.result
                );
            }
            other => panic!("expected InsufficientMemoryForResult, got {other:?}"),
        }
    }

    /// A window of `cap` circuits reserves its maps beside all `cap` of its
    /// statevectors: maps that fit beside one statevector but not beside two
    /// make a window of two drop to one circuit at a time, and nothing
    /// drops with room for both. Needs two threads to have two in flight.
    #[test]
    fn a_window_counts_every_statevector_it_holds() {
        if rayon::current_num_threads() < 2 {
            return;
        }
        let statevector = 16u64 << 10;
        let map = exact_map_bytes(1 << 10, 10);
        let batch: Vec<BoundCircuit> = (0..4).map(|_| dense(10)).collect();
        let backend = NativeStatevectorBackend::new(0);
        let params = config_with(OptLevel::default()).run_params();
        let run = |bytes| kept_throttled(&backend, &batch, &params, 2, 10, explicit(bytes));
        let (one_at_a_time, throttled) = run(statevector + 4 * map).unwrap();
        assert!(throttled, "4 maps beside 2 statevectors do not fit");
        let (two_at_a_time, throttled) = run(2 * statevector + 4 * map).unwrap();
        assert!(!throttled, "4 maps beside 2 statevectors fit");
        assert_eq!(one_at_a_time, two_at_a_time);
    }

    #[test]
    fn exact_windows_that_bind_count_their_statevectors() {
        // Five dense 10-qubit circuits in windows of two (the cap binds):
        // two statevectors and all five maps fit, or the batch drops to one
        // statevector, and only maps plus one statevector decide a refusal.
        let statevector = 16u64 << 10;
        let map = exact_map_bytes(1 << 10, 10);
        let batch: Vec<BoundCircuit> = (0..5).map(|_| dense(10)).collect();
        let backend = NativeStatevectorBackend::new(0);
        let params = config_with(OptLevel::default()).run_params();
        let run = |bytes| kept_with_cap(&backend, &batch, &params, 2, 10, explicit(bytes));
        let expected = run(1 << 30).unwrap();
        assert_eq!(run(2 * statevector + 5 * map).unwrap(), expected);
        assert_eq!(run(statevector + 5 * map).unwrap(), expected);
        match run(statevector + 5 * map - 1) {
            Err(BackendError::InsufficientMemoryForResult(e)) => {
                assert_eq!((e.statevectors, e.result_bytes), (1, 5 * map));
            }
            other => panic!("expected InsufficientMemoryForResult, got {other:?}"),
        }
    }

    #[test]
    fn exact_maps_are_not_refused_under_the_fallback_budget() {
        let fallback = MemBudget {
            bytes: 16u64 << 16,
            source: BudgetSource::Fallback,
        };
        let probs = exact_against(&[dense(16)], fallback).unwrap();
        assert_eq!(probs[0].len(), 1 << 16);
    }

    #[test]
    fn a_read_map_counts_only_while_it_is_read() {
        // Three dense 12-qubit circuits: kept, their maps and a statevector do
        // not fit; read one at a time (issue #645), each map is released once
        // read, so one map beside one statevector is all they need.
        let statevector = 16u64 << 12;
        let map = exact_map_bytes(1 << 12, 12);
        let batch = [dense(12), dense(12), dense(12)];
        let budget = explicit(statevector + map);
        assert!(matches!(
            exact_against(&batch, budget),
            Err(BackendError::InsufficientMemoryForResult(_))
        ));
        assert_eq!(read_against(&batch, budget).unwrap(), vec![1 << 12; 3]);
        // One map that does not fit beside its statevector is refused all the
        // same, after dropping to one circuit at a time.
        match read_against(&batch, explicit(statevector + map - 1)) {
            Err(BackendError::InsufficientMemoryForResult(e)) => {
                assert_eq!((e.statevectors, e.result_bytes), (1, map));
            }
            other => panic!("expected InsufficientMemoryForResult, got {other:?}"),
        }
    }

    /// `run_circuits_exact_on_states` against an explicit `budget`, each state
    /// read into the map `run_circuits_exact` builds from it.
    fn states_against(
        qcs: &[BoundCircuit],
        budget: MemBudget,
    ) -> Result<Vec<HashMap<String, f64>>, BackendError> {
        NativeStatevectorBackend::new(0).run_states_against(
            qcs,
            &config_with(OptLevel::default()).run_params(),
            budget,
            &|amplitudes: &[C64], width: usize| {
                Ok::<_, BackendError>(
                    amplitudes
                        .iter()
                        .enumerate()
                        .filter(|(_, a)| a.norm_sqr() != 0.0)
                        .map(|(state, a)| (bitstring(state, width), a.norm_sqr()))
                        .collect(),
                )
            },
        )
    }

    /// #628: the states path hands the reader what the maps are built from,
    /// in order, and needs only the statevector budget: dense outputs whose
    /// maps would not fit run, one statevector at a time if need be.
    #[test]
    fn states_are_what_the_maps_are_built_from_and_need_no_map_budget() {
        let batch = vec![
            BoundCircuit::Native(skewed3()),
            BoundCircuit::Native(bell()),
            dense(4),
        ];
        let roomy = explicit(1 << 30);
        let maps = exact_against(&batch, roomy).unwrap();
        let from_states = states_against(&batch, roomy).unwrap();
        assert_eq!(from_states.len(), maps.len());
        for (state, map) in from_states.iter().zip(&maps) {
            assert_eq!(state.len(), map.len());
            for (key, p) in map {
                assert_eq!(state[key].to_bits(), p.to_bits(), "{key}");
            }
        }
        // Three dense 12-qubit circuits under exactly one statevector: the
        // kept maps are refused, the states run.
        let statevector = 16u64 << 12;
        let dense_batch = [dense(12), dense(12), dense(12)];
        assert!(exact_against(&dense_batch, explicit(statevector)).is_err());
        let read = NativeStatevectorBackend::new(0)
            .run_states_against(
                &dense_batch,
                &config_with(OptLevel::default()).run_params(),
                explicit(statevector),
                &|amplitudes: &[C64], width: usize| {
                    Ok::<_, BackendError>((amplitudes.len(), width))
                },
            )
            .unwrap();
        assert_eq!(read, vec![(1 << 12, 12); 3]);
        // Less than one statevector is still refused before anything runs.
        assert!(matches!(
            states_against(&dense_batch, explicit(statevector - 1)),
            Err(BackendError::InsufficientMemory(_))
        ));
    }

    /// Of the circuits of a window that fail, the earliest one's error is
    /// returned, whatever order they finish in.
    #[test]
    fn the_earliest_failing_circuit_gives_the_error() {
        let measured = || {
            BoundCircuit::Native(
                ParameterizedCircuit::new(2)
                    .h(0)
                    .measure(0, 0)
                    .assign_parameters(&[])
                    .unwrap(),
            )
        };
        let unparsable = || BoundCircuit::Qasm2("OPENQASM 2.0;\nnot a program;\n".to_string());
        let backend = NativeStatevectorBackend::new(0);
        let params = config_with(OptLevel::default()).run_params();
        let first = |batch: &[BoundCircuit]| {
            std::mem::discriminant(&backend.run_circuits_exact(batch, &params).unwrap_err())
        };
        let unsupported = first(&[measured()]);
        let parse = first(&[unparsable()]);
        assert_ne!(unsupported, parse);
        for _ in 0..20 {
            let forward = [measured(), dense(8), unparsable()];
            let backward = [unparsable(), dense(8), measured()];
            assert_eq!(first(&forward), unsupported);
            assert_eq!(first(&backward), parse);
        }
    }

    #[test]
    fn a_released_reservation_frees_its_room() {
        let statevector = 16u64 << 10;
        let map = exact_map_bytes(1 << 10, 10);
        let allowance = ResultAllowance::new(2, 10, explicit(statevector + map), true);
        allowance.begin_window(1);
        let first = allowance.reserve(1 << 10, 10).unwrap();
        assert_eq!((first.bytes, first.entries), (map, 1 << 10));
        // A refusal reserves nothing...
        assert!(allowance.reserve(1 << 10, 10).is_err());
        // ...and once the first map is released, the second fits.
        allowance.release(first);
        allowance.reserve(1 << 10, 10).unwrap();
    }

    #[test]
    fn exact_measurement_free_circuit_is_read_on_every_qubit() {
        let circuit = ParameterizedCircuit::new(3)
            .x(2)
            .assign_parameters(&[])
            .unwrap();
        let probs = exact(&[BoundCircuit::Native(circuit)]);
        assert_eq!(probs[0], HashMap::from([("100".to_string(), 1.0)]));
    }

    #[test]
    fn exact_qasm2_matches_native() {
        let qasm = "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[2];\ncreg c[2];\n\
                    h q[0];\ncx q[0],q[1];\nmeasure q -> c;\n";
        assert_eq!(
            exact(&[BoundCircuit::Qasm2(qasm.to_string())]),
            exact(&[BoundCircuit::Native(bell())])
        );
    }

    #[test]
    fn exact_rejects_a_partial_read_out() {
        let circuit = ParameterizedCircuit::new(2)
            .h(0)
            .cx(0, 1)
            .measure(0, 0)
            .assign_parameters(&[])
            .unwrap();
        let err = NativeStatevectorBackend::new(0)
            .run_circuits_exact(
                &[BoundCircuit::Native(circuit)],
                &config_with(OptLevel::default()).run_params(),
            )
            .unwrap_err();
        match err {
            BackendError::UnsupportedCircuit(message) => {
                assert!(message.contains("measure_all"), "{message}")
            }
            other => panic!("expected UnsupportedCircuit, got {other:?}"),
        }
    }

    // ── Adjoint gradients (issue #503) ──────────────────────────────────────

    /// `Z₀` and a circuit whose rotations at positions 1 and 3 are
    /// differentiated, on `n` qubits.
    fn adjoint_circuit(n: usize, angle: f64) -> ConcreteCircuit {
        let mut circuit = ParameterizedCircuit::new(n).h(0).ry(0, angle).cx(0, 1);
        circuit = circuit.rz(1, 0.3 * angle).rx(0, -angle).measure_all();
        circuit.assign_parameters(&[]).unwrap()
    }

    fn z0(b: usize) -> f64 {
        if b & 1 == 0 {
            1.0
        } else {
            -1.0
        }
    }

    /// A capture logger for the fallback's `info` record. `log::set_logger` is
    /// global to this test binary, so it is installed once and the test looks
    /// for its own message only; no other test here asserts on logs.
    struct Capture(std::sync::Mutex<Vec<(log::Level, String)>>);

    impl log::Log for Capture {
        fn enabled(&self, _: &log::Metadata<'_>) -> bool {
            true
        }

        fn log(&self, record: &log::Record<'_>) {
            self.0
                .lock()
                .expect("the capture lock is never poisoned")
                .push((record.level(), record.args().to_string()));
        }

        fn flush(&self) {}
    }

    static CAPTURE: Capture = Capture(std::sync::Mutex::new(Vec::new()));

    fn captured_fallbacks(num_qubits: usize) -> usize {
        static INSTALL: std::sync::Once = std::sync::Once::new();
        INSTALL.call_once(|| {
            if log::set_logger(&CAPTURE).is_ok() {
                log::set_max_level(log::LevelFilter::Info);
            }
        });
        let needle = format!("gradient of a {num_qubits}-qubit circuit falls back");
        CAPTURE
            .0
            .lock()
            .expect("the capture lock is never poisoned")
            .iter()
            .filter(|(level, message)| *level == log::Level::Info && message.contains(&needle))
            .count()
    }

    /// The adjoint holds two statevectors (M2): with a known budget that holds
    /// exactly two `n`-qubit statevectors it runs; one byte less and it falls
    /// back to the parameter shift — logged at `info`, never silently, once per
    /// backend rather than on every gradient of a long fit — as long as one
    /// statevector fits; with less than one, the error is the exact path's own
    /// refusal. Pure: the budgets are explicit.
    #[test]
    fn the_adjoint_needs_two_statevectors_and_falls_back_to_the_shift_with_one() {
        use polypus_backend::BudgetSource;
        let backend = NativeStatevectorBackend::new(0);
        let n = 16; // one statevector = 1 MiB
        let one = 16u64 << n;
        let budget = |bytes| MemBudget {
            bytes,
            source: BudgetSource::Explicit,
        };
        captured_fallbacks(n);
        assert!(backend.adjoint_fits_against(n, budget(2 * one)).unwrap());
        assert_eq!(captured_fallbacks(n), 0, "no fallback, no record");
        assert!(!backend
            .adjoint_fits_against(n, budget(2 * one - 1))
            .unwrap());
        assert!(!backend.adjoint_fits_against(n, budget(one)).unwrap());
        assert_eq!(
            captured_fallbacks(n),
            1,
            "two fallbacks of one backend are logged once, at info"
        );
        // #561: the record does not promise a fallback a model only the
        // adjoint differentiates cannot take.
        assert!(CAPTURE
            .0
            .lock()
            .expect("the capture lock is never poisoned")
            .iter()
            .any(|(_, message)| message.contains("only the adjoint differentiates fails instead")));
        let fresh = NativeStatevectorBackend::new(0);
        assert!(!fresh.adjoint_fits_against(n, budget(one)).unwrap());
        assert_eq!(captured_fallbacks(n), 2, "another backend logs its own");
        let refused = backend
            .adjoint_fits_against(n, budget(one - 1))
            .unwrap_err();
        assert!(
            matches!(&refused, BackendError::InsufficientMemory(e)
                if e.num_qubits == n && e.required_bytes == one),
            "not even one statevector: the exact path's own error, got {refused:?}"
        );
        assert_eq!(
            refused.to_string(),
            backend
                .check_memory_against(n, budget(one - 1))
                .unwrap_err()
                .to_string()
        );
        // No known limit refuses nothing up to 30 qubits; above the ceiling is
        // the simulator's.
        let fallback = MemBudget {
            bytes: 1,
            source: BudgetSource::Fallback,
        };
        assert!(backend.adjoint_fits_against(30, fallback).unwrap());
        assert!(backend
            .adjoint_fits_against(polypus_sim::MAX_QUBITS + 1, budget(1))
            .unwrap());
    }

    /// Each row is the simulator's own adjoint gradient of its task, and the
    /// window size (how many tasks are in flight) changes nothing.
    #[test]
    fn adjoint_rows_are_the_simulators_and_windows_do_not_change_them() {
        let circuits: Vec<ConcreteCircuit> = (0..5)
            .map(|i| adjoint_circuit(3, 0.4 + 0.3 * i as f64))
            .collect();
        let wrt = [1, 3, 4].map(|position| AngleRef::new(position, 0));
        let tasks: Vec<AdjointTask<'_, _>> = circuits
            .iter()
            .map(|circuit| AdjointTask {
                circuit,
                wrt: &wrt,
                weight: z0,
            })
            .collect();
        let backend = NativeStatevectorBackend::new(0);
        let unbounded = backend
            .run_adjoint_with_cap(&tasks, None, usize::MAX)
            .unwrap();
        for (row, circuit) in unbounded.iter().zip(&circuits) {
            let direct = StatevectorSimulator::new()
                .adjoint_gradient(circuit, &wrt, z0, None)
                .unwrap();
            assert_eq!(*row, direct.derivatives);
        }
        for cap in [1, 2, 3] {
            assert_eq!(
                backend.run_adjoint_with_cap(&tasks, None, cap).unwrap(),
                unbounded,
                "cap {cap}"
            );
        }
        assert_eq!(backend.run_adjoint(&tasks, None).unwrap(), unbounded);
        assert!(backend
            .run_adjoint::<fn(usize) -> f64>(&[], None)
            .unwrap()
            .is_empty());
    }

    /// Issue #560: a window of two or more adjoint runs takes the sequential
    /// gate kernels, whatever the pool's size, and only a lone run keeps the
    /// simulator's threshold — not the sampled and exact paths' "fewer tasks
    /// than threads" rule, which is left as it was. Each boundary has its case:
    /// one run against two, and windows below, at and above a 16-thread pool.
    #[test]
    fn adjoint_windows_of_two_or_more_take_the_sequential_gate_kernels() {
        for threshold in [0, 12, usize::MAX] {
            assert_eq!(adjoint_parallel_threshold(1, threshold), threshold);
        }
        for window in [2, 8, 15, 16, 17, usize::MAX] {
            assert_eq!(adjoint_parallel_threshold(window, 12), usize::MAX);
            assert_eq!(adjoint_parallel_threshold(window, 0), usize::MAX);
        }
        // The other paths still hand a window smaller than the pool the
        // simulator's threshold.
        let mut backend = NativeStatevectorBackend::new(0);
        backend.simulator.parallel_threshold = 12;
        assert_eq!(backend.gate_parallel_threshold(8, 16), 12);
        assert_eq!(adjoint_parallel_threshold(8, 12), usize::MAX);
    }

    /// The simulator `run_adjoint_with_cap` gives each window: the backend's
    /// qubit ceiling and fusion flag, and the adjoint's gate kernels — the
    /// simulator's threshold for a lone run, the sequential kernels for two.
    #[test]
    fn each_adjoint_window_runs_on_the_adjoints_gate_kernels() {
        let mut backend = NativeStatevectorBackend::new(0).with_fusion(false);
        backend.simulator.parallel_threshold = 12;
        backend.simulator.max_qubits = 20;
        let lone = backend.adjoint_window_simulator(1);
        assert_eq!(lone.parallel_threshold, 12);
        assert_eq!(lone.max_qubits, 20);
        assert!(!lone.fusion);
        let pair = backend.adjoint_window_simulator(2);
        assert_eq!(pair.parallel_threshold, usize::MAX);
        assert_eq!(pair.max_qubits, 20);
        assert!(!pair.fusion);
    }

    /// `run_adjoint_with_cap` runs each window on those kernels, seen from the
    /// inside: on a one-thread pool, the weight of each run's first amplitude
    /// runs whatever work that thread has queued. The parallel kernels queue
    /// their reduction's other blocks there, so those run while the first
    /// block is still under way; the sequential kernels queue nothing of the
    /// run's own, and its blocks run one after the other. A lone run is the
    /// control that the probe sees the parallel kernels at all.
    #[test]
    fn run_adjoint_with_cap_runs_each_window_on_the_adjoints_gate_kernels() {
        // Whether any later block of this run's reduction started while its
        // first block (amplitudes 0..4096) was under way.
        #[derive(Default)]
        struct Probe {
            in_first_block: AtomicBool,
            overlapped: AtomicBool,
        }
        impl Probe {
            fn weight(&self, b: usize) -> f64 {
                if b == 0 {
                    self.in_first_block.store(true, Ordering::SeqCst);
                    while rayon::yield_local() == Some(rayon::Yield::Executed) {}
                } else if b >= 4096 && self.in_first_block.load(Ordering::SeqCst) {
                    self.overlapped.store(true, Ordering::SeqCst);
                }
                if b == 4095 {
                    self.in_first_block.store(false, Ordering::SeqCst);
                }
                z0(b)
            }
        }

        let n = 14;
        let circuits: Vec<ConcreteCircuit> = (0..2)
            .map(|i| spread_adjoint_circuit(n, 0.2 + 0.45 * i as f64))
            .collect();
        let wrt = [n + 1, n + 3].map(|position| AngleRef::new(position, 0));
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        // Every gate on the parallel kernels, unless the window says otherwise.
        let mut backend = NativeStatevectorBackend::new(0);
        backend.simulator.parallel_threshold = 0;
        let overlapped = |runs: usize| -> Vec<bool> {
            let probes: Vec<Probe> = (0..runs).map(|_| Probe::default()).collect();
            let tasks: Vec<AdjointTask<'_, _>> = circuits[..runs]
                .iter()
                .zip(&probes)
                .map(|(circuit, probe)| AdjointTask {
                    circuit,
                    wrt: &wrt,
                    weight: move |b: usize| probe.weight(b),
                })
                .collect();
            pool.install(|| backend.run_adjoint_with_cap(&tasks, None, usize::MAX))
                .unwrap();
            probes
                .iter()
                .map(|probe| probe.overlapped.load(Ordering::SeqCst))
                .collect()
        };
        assert_eq!(overlapped(1), [true], "a lone run, parallel kernels");
        assert_eq!(overlapped(2), [false, false], "a window of two, sequential");
    }

    /// [`adjoint_circuit`] after an `Ry` of its own angle on every one of the
    /// `n` qubits, so the amplitude spreads over the whole register: the
    /// differentiated rotations are at `n + 1`, `n + 3` and `n + 4`. The `Ry`
    /// angles stay clear of `0` and `π` for the angles and widths used here, so
    /// no qubit is left without amplitude in either of its states.
    fn spread_adjoint_circuit(n: usize, angle: f64) -> ConcreteCircuit {
        let mut circuit = ParameterizedCircuit::new(n);
        for q in 0..n {
            circuit = circuit.ry(q, angle + 0.1 * q as f64);
        }
        circuit = circuit.h(0).ry(0, angle).cx(0, 1);
        circuit = circuit.rz(1, 0.3 * angle).rx(0, -angle).measure_all();
        circuit.assign_parameters(&[]).unwrap()
    }

    /// The rows are the same bits whatever kernels run them: a backend whose
    /// threshold sends every gate of a lone run to the parallel kernels, one
    /// that keeps them all sequential, any window size, and the simulator's
    /// own gradient on either path. 14 qubits with amplitude on every one, so
    /// the reductions sum four non-zero blocks of 4096 amplitudes: with two,
    /// any order of adding them gives the same bits, and a combine out of
    /// order could not fail the test.
    #[test]
    fn adjoint_rows_do_not_depend_on_the_gate_kernels() {
        let n = 14;
        let circuits: Vec<ConcreteCircuit> = (0..4)
            .map(|i| spread_adjoint_circuit(n, 0.2 + 0.45 * i as f64))
            .collect();
        let wrt = [0, n - 1, n + 1, n + 3, n + 4].map(|position| AngleRef::new(position, 0));
        let tasks: Vec<AdjointTask<'_, _>> = circuits
            .iter()
            .map(|circuit| AdjointTask {
                circuit,
                wrt: &wrt,
                weight: z0,
            })
            .collect();
        let sequential = StatevectorSimulator {
            parallel_threshold: usize::MAX,
            ..StatevectorSimulator::new()
        };
        let parallel = StatevectorSimulator {
            parallel_threshold: 0,
            ..StatevectorSimulator::new()
        };
        let expected: Vec<Vec<f64>> = circuits
            .iter()
            .map(|circuit| {
                // Every reduction block must hold amplitude, or its partial
                // sum would be zero and the order of the four unobservable.
                let state = sequential.run(circuit).unwrap();
                for block in state.amplitudes().chunks(4096) {
                    assert!(block.iter().any(|a| a.norm() > 1e-3));
                }
                assert_eq!(state.amplitudes().len(), 4 * 4096);
                let seq = sequential
                    .adjoint_gradient(circuit, &wrt, z0, None)
                    .unwrap()
                    .derivatives;
                let par = parallel
                    .adjoint_gradient(circuit, &wrt, z0, None)
                    .unwrap()
                    .derivatives;
                assert_eq!(bits(&seq), bits(&par), "simulator, both paths");
                seq
            })
            .collect();
        for threshold in [0, usize::MAX] {
            let mut backend = NativeStatevectorBackend::new(0);
            backend.simulator.parallel_threshold = threshold;
            for cap in [1, 2, 3, usize::MAX] {
                let rows = backend.run_adjoint_with_cap(&tasks, None, cap).unwrap();
                for (row, want) in rows.iter().zip(&expected) {
                    assert_eq!(bits(row), bits(want), "threshold {threshold}, cap {cap}");
                }
            }
        }
    }

    fn bits(values: &[f64]) -> Vec<u64> {
        values.iter().map(|v| v.to_bits()).collect()
    }

    /// A cancellation is `Aborted` (Ctrl+C at the edge); any other simulator
    /// error is the native backend's typed one, never a panic.
    #[test]
    fn adjoint_errors_are_typed() {
        // A long circuit, so the throttled hook comes due mid-run.
        let mut long = ParameterizedCircuit::new(12).ry(0, 0.2);
        for i in 0..40_000 {
            long = long.rx(i % 12, 0.001).barrier();
        }
        let long = long.assign_parameters(&[]).unwrap();
        let backend = NativeStatevectorBackend::new(0);
        let stop = || true;
        let task = [AdjointTask {
            circuit: &long,
            wrt: &[AngleRef::new(0, 0)],
            weight: z0,
        }];
        assert!(matches!(
            backend.run_adjoint(&task, Some(&stop)),
            Err(BackendError::Aborted(_))
        ));
        let bad = adjoint_circuit(2, 0.1);
        // Gate 0 is an `H`: no angle to differentiate.
        let no_angle = [AdjointTask {
            circuit: &bad,
            wrt: &[AngleRef::new(0, 0)],
            weight: z0,
        }];
        match backend.run_adjoint(&no_angle, None) {
            Err(BackendError::NativeCircuit(message)) => {
                assert!(message.contains("has no angle"), "{message}")
            }
            other => panic!("expected NativeCircuit, got {other:?}"),
        }
    }

    // ── Fidelity matrix (fidelity_matrix) ─────────────────────────────────────

    /// Distinct, entangled 3-qubit states: rows `0..n` of a kernel.
    fn state_circuits(n: usize, shift: f64) -> Vec<ConcreteCircuit> {
        (0..n)
            .map(|k| {
                let t = 0.37 * k as f64 + shift;
                ParameterizedCircuit::new(3)
                    .h(0)
                    .ry(1, t)
                    .rzz(0, 1, 0.5 * t)
                    .cx(1, 2)
                    .rx(2, -t)
                    .rz(0, t * t)
                    .assign_parameters(&[])
                    .unwrap()
            })
            .collect()
    }

    /// The naive reference: every state from `simulator.run`, every entry an
    /// inner product.
    fn naive_fidelities(rows: &[ConcreteCircuit], columns: &[ConcreteCircuit]) -> Vec<f64> {
        let run = |c: &ConcreteCircuit| StatevectorSimulator::new().run(c).unwrap();
        let a: Vec<_> = rows.iter().map(run).collect();
        let b: Vec<_> = columns.iter().map(run).collect();
        a.iter()
            .flat_map(|x| {
                b.iter().map(move |y| {
                    x.amplitudes()
                        .iter()
                        .zip(y.amplitudes())
                        .map(|(p, q)| p.conj() * q)
                        .sum::<C64>()
                        .norm_sqr()
                })
            })
            .collect()
    }

    fn assert_close_to(got: &[f64], want: &[f64]) {
        assert_eq!(got.len(), want.len());
        for (k, (g, w)) in got.iter().zip(want).enumerate() {
            // Both are a few dozen roundings of `f64` arithmetic; `1e-12` is
            // four orders of magnitude above that and far below any real error.
            assert!((g - w).abs() < 1e-12, "entry {k}: {g} != {w}");
        }
    }

    #[test]
    fn fidelities_are_the_inner_products_of_the_simulators_states() {
        let backend = NativeStatevectorBackend::new(0);
        let (rows, columns) = (state_circuits(4, 0.1), state_circuits(3, -0.8));
        let full = backend
            .fidelity_matrix(&rows, Some(&columns), None)
            .unwrap();
        assert_close_to(&full, &naive_fidelities(&rows, &columns));
        let symmetric = backend.fidelity_matrix(&rows, None, None).unwrap();
        assert_close_to(&symmetric, &naive_fidelities(&rows, &rows));
        for i in 0..4 {
            assert!((symmetric[i * 4 + i] - 1.0).abs() < 1e-12);
            for j in 0..4 {
                assert_eq!(
                    symmetric[i * 4 + j].to_bits(),
                    symmetric[j * 4 + i].to_bits()
                );
                assert!((0.0..=1.0).contains(&symmetric[i * 4 + j]));
            }
        }
    }

    /// The tiling is a pure resource bound: every cap from the smallest (two
    /// statevectors, one row held and one column streamed) up gives the same
    /// matrix, bit for bit, for both shapes; and the symmetric matrix is the
    /// full one of the rows against themselves, its upper triangle bit for bit.
    #[test]
    fn fidelities_do_not_depend_on_the_tiling_and_the_triangle_is_the_full_matrix() {
        let backend = NativeStatevectorBackend::new(0);
        let (rows, columns) = (state_circuits(5, 0.2), state_circuits(4, 1.3));
        let full = backend
            .fidelity_with_cap(&rows, Some(&columns), None, usize::MAX)
            .unwrap();
        let symmetric = backend
            .fidelity_with_cap(&rows, None, None, usize::MAX)
            .unwrap();
        for cap in [0, 1, 2, 3, 4, 5, 7, 9, 10, 64] {
            let got = backend
                .fidelity_with_cap(&rows, Some(&columns), None, cap)
                .unwrap();
            assert!(
                got.iter()
                    .zip(&full)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "cap {cap}"
            );
            let got = backend.fidelity_with_cap(&rows, None, None, cap).unwrap();
            assert!(
                got.iter()
                    .zip(&symmetric)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "symmetric, cap {cap}"
            );
        }
        let against_themselves = backend.fidelity_matrix(&rows, Some(&rows), None).unwrap();
        for i in 0..5 {
            for j in i..5 {
                assert_eq!(
                    symmetric[i * 5 + j].to_bits(),
                    against_themselves[i * 5 + j].to_bits()
                );
            }
        }
        assert_close_to(&symmetric, &against_themselves);
    }

    #[test]
    fn a_fidelity_matrix_refuses_what_it_cannot_hold_before_simulating() {
        use polypus_backend::BudgetSource;
        let backend = NativeStatevectorBackend::new(0);
        // 29 qubits: 8 GiB a statevector. Refused at once against a 1 KiB
        // budget, which does not hold one, so nothing was simulated.
        let wide = vec![ParameterizedCircuit::new(29)
            .h(0)
            .assign_parameters(&[])
            .unwrap()];
        let budget = MemBudget {
            bytes: 1 << 10,
            source: BudgetSource::Explicit,
        };
        let refused = backend
            .fidelity_matrix_against(&wide, None, None, budget)
            .unwrap_err();
        assert!(
            matches!(&refused, BackendError::InsufficientMemory(e) if e.num_qubits == 29),
            "the exact path's own refusal of one 29-qubit statevector: {refused:?}"
        );
    }

    /// The route is decided with the matrix counted: room for two
    /// statevectors beside it → the inner products; for one → one
    /// compute-uncompute circuit per entry, the same fidelities to rounding,
    /// logged once per backend; for none → `InsufficientMemoryForResult`
    /// naming one statevector; and a budget that does not hold one statevector
    /// at all → the exact path's own refusal. 3-qubit states take 128 bytes, the
    /// 4 x 3 and 4 x 4 matrices 96 and 128.
    #[test]
    fn the_fidelity_takes_one_statevector_per_entry_when_two_do_not_fit() {
        let backend = NativeStatevectorBackend::new(0);
        let budget = |bytes| MemBudget {
            bytes,
            source: BudgetSource::Explicit,
        };
        captured_fallbacks(15);
        let needle = "kernel of 3-qubit states falls back";
        let logged = || {
            CAPTURE
                .0
                .lock()
                .expect("the capture lock is never poisoned")
                .iter()
                .filter(|(level, message)| *level == log::Level::Info && message.contains(needle))
                .count()
        };
        let (rows, columns) = (state_circuits(4, 0.3), state_circuits(3, -1.1));
        let bits = |m: &[f64]| m.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        for (columns, matrix) in [(Some(&columns[..]), 96), (None, 128)] {
            let inner = backend
                .fidelity_with_cap(&rows, columns, None, usize::MAX)
                .unwrap();
            let two = backend
                .fidelity_matrix_against(&rows, columns, None, budget(matrix + 2 * 128))
                .unwrap();
            assert_eq!(bits(&two), bits(&inner));
            // Only the one-statevector route logs, once per backend: nothing
            // before the first `one`, and still that one record after it.
            assert_eq!(logged(), usize::from(columns.is_none()));
            let one = backend
                .fidelity_matrix_against(&rows, columns, None, budget(matrix + 2 * 128 - 1))
                .unwrap();
            assert_close_to(&one, &inner);
            assert!(one.iter().all(|v| (0.0..=1.0).contains(v)));
            assert_eq!(
                bits(&one),
                bits(&backend.fidelity_by_uncompute(&rows, columns, None).unwrap()),
                "the route with one statevector"
            );
            assert_ne!(bits(&one), bits(&inner), "the check needs another route");
            match backend.fidelity_matrix_against(&rows, columns, None, budget(matrix + 127)) {
                Err(BackendError::InsufficientMemoryForResult(e)) => {
                    assert_eq!((e.result_bytes, e.statevectors), (matrix, 1));
                }
                other => panic!("expected the refusal, got {other:?}"),
            }
            assert!(matches!(
                backend.fidelity_matrix_against(&rows, columns, None, budget(127)),
                Err(BackendError::InsufficientMemory(e)) if e.num_qubits == 3
            ));
        }
        let symmetric = backend.fidelity_by_uncompute(&rows, None, None).unwrap();
        for i in 0..4 {
            for j in 0..4 {
                assert_eq!(
                    symmetric[i * 4 + j].to_bits(),
                    symmetric[j * 4 + i].to_bits()
                );
            }
        }
        assert_eq!(logged(), 1, "logged once per backend, at info");
        // The adjoint's own record is separate: this backend may still log it.
        assert!(!backend
            .adjoint_fits_against(15, budget(16u64 << 15))
            .unwrap());
        assert_eq!(captured_fallbacks(15), 1);
    }

    #[test]
    fn a_fidelity_matrix_rejects_measured_or_mismatched_states() {
        let backend = NativeStatevectorBackend::new(0);
        // Whatever cannot be inverted, on either route: a budget that holds
        // two 2-qubit statevectors (64 bytes each) beside the matrix, and one
        // that holds a single one.
        let declared = ParameterizedCircuit::from_qasm2(
            "OPENQASM 2.0;\ninclude \"qelib1.inc\";\n\
             gate g(t) a,b { rz(t) a; cx a,b; }\nqreg q[2];\ng(0.25) q[1],q[0];\n",
        )
        .unwrap()
        .assign_parameters(&[])
        .unwrap();
        for (circuit, refused) in [
            (
                ParameterizedCircuit::new(2)
                    .h(0)
                    .measure(0, 0)
                    .assign_parameters(&[])
                    .unwrap(),
                "measure",
            ),
            (
                ParameterizedCircuit::new(2)
                    .h(0)
                    .measure_all()
                    .assign_parameters(&[])
                    .unwrap(),
                "measure_all",
            ),
            (declared, "declared gate"),
        ] {
            for bytes in [8 + 2 * 64, 8 + 64] {
                let budget = MemBudget {
                    bytes,
                    source: BudgetSource::Explicit,
                };
                match backend.fidelity_matrix_against(
                    std::slice::from_ref(&circuit),
                    None,
                    None,
                    budget,
                ) {
                    Err(BackendError::UnsupportedCircuit(m)) => {
                        assert!(m.contains(FIDELITY_UNITARY), "{m}");
                        assert!(m.contains(refused), "{m}");
                    }
                    other => panic!("{refused}, {bytes} bytes: got {other:?}"),
                }
            }
        }
        let (two, three) = (state_circuits(1, 0.0), {
            vec![ParameterizedCircuit::new(2)
                .h(0)
                .assign_parameters(&[])
                .unwrap()]
        });
        assert!(matches!(
            backend.fidelity_matrix(&two, Some(&three), None),
            Err(BackendError::UnsupportedCircuit(m)) if m.contains("equally wide")
        ));
        // No states: an empty matrix, not an error.
        assert!(backend.fidelity_matrix(&[], None, None).unwrap().is_empty());
        assert!(backend
            .fidelity_matrix(&two, Some(&[]), None)
            .unwrap()
            .is_empty());
    }

    #[test]
    fn a_cancelled_fidelity_matrix_is_aborted() {
        let backend = NativeStatevectorBackend::new(0);
        let rows = state_circuits(6, 0.4);
        let stop = || true;
        for cap in [2, usize::MAX] {
            assert!(matches!(
                backend.fidelity_with_cap(&rows, None, Some(&stop), cap),
                Err(BackendError::Aborted(_))
            ));
        }
        assert!(matches!(
            backend.fidelity_by_uncompute(&rows, None, Some(&stop)),
            Err(BackendError::Aborted(_))
        ));
        let go = || false;
        assert_eq!(
            backend.fidelity_matrix(&rows, None, Some(&go)).unwrap(),
            backend.fidelity_matrix(&rows, None, None).unwrap()
        );
    }

    /// The tiling with gate kernels that run in parallel on one side and
    /// sequentially on the other: `polypus-sim`'s `tests/properties.rs` checks
    /// that a parallel gate gives the sequential gate's bits on the
    /// simulator; this is the same property where the backend picks between
    /// them (`gate_parallel_threshold`). With a threshold of 1:
    ///
    /// - `cap` 2 simulates one state at a time, a window shorter than the
    ///   threads, so its gates run in parallel;
    /// - `cap` `usize::MAX` holds every state: the full matrix simulates its
    ///   rows, then its columns, in one window each, and the symmetric one all
    ///   its states in one window. With `threads` rows and `threads` columns
    ///   every window has at least as many states as threads, so the gates run
    ///   sequentially.
    #[test]
    fn fidelities_are_the_same_bits_with_parallel_and_sequential_gates() {
        let mut backend = NativeStatevectorBackend::new(0);
        backend.simulator.parallel_threshold = 1;
        let threads = rayon::current_num_threads();
        let n = (2 * threads).max(2);
        let states: Vec<ConcreteCircuit> = (0..n)
            .map(|k| {
                let t = 0.29 * k as f64 + 0.1;
                let mut circuit = ParameterizedCircuit::new(6);
                for q in 0..6 {
                    circuit = circuit.h(q).ry(q, t * (q + 1) as f64);
                }
                for q in 0..5 {
                    circuit = circuit.cx(q, q + 1).rzz(q, q + 1, t - 0.05 * q as f64);
                }
                circuit.assign_parameters(&[]).unwrap()
            })
            .collect();
        let (rows, columns) = states.split_at(n / 2);
        // The precondition of the sequential side: without it the test would
        // compare parallel gates with parallel gates and pass for nothing.
        assert!(rows.len() >= threads && columns.len() >= threads);
        for (rows, columns) in [(rows, Some(columns)), (&states[..], None)] {
            let parallel = backend.fidelity_with_cap(rows, columns, None, 2).unwrap();
            let sequential = backend
                .fidelity_with_cap(rows, columns, None, usize::MAX)
                .unwrap();
            assert!(parallel
                .iter()
                .zip(&sequential)
                .all(|(a, b)| a.to_bits() == b.to_bits()));
        }
    }

    #[test]
    fn fidelity_entries_refuse_a_matrix_that_is_not_addressable() {
        let too_large = |n1: usize, n2: usize| match fidelity_entries(n1, n2) {
            Err(BackendError::UnsupportedCircuit(m)) => {
                assert_eq!(
                    m,
                    format!("a {n1} x {n2} fidelity matrix does not fit in memory")
                );
            }
            other => panic!("{n1} x {n2}: expected the refusal, got {other:?}"),
        };
        let half = 1usize << (usize::BITS / 2 + 1);
        too_large(usize::MAX, 2);
        too_large(half, half);
        // Entries that fit in a `usize` but whose bytes do not.
        too_large(1usize << (usize::BITS / 2 - 1), 1usize << (usize::BITS / 2));
        // The limit: `isize::MAX` bytes hold `isize::MAX / 8` f64s, not one
        // more. And an empty matrix.
        let most = isize::MAX as usize / std::mem::size_of::<f64>();
        assert_eq!(fidelity_entries(most, 1).unwrap(), most);
        too_large(most + 1, 1);
        assert_eq!(fidelity_entries(0, usize::MAX).unwrap(), 0);
    }

    #[test]
    fn the_fidelity_cap_is_what_the_budget_leaves_beside_the_matrix() {
        let budget = |bytes, source| MemBudget { bytes, source };
        let explicit = |bytes| budget(bytes, BudgetSource::Explicit);
        // 3-qubit states take 128 bytes; a 4 x 5 matrix takes 160.
        let cap = |bytes| fidelity_cap(3, 4, 5, 20, explicit(bytes));
        assert_eq!(cap(160 + 7 * 128 + 127).unwrap(), 7);
        assert_eq!(cap(160 + 2 * 128).unwrap(), 2);
        // Room for one: the one-statevector route.
        assert_eq!(cap(160 + 2 * 128 - 1).unwrap(), 1);
        assert_eq!(cap(160 + 128).unwrap(), 1);
        let refused = cap(160 + 128 - 1).unwrap_err();
        match &refused {
            BackendError::InsufficientMemoryForResult(e) => assert_eq!(
                *e,
                InsufficientMemoryForResult {
                    result: "a 4 x 5 fidelity matrix".to_string(),
                    result_bytes: 160,
                    num_qubits: 3,
                    statevectors: 1,
                    statevector_bytes: 128,
                    budget_bytes: 287,
                    source: BudgetSource::Explicit,
                }
            ),
            other => panic!("expected the refusal, got {other:?}"),
        }
        // Detected budgets refuse too; the blind fallback never does.
        assert!(fidelity_cap(3, 4, 5, 20, budget(100, BudgetSource::Detected)).is_err());
        assert_eq!(
            fidelity_cap(3, 4, 5, 20, budget(100, BudgetSource::Fallback)).unwrap(),
            2
        );
        // No overflow: huge widths and entry counts saturate.
        for (width, entries) in [(200, 1), (64, 1), (3, usize::MAX), (usize::MAX, usize::MAX)] {
            assert!(fidelity_cap(width, 1, 1, entries, explicit(u64::MAX)).is_err());
            assert_eq!(
                fidelity_cap(
                    width,
                    1,
                    1,
                    entries,
                    budget(u64::MAX, BudgetSource::Fallback)
                )
                .unwrap(),
                2
            );
        }
        assert_eq!(
            fidelity_cap(0, 1, 1, 0, explicit(u64::MAX)).unwrap(),
            usize::try_from(u64::MAX / 16).unwrap_or(usize::MAX)
        );
    }

    /// The matrix counts against the budget: 1-qubit states take 32 bytes, so
    /// in 1 KiB a 12 x 12 matrix (1152 bytes) leaves nothing, refused before
    /// a single state is simulated (the cancellation hook, polled in every
    /// simulation and before every row, is never called); an 11 x 11 one (968
    /// bytes) leaves room for one state, so it takes one compute-uncompute
    /// circuit per entry rather than being refused; and a 10 x 10 one (800
    /// bytes) leaves room for seven states, so it runs in tiles.
    #[test]
    fn a_fidelity_matrix_counts_its_result_against_the_budget() {
        let backend = NativeStatevectorBackend::new(0);
        let one_qubit = |n: usize, shift: f64| -> Vec<ConcreteCircuit> {
            (0..n)
                .map(|k| {
                    ParameterizedCircuit::new(1)
                        .ry(0, 0.3 * k as f64 + shift)
                        .assign_parameters(&[])
                        .unwrap()
                })
                .collect()
        };
        let budget = MemBudget {
            bytes: 1 << 10,
            source: BudgetSource::Explicit,
        };
        let polls = std::sync::atomic::AtomicUsize::new(0);
        let poll = || {
            polls.fetch_add(1, Ordering::Relaxed);
            false
        };
        let (twelve, eleven, ten) = (one_qubit(12, 0.1), one_qubit(11, 0.7), one_qubit(10, -0.4));
        match backend.fidelity_matrix_against(&twelve, None, Some(&poll), budget) {
            Err(BackendError::InsufficientMemoryForResult(e)) => {
                assert_eq!(e.result, "a 12 x 12 fidelity matrix");
                assert_eq!(e.result_bytes, 1152);
                assert_eq!(
                    (e.num_qubits, e.statevectors, e.statevector_bytes),
                    (1, 1, 32)
                );
                assert_eq!(
                    (e.budget_bytes, e.source),
                    (1 << 10, BudgetSource::Explicit)
                );
            }
            other => panic!("expected the refusal, got {other:?}"),
        }
        assert!(matches!(
            backend.fidelity_matrix_against(&twelve, Some(&twelve), Some(&poll), budget),
            Err(BackendError::InsufficientMemoryForResult(_))
        ));
        assert_eq!(
            polls.load(Ordering::Relaxed),
            0,
            "refused before simulating"
        );
        let accepted = backend
            .fidelity_matrix_against(&ten, Some(&ten[..]), Some(&poll), budget)
            .unwrap();
        assert!(polls.load(Ordering::Relaxed) > 0);
        assert_close_to(&accepted, &naive_fidelities(&ten, &ten));
        let one_at_a_time = backend
            .fidelity_matrix_against(&eleven, None, Some(&poll), budget)
            .unwrap();
        assert_close_to(&one_at_a_time, &naive_fidelities(&eleven, &eleven));
    }

    /// Whatever budget accepts it, the matrix is the same bits: every budget
    /// below forces tiles of a different size (the matrices take 160 and 200
    /// bytes, a 3-qubit state 128), and the unlimited cap holds every state.
    #[test]
    fn fidelities_do_not_depend_on_the_budget_that_accepts_them() {
        let backend = NativeStatevectorBackend::new(0);
        let (rows, columns) = (state_circuits(5, 0.6), state_circuits(4, -0.2));
        let whole_full = backend
            .fidelity_with_cap(&rows, Some(&columns), None, usize::MAX)
            .unwrap();
        let whole_symmetric = backend
            .fidelity_with_cap(&rows, None, None, usize::MAX)
            .unwrap();
        let same = |a: &[f64], b: &[f64]| a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
        for states in [2u64, 3, 4, 6, 9, 64] {
            let budget = MemBudget {
                bytes: 200 + states * 128,
                source: BudgetSource::Explicit,
            };
            let full = backend
                .fidelity_matrix_against(&rows, Some(&columns), None, budget)
                .unwrap();
            assert!(same(&full, &whole_full), "{states} states");
            let symmetric = backend
                .fidelity_matrix_against(&rows, None, None, budget)
                .unwrap();
            assert!(
                same(&symmetric, &whole_symmetric),
                "{states} states, symmetric"
            );
        }
    }

    // ------------------------------------------------------------------
    // `cancel()` stops a sampled call in flight (issue #438)
    // ------------------------------------------------------------------

    /// A long circuit that ends in `Rx(NaN)`, as in `polypus-sim`'s
    /// `tests/cancellation.rs`: a run that stops early is `Aborted`, one that
    /// reaches the end is `NonFiniteAmplitude`, so the outcome says whether
    /// `cancel` stopped it, whatever the machine's speed. 16 qubits and 60 000
    /// barrier-separated rotations (the barriers keep fusion from merging them)
    /// take ~26 s to reach the end in a test build (measured on the reference
    /// machine, with `cancel()` made a no-op), far past the cancel at 100 ms;
    /// the run is never completed when the test passes.
    fn long_nan_circuit() -> BoundCircuit {
        use polypus_circuit::GateParam::Fixed;
        const N: usize = 16;
        let mut gates = Vec::new();
        for i in 0..60_000 {
            gates.push(GateInstruction::Rx {
                qubit: i % N,
                theta: Fixed(0.1),
            });
            gates.push(GateInstruction::Barrier(Vec::new()));
        }
        gates.push(GateInstruction::Rx {
            qubit: 0,
            theta: Fixed(f64::NAN),
        });
        BoundCircuit::Native(ConcreteCircuit::new_unchecked(N, gates))
    }

    impl NativeStatevectorBackend {
        /// `run_batch_as` with the counts as `run_circuits` returns them.
        fn run_batch_with_cap(
            &self,
            sources: Vec<Result<NativeSource<'_>, BackendError>>,
            config: &RunParams,
            cap: usize,
            max_live: usize,
            epoch: u64,
        ) -> Result<Vec<HashMap<String, u64>>, BackendError> {
            self.run_batch_as(sources, config, cap, max_live, epoch, Self::simulate_one)
        }
    }

    /// The batch's circuits as `run_circuits` hands them to
    /// `run_batch_with_cap`.
    fn sources(qcs: &[BoundCircuit]) -> Vec<Result<NativeSource<'_>, BackendError>> {
        qcs.iter().map(native_source).collect()
    }

    /// A `run_quantum_circuit` of one OpenQASM program (the planner, then the
    /// backend's `capabilities_for` and `run_circuits`) parses it once, not
    /// once for the wave size, once for the memory budget and once to
    /// simulate it (#430).
    #[test]
    fn a_run_parses_its_openqasm_program_once() {
        use crate::{CircuitTask, Planner, SequentialPlanner};
        let qasm = format!(
            "OPENQASM 2.0;\ninclude \"qelib1.inc\";\n{} {}\nqreg q[2];\ncreg c[2];\n\
             h q[0];\ncx q[0],q[1];\nmeasure q -> c;\n",
            parse_count::MARK,
            "native::tests::a_run_parses_its_openqasm_program_once",
        );
        let circuit = BoundCircuit::Qasm2(qasm.clone());
        let tasks = [CircuitTask {
            circuit: &circuit,
            shots: 64,
        }];

        let counts = SequentialPlanner
            .execute(
                &NativeStatevectorBackend::new(7),
                &tasks,
                &sampled_params(64),
                &crate::CancelToken::default(),
            )
            .unwrap();

        assert_eq!(counts.len(), 1);
        assert_eq!(counts[0].values().sum::<u64>(), 64);
        assert_eq!(parse_count::of(&qasm), 1);
    }

    fn sampled_params(shots: u32) -> RunParams {
        RunParams {
            id: "cancel".to_string(),
            shots,
            seed: None,
            opt_level: OptLevel::default(),
        }
    }

    /// Run `call` while another thread calls `backend.cancel()` after 100 ms.
    fn cancelled_after_100ms<T: Send>(
        backend: &NativeStatevectorBackend,
        call: impl FnOnce() -> Result<T, BackendError> + Send,
    ) -> Result<T, BackendError> {
        std::thread::scope(|scope| {
            scope.spawn(|| {
                std::thread::sleep(std::time::Duration::from_millis(100));
                backend.cancel();
            });
            call()
        })
    }

    fn assert_aborted<T>(outcome: Result<T, BackendError>, path: &str) {
        match outcome {
            Err(BackendError::Aborted(message)) => {
                assert_eq!(message, "the native simulation was cancelled", "{path}")
            }
            Err(other) => panic!("{path}: expected Aborted, got {other:?}"),
            Ok(_) => panic!("{path}: expected Aborted, got counts"),
        }
    }

    /// Circuits whose counts differ in width and in how their outcomes fall:
    /// every qubit measured, some of them into crossed bits of a wider
    /// register, none, OpenQASM text with a declared register, and a dynamic
    /// circuit (ADR 0011), which the branch engine runs.
    fn varied_batch(n: usize) -> Vec<BoundCircuit> {
        let crossed = ParameterizedCircuit::new(3)
            .h(0)
            .h(1)
            .h(2)
            .measure(0, 4)
            .measure(2, 1)
            .assign_parameters(&[])
            .unwrap();
        let unmeasured = ParameterizedCircuit::new(4)
            .h(0)
            .h(1)
            .h(2)
            .h(3)
            .assign_parameters(&[])
            .unwrap();
        let declared = "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[2];\ncreg c[6];\n\
                        h q[0];\nh q[1];\nmeasure q[0] -> c[3];\nmeasure q[1] -> c[0];\n";
        (0..n)
            .map(|i| match i % 5 {
                0 => BoundCircuit::Native(uniform3()),
                1 => BoundCircuit::Native(crossed.clone()),
                2 => BoundCircuit::Native(unmeasured.clone()),
                3 => BoundCircuit::Qasm2(declared.to_string()),
                _ => BoundCircuit::Native(branching()),
            })
            .collect()
    }

    /// A dynamic circuit whose branches split at each of its three rounds, with
    /// feedforward and a reset between them, and whose last measurements are
    /// sampled at each branch's leaf. Seven classical bits.
    fn branching() -> ConcreteCircuit {
        let mut circuit = ParameterizedCircuit::new(3);
        for round in 0..3 {
            circuit = circuit
                .ry(0, 0.7 + 0.5 * round as f64)
                .measure(0, round)
                .if_bit(round, GateInstruction::X(1))
                .h(2)
                .cx(2, 1)
                .measure(1, 3 + round)
                .reset(1);
        }
        let circuit = circuit.h(2).measure(2, 6).assign_parameters(&[]).unwrap();
        assert!(circuit.is_dynamic());
        circuit
    }

    fn packed(batch: BatchCounts) -> Vec<PackedCounts> {
        match batch {
            BatchCounts::Packed(counts) => counts,
            BatchCounts::Text(counts) => panic!("expected packed counts, got {counts:?}"),
        }
    }

    /// C-7 in both forms (#429): two backends of one seed give the same counts
    /// through `run_circuits` and `run_circuits_compact`, call after call, and
    /// whatever the memory window or the branches a dynamic circuit may store.
    #[test]
    fn compact_counts_are_the_counts_of_run_circuits() {
        let params = sampled_params(200);
        let batch = varied_batch(rayon::current_num_threads() + 7);
        let (text, compact) = (
            NativeStatevectorBackend::new(2024),
            NativeStatevectorBackend::new(2024),
        );
        for call in 0..3 {
            let expected = text.run_circuits(&batch, &params).unwrap();
            let counts = packed(compact.run_circuits_compact(&batch, &params).unwrap());
            assert_eq!(
                counts
                    .iter()
                    .map(PackedCounts::width)
                    .take(5)
                    .collect::<Vec<_>>(),
                [3, 5, 4, 6, 7]
            );
            assert_eq!(
                BatchCounts::Packed(counts).into_text(),
                expected,
                "call {call}"
            );
        }
        // The seeds move on alike whichever method drew them.
        assert_eq!(
            text.run_circuits_compact(&batch, &params)
                .unwrap()
                .into_text(),
            compact.run_circuits(&batch, &params).unwrap()
        );

        let full = NativeStatevectorBackend::new(7)
            .run_circuits(&batch, &params)
            .unwrap();
        for cap in [1, 2, batch.len() - 1, usize::MAX] {
            for max_live in [1, 2, usize::MAX] {
                let windows = NativeStatevectorBackend::new(7)
                    .run_batch_as(
                        sources(&batch),
                        &params,
                        cap,
                        max_live,
                        0,
                        NativeStatevectorBackend::simulate_one_compact,
                    )
                    .unwrap();
                assert_eq!(
                    one_form(windows).into_text(),
                    full,
                    "cap {cap}, max_live {max_live}"
                );
            }
        }
    }

    /// The widest register: bit 63 of the key, and no overflow on the way.
    #[test]
    fn a_64_bit_register_is_packed() {
        let circuit = ParameterizedCircuit::new(1)
            .x(0)
            .measure(0, 63)
            .assign_parameters(&[])
            .unwrap();
        let counts = NativeStatevectorBackend::new(1)
            .run_circuits_compact(&[BoundCircuit::Native(circuit)], &sampled_params(9))
            .unwrap();
        let counts = packed(counts);
        assert_eq!(counts[0].width(), 64);
        assert_eq!(counts[0].entries(), [(1 << 63, 9)]);
    }

    /// A circuit of no qubits measures the empty outcome, which integer keys
    /// cannot hold: the whole batch comes back as text, so a run ends in the
    /// error it always did.
    #[test]
    fn a_batch_with_a_circuit_of_no_qubits_comes_back_as_text() {
        use crate::{CancelToken, Planner, SequentialPlanner};
        let nothing = ParameterizedCircuit::new(0).assign_parameters(&[]).unwrap();
        let batch = [BoundCircuit::Native(bell()), BoundCircuit::Native(nothing)];
        let params = sampled_params(16);
        let expected = NativeStatevectorBackend::new(5)
            .run_circuits(&batch, &params)
            .unwrap();
        assert_eq!(expected[1], HashMap::from([(String::new(), 16)]));
        assert_eq!(
            NativeStatevectorBackend::new(5)
                .run_circuits_compact(&batch, &params)
                .unwrap(),
            BatchCounts::Text(expected)
        );

        let tasks: Vec<CircuitTask<'_>> = batch
            .iter()
            .map(|circuit| CircuitTask { circuit, shots: 16 })
            .collect();
        let backend = NativeStatevectorBackend::new(5);
        let result =
            SequentialPlanner.execute_compact(&backend, &tasks, &params, &CancelToken::default());
        match result {
            Err(InfrastructureError::Backend(BackendError::InvalidResults(message))) => assert_eq!(
                message,
                "counts for circuit 1 contain a non-bitstring key \"\" (expected a string of 0/1 \
                 outcomes)"
            ),
            other => panic!("expected InvalidResults, got {other:?}"),
        }
    }

    /// The errors of a circuit that cannot run are those of `run_circuits`.
    #[test]
    fn compact_runs_fail_as_run_circuits_does() {
        let wide = ParameterizedCircuit::new(1)
            .x(0)
            .measure(0, 64)
            .assign_parameters(&[])
            .unwrap();
        let batch = [BoundCircuit::Native(bell()), BoundCircuit::Native(wide)];
        let backend = NativeStatevectorBackend::new(5);
        let expected = backend
            .run_circuits(&batch, &sampled_params(4))
            .unwrap_err();
        let compact = backend
            .run_circuits_compact(&batch, &sampled_params(4))
            .unwrap_err();
        assert!(
            matches!(&compact, BackendError::NativeCircuit(m) if m.contains("65 bits wide")),
            "{compact:?}"
        );
        assert_eq!(compact.to_string(), expected.to_string());
    }

    /// `cancel()` stops a compact call in flight as it does the others.
    #[test]
    fn cancel_stops_a_compact_call_in_flight() {
        let backend = NativeStatevectorBackend::new(1);
        let circuit = long_nan_circuit();
        assert_aborted(
            cancelled_after_100ms(&backend, || {
                backend.run_circuits_compact(&[circuit.duplicate()], &sampled_params(8))
            }),
            "run_circuits_compact",
        );
    }

    /// Criterion 3: `cancel()` from another thread stops `run_circuits` (one
    /// window, and several windows of a budget-capped batch) and
    /// `run_shots_distributed` with `Aborted`. Before #438 `cancel()` was a
    /// no-op and every call ended in `NonFiniteAmplitude`.
    #[test]
    fn cancel_stops_a_sampled_call_in_flight() {
        let backend = NativeStatevectorBackend::new(1);
        let circuit = long_nan_circuit();
        assert_aborted(
            cancelled_after_100ms(&backend, || {
                backend.run_circuits(&[circuit.duplicate()], &sampled_params(8))
            }),
            "run_circuits",
        );
        let three = [
            circuit.duplicate(),
            circuit.duplicate(),
            circuit.duplicate(),
        ];
        assert_aborted(
            cancelled_after_100ms(&backend, || {
                // One circuit per window: three windows in one call.
                let epoch = backend.cancel_epoch();
                backend.run_batch_with_cap(
                    sources(&three),
                    &sampled_params(8),
                    1,
                    usize::MAX,
                    epoch,
                )
            }),
            "run_circuits, several windows",
        );
        assert_aborted(
            cancelled_after_100ms(&backend, || {
                backend.run_shots_distributed(&circuit, &[4, 4], &sampled_params(8))
            }),
            "run_shots_distributed",
        );
        assert!(backend.interrupts_mid_wave(&[crate::CircuitTask {
            circuit: &circuit,
            shots: 8,
        }]));
        assert!(
            !backend.wants_cancel_watcher(),
            "the scheduler's watcher would add up to 50 ms to every run"
        );
    }

    /// A `cancel()` stops the calls in flight, not the next ones: after it, a
    /// call runs as usual. (A latch that stayed set would refuse every call
    /// from then on.) Before #438 `cancel()` did nothing, so this cannot fail
    /// there; it pins the epoch against a latch.
    #[test]
    fn a_cancel_does_not_stop_a_later_call() {
        let backend = NativeStatevectorBackend::new(3);
        backend.cancel();
        let counts = backend
            .run_circuits(&[BoundCircuit::Native(bell())], &sampled_params(64))
            .expect("a call after cancel() runs");
        assert_eq!(counts[0].values().sum::<u64>(), 64);
        let replicas = backend
            .run_shots_distributed(
                &BoundCircuit::Native(bell()),
                &[32, 32],
                &sampled_params(64),
            )
            .expect("a call after cancel() runs");
        assert_eq!(replicas.len(), 2);
    }

    /// Only a wave long enough to be worth a thread asks to be watched: its
    /// work, Σ gates × (2ⁿ + 128), reaches 2²¹ per thread it keeps busy (its
    /// circuits, at most the pool's threads). Gates are counted only on native
    /// circuits; OpenQASM text is always watched.
    #[test]
    fn only_a_wave_long_enough_asks_to_be_watched() {
        let backend = NativeStatevectorBackend::new(0);
        let task = |circuit| CircuitTask { circuit, shots: 8 };
        // `gates` Hadamards on an 18-qubit register, no measurement: each gate
        // is 2^18 + 128 = 262 272 units.
        let wide = |gates: usize| {
            let mut circuit = ParameterizedCircuit::new(18);
            for q in 0..gates {
                circuit = circuit.h(q);
            }
            BoundCircuit::Native(circuit.assign_parameters(&[]).unwrap())
        };
        let (seven, eight) = (wide(7), wide(8));
        // 3 gates × (4 + 128): far below.
        let small = BoundCircuit::Native(bell());
        assert!(!backend.interrupts_mid_wave(&[task(&small)]));
        // One circuit: 7 × 262 272 = 1 835 904 < 2^21 = 2 097 152 ≤ 8 × 262 272.
        assert!(!backend.interrupts_mid_wave(&[task(&seven)]));
        assert!(backend.interrupts_mid_wave(&[task(&eight)]));
        // Two circuits keep two threads busy when the pool has them: 3 671 808
        // units reach one thread's 2^21, not two threads' 4 194 304.
        assert_eq!(
            backend.interrupts_mid_wave(&[task(&seven), task(&seven)]),
            rayon::current_num_threads() == 1
        );
        // OpenQASM text, whose gates are not counted: watched.
        let qasm = BoundCircuit::Qasm2(bell().try_to_qasm2().unwrap());
        assert!(backend.interrupts_mid_wave(&[task(&qasm)]));
        assert!(!backend.interrupts_mid_wave(&[]));
    }

    /// Native forwarded with a wave cap, recording the thread each wave ran on,
    /// so the planner splits a batch into several watched waves.
    struct CappedWaves<'a> {
        inner: &'a NativeStatevectorBackend,
        cap: usize,
        threads: std::sync::Mutex<Vec<std::thread::ThreadId>>,
    }

    impl CappedWaves<'_> {
        fn note(&self) {
            self.threads
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .push(std::thread::current().id());
        }
    }

    impl QuantumBackend for CappedWaves<'_> {
        fn run_circuits(
            &self,
            qcs: &[BoundCircuit],
            params: &RunParams,
        ) -> Result<Vec<HashMap<String, u64>>, BackendError> {
            self.note();
            self.inner.run_circuits(qcs, params)
        }
        fn run_shots_distributed(
            &self,
            qc: &BoundCircuit,
            shot_batches: &[u32],
            params: &RunParams,
        ) -> Result<Vec<HashMap<String, u64>>, BackendError> {
            self.note();
            self.inner.run_shots_distributed(qc, shot_batches, params)
        }
        fn cancel(&self) {
            self.inner.cancel();
        }
        /// Always watched: the circuits here are far below native's threshold,
        /// and the test is about what watching does to the counts.
        fn interrupts_mid_wave(&self, _tasks: &[CircuitTask<'_>]) -> bool {
            true
        }
        fn capabilities(&self) -> BackendCapabilities {
            BackendCapabilities {
                max_concurrency: self.cap,
                supports_shot_distribution: true,
            }
        }
    }

    /// A guard that never reports an interrupt: it makes a token watched.
    struct Quiet;
    impl crate::Interrupt for Quiet {
        fn poll(&self) -> Result<(), BackendError> {
            Ok(())
        }
    }

    /// Criterion 4 (C-7, C-3): watching does not change a single count. Through
    /// both planners, with waves of two circuits (and two replicas), a run with
    /// a guarded token (each wave on its own thread) equals a run with a
    /// guard-less one (each wave on the calling thread), and both equal
    /// `run_and_sample` with each circuit's seed — the route every sampled
    /// call took before #438, so the cancellation hook and the classical-bit
    /// check moved before the simulation change nothing.
    #[test]
    fn watched_waves_give_the_same_counts_as_unwatched_ones() {
        use crate::{CircuitTask, Planner, SequentialPlanner, ShotDistributingPlanner};
        let caller = std::thread::current().id();
        let circuits: Vec<BoundCircuit> = (0..5)
            .map(|k| {
                BoundCircuit::Native(
                    ParameterizedCircuit::new(4)
                        .h(0)
                        .h(1)
                        .ry(2, polypus_circuit::Param(0))
                        .cx(1, 3)
                        .measure_all()
                        .assign_parameters(&[0.3 * f64::from(k)])
                        .unwrap(),
                )
            })
            .collect();
        let tasks: Vec<CircuitTask<'_>> = circuits
            .iter()
            .map(|circuit| CircuitTask {
                circuit,
                shots: 500,
            })
            .collect();
        let run = |token: crate::CancelToken| {
            let native = NativeStatevectorBackend::new(77);
            let backend = CappedWaves {
                inner: &native,
                cap: 2,
                threads: std::sync::Mutex::new(Vec::new()),
            };
            let sequential = SequentialPlanner
                .execute(&backend, &tasks, &sampled_params(500), &token)
                .unwrap();
            let replicas = ShotDistributingPlanner::new(4)
                .execute_replicas(&backend, &tasks[..1], &sampled_params(500), &token)
                .unwrap();
            let threads = backend.threads.into_inner().unwrap();
            assert_eq!(
                threads.len(),
                5,
                "three sequential waves, two replica waves"
            );
            (sequential, replicas, threads)
        };
        let (watched, watched_replicas, watched_threads) =
            run(crate::CancelToken::with_interrupt(Arc::new(Quiet)));
        let (plain, plain_replicas, plain_threads) = run(crate::CancelToken::default());
        assert!(watched_threads.iter().all(|&t| t != caller));
        assert!(plain_threads.iter().all(|&t| t == caller));
        assert_eq!(watched, plain);
        assert_eq!(watched_replicas, plain_replicas);

        // The independent route: `run_and_sample` per circuit, seeded as the
        // backend seeds circuit i of its first call.
        let simulator = StatevectorSimulator::new();
        let expected: Vec<HashMap<String, u64>> = circuits
            .iter()
            .enumerate()
            .map(|(i, circuit)| {
                let BoundCircuit::Native(concrete) = circuit else {
                    unreachable!("the test builds native circuits")
                };
                let raw = simulator
                    .run_and_sample(concrete, 500, circuit_seed(77, i as u64))
                    .unwrap();
                format_counts(concrete, concrete.declared_clbits(), raw)
            })
            .collect();
        assert_eq!(plain, expected);
    }
}

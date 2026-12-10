use crate::{CircuitSource, CostObservable, EvaluationError, EvaluationOracle, OracleErrorSlot};
use polypus_circuit::ParameterizedCircuit;
use polypus_infrastructure::{
    BoundCircuit, CancelToken, CircuitTask, Planner, QuantumBackend, RunParams,
};
use polypus_orchestration::{OracleFactory, Oracles, Resources};
use rayon::prelude::*;
use std::sync::Arc;

/// The least binding work, candidates × the template's instructions, that is
/// spread over rayon's pool; less is bound on the calling thread, where
/// handing it to the pool costs more than it saves. Binding takes 0.03 to
/// 0.05 µs per instruction, and the pool 5 to 20 µs to start and join even
/// for two candidates. In #430 (`bench_native_binding`, three runs on 4 and 16
/// threads) the parallel binding lost in some run at up to 13312
/// instructions (a 4-qubit QAOA, 1024 candidates) and won in every run from
/// 19584 up; this is the first power of two above every loss.
const PARALLEL_BINDING_MIN_INSTRUCTIONS: usize = 16384;

/// Oracle for standard VQC training.
///
/// Holds a single parameterised circuit template ([`CircuitSource`]). For each
/// candidate parameter vector `θ`, it binds `θ` to the template, runs the
/// resulting circuit through the backend, and returns the expectation value
/// computed by `observable`.
///
/// With a [`CircuitSource::Native`] template the per-candidate binding is pure
/// Rust (no GIL), and a batch large enough
/// (`PARALLEL_BINDING_MIN_INSTRUCTIONS`) is bound in parallel on rayon's
/// pool; with
/// [`CircuitSource::Qiskit`] it calls Python's `assign_parameters`, one
/// candidate after another.
///
/// The oracle owns only the *what* (bind candidates, build tasks, validate C-5);
/// the [`Planner`] owns the *how* (waves, concurrency cap, between-wave
/// `check_signals`, cancellation).
pub struct VqcOracle {
    /// Parameterised circuit template (ansatz parameters unbound).
    pub circuit: CircuitSource,
    pub config: Arc<RunParams>,
    pub backend: Arc<dyn QuantumBackend>,
    /// Owns how the bound circuits are executed and reduced (waves, concurrency).
    pub planner: Arc<dyn Planner>,
    pub observable: Arc<dyn CostObservable>,
    /// Cooperative cancellation, shared with the run's `Scheduler`/entry point.
    pub cancel: CancelToken,
    /// Shared with the `train` entry point: the first evaluation failure is
    /// recorded here and surfaced as a `PyErr` after `optimize` returns, since
    /// [`EvaluationOracle::evaluate_batch`] cannot return a `Result`.
    pub errors: OracleErrorSlot,
}

impl EvaluationOracle for VqcOracle {
    fn evaluate_batch(&self, candidates: &[Vec<f64>]) -> Vec<f64> {
        self.evaluate(candidates, self.config.shots, &self.config)
    }

    /// Every circuit of the batch runs with `shots` shots instead of the run's
    /// (`final_shots` of a training run). The backend gives each call its own
    /// sampling stream (contract C-7), so its shot noise is independent of the
    /// training's.
    fn evaluate_batch_with_shots(&self, candidates: &[Vec<f64>], shots: u32) -> Vec<f64> {
        self.evaluate(candidates, shots, &self.config)
    }
}

impl VqcOracle {
    /// Both trait methods: one value per candidate, each circuit measured with
    /// `shots` shots, every call to the backend with `config`.
    fn evaluate(&self, candidates: &[Vec<f64>], shots: u32, config: &RunParams) -> Vec<f64> {
        // Once evaluation has failed, stop doing work: return finite sentinels
        // and let the entry point surface the recorded error.
        if self.errors.failed() {
            return vec![0.0; candidates.len()];
        }
        match self.try_evaluate(candidates, shots, config) {
            Ok(values) => values,
            Err(e) => {
                // Type-erase the failure into the (pyo3-free) slot; the FFI edge
                // downcasts it back to re-raise the original exception.
                self.errors.record(Box::new(e), &self.config.id);
                vec![0.0; candidates.len()]
            }
        }
    }

    /// Fallible core of [`EvaluationOracle::evaluate_batch`]. Kept separate so
    /// the trait method (which must return `Vec<f64>`) can record any error and
    /// yield finite sentinels while the entry point re-raises it.
    fn try_evaluate(
        &self,
        candidates: &[Vec<f64>],
        shots: u32,
        config: &RunParams,
    ) -> Result<Vec<f64>, EvaluationError> {
        // Bind each candidate eagerly to the template. The concurrency/memory cap
        // is the Planner's job (`max_concurrency`), not this step.
        let bound = self.bind_all(candidates)?;

        // One 2D task per candidate, every one with the batch's `shots`: the
        // run's in training, `final_shots` for the final batch. `shots` comes
        // from the task, the single source of truth the Planner reads.
        let tasks: Vec<CircuitTask> = bound
            .iter()
            .map(|circuit| CircuitTask { circuit, shots })
            .collect();

        // Delegate execution + reduction to the Planner: it owns the waves, the
        // concurrency cap, the between-wave `check_signals` and the shot merge.
        // This replaces the oracle's former per-chunk submission loop entirely.
        let values = self.planner.evaluate(
            self.backend.as_ref(),
            &tasks,
            self.observable.as_ref(),
            config,
            &self.cancel,
        )?;

        // Contract C-5 stays in the oracle (its contract with the optimizer):
        // exactly one finite value per candidate. A short/long batch would index
        // out of bounds inside the pure-Rust optimizer; a NaN/inf would silently
        // poison it. Reported as a `Result`, never a panic (this runs under
        // `OracleErrorSlot`).
        if values.len() != candidates.len() {
            return Err(EvaluationError::WrongLength {
                expected: candidates.len(),
                got: values.len(),
            });
        }
        if let Some((index, &value)) = values.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return Err(EvaluationError::NonFinite { index, value });
        }
        Ok(values)
    }
}

impl VqcOracle {
    /// One bound circuit per candidate, in candidate order. A native template
    /// binds GIL-free, so a large enough batch is bound in parallel; a Qiskit
    /// one attaches for every candidate, so it stays on this thread. Either
    /// way a failure is the lowest-index candidate's, whichever thread bound
    /// it: every result is kept, then read in order, rather than letting
    /// rayon's `collect` keep whichever error it meets first.
    fn bind_all(&self, candidates: &[Vec<f64>]) -> Result<Vec<BoundCircuit>, EvaluationError> {
        match &self.circuit {
            CircuitSource::Native(template) if binds_in_parallel(template, candidates.len()) => {
                let results: Vec<Result<BoundCircuit, EvaluationError>> = candidates
                    .par_iter()
                    .map(|params| self.circuit.bind(params))
                    .collect();
                results.into_iter().collect()
            }
            _ => candidates
                .iter()
                .map(|params| self.circuit.bind(params))
                .collect(),
        }
    }
}

/// Whether `candidates` bindings of a native `template` are worth rayon's
/// pool (`PARALLEL_BINDING_MIN_INSTRUCTIONS`).
fn binds_in_parallel(template: &ParameterizedCircuit, candidates: usize) -> bool {
    template.gates().len().saturating_mul(candidates) >= PARALLEL_BINDING_MIN_INSTRUCTIONS
}

/// Assembles a [`VqcOracle`] for a training flow from the run's [`Resources`].
///
/// The `pyo3`-touching half of the training seam: it carries the domain inputs the
/// edge parsed (the parameterised template and the reducer) and, when
/// [`polypus_orchestration::TrainFlow`] runs, wires them to the run's backend,
/// planner, config, cancellation and error slot to produce the oracle the optimizer
/// queries. The *order* (`TrainFlow`) lives in `polypus-orchestration`; only this
/// assembly lives here.
pub struct VqcOracleFactory {
    /// Parameterised circuit template (ansatz parameters unbound).
    pub circuit: CircuitSource,
    /// Reduces measurement counts to the fitness scalar.
    pub observable: Arc<dyn CostObservable>,
}

impl OracleFactory for VqcOracleFactory {
    fn build(
        self,
        resources: &Resources,
        cancel: &CancelToken,
        errors: &OracleErrorSlot,
    ) -> Oracles {
        Box::new(VqcOracle {
            circuit: self.circuit,
            config: Arc::clone(&resources.config),
            backend: Arc::clone(&resources.backend),
            planner: Arc::clone(&resources.planner),
            observable: self.observable,
            cancel: cancel.clone(),
            errors: errors.clone(),
        })
        .into()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use polypus_circuit::{GateParam, ParameterizedCircuit};
    use polypus_infrastructure::{BackendError, OptLevel, RunParams};
    use polypus_observable::ObservableError;
    use std::collections::HashMap;
    use std::sync::Mutex;

    /// Native test double for the reduction step, replacing the former Python
    /// `expectation_values` seam: it returns the synthetic count the mock backend
    /// encodes under key "1" as the expectation, so a mis-ordered result vector is
    /// still detectable without touching Python.
    struct KeyOneObservable;

    impl CostObservable for KeyOneObservable {
        fn expectation_batch(
            &self,
            counts: &[HashMap<String, u64>],
        ) -> Result<Vec<f64>, ObservableError> {
            Ok(counts.iter().map(|c| c["1"] as f64).collect())
        }
    }

    /// A [`QuantumBackend`] that records the OpenQASM 2.0 text of every circuit
    /// handed to each `run_circuits` call, so a test can assert *how* the oracle
    /// chunked and ordered the work.
    ///
    /// With `fail = true` the call errors out before returning any counts, which
    /// is also before the Planner's between-wave `check_signals` reaches
    /// `Python::attach` — that is what lets the chunking/short-circuit tests
    /// below run against a bare interpreter.
    struct MockBackend {
        batch_size: usize,
        fail: bool,
        /// One entry per `run_circuits` call: the QASM of each circuit in it.
        calls: Mutex<Vec<Vec<String>>>,
        /// One entry per `run_circuits` call: the shots and the seed it was
        /// asked for.
        params: Mutex<Vec<(u32, Option<u64>)>>,
    }

    impl MockBackend {
        fn new(batch_size: usize, fail: bool) -> Self {
            Self {
                batch_size,
                fail,
                calls: Mutex::new(Vec::new()),
                params: Mutex::new(Vec::new()),
            }
        }

        /// The shots of each call so far.
        fn shots_per_call(&self) -> Vec<u32> {
            let params = self.params.lock().unwrap_or_else(|p| p.into_inner());
            params.iter().map(|&(shots, _)| shots).collect()
        }

        /// The seed of each call so far.
        fn seeds_per_call(&self) -> Vec<Option<u64>> {
            let params = self.params.lock().unwrap_or_else(|p| p.into_inner());
            params.iter().map(|&(_, seed)| seed).collect()
        }

        /// The per-call chunk sizes observed so far.
        fn chunk_sizes(&self) -> Vec<usize> {
            self.locked_calls().iter().map(Vec::len).collect()
        }

        /// Every circuit seen, flattened across calls in submission order.
        fn submitted_qasm(&self) -> Vec<String> {
            self.locked_calls().iter().flatten().cloned().collect()
        }

        fn locked_calls(&self) -> std::sync::MutexGuard<'_, Vec<Vec<String>>> {
            self.calls.lock().unwrap_or_else(|p| p.into_inner())
        }
    }

    impl QuantumBackend for MockBackend {
        fn run_circuits(
            &self,
            qcs: &[BoundCircuit],
            config: &RunParams,
        ) -> Result<Vec<HashMap<String, u64>>, BackendError> {
            let mut calls = self.locked_calls();
            // Index of the first circuit of this chunk within the whole batch;
            // it is what the synthetic counts encode, so a mis-ordered result
            // vector is detectable.
            let offset: usize = calls.iter().map(Vec::len).sum();
            calls.push(qcs.iter().map(qasm_of).collect());
            drop(calls);
            self.params
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .push((config.shots, config.seed));

            if self.fail {
                return Err(BackendError::Conversion("mock failure".to_string()));
            }
            // Encode each candidate's batch position in the "1" count (read back by
            // `KeyOneObservable`) and park the rest of the shots under "0", so the
            // synthetic result still conserves `config.shots` (contract C-3, now
            // validated centrally by the Planner's `validate_run_results`).
            // `offset + i` stays well
            // under the 16 shots for these 5 candidates.
            Ok((0..qcs.len())
                .map(|i| {
                    let ones = (offset + i) as u64;
                    HashMap::from([
                        ("1".to_string(), ones),
                        ("0".to_string(), u64::from(config.shots) - ones),
                    ])
                })
                .collect())
        }

        fn capabilities(&self) -> polypus_infrastructure::BackendCapabilities {
            // The Planner waves at this size, reproducing the old chunking that
            // these tests assert on.
            polypus_infrastructure::BackendCapabilities {
                max_concurrency: self.batch_size,
                supports_shot_distribution: true,
            }
        }
    }

    /// The tests only ever bind native templates, so every circuit the mock sees
    /// is `Native`; the other arms exist to keep the match exhaustive.
    fn qasm_of(circuit: &BoundCircuit) -> String {
        match circuit {
            BoundCircuit::Native(cc) => cc.try_to_qasm2().unwrap(),
            BoundCircuit::Qasm2(qasm) => qasm.clone(),
            BoundCircuit::Foreign(_) => panic!("the mock never receives a Qiskit circuit"),
        }
    }

    /// One-parameter template, so each candidate binds to a distinguishable
    /// circuit (a different `ry` angle in the emitted QASM).
    fn template() -> CircuitSource {
        CircuitSource::Native(
            ParameterizedCircuit::new(1)
                .ry(0, GateParam::Param(0))
                .measure_all(),
        )
    }

    fn config() -> Arc<RunParams> {
        Arc::new(RunParams {
            id: "vqc-oracle-test".to_string(),
            shots: 16,
            seed: Some(7),
            opt_level: OptLevel::default(),
        })
    }

    /// Five one-dimensional candidates with distinct angles.
    fn candidates() -> Vec<Vec<f64>> {
        (0..5).map(|i| vec![0.1 * (i as f64 + 1.0)]).collect()
    }

    /// Build an oracle over `backend`, reducing counts with [`KeyOneObservable`]
    /// (the native stand-in for the former Python `expectation_values` seam, so
    /// the tests need no installed package and only a bare interpreter for
    /// the Planner's between-wave signal check).
    fn oracle(backend: Arc<MockBackend>) -> VqcOracle {
        VqcOracle {
            circuit: template(),
            config: config(),
            backend,
            planner: Arc::new(polypus_infrastructure::SequentialPlanner),
            observable: Arc::new(KeyOneObservable),
            cancel: polypus_infrastructure::CancelToken::default(),
            errors: OracleErrorSlot::new(),
        }
    }

    #[test]
    fn first_wave_is_sized_by_max_concurrency_and_a_failure_short_circuits() {
        pyo3::Python::initialize();
        let backend = Arc::new(MockBackend::new(3, true));
        let oracle = oracle(Arc::clone(&backend));

        let values = oracle.evaluate_batch(&candidates());

        assert_eq!(
            values,
            vec![0.0; 5],
            "a failed evaluation must yield one finite sentinel per candidate (contract C-5)"
        );
        assert!(
            oracle.errors.failed(),
            "the backend failure must be recorded in the shared slot"
        );
        assert_eq!(
            backend.chunk_sizes(),
            vec![3],
            "the first wave must be `max_concurrency` circuits, and the `?` must \
             short-circuit the wave loop instead of submitting the remainder"
        );
    }

    #[test]
    fn a_recorded_failure_short_circuits_later_batches_without_touching_the_backend() {
        pyo3::Python::initialize();
        let backend = Arc::new(MockBackend::new(3, true));
        let oracle = oracle(Arc::clone(&backend));

        let first = oracle.evaluate_batch(&candidates());
        let second = oracle.evaluate_batch(&candidates());

        assert_eq!(first, vec![0.0; 5]);
        assert_eq!(second, vec![0.0; 5]);
        assert_eq!(
            backend.chunk_sizes().len(),
            1,
            "once a failure is recorded, `evaluate_batch` must return sentinels \
             without calling the backend again"
        );
    }

    #[test]
    fn multiple_successful_chunks_preserve_candidate_order() {
        // The Planner still touches the GIL once per wave for its signal check, so
        // the interpreter must be initialised even though the reduction is native.
        pyo3::Python::initialize();

        let backend = Arc::new(MockBackend::new(3, false));
        let oracle = oracle(Arc::clone(&backend));
        let candidates = candidates();

        let values = oracle.evaluate_batch(&candidates);

        assert!(
            !oracle.errors.failed(),
            "a fully successful evaluation must record no error"
        );
        // The mock encodes each circuit's position in the whole batch as its
        // count and the shim turns that into the expectation value, so this is
        // exactly "candidate i's result landed at index i".
        assert_eq!(values, vec![0.0, 1.0, 2.0, 3.0, 4.0]);
        assert_eq!(
            backend.chunk_sizes(),
            vec![3, 2],
            "5 candidates at max_concurrency 3 must be submitted as 3 + 2"
        );
        // …and the circuits themselves reached the backend in candidate order.
        let expected: Vec<String> = candidates
            .iter()
            .map(|params| qasm_of(&template().bind(params).expect("binding succeeds")))
            .collect();
        assert_eq!(backend.submitted_qasm(), expected);
    }

    /// `evaluate_batch` measures every circuit with the run's shots, and
    /// `evaluate_batch_with_shots` with the shots it is given, in every wave,
    /// for the same candidates in the same order; both send the run's seed,
    /// which the backend derives each call's from (C-7).
    #[test]
    fn a_batch_with_shots_puts_them_in_every_task() {
        pyo3::Python::initialize();
        let backend = Arc::new(MockBackend::new(3, false));
        let oracle = oracle(Arc::clone(&backend));
        let candidates = candidates();

        let values = oracle.evaluate_batch(&candidates);
        assert_eq!(backend.shots_per_call(), vec![16, 16]);
        let with_shots = oracle.evaluate_batch_with_shots(&candidates, 4096);

        assert!(!oracle.errors.failed());
        // Two waves of 3 + 2 at the run's 16 shots, then two at 4096.
        assert_eq!(backend.shots_per_call(), vec![16, 16, 4096, 4096]);
        assert_eq!(backend.chunk_sizes(), vec![3, 2, 3, 2]);
        // The run's seed on every call: the backend derives each call's.
        assert_eq!(backend.seeds_per_call(), vec![Some(7); 4]);
        // The same circuits, in candidate order.
        let submitted = backend.submitted_qasm();
        assert_eq!(submitted[..5], submitted[5..]);
        // The mock counts each circuit's position in the run, so the second
        // batch reads 5 to 9 where the first read 0 to 4: a value per
        // candidate, in order.
        assert_eq!(values, vec![0.0, 1.0, 2.0, 3.0, 4.0]);
        assert_eq!(with_shots, vec![5.0, 6.0, 7.0, 8.0, 9.0]);
    }

    /// An oracle over `backend` measuring `shots` shots per circuit.
    fn oracle_with_shots(backend: Arc<MockBackend>, shots: u32) -> VqcOracle {
        VqcOracle {
            config: Arc::new(RunParams {
                shots,
                ..(*config()).clone()
            }),
            ..oracle(backend)
        }
    }

    /// A pool of four threads, so a test of the parallel binding has several
    /// threads to race even on a CI runner with one or two CPUs.
    fn four_threads() -> rayon::ThreadPool {
        rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .expect("a four-thread pool")
    }

    /// Enough candidates of [`template`] to be bound in parallel, twice over.
    fn a_parallel_batch_size() -> usize {
        let CircuitSource::Native(template) = template() else {
            unreachable!("the test template is native")
        };
        let n = 2 * PARALLEL_BINDING_MIN_INSTRUCTIONS.div_ceil(template.gates().len());
        assert!(binds_in_parallel(&template, n));
        n
    }

    /// A batch large enough to be bound in parallel still reaches the backend,
    /// and comes back, in candidate order (#430).
    #[test]
    fn a_batch_bound_in_parallel_keeps_candidate_order() {
        pyo3::Python::initialize();
        let n = a_parallel_batch_size();
        let candidates: Vec<Vec<f64>> = (0..n).map(|i| vec![0.01 * (i as f64 + 1.0)]).collect();
        let backend = Arc::new(MockBackend::new(n, false));
        let oracle = oracle_with_shots(Arc::clone(&backend), n as u32);

        let values = four_threads().install(|| oracle.evaluate_batch(&candidates));

        assert!(!oracle.errors.failed());
        let expected: Vec<String> = candidates
            .iter()
            .map(|params| qasm_of(&template().bind(params).expect("binding succeeds")))
            .collect();
        assert_eq!(backend.submitted_qasm(), expected);
        assert_eq!(values, (0..n).map(|i| i as f64).collect::<Vec<_>>());
    }

    /// When several candidates of a batch bound in parallel fail, the error
    /// is the lowest-index one's on every run, not whichever thread failed
    /// first (#430), and nothing reaches the backend. The two failures sit at
    /// the end of the batch's first half and the start of its second, which
    /// rayon's split hands to different threads: the second is reached almost
    /// at once, the first only after its whole half, so taking the first
    /// error met (rayon's `collect` into a `Result`) reports the wrong one.
    #[test]
    fn a_batch_bound_in_parallel_fails_with_its_first_candidate_s_error() {
        let n = a_parallel_batch_size();
        let mut candidates: Vec<Vec<f64>> = (0..n).map(|i| vec![0.01 * i as f64]).collect();
        // The template takes one angle: two here and three there, so the two
        // errors read differently.
        candidates[n / 2 - 1] = vec![0.1, 0.2];
        candidates[n / 2] = vec![0.1, 0.2, 0.3];
        let backend = Arc::new(MockBackend::new(n, false));
        let oracle = oracle_with_shots(Arc::clone(&backend), 16);
        let pool = four_threads();

        for _ in 0..50 {
            match pool.install(|| oracle.try_evaluate(&candidates, 16, &oracle.config)) {
                Err(EvaluationError::Binding(
                    polypus_circuit::CircuitError::WrongNumberOfParams { got, .. },
                )) => assert_eq!(got, 2, "the first failing candidate's error"),
                other => {
                    panic!("expected the first failing candidate's binding error, got {other:?}")
                }
            }
        }
        assert!(backend.chunk_sizes().is_empty());
    }

    /// Timings behind `PARALLEL_BINDING_MIN_INSTRUCTIONS`: binding a batch of
    /// native candidates on one thread and on rayon's pool, for the
    /// benchmarks' ansatzes. Assertion-free; run with
    /// ```text
    /// LD_LIBRARY_PATH=~/miniconda3/lib cargo test --release -p polypus-evaluation \
    ///   vqc_oracle::tests::bench_native_binding -- --ignored --nocapture
    /// ```
    #[test]
    #[ignore = "perf micro-benchmark: prints timings, run explicitly with --ignored --nocapture"]
    fn bench_native_binding() {
        use std::hint::black_box;
        use std::time::Instant;

        // `bench_native_vs_qiskit.py`'s QAOA (4 qubits) and `bench_batching.py`'s
        // ansatz (8 qubits), both with two angles.
        let ring = |n: usize, edges: &[(usize, usize)]| {
            let mut qc = ParameterizedCircuit::new(n);
            for q in 0..n {
                qc = qc.h(q);
            }
            for &(a, b) in edges {
                qc = qc.rzz(a, b, GateParam::Param(0));
            }
            for q in 0..n {
                qc = qc.rx(q, GateParam::Param(1));
            }
            CircuitSource::Native(qc.measure_all())
        };
        let chain: Vec<(usize, usize)> = (0..7).map(|q| (q, q + 1)).collect();
        // A deeper one: 16 qubits, the 8-qubit chain's layer repeated 8 times.
        let deep: Vec<(usize, usize)> = (0..8).flat_map(|_| (0..15).map(|q| (q, q + 1))).collect();
        let templates = [
            ("qaoa 4q", ring(4, &[(0, 1), (1, 2), (2, 3), (3, 0)])),
            ("chain 8q", ring(8, &chain)),
            ("deep 16q", ring(16, &deep)),
        ];
        println!("threads: {}", rayon::current_num_threads());
        for (name, template) in &templates {
            for n in [2usize, 4, 8, 16, 32, 64, 128, 256, 1024] {
                let candidates: Vec<Vec<f64>> = (0..n)
                    .map(|i| vec![0.01 * i as f64, 0.02 * i as f64])
                    .collect();
                let time = |parallel: bool| {
                    let rounds = (20_000 / n).max(20);
                    let start = Instant::now();
                    for _ in 0..rounds {
                        let bound: Vec<BoundCircuit> = if parallel {
                            candidates
                                .par_iter()
                                .map(|p| template.bind(p).unwrap())
                                .collect()
                        } else {
                            candidates
                                .iter()
                                .map(|p| template.bind(p).unwrap())
                                .collect()
                        };
                        black_box(bound);
                    }
                    start.elapsed().as_secs_f64() / rounds as f64 * 1e6
                };
                // Warm the pool and the allocator before timing.
                time(true);
                time(false);
                let (serial, parallel) = (time(false), time(true));
                let CircuitSource::Native(circuit) = template else {
                    unreachable!("native templates")
                };
                println!(
                    "{name} n={n:>4} ({:>6} instructions): serial {serial:8.2} us  \
                     parallel {parallel:8.2} us  ratio {:5.2}",
                    n * circuit.gates().len(),
                    serial / parallel
                );
            }
        }
    }
}

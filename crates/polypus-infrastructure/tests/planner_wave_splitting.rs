//! Issue #147 regression: `SequentialPlanner::execute` sizes its waves with the
//! *batch-aware* cap (`capabilities_for`), so a high-qubit batch on the native or
//! local backend is split into several memory-capped waves — with the between-wave
//! cancellation/interrupt checkpoint running once per wave — instead of one
//! uninterruptible wave.
//!
//! These live here (not in `polypus-backend`, where the `Planner` now lives)
//! because they exercise the *real* `NativeStatevectorBackend` / `LocalBackend`
//! capability arithmetic, which those backends only implement in this crate. The
//! cap decision is taken by the real backend (`WaveSpy::capabilities_for` delegates
//! to it), but the circuits are never simulated: a `WaveSpy` intercepts
//! `run_circuits`, records each wave's size and returns dummy valid counts — so a
//! 40-qubit circuit (16 TiB statevector ⇒ cap 1 under any budget the host can
//! detect or a user can set; issue #215 made the default host-dependent, so a
//! 30-qubit circuit vs. a fixed 16 GiB no longer pins the outcome) never
//! allocates `2^40` amplitudes.

use std::sync::Mutex;

use polypus_circuit::ParameterizedCircuit;
use polypus_infrastructure::{
    BackendCapabilities, BackendError, BoundCircuit, CancelToken, CircuitTask, Counts,
    InfrastructureError, LocalBackend, NativeStatevectorBackend, OptLevel, Planner, QuantumBackend,
    RunParams, SequentialPlanner,
};

/// Wraps a real backend to borrow its batch-aware cap while stubbing out
/// execution: `run_circuits` records the wave size and returns one valid counts
/// map per circuit, so nothing is ever simulated. Optionally cancels a shared
/// token from inside the first wave.
struct WaveSpy<'b> {
    inner: &'b dyn QuantumBackend,
    calls: Mutex<Vec<usize>>,
    cancel_after_first: Option<CancelToken>,
}

impl QuantumBackend for WaveSpy<'_> {
    fn run_circuits(
        &self,
        qcs: &[BoundCircuit],
        params: &RunParams,
    ) -> Result<Vec<Counts>, BackendError> {
        self.calls.lock().unwrap().push(qcs.len());
        if let Some(token) = &self.cancel_after_first {
            token.cancel();
        }
        Ok(qcs
            .iter()
            .map(|_| Counts::from([("0".to_string(), u64::from(params.shots))]))
            .collect())
    }

    // The whole point: waves are sized by the real backend's batch-aware cap.
    fn capabilities_for(
        &self,
        tasks: &[CircuitTask<'_>],
    ) -> Result<BackendCapabilities, InfrastructureError> {
        self.inner.capabilities_for(tasks)
    }
}

fn params() -> RunParams {
    RunParams {
        id: "wave-test".to_string(),
        shots: 8,
        seed: Some(7),
        opt_level: OptLevel::default(),
    }
}

/// Four 40-qubit tasks, referencing one zero-gate circuit (never simulated).
fn wide_batch(circuit: &BoundCircuit) -> Vec<CircuitTask<'_>> {
    (0..4).map(|_| CircuitTask { circuit, shots: 8 }).collect()
}

fn wide_native() -> BoundCircuit {
    BoundCircuit::Native(
        ParameterizedCircuit::new(40)
            .assign_parameters(&[])
            .unwrap(),
    )
}

/// Native: a high-qubit batch is split into several waves respecting the
/// memory-derived cap (cap 1 for a 16 TiB statevector ⇒ four single-circuit waves).
#[test]
fn execute_splits_high_qubit_native_batch_into_memory_capped_waves() {
    let native = NativeStatevectorBackend::new(0);
    let wide = wide_native();
    let tasks = wide_batch(&wide);
    let spy = WaveSpy {
        inner: &native,
        calls: Mutex::new(Vec::new()),
        cancel_after_first: None,
    };

    let out = SequentialPlanner
        .execute(&spy, &tasks, &params(), &CancelToken::default())
        .unwrap();

    assert_eq!(out.len(), 4);
    assert_eq!(
        *spy.calls.lock().unwrap(),
        vec![1, 1, 1, 1],
        "cap 1 must split the batch into four single-circuit waves"
    );
}

/// Local: same split, cap taken from the real `LocalBackend::capabilities_for`.
#[test]
fn execute_splits_high_qubit_local_batch_into_memory_capped_waves() {
    pyo3::Python::initialize();
    let local = LocalBackend::new("statevector".to_string(), None);
    let wide = wide_native();
    let tasks = wide_batch(&wide);
    let spy = WaveSpy {
        inner: &local,
        calls: Mutex::new(Vec::new()),
        cancel_after_first: None,
    };

    let out = SequentialPlanner
        .execute(&spy, &tasks, &params(), &CancelToken::default())
        .unwrap();

    assert_eq!(out.len(), 4);
    assert_eq!(*spy.calls.lock().unwrap(), vec![1, 1, 1, 1]);
}

/// Native: the wave boundary is honoured *between* waves — cancelling from inside
/// the first wave stops the second from launching.
#[test]
fn execute_checks_between_native_waves_not_only_at_the_end() {
    let native = NativeStatevectorBackend::new(0);
    let wide = wide_native();
    let tasks = wide_batch(&wide);
    let token = CancelToken::default();
    let spy = WaveSpy {
        inner: &native,
        calls: Mutex::new(Vec::new()),
        cancel_after_first: Some(token.clone()),
    };

    let err = SequentialPlanner
        .execute(&spy, &tasks, &params(), &token)
        .unwrap_err();

    assert!(matches!(err, InfrastructureError::Cancelled));
    assert_eq!(
        *spy.calls.lock().unwrap(),
        vec![1],
        "the second wave must not launch after cancellation at the first boundary"
    );
}

/// Local: same between-wave boundary, cap from the real `LocalBackend`.
#[test]
fn execute_checks_between_local_waves_not_only_at_the_end() {
    pyo3::Python::initialize();
    let local = LocalBackend::new("statevector".to_string(), None);
    let wide = wide_native();
    let tasks = wide_batch(&wide);
    let token = CancelToken::default();
    let spy = WaveSpy {
        inner: &local,
        calls: Mutex::new(Vec::new()),
        cancel_after_first: Some(token.clone()),
    };

    let err = SequentialPlanner
        .execute(&spy, &tasks, &params(), &token)
        .unwrap_err();

    assert!(matches!(err, InfrastructureError::Cancelled));
    assert_eq!(*spy.calls.lock().unwrap(), vec![1]);
}

/// A circuit that splits a branch twelve times: at 1024 shots it keeps
/// `live_statevectors(1024, 12) = 11` statevectors alive, and is planned with
/// one more for the transient copy (`statevectors_per_circuit` = 12).
fn dynamic_at(width: usize) -> BoundCircuit {
    let mut pc = ParameterizedCircuit::new(width);
    for _ in 0..12 {
        pc = pc.h(0).measure(0, 0);
    }
    BoundCircuit::Native(pc.h(0).assign_parameters(&[]).unwrap())
}

/// A native batch of dynamic circuits at 1024 shots plans with the live
/// factor: the same width and batch that a terminal circuit runs as one wave
/// is split one circuit at a time, as `wave_concurrency` with factor 12 says.
/// A dynamic OpenQASM 2.0 program counts the same as the circuit it imports to.
#[test]
fn dynamic_batch_uses_live_factor() {
    // A width whose statevector the active budget holds two or three of:
    // two terminal circuits fit at once, two dynamic ones (12 each) do not.
    let budget = polypus_infrastructure::active_budget().bytes;
    let width = ((budget / 16).ilog2() - 1) as usize;
    assert!(width <= polypus_sim::MAX_QUBITS, "budget {budget}");
    let threads = rayon::current_num_threads();

    let dynamic = dynamic_at(width);
    let BoundCircuit::Native(cc) = &dynamic else {
        unreachable!()
    };
    assert_eq!(polypus_sim::live_statevectors(1024, 12), 11);
    assert_eq!(polypus_sim::statevectors_per_circuit(cc, 1024), 12);
    let terminal = BoundCircuit::Native(
        ParameterizedCircuit::new(width)
            .h(0)
            .measure_all()
            .assign_parameters(&[])
            .unwrap(),
    );
    let native = NativeStatevectorBackend::new(0);
    let run = RunParams {
        shots: 1024,
        ..params()
    };
    // The same dynamic circuit as OpenQASM 2.0 text plans with the same factor.
    let dynamic_qasm = BoundCircuit::Qasm2(cc.try_to_qasm2().unwrap());
    for (circuit, factor, waves) in [
        (&terminal, 1, vec![2]),
        (&dynamic, 12, vec![1, 1]),
        (&dynamic_qasm, 12, vec![1, 1]),
    ] {
        let tasks: Vec<CircuitTask<'_>> = (0..2)
            .map(|_| CircuitTask {
                circuit,
                shots: 1024,
            })
            .collect();
        let caps = native.capabilities_for(&tasks).unwrap();
        assert_eq!(
            caps.max_concurrency,
            polypus_infrastructure::wave_concurrency(width, threads, 2, factor),
            "factor {factor}"
        );
        let spy = WaveSpy {
            inner: &native,
            calls: Mutex::new(Vec::new()),
            cancel_after_first: None,
        };
        SequentialPlanner
            .execute(&spy, &tasks, &run, &CancelToken::default())
            .unwrap();
        assert_eq!(*spy.calls.lock().unwrap(), waves, "factor {factor}");
    }
}

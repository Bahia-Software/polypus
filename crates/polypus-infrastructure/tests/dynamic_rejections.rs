//! Contract C-4 rejections in the built-in backends (ADR 0011): every native
//! consumer that needs one final state, QMIO and a native backend with a
//! transpiler that does not declare it keeps dynamic instructions refuse a
//! dynamic circuit (a reset, an `IfBit`, or a gate after a measurement of its
//! qubit) with a typed error, before any simulation or submission.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use polypus_circuit::{ConcreteCircuit, GateInstruction as G, ParameterizedCircuit};
use polypus_infrastructure::transpiler::{TranspileOptions, Transpiler};
use polypus_infrastructure::{
    AdjointTask, BackendError, BoundCircuit, NativeStatevectorBackend, OptLevel, QuantumBackend,
    RunParams,
};
use polypus_sim::AngleRef;

fn params() -> RunParams {
    RunParams {
        id: "dynamic-rejections".to_string(),
        shots: 16,
        seed: Some(3),
        opt_level: OptLevel::default(),
    }
}

/// `measure q[0]; x q[0]`: the dynamic circuit Python users build first.
fn measure_then_x() -> ConcreteCircuit {
    ParameterizedCircuit::new(1)
        .measure(0, 0)
        .x(0)
        .assign_parameters(&[])
        .unwrap()
}

/// A reset with no measurement: the exact path's partial-measurement rule does
/// not see it.
fn reset_without_measure() -> ConcreteCircuit {
    ParameterizedCircuit::new(2)
        .h(0)
        .reset(0)
        .assign_parameters(&[])
        .unwrap()
}

/// `measure_all` followed by a gate: a full read-out, which the exact path
/// accepts, and then a unitary.
fn measure_all_then_gate() -> ConcreteCircuit {
    ParameterizedCircuit::new(2)
        .h(0)
        .measure_all()
        .x(1)
        .assign_parameters(&[])
        .unwrap()
}

/// A gate conditioned on an unwritten bit, with no measurement at all.
fn unmeasured_ifbit() -> ConcreteCircuit {
    ParameterizedCircuit::new(2)
        .h(0)
        .if_bit(0, G::X(1))
        .assign_parameters(&[])
        .unwrap()
}

fn dynamic_circuits() -> Vec<ConcreteCircuit> {
    vec![
        measure_then_x(),
        reset_without_measure(),
        measure_all_then_gate(),
        unmeasured_ifbit(),
    ]
}

/// The message of a `NativeCircuit` error, or a panic naming what came instead.
fn native_message<T: std::fmt::Debug>(result: Result<T, BackendError>) -> String {
    match result {
        Err(BackendError::NativeCircuit(message)) => message,
        other => panic!("expected NativeCircuit, got {other:?}"),
    }
}

fn assert_dynamic_message(message: &str) {
    assert!(
        message.contains("does not support dynamic circuits"),
        "{message}"
    );
}

#[test]
fn run_circuits_exact_family_rejects_reset_without_measure() {
    assert_exact_family_rejects(reset_without_measure());
}

#[test]
fn run_circuits_exact_family_rejects_measure_all_then_gate() {
    assert_exact_family_rejects(measure_all_then_gate());
}

fn assert_exact_family_rejects(circuit: ConcreteCircuit) {
    let backend = NativeStatevectorBackend::new(0);
    let qcs = [BoundCircuit::Native(circuit)];
    let read = AtomicUsize::new(0);
    assert_dynamic_message(&native_message(backend.run_circuits_exact(&qcs, &params())));
    assert_dynamic_message(&native_message(backend.run_circuits_exact_with(
        &qcs,
        &params(),
        |_| {
            read.fetch_add(1, Ordering::SeqCst);
            Ok::<_, BackendError>(())
        },
    )));
    assert_dynamic_message(&native_message(backend.run_circuits_exact_on_states(
        &qcs,
        &params(),
        |_, _| {
            read.fetch_add(1, Ordering::SeqCst);
            Ok::<_, BackendError>(())
        },
    )));
    assert_eq!(read.load(Ordering::SeqCst), 0, "nothing was read");
}

/// `fidelity_matrix` holds the states it pairs (`simulate_states`) and, when
/// two statevectors do not fit, uncomputes the columns: both need unitary
/// circuits. A dynamic row or column is refused whatever the route.
#[test]
fn fidelity_matrix_and_simulate_states_reject_dynamic() {
    let backend = NativeStatevectorBackend::new(0);
    let unitary = ParameterizedCircuit::new(2)
        .h(0)
        .cx(0, 1)
        .assign_parameters(&[])
        .unwrap();
    for dynamic in [
        reset_without_measure(),
        unmeasured_ifbit(),
        measure_then_x(),
    ] {
        let dynamic = ConcreteCircuit::new(2, dynamic.gates().to_vec());
        for (rows, columns) in [
            (vec![dynamic.clone()], None),
            (vec![unitary.clone()], Some(vec![dynamic.clone()])),
            (vec![dynamic.clone()], Some(vec![unitary.clone()])),
        ] {
            match backend.fidelity_matrix(&rows, columns.as_deref(), None) {
                Err(BackendError::UnsupportedCircuit(message)) => {
                    assert!(message.contains("unitary"), "{message}")
                }
                other => panic!("expected UnsupportedCircuit, got {other:?}"),
            }
        }
    }
}

/// `qml.kernel_matrix`'s exact path is [`NativeStatevectorBackend::fidelity_matrix`]
/// on the states of a feature map; its sampled path inverts the columns
/// (`ConcreteCircuit::inverse`). Both refuse a dynamic state. (A
/// `polypus_qml::FeatureStates` can only be built by encoders, which never emit
/// a dynamic instruction.)
#[test]
fn qml_kernel_rejects_dynamic() {
    let backend = NativeStatevectorBackend::new(0);
    for dynamic in dynamic_circuits() {
        let dynamic = ConcreteCircuit::new(2, dynamic.gates().to_vec());
        assert!(matches!(
            backend.fidelity_matrix(std::slice::from_ref(&dynamic), None, None),
            Err(BackendError::UnsupportedCircuit(_))
        ));
        assert!(dynamic.inverse().is_err());
    }
}

#[test]
fn run_adjoint_rejects_dynamic() {
    let backend = NativeStatevectorBackend::new(0);
    let z0 = |b: usize| if b & 1 == 0 { 1.0 } else { -1.0 };
    for dynamic in dynamic_circuits() {
        let mut gates = vec![G::Ry {
            qubit: 0,
            theta: polypus_circuit::GateParam::Fixed(0.4),
        }];
        gates.extend_from_slice(dynamic.gates());
        let circuit = ConcreteCircuit::new(2, gates);
        let task = [AdjointTask {
            circuit: &circuit,
            wrt: &[AngleRef::new(0, 0)],
            weight: z0,
        }];
        assert_dynamic_message(&native_message(backend.run_adjoint(&task, None)));
    }
}

/// The pre-check `polypus.backend_compatibility` reports is the step a run
/// takes first, with the error it fails with: a dynamic native circuit is
/// refused by both with the same message.
#[test]
fn check_circuit_rejects_a_dynamic_native_circuit_as_the_run_does() {
    let backend = NativeStatevectorBackend::new(0);
    for dynamic in dynamic_circuits() {
        let circuit = BoundCircuit::Native(dynamic);
        let checked = native_message(NativeStatevectorBackend::check_circuit(&circuit));
        let run = native_message(backend.run_circuits(std::slice::from_ref(&circuit), &params()));
        let distributed =
            native_message(backend.run_shots_distributed(&circuit, &[7, 5], &params()));
        assert_dynamic_message(&checked);
        assert_eq!(checked, run);
        assert_eq!(checked, distributed);
    }
}

/// Counts its calls; optionally declares that it keeps dynamic instructions.
struct CountingTranspiler {
    calls: Arc<AtomicUsize>,
    preserves: bool,
}

impl Transpiler for CountingTranspiler {
    fn transpile(&self, circuit: &ConcreteCircuit, _opts: &TranspileOptions) -> ConcreteCircuit {
        self.calls.fetch_add(1, Ordering::SeqCst);
        circuit.clone()
    }

    fn preserves_dynamic_instructions(&self) -> bool {
        self.preserves
    }
}

/// Review Focus 5: a user `Transpiler` that does not declare it keeps
/// dynamic instructions is never handed a dynamic circuit (it could strip a
/// condition and run the gate unconditionally); the run fails, typed, before
/// it is called. One that declares it is called, and the circuit then meets
/// the simulator's own rejection.
#[test]
fn non_identity_transpiler_rejects_dynamic() {
    for preserves in [false, true] {
        let calls = Arc::new(AtomicUsize::new(0));
        let backend = NativeStatevectorBackend::with_transpiler(
            0,
            Box::new(CountingTranspiler {
                calls: Arc::clone(&calls),
                preserves,
            }),
        );
        let circuit = BoundCircuit::Native(unmeasured_ifbit());
        let message = native_message(backend.run_circuits(&[circuit], &params()));
        if preserves {
            assert_eq!(calls.load(Ordering::SeqCst), 1);
            assert_dynamic_message(&message);
        } else {
            assert_eq!(calls.load(Ordering::SeqCst), 0, "{message}");
            assert!(
                message.contains("transpiler") && message.contains("dynamic"),
                "{message}"
            );
        }
    }
    // A terminal circuit still goes through the transpiler.
    let calls = Arc::new(AtomicUsize::new(0));
    let backend = NativeStatevectorBackend::with_transpiler(
        0,
        Box::new(CountingTranspiler {
            calls: Arc::clone(&calls),
            preserves: false,
        }),
    );
    let bell = ParameterizedCircuit::new(2)
        .h(0)
        .cx(0, 1)
        .measure_all()
        .assign_parameters(&[])
        .unwrap();
    backend
        .run_circuits(&[BoundCircuit::Native(bell)], &params())
        .expect("a terminal circuit runs");
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}

#[cfg(feature = "qmio")]
#[test]
fn qmio_rejects_dynamic_before_submission() {
    use polypus_infrastructure::execution_config::QmioProgramFormat;
    use polypus_infrastructure::QmioBackend;

    for format in [
        QmioProgramFormat::OpenQasm,
        QmioProgramFormat::QirText,
        QmioProgramFormat::QirBitcode,
    ] {
        // An endpoint nothing listens on: a request would fail to connect,
        // after the retries. The rejection comes before any socket exists.
        let backend = QmioBackend::new(
            "tcp://127.0.0.1:1".to_string(),
            format,
            0,
            None,
            "binary_count".to_string(),
        )
        .unwrap();
        for dynamic in dynamic_circuits() {
            let err = backend
                .run_circuits(&[BoundCircuit::Native(dynamic)], &params())
                .unwrap_err();
            let message = err.to_string();
            assert!(
                message.contains("QMIO runs terminal circuits only"),
                "{format:?}: {message}"
            );
        }
    }
}

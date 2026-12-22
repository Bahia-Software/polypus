//! Contract C-4 rejections in the built-in backends (ADR 0011): every native
//! consumer that needs one final state, QMIO and a native backend with a
//! transpiler that does not declare it keeps dynamic instructions refuse a
//! dynamic circuit (a reset, an `IfBit`, or a gate after a measurement of its
//! qubit) with a typed error, before any simulation or submission. The native
//! sampling paths (`run_circuits`, `run_shots_distributed`) run one; see
//! `dynamic_native.rs`.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use polypus_circuit::{ConcreteCircuit, GateInstruction as G, ParameterizedCircuit};
use polypus_infrastructure::transpiler::{TranspileOptions, Transpiler};
use polypus_infrastructure::{
    AdjointTask, BackendError, BoundCircuit, NativeStatevectorBackend, OptLevel, QuantumBackend,
    RunParams,
};
use polypus_sim::{AngleRef, MAX_QUBITS};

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

/// Each one twice: as built, and as wide as a circuit can be, which proves the
/// refusal comes before the memory budget and any simulation (a later refusal
/// would be the budget's error).
fn assert_exact_family_rejects(circuit: ConcreteCircuit) {
    let wide = ConcreteCircuit::new(MAX_QUBITS, circuit.gates().to_vec());
    for circuit in [circuit, wide] {
        assert_exact_family_rejects_one(circuit);
    }
}

fn assert_exact_family_rejects_one(circuit: ConcreteCircuit) {
    assert_exact_family_rejects_bound(BoundCircuit::Native(circuit));
}

/// The importer accepts `reset` and `if`, so OpenQASM 2.0 text can be dynamic
/// too: the exact family refuses it as dynamic, also when it is too wide for
/// the memory budget.
#[test]
fn run_circuits_exact_family_rejects_dynamic_openqasm() {
    for circuit in dynamic_circuits() {
        for width in [circuit.num_qubits(), MAX_QUBITS] {
            let circuit = ConcreteCircuit::new(width, circuit.gates().to_vec());
            let qasm = circuit.try_to_qasm2().expect("a dynamic circuit exports");
            assert_exact_family_rejects_bound(BoundCircuit::Qasm2(qasm));
        }
    }
}

fn assert_exact_family_rejects_bound(circuit: BoundCircuit) {
    let backend = NativeStatevectorBackend::new(0);
    let qcs = [circuit];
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
    let wide_unitary = ConcreteCircuit::new(MAX_QUBITS, unitary.gates().to_vec());
    for dynamic in [
        reset_without_measure(),
        unmeasured_ifbit(),
        measure_then_x(),
    ] {
        let dynamic = ConcreteCircuit::new(2, dynamic.gates().to_vec());
        let wide = ConcreteCircuit::new(MAX_QUBITS, dynamic.gates().to_vec());
        for (rows, columns) in [
            (vec![dynamic.clone()], None),
            (vec![unitary.clone()], Some(vec![dynamic.clone()])),
            (vec![dynamic.clone()], Some(vec![unitary.clone()])),
            // As wide as a circuit can be: refused before the memory budget
            // or any simulation (a later refusal would be the budget's error).
            (vec![wide.clone()], None),
            (vec![wide_unitary.clone()], Some(vec![wide.clone()])),
            (vec![wide.clone()], Some(vec![wide_unitary.clone()])),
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

/// The two primitives `qml.kernel_matrix` is built on refuse a dynamic state:
/// its exact path is [`NativeStatevectorBackend::fidelity_matrix`] on the
/// states of a feature map, its sampled path inverts the columns
/// (`ConcreteCircuit::inverse`). The kernel entry point itself is not reached
/// with one: a `polypus_qml::FeatureStates` is built only by encoders, which
/// never emit a dynamic instruction. Wide states prove the refusal comes before
/// the memory budget and any simulation.
#[test]
fn kernel_primitives_reject_a_dynamic_state() {
    let backend = NativeStatevectorBackend::new(0);
    for dynamic in dynamic_circuits() {
        let dynamic = ConcreteCircuit::new(MAX_QUBITS, dynamic.gates().to_vec());
        match backend.fidelity_matrix(std::slice::from_ref(&dynamic), None, None) {
            Err(BackendError::UnsupportedCircuit(message)) => {
                assert!(message.contains("unitary"), "{message}")
            }
            other => panic!("expected UnsupportedCircuit, got {other:?}"),
        }
        assert!(matches!(
            dynamic.inverse(),
            Err(polypus_circuit::CircuitError::DynamicCircuit { .. })
        ));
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
        // As wide as a circuit can be, with a hook that counts its polls: the
        // refusal comes before the memory budget and before any gate runs
        // (the hook is polled between gates).
        let circuit = ConcreteCircuit::new(MAX_QUBITS, gates);
        let task = [AdjointTask {
            circuit: &circuit,
            wrt: &[AngleRef::new(0, 0)],
            weight: z0,
        }];
        let polls = AtomicUsize::new(0);
        let hook = || {
            polls.fetch_add(1, Ordering::SeqCst);
            false
        };
        assert_dynamic_message(&native_message(backend.run_adjoint(&task, Some(&hook))));
        assert_eq!(polls.load(Ordering::SeqCst), 0, "a gate ran");
    }
}

/// The pre-check `polypus.backend_compatibility` reports is the step a run
/// takes first: a dynamic native circuit passes both, and the sampling runs
/// return every shot.
#[test]
fn check_circuit_accepts_a_dynamic_native_circuit_as_the_run_does() {
    let backend = NativeStatevectorBackend::new(0);
    for dynamic in dynamic_circuits() {
        let circuit = BoundCircuit::Native(dynamic);
        NativeStatevectorBackend::check_circuit(&circuit).expect("the check accepts it");
        let run = backend
            .run_circuits(std::slice::from_ref(&circuit), &params())
            .expect("run_circuits runs it");
        assert_eq!(run[0].values().sum::<u64>(), 16);
        let distributed = backend
            .run_shots_distributed(&circuit, &[7, 5], &params())
            .expect("run_shots_distributed runs it");
        let shots: Vec<u64> = distributed.iter().map(|c| c.values().sum()).collect();
        assert_eq!(shots, [7, 5]);
    }
    // As wide as a circuit can be: structurally fine, refused by the memory
    // budget (or the fallback's ceiling), not as dynamic.
    for dynamic in dynamic_circuits() {
        let circuit =
            BoundCircuit::Native(ConcreteCircuit::new(MAX_QUBITS, dynamic.gates().to_vec()));
        NativeStatevectorBackend::check_circuit(&circuit).expect("the check is structural");
        for err in [
            backend
                .run_circuits(std::slice::from_ref(&circuit), &params())
                .unwrap_err(),
            backend
                .run_shots_distributed(&circuit, &[7, 5], &params())
                .unwrap_err(),
        ] {
            assert!(
                matches!(&err, BackendError::InsufficientMemory(_))
                    || matches!(&err, BackendError::NativeCircuit(m) if m.contains("POLYPUS_MEM_BUDGET")),
                "{err:?}"
            );
        }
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
/// it is called, naming the transpiler. One that declares it transpiles the
/// circuit, which then runs on the branch engine.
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
        let run = backend.run_circuits(std::slice::from_ref(&circuit), &params());
        let distributed = backend.run_shots_distributed(&circuit, &[7, 5], &params());
        if preserves {
            assert_eq!(run.expect("it runs")[0].values().sum::<u64>(), 16);
            distributed.expect("it runs in batches");
            assert_eq!(calls.load(Ordering::SeqCst), 2);
        } else {
            for message in [native_message(run), native_message(distributed)] {
                assert!(
                    message.contains("transpiler") && message.contains("dynamic"),
                    "{message}"
                );
            }
            assert_eq!(calls.load(Ordering::SeqCst), 0);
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

const QASM_HEAD: &str = "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[1];\ncreg c[1];\n";

/// OpenQASM 2.0 text QMIO's OpenQASM format would otherwise forward unread:
/// `(program, dynamic)`. A syntax error is not dynamic, and is still forwarded.
fn qmio_programs() -> Vec<(String, bool)> {
    vec![
        (
            format!("{QASM_HEAD}x q[0];\nreset q[0];\nmeasure q[0] -> c[0];\n"),
            true,
        ),
        (format!("{QASM_HEAD}measure q[0] -> c[0];\nx q[0];\n"), true),
        (
            format!("{QASM_HEAD}if (c == 1) x q[0];\nmeasure q[0] -> c[0];\n"),
            true,
        ),
        (
            format!("{QASM_HEAD}h q[0];\nmeasure q[0] -> c[0];\n"),
            false,
        ),
        (format!("{QASM_HEAD}h q[0]\nmeasure q[0] -> c[0];\n"), false),
        // The `if` forms the OpenQASM 2.0 importer refuses are dynamic too:
        // a parse error that `is_dynamic_program` still recognises.
        (format!("{QASM_HEAD}if (c == 0) x q[0];\n"), true),
        (
            "OPENQASM 2.0;\nqreg q[1];\ncreg c[2];\nif (c == 1) x q[0];\n".to_string(),
            true,
        ),
        (format!("{QASM_HEAD}if (c == 1) reset q[0];\n"), true),
        // A later parse error does not hide the dynamic construct before it,
        // and a dynamic construct after the error is found by the text scan.
        (format!("{QASM_HEAD}reset q[0];\nfoo q[0];\n"), true),
        (
            format!("{QASM_HEAD}measure q[0] -> c[0];\nx q[0];\nfoo q[0];\n"),
            true,
        ),
        (format!("{QASM_HEAD}if (c == 1) foo q[0];\n"), true),
        (format!("{QASM_HEAD}if (c == -1) x q[0];\n"), true),
        (format!("{QASM_HEAD}if ((c) == 1) x q[0];\n"), true),
        (format!("{QASM_HEAD}if (q == 1) x q[0];\n"), true),
        (format!("{QASM_HEAD}foo q[0];\nreset q[0];\n"), true),
        (format!("{QASM_HEAD}foo q[0];\nif (c == 1) x q[0];\n"), true),
        (format!("{QASM_HEAD}foo q[0];\n"), false),
    ]
}

/// The decision QMIO's run and `polypus.backend_compatibility` share.
#[test]
fn qmio_decides_a_dynamic_openqasm_string_as_dynamic() {
    use polypus_infrastructure::qmio_rejects_as_dynamic;
    for (program, dynamic) in qmio_programs() {
        assert_eq!(
            qmio_rejects_as_dynamic(&BoundCircuit::Qasm2(program.clone())),
            dynamic,
            "{program}"
        );
    }
    for circuit in dynamic_circuits() {
        assert!(qmio_rejects_as_dynamic(&BoundCircuit::Native(circuit)));
    }
}

/// QMIO refuses a dynamic OpenQASM string in every format, the default
/// OpenQASM one included, before any socket exists: against an endpoint
/// nothing listens on, the error is the rejection, not a connection failure.
#[cfg(feature = "qmio")]
#[test]
fn qmio_rejects_a_dynamic_openqasm_string_before_submission() {
    use polypus_infrastructure::execution_config::QmioProgramFormat;
    use polypus_infrastructure::{QmioBackend, QMIO_REJECTS_DYNAMIC};

    for format in [
        QmioProgramFormat::OpenQasm,
        QmioProgramFormat::QirText,
        QmioProgramFormat::QirBitcode,
    ] {
        let backend = QmioBackend::new(
            "tcp://127.0.0.1:1".to_string(),
            format,
            0,
            None,
            "binary_count".to_string(),
        )
        .unwrap();
        for (program, dynamic) in qmio_programs() {
            if !dynamic {
                continue;
            }
            let message = backend
                .run_circuits(&[BoundCircuit::Qasm2(program.clone())], &params())
                .unwrap_err()
                .to_string();
            assert!(
                message.contains(QMIO_REJECTS_DYNAMIC),
                "{format:?}, {program}: {message}"
            );
        }
    }
}

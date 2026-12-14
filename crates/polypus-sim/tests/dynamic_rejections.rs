//! Contract C-4 rejections in `polypus-sim` (ADR 0011): every entry point that
//! needs one final state refuses a dynamic circuit (a reset, an `IfBit`, or a
//! gate after a measurement of its qubit) with a typed error before the `2^n`
//! statevector is allocated.
//!
//! The circuits are [`MAX_QUBITS`] wide: a 16 TiB statevector cannot be
//! allocated here, so a rejection that came after the allocation would be an
//! allocation failure, not `DynamicCircuit`.

use polypus_circuit::{ConcreteCircuit, GateInstruction as G, GateParam};
use polypus_sim::{AngleRef, SimError, Simulator, Statevector, StatevectorSimulator};
use polypus_sim::{MAX_CLBITS, MAX_QUBITS};

/// The three ways a circuit is dynamic, each after an `Ry` on qubit 0.
fn dynamic_circuits(num_qubits: usize) -> Vec<ConcreteCircuit> {
    let ry = G::Ry {
        qubit: 0,
        theta: GateParam::Fixed(0.3),
    };
    [
        vec![ry.clone(), G::Reset(1)],
        vec![
            ry.clone(),
            G::IfBit {
                cbit: 0,
                gate: Box::new(G::X(1)),
            },
        ],
        vec![ry.clone(), G::Measure { qubit: 0, cbit: 0 }, G::X(0)],
        vec![ry, G::MeasureAll, G::X(1)],
    ]
    .into_iter()
    .map(|gates| ConcreteCircuit::try_new(num_qubits, gates).expect("a valid circuit"))
    .collect()
}

fn assert_dynamic<T: std::fmt::Debug>(result: Result<T, SimError>, circuit: &ConcreteCircuit) {
    match result {
        Err(SimError::DynamicCircuit { .. }) => {}
        other => panic!(
            "{:?}: expected DynamicCircuit, got {other:?}",
            circuit.gates()
        ),
    }
}

#[test]
fn statevector_rejects_dynamic() {
    let simulator = StatevectorSimulator::new();
    for circuit in dynamic_circuits(MAX_QUBITS) {
        assert!(circuit.is_dynamic());
        assert_dynamic(simulator.run(&circuit), &circuit);
    }
}

#[test]
fn run_and_run_cancellable_reject_dynamic() {
    let simulator = StatevectorSimulator::new();
    for circuit in dynamic_circuits(MAX_QUBITS) {
        let mut polled = false;
        let mut hook = || {
            polled = true;
            false
        };
        assert_dynamic(
            simulator.run_cancellable(&circuit, Some(&mut hook)),
            &circuit,
        );
        assert!(!polled, "no gate ran, so the hook was never polled");
        assert_dynamic(simulator.run_and_sample(&circuit, 8, 1), &circuit);
        assert_dynamic(
            simulator.run_and_sample_cancellable(&circuit, 8, 1, None),
            &circuit,
        );
    }
}

#[test]
fn adjoint_gradient_rejects_reset_and_ifbit() {
    let simulator = StatevectorSimulator::new();
    for circuit in dynamic_circuits(MAX_QUBITS) {
        assert_dynamic(
            simulator.adjoint_gradient(&circuit, &[AngleRef::new(0, 0)], |_| 1.0, None),
            &circuit,
        );
    }
}

#[test]
fn apply_errors_on_reset_and_ifbit() {
    for gate in [
        G::Reset(0),
        G::IfBit {
            cbit: 0,
            gate: Box::new(G::X(0)),
        },
    ] {
        let mut sv = Statevector::new(1).expect("one qubit");
        let before = sv.clone();
        assert!(
            matches!(
                sv.apply(&gate),
                Err(SimError::UnsupportedInstruction { .. })
            ),
            "{gate:?}"
        );
        assert_eq!(sv, before, "{gate:?} left the state alone");
    }
}

/// `IfBit.cbit` is bounded like a measurement's: the counts key cannot read a
/// bit at or above `MAX_CLBITS`, so it is refused before anything is simulated.
#[test]
fn an_ifbit_past_the_counts_key_is_clbit_out_of_range() {
    let circuit = ConcreteCircuit::try_new(
        1,
        vec![G::IfBit {
            cbit: MAX_CLBITS,
            gate: Box::new(G::X(0)),
        }],
    )
    .expect("a valid circuit");
    assert_eq!(
        StatevectorSimulator::new().run_and_sample(&circuit, 8, 1),
        Err(SimError::ClbitOutOfRange {
            cbit: MAX_CLBITS,
            max: MAX_CLBITS,
        })
    );
}

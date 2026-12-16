//! The same bound dynamic circuits (ADR 0011) on Aer, through the OpenQASM
//! 2.0 export, and on the native backend: equal counts, so the same keys and
//! widths (contract C-3), on circuits whose outcome is deterministic.
//!
//! `#[ignore]`d like the Aer conformance battery: it needs Qiskit Aer and the
//! `polypus_python` seal, and Aer's OpenMP engine is fragile off the main
//! thread. Run it with `OMP_NUM_THREADS=1 cargo test -p polypus-infrastructure
//! --test dynamic_aer_parity -- --ignored`. With `POLYPUS_REQUIRE_AER=1` a
//! missing Aer fails it instead of skipping it.

use polypus_circuit::{ConcreteCircuit, GateInstruction as G};
use polypus_infrastructure::{
    BoundCircuit, LocalBackend, NativeStatevectorBackend, OptLevel, QuantumBackend, RunParams,
};
use std::collections::HashMap;

fn aer_available() -> bool {
    use pyo3::prelude::*;
    pyo3::Python::initialize();
    Python::attach(|py| py.import("qiskit_aer").is_ok() && py.import("polypus_python").is_ok())
}

fn params() -> RunParams {
    RunParams {
        id: "dynamic-aer-parity".to_string(),
        shots: 20,
        seed: Some(7),
        opt_level: OptLevel::default(),
    }
}

fn if_bit(cbit: usize, gate: G) -> G {
    G::IfBit {
        cbit,
        gate: Box::new(gate),
    }
}

fn counts(backend: &dyn QuantumBackend, circuit: &ConcreteCircuit) -> HashMap<String, u64> {
    let bound = BoundCircuit::Native(circuit.clone());
    backend
        .run_circuits(std::slice::from_ref(&bound), &params())
        .expect("the run succeeds")
        .remove(0)
}

#[test]
#[ignore = "needs Qiskit Aer and polypus_python; run with OMP_NUM_THREADS=1"]
fn aer_and_native_agree_on_dynamic_circuits() {
    if !aer_available() {
        assert!(
            std::env::var_os("POLYPUS_REQUIRE_AER").is_none_or(|v| v != "1"),
            "qiskit_aer / polypus_python not importable, and POLYPUS_REQUIRE_AER=1 requires them"
        );
        eprintln!("skipping: qiskit_aer / polypus_python not importable in this environment");
        return;
    }
    let aer = LocalBackend::new("statevector".to_string(), None);
    let native = NativeStatevectorBackend::new(7);
    let cases: Vec<(&str, ConcreteCircuit, &str)> = vec![
        // One qubit, one bit read: the export has the single register `c0`.
        (
            "one-qubit active reset",
            ConcreteCircuit::new(
                1,
                vec![
                    G::X(0),
                    G::Measure { qubit: 0, cbit: 0 },
                    if_bit(0, G::X(0)),
                ],
            ),
            "1",
        ),
        // No measurement: full read-out of every qubit, at num_qubits.
        (
            "condition without a measurement",
            ConcreteCircuit::new(2, vec![G::X(0), if_bit(0, G::X(1))]),
            "01",
        ),
        (
            "reset without a measurement",
            ConcreteCircuit::new(2, vec![G::X(0), G::X(1), G::Reset(1)]),
            "01",
        ),
        // A condition on bit 2 of 5.
        (
            "condition on a middle bit",
            ConcreteCircuit::new(
                5,
                vec![
                    G::X(0),
                    G::Measure { qubit: 0, cbit: 0 },
                    G::X(1),
                    G::Measure { qubit: 1, cbit: 2 },
                    if_bit(2, G::X(3)),
                    G::Measure { qubit: 3, cbit: 3 },
                    G::Measure { qubit: 4, cbit: 4 },
                ],
            ),
            "01101",
        ),
    ];
    for (name, circuit, key) in cases {
        let expected = HashMap::from([(key.to_string(), 20u64)]);
        assert_eq!(counts(&native, &circuit), expected, "native: {name}");
        assert_eq!(counts(&aer, &circuit), expected, "aer: {name}");
    }
}

//! Dynamic circuits (ADR 0011): the `Reset` and `IfBit` instructions, the
//! builder helpers that make them, and the `is_dynamic` classifier that
//! replaced the terminal-measurement check.

use polypus_circuit::draw::TextOptions;
use polypus_circuit::{
    is_dynamic, CircuitError, ConcreteCircuit, GateInstruction, GateParam, Param,
    ParameterizedCircuit,
};

/// The importers' and the builder's bound on classical bits.
const MAX_REGISTER_BITS: usize = 1_000_000;

fn if_bit(cbit: usize, gate: GateInstruction) -> GateInstruction {
    GateInstruction::IfBit {
        cbit,
        gate: Box::new(gate),
    }
}

#[test]
fn unitary_after_measure_is_dynamic() {
    let qc = ParameterizedCircuit::new(1).h(0).measure(0, 0).x(0);
    assert!(qc.is_dynamic());
    assert!(is_dynamic(qc.gates()));
    assert!(qc.assign_parameters(&[]).unwrap().is_dynamic());
}

#[test]
fn remeasure_barrier_and_measure_all_stay_terminal() {
    let circuits = [
        ParameterizedCircuit::new(1).measure(0, 0).measure(0, 1),
        ParameterizedCircuit::new(1).measure(0, 0).barrier(),
        ParameterizedCircuit::new(1).measure(0, 0).measure_all(),
    ];
    for qc in circuits {
        assert!(!qc.is_dynamic(), "{:?}", qc.gates());
        assert!(!is_dynamic(qc.gates()), "{:?}", qc.gates());
        assert!(!qc.assign_parameters(&[]).unwrap().is_dynamic());
    }
}

#[test]
fn reset_or_ifbit_is_dynamic() {
    let reset = ParameterizedCircuit::new(1).reset(0);
    assert_eq!(reset.gates(), [GateInstruction::Reset(0)]);
    assert!(reset.is_dynamic());

    let conditional = ParameterizedCircuit::new(2).if_bit(0, GateInstruction::X(1));
    assert_eq!(conditional.gates(), [if_bit(0, GateInstruction::X(1))]);
    assert!(conditional.is_dynamic());
    assert!(conditional.assign_parameters(&[]).unwrap().is_dynamic());
}

#[test]
fn ifbit_rejects_non_unitary_inner() {
    for inner in [
        GateInstruction::Measure { qubit: 0, cbit: 0 },
        GateInstruction::MeasureAll,
        GateInstruction::Reset(0),
        GateInstruction::Barrier(Vec::new()),
        if_bit(1, GateInstruction::X(0)),
    ] {
        let err = ParameterizedCircuit::new(2)
            .try_if_bit(0, inner.clone())
            .unwrap_err();
        assert!(
            matches!(err, CircuitError::InvalidConditionalGate { .. }),
            "{inner:?}: {err:?}"
        );
        let mut qc = ParameterizedCircuit::new(2);
        let err = qc.try_push(if_bit(0, inner.clone())).unwrap_err();
        assert!(
            matches!(err, CircuitError::InvalidConditionalGate { .. }),
            "try_push {inner:?}: {err:?}"
        );
        assert!(qc.gates().is_empty());
    }
}

#[test]
fn if_bit_block_expands_one_per_gate() {
    let qc = ParameterizedCircuit::new(3).if_bit_block(
        2,
        [
            GateInstruction::X(1),
            GateInstruction::P {
                qubit: 2,
                lam: GateParam::Fixed(0.5),
            },
        ],
    );
    assert_eq!(
        qc.gates(),
        [
            if_bit(2, GateInstruction::X(1)),
            if_bit(
                2,
                GateInstruction::P {
                    qubit: 2,
                    lam: GateParam::Fixed(0.5),
                }
            ),
        ]
    );
}

#[test]
fn ifbit_cbit_bounded_like_measure() {
    let measure_err = ParameterizedCircuit::new(1)
        .try_push(GateInstruction::Measure {
            qubit: 0,
            cbit: MAX_REGISTER_BITS,
        })
        .unwrap_err();
    assert_eq!(
        measure_err,
        CircuitError::ClbitOutOfRange {
            cbit: MAX_REGISTER_BITS,
            max: MAX_REGISTER_BITS,
        }
    );
    let ifbit_err = ParameterizedCircuit::new(1)
        .try_if_bit(MAX_REGISTER_BITS, GateInstruction::X(0))
        .unwrap_err();
    assert_eq!(ifbit_err, measure_err);
    // One below the bound is accepted.
    assert!(ParameterizedCircuit::new(1)
        .try_if_bit(MAX_REGISTER_BITS - 1, GateInstruction::X(0))
        .is_ok());
}

// ──────────────── every match site (Task 3) ────────────────

/// A dynamic circuit: a reset and a gate conditioned on bit 0.
fn dynamic_circuit() -> ParameterizedCircuit {
    ParameterizedCircuit::new(2)
        .h(0)
        .measure(0, 0)
        .if_bit(0, GateInstruction::X(1))
        .reset(0)
}

fn assert_dynamic_error<T: std::fmt::Debug>(result: Result<T, CircuitError>, operation: &str) {
    match result {
        Err(CircuitError::DynamicCircuit { operation: got }) => assert_eq!(got, operation),
        other => panic!("expected DynamicCircuit({operation}), got {other:?}"),
    }
}

#[test]
fn to_qir_rejects_dynamic() {
    let qc = dynamic_circuit();
    let concrete = qc.assign_parameters(&[]).unwrap();
    assert_dynamic_error(qc.to_qir_with_params(&[]), "to_qir");
    assert_dynamic_error(qc.to_qir_bitcode_with_params(&[]), "to_qir");
    assert_dynamic_error(concrete.try_to_qir(), "to_qir");
    assert_dynamic_error(concrete.to_qir_bitcode(), "to_qir");
    // The operation is the method's name; the context stays in the message.
    let message = concrete.try_to_qir().unwrap_err().to_string();
    assert!(
        message.starts_with("to_qir does not support dynamic circuits"),
        "{message}"
    );
    assert!(message.contains("Base Profile"), "{message}");
}

#[test]
#[should_panic(expected = "dynamic")]
#[allow(deprecated)]
fn to_qir_panics_on_dynamic() {
    let _ = dynamic_circuit().assign_parameters(&[]).unwrap().to_qir();
}

#[test]
fn to_qasm3_rejects_dynamic() {
    let qc = dynamic_circuit();
    assert_dynamic_error(qc.to_qasm3(), "to_qasm3");
    assert_dynamic_error(qc.to_qasm3_with_params(&[]), "to_qasm3");
    let message = qc.to_qasm3().unwrap_err().to_string();
    assert!(
        message.starts_with("to_qasm3 does not support dynamic circuits"),
        "{message}"
    );
    assert!(message.contains("OpenQASM 2.0"), "{message}");
}

#[test]
fn qasm2_exports_dynamic() {
    let qc = dynamic_circuit();
    let expected = "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[2];\ncreg c0[1];\n\
                    h q[0];\nmeasure q[0] -> c0[0];\nif (c0 == 1) x q[1];\nreset q[0];\n";
    assert_eq!(qc.to_qasm2_with_params(&[]).unwrap(), expected);
    let concrete = qc.assign_parameters(&[]).unwrap();
    assert_eq!(concrete.try_to_qasm2().unwrap(), expected);
    #[allow(deprecated)]
    let panicking = concrete.to_qasm2();
    assert_eq!(panicking, expected);
}

#[test]
fn inverse_rejects_dynamic() {
    let concrete = dynamic_circuit().assign_parameters(&[]).unwrap();
    assert_dynamic_error(concrete.inverse(), "inverse");
    let reset_only = ConcreteCircuit::new(1, vec![GateInstruction::Reset(0)]);
    assert_dynamic_error(reset_only.inverse(), "inverse");
}

#[test]
fn compose_keeps_ifbit_cbit_unmapped() {
    let fragment = ParameterizedCircuit::new(1).if_bit(0, GateInstruction::X(0));
    let mut qc = ParameterizedCircuit::new(3).measure(1, 1);
    qc.try_compose(&fragment, &[2]).unwrap();
    assert_eq!(
        qc.gates(),
        [
            GateInstruction::Measure { qubit: 1, cbit: 1 },
            if_bit(0, GateInstruction::X(2)),
        ]
    );
    assert!(qc.is_dynamic());
    // A 2-qubit fragment placed at offset 2 of a 3-qubit host: the qubit
    // moves, the classical bit does not.
    let fragment = ParameterizedCircuit::new(1).if_bit(0, GateInstruction::X(0));
    let qc = ParameterizedCircuit::new(3).compose(&fragment, &[2]);
    assert_eq!(qc.gates(), [if_bit(0, GateInstruction::X(2))]);
}

#[test]
fn compose_range_checks_ifbit_inner_qubit() {
    let fragment = ParameterizedCircuit::new(2).if_bit(0, GateInstruction::X(1));
    let mut host = ParameterizedCircuit::new(3);
    let err = host.try_compose(&fragment, &[0, 5]).unwrap_err();
    assert!(matches!(
        err,
        CircuitError::QubitOutOfRange { qubit: 5, .. }
    ));
}

const TWO_PI_GATE: &str =
    "OPENQASM 2.0;\ninclude \"qelib1.inc\";\ngate g(t) a { rz(t) a; }\nqreg q[2];\ng(0) q[0];\n";

#[test]
fn ifbit_inner_parameters_bind() {
    let qc = ParameterizedCircuit::new(2).if_bit(
        0,
        GateInstruction::P {
            qubit: 1,
            lam: Param(0),
        },
    );
    assert_eq!(qc.num_params(), 1);
    let bound = qc.assign_parameters(&[0.3]).unwrap();
    assert_eq!(
        bound.gates(),
        [if_bit(
            0,
            GateInstruction::P {
                qubit: 1,
                lam: GateParam::Fixed(0.3),
            }
        )]
    );
    assert!(matches!(
        qc.assign_parameters(&[]),
        Err(CircuitError::WrongNumberOfParams {
            expected: 1,
            got: 0
        })
    ));
}

#[test]
fn ifbit_custom_inner_parameters_bind() {
    let imported = ParameterizedCircuit::from_qasm2(TWO_PI_GATE).unwrap();
    let GateInstruction::Custom(template) = &imported.gates()[0] else {
        panic!("expected a call");
    };
    let call = template.with_arguments(vec![Param(0)], vec![1]).unwrap();
    let qc = ParameterizedCircuit::new(2).if_bit(0, GateInstruction::Custom(call));
    assert_eq!(qc.num_params(), 1);
    let bound = qc.assign_parameters(&[0.3]).unwrap();
    let [GateInstruction::IfBit { cbit: 0, gate }] = bound.gates() else {
        panic!("binding must keep the IfBit: {:?}", bound.gates());
    };
    let GateInstruction::Custom(bound_call) = &**gate else {
        panic!("binding must keep the call");
    };
    assert_eq!(bound_call.params(), [GateParam::Fixed(0.3)]);
    assert!(matches!(
        qc.assign_parameters(&[]),
        Err(CircuitError::WrongNumberOfParams {
            expected: 1,
            got: 0
        })
    ));
}

#[test]
fn draw_shows_condition() {
    let qc = ParameterizedCircuit::new(2)
        .measure(0, 0)
        .if_bit(0, GateInstruction::X(1))
        .reset(0);
    for ascii in [false, true] {
        let text = qc.draw_text(TextOptions { ascii, fold: None });
        assert!(text.contains("c[0]==1"), "{text}");
        assert!(text.contains("|0>"), "{text}");
    }
}

#[test]
fn draw_shows_condition_on_any_inner_gate() {
    // Unreachable through checked construction; drawing stays total.
    let qc = ConcreteCircuit::new_unchecked(
        2,
        vec![
            if_bit(1, GateInstruction::Measure { qubit: 0, cbit: 0 }),
            if_bit(1, GateInstruction::Barrier(vec![0, 1])),
        ],
    );
    let text = qc.draw_text(TextOptions {
        ascii: true,
        fold: None,
    });
    assert!(text.contains("c[1]==1"), "{text}");
}

#[test]
fn qubit_range_check_covers_any_inner_gate() {
    use polypus_circuit::qubit_index_violation;
    for inner in [
        GateInstruction::Measure { qubit: 7, cbit: 0 },
        GateInstruction::Reset(7),
        GateInstruction::Barrier(vec![0, 7]),
        GateInstruction::X(7),
    ] {
        assert_eq!(
            qubit_index_violation(&[if_bit(0, inner.clone())], 2),
            Some(7),
            "{inner:?}"
        );
    }
    assert_eq!(
        qubit_index_violation(
            &[if_bit(0, GateInstruction::Measure { qubit: 1, cbit: 0 })],
            2
        ),
        None
    );
}

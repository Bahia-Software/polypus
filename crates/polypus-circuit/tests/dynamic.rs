//! Dynamic circuits (ADR 0011): the `Reset` and `IfBit` instructions, the
//! builder helpers that make them, and the `is_dynamic` classifier that
//! replaced the terminal-measurement check.

use polypus_circuit::{is_dynamic, CircuitError, GateInstruction, GateParam, ParameterizedCircuit};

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

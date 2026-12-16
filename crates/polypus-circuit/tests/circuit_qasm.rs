//! Integration tests for polypus-circuit: builder, parameter binding and
//! OpenQASM 2.0 round-trips.

use polypus_circuit::{
    CircuitError, ConcreteCircuit, GateInstruction, GateParam, Param, ParameterizedCircuit,
};

// ─────────────────────────────────────────────────────────────────────────────
// QASM round-trip: build circuit → to_qasm2 → verify exact string
// ─────────────────────────────────────────────────────────────────────────────

#[test]
fn fixed_circuit_round_trip_exact_string() {
    let qasm = ParameterizedCircuit::new(2)
        .h(0)
        .cx(0, 1)
        .rz(1, 0.25)
        .measure(0, 0)
        .measure(1, 1)
        .to_qasm2_with_params(&[])
        .unwrap();

    let expected = "\
OPENQASM 2.0;
include \"qelib1.inc\";
qreg q[2];
creg c[2];
h q[0];
cx q[0],q[1];
rz(0.25) q[1];
measure q -> c;
";
    assert_eq!(qasm, expected);
}

#[test]
fn all_gate_variants_serialize_with_qelib1_names() {
    let qasm = ParameterizedCircuit::new(3)
        .h(0)
        .x(1)
        .y(2)
        .z(0)
        .s(1)
        .t(2)
        .sdg(0)
        .tdg(1)
        .rx(0, 0.1)
        .ry(1, 0.2)
        .rz(2, 0.3)
        .cx(0, 1)
        .cz(1, 2)
        .rzz(0, 1, 0.4)
        .rxx(1, 2, 0.5)
        .u(0, 0.6, 0.7, 0.8)
        .barrier()
        .barrier_on(&[0, 2])
        .measure(0, 0)
        .to_qasm2_with_params(&[])
        .unwrap();

    let expected = "\
OPENQASM 2.0;
include \"qelib1.inc\";
qreg q[3];
creg c[1];
h q[0];
x q[1];
y q[2];
z q[0];
s q[1];
t q[2];
sdg q[0];
tdg q[1];
rx(0.1) q[0];
ry(0.2) q[1];
rz(0.3) q[2];
cx q[0],q[1];
cz q[1],q[2];
rzz(0.4) q[0],q[1];
rxx(0.5) q[1],q[2];
u3(0.6,0.7,0.8) q[0];
barrier q;
barrier q[0],q[2];
measure q[0] -> c[0];
";
    assert_eq!(qasm, expected);
}

#[test]
fn circuit_without_measurements_has_no_creg() {
    let qasm = ParameterizedCircuit::new(1)
        .h(0)
        .to_qasm2_with_params(&[])
        .unwrap();
    assert!(!qasm.contains("creg"));
    assert!(qasm.contains("qreg q[1];"));
}

// ─────────────────────────────────────────────────────────────────────────────
// assign_parameters: values correctly substituted
// ─────────────────────────────────────────────────────────────────────────────

#[test]
fn assign_parameters_substitutes_values() {
    let qc = ParameterizedCircuit::new(2)
        .rx(0, Param(0))
        .ry(1, Param(1))
        .rz(0, 0.5); // fixed angle must survive binding untouched

    assert_eq!(qc.num_params(), 2);

    let bound = qc.assign_parameters(&[1.0, 2.0]).unwrap();
    assert_eq!(bound.num_qubits(), 2);
    assert_eq!(
        bound.gates(),
        vec![
            GateInstruction::Rx {
                qubit: 0,
                theta: GateParam::Fixed(1.0)
            },
            GateInstruction::Ry {
                qubit: 1,
                theta: GateParam::Fixed(2.0)
            },
            GateInstruction::Rz {
                qubit: 0,
                theta: GateParam::Fixed(0.5)
            },
        ]
    );
}

#[test]
fn assign_parameters_reuses_same_param_index() {
    let bound = ParameterizedCircuit::new(2)
        .rzz(0, 1, Param(0))
        .rx(0, Param(0))
        .rx(1, Param(0))
        .assign_parameters(&[0.7])
        .unwrap();

    let qasm = bound.try_to_qasm2().unwrap();
    assert!(qasm.contains("rzz(0.7) q[0],q[1];"));
    assert_eq!(qasm.matches("0.7").count(), 3);
}

#[test]
fn to_qasm2_with_params_matches_assign_then_serialize() {
    let qc = ParameterizedCircuit::new(2)
        .h(0)
        .rzz(0, 1, Param(0))
        .rx(0, Param(1))
        .measure_all();

    let direct = qc.to_qasm2_with_params(&[0.3, 0.9]).unwrap();
    let two_step = qc
        .assign_parameters(&[0.3, 0.9])
        .unwrap()
        .try_to_qasm2()
        .unwrap();
    assert_eq!(direct, two_step);
}

#[test]
fn u_gate_binds_all_three_angles() {
    let qasm = ParameterizedCircuit::new(1)
        .u(0, Param(0), 0.5, Param(1))
        .to_qasm2_with_params(&[0.1, 0.9])
        .unwrap();
    assert!(qasm.contains("u3(0.1,0.5,0.9) q[0];"));
}

// ─────────────────────────────────────────────────────────────────────────────
// Errors
// ─────────────────────────────────────────────────────────────────────────────

#[test]
fn wrong_number_of_params_is_rejected() {
    let qc = ParameterizedCircuit::new(1).rx(0, Param(0)).ry(0, Param(1));
    assert_eq!(qc.num_params(), 2);

    assert_eq!(
        qc.assign_parameters(&[0.1]),
        Err(CircuitError::WrongNumberOfParams {
            expected: 2,
            got: 1
        })
    );
    assert_eq!(
        qc.to_qasm2_with_params(&[0.1, 0.2, 0.3]).unwrap_err(),
        CircuitError::WrongNumberOfParams {
            expected: 2,
            got: 3
        }
    );
}

#[test]
fn param_index_out_of_bounds_is_rejected() {
    // Assemble manually so num_params and gate indices disagree.
    let qc = ParameterizedCircuit::from_parts_unchecked(
        1,
        1,
        vec![GateInstruction::Rx {
            qubit: 0,
            theta: GateParam::Param(5),
        }],
    );
    assert_eq!(
        qc.assign_parameters(&[0.1]),
        Err(CircuitError::ParamIndexOutOfBounds {
            index: 5,
            num_params: 1
        })
    );
}

#[test]
fn errors_display_human_readable_messages() {
    let e = CircuitError::WrongNumberOfParams {
        expected: 2,
        got: 1,
    };
    assert!(e.to_string().contains("2"));
    let e = CircuitError::ParamIndexOutOfBounds {
        index: 5,
        num_params: 1,
    };
    assert!(e.to_string().contains("5"));
}

#[test]
#[should_panic(expected = "qubit index 3 out of range")]
fn builder_panics_on_qubit_out_of_range() {
    let _ = ParameterizedCircuit::new(3).h(3);
}

#[test]
#[should_panic(expected = "distinct qubits")]
fn builder_panics_on_identical_two_qubit_operands() {
    let _ = ParameterizedCircuit::new(2).cx(1, 1);
}

// ─────────────────────────────────────────────────────────────────────────────
// Measurement / classical register handling
// ─────────────────────────────────────────────────────────────────────────────

#[test]
fn measure_all_emits_register_level_measure() {
    let qasm = ParameterizedCircuit::new(2)
        .h(0)
        .measure_all()
        .to_qasm2_with_params(&[])
        .unwrap();
    assert!(qasm.contains("creg c[2];"));
    assert!(qasm.ends_with("measure q -> c;\n"));
}

#[test]
fn measure_all_expands_when_register_sizes_differ() {
    // An explicit measure into c[4] grows creg beyond num_qubits, so the
    // register-level `measure q -> c;` shorthand would be invalid QASM.
    let qasm = ParameterizedCircuit::new(2)
        .measure(0, 4)
        .measure_all()
        .to_qasm2_with_params(&[])
        .unwrap();
    assert!(qasm.contains("creg c[5];"));
    assert!(qasm.contains("measure q[0] -> c[4];"));
    assert!(qasm.contains("measure q[0] -> c[0];"));
    assert!(qasm.contains("measure q[1] -> c[1];"));
    assert!(!qasm.contains("measure q -> c;"));
}

#[test]
fn num_clbits_reflects_measurements() {
    assert_eq!(ParameterizedCircuit::new(3).num_clbits(), 0);
    assert_eq!(ParameterizedCircuit::new(3).measure(0, 1).num_clbits(), 2);
    assert_eq!(ParameterizedCircuit::new(3).measure_all().num_clbits(), 3);
}

// ─────────────────────────────────────────────────────────────────────────────
// ConcreteCircuit invariants
// ─────────────────────────────────────────────────────────────────────────────

#[test]
#[should_panic(expected = "unbound Param")]
#[allow(deprecated)] // exercises the panicking export on purpose
fn concrete_circuit_panics_on_unbound_param() {
    let qc = ConcreteCircuit::new_unchecked(
        1,
        vec![GateInstruction::Rx {
            qubit: 0,
            theta: GateParam::Param(0),
        }],
    );
    let _ = qc.to_qasm2();
}

#[test]
#[should_panic(expected = "non-finite")]
#[allow(deprecated)] // exercises the panicking export on purpose
fn concrete_circuit_panics_on_non_finite_fixed_angle() {
    // A hand-assembled ConcreteCircuit bypasses the builder's validation; the
    // exporter still refuses a non-finite fixed angle rather than serialising it.
    let qc = ConcreteCircuit::new_unchecked(
        1,
        vec![GateInstruction::Rx {
            qubit: 0,
            theta: GateParam::Fixed(f64::NAN),
        }],
    );
    let _ = qc.to_qasm2();
}

// ─────────────────────────────────────────────────────────────────────────────
// Real-world case: QAOA MaxCut on 4 qubits (ring graph), p = 1
// ─────────────────────────────────────────────────────────────────────────────

#[test]
fn qaoa_maxcut_4_qubits() {
    let edges = [(0usize, 1usize), (1, 2), (2, 3), (3, 0)];
    let (gamma, beta) = (0.4, 0.8);

    let mut qc = ParameterizedCircuit::new(4);
    for q in 0..4 {
        qc = qc.h(q);
    }
    for &(a, b) in &edges {
        qc = qc.rzz(a, b, Param(0)); // cost layer: 2*gamma per edge convention left to caller
    }
    for q in 0..4 {
        qc = qc.rx(q, Param(1)); // mixer layer
    }
    let qc = qc.measure_all();

    assert_eq!(qc.num_qubits(), 4);
    assert_eq!(qc.num_params(), 2);
    assert_eq!(qc.num_clbits(), 4);

    let qasm = qc.to_qasm2_with_params(&[gamma, beta]).unwrap();

    let expected = "\
OPENQASM 2.0;
include \"qelib1.inc\";
qreg q[4];
creg c[4];
h q[0];
h q[1];
h q[2];
h q[3];
rzz(0.4) q[0],q[1];
rzz(0.4) q[1],q[2];
rzz(0.4) q[2],q[3];
rzz(0.4) q[3],q[0];
rx(0.8) q[0];
rx(0.8) q[1];
rx(0.8) q[2];
rx(0.8) q[3];
measure q -> c;
";
    assert_eq!(qasm, expected);
}

// ─────────────────────────────────────────────────────────────────────────────
// Dynamic circuits (encoding E1, ADR 0011)
// ─────────────────────────────────────────────────────────────────────────────

const HEADER: &str = "OPENQASM 2.0;\ninclude \"qelib1.inc\";\n";

/// The terminal export is the same text it was before E1: one `creg c[N]`.
#[test]
fn terminal_export_unchanged() {
    let bell = ParameterizedCircuit::new(2)
        .h(0)
        .cx(0, 1)
        .measure_all()
        .to_qasm2_with_params(&[])
        .unwrap();
    assert_eq!(
        bell,
        format!("{HEADER}qreg q[2];\ncreg c[2];\nh q[0];\ncx q[0],q[1];\nmeasure q -> c;\n")
    );
    let wide = ParameterizedCircuit::new(2)
        .h(1)
        .measure(0, 2)
        .measure_all()
        .to_qasm2_with_params(&[])
        .unwrap();
    assert_eq!(
        wide,
        format!(
            "{HEADER}qreg q[2];\ncreg c[3];\nh q[1];\nmeasure q[0] -> c[2];\n\
             measure q[0] -> c[0];\nmeasure q[1] -> c[1];\n"
        )
    );
    let partial = ParameterizedCircuit::new(3)
        .x(2)
        .measure(2, 0)
        .to_qasm2_with_params(&[])
        .unwrap();
    assert_eq!(
        partial,
        format!("{HEADER}qreg q[3];\ncreg c[1];\nx q[2];\nmeasure q[2] -> c[0];\n")
    );
}

/// A reset that no `IfBit` reads from keeps the single register `c`.
#[test]
fn dynamic_without_conditions_keeps_one_register() {
    let qasm = ParameterizedCircuit::new(2)
        .h(0)
        .measure(0, 0)
        .reset(0)
        .x(0)
        .measure_all()
        .to_qasm2_with_params(&[])
        .unwrap();
    assert_eq!(
        qasm,
        format!(
            "{HEADER}qreg q[2];\ncreg c[2];\nh q[0];\nmeasure q[0] -> c[0];\nreset q[0];\n\
             x q[0];\nmeasure q -> c;\n"
        )
    );
}

#[test]
fn dynamic_export_layout() {
    // Declared width 5, the last bit never written: it still gets a register.
    let src = format!(
        "{HEADER}qreg q[5];\ncreg c[5];\nh q[0];\nh q[1];\nh q[2];\nh q[3];\nh q[4];\n\
         measure q[1] -> c[1];\nmeasure q[3] -> c[3];\nmeasure q[0] -> c[0];\n"
    );
    let mut qc = ParameterizedCircuit::from_qasm2(&src).unwrap();
    qc = qc
        .if_bit(1, GateInstruction::X(0))
        .if_bit(3, GateInstruction::Cx(0, 2));
    let qasm = qc.to_qasm2_with_params(&[]).unwrap();
    assert_eq!(
        qasm,
        format!(
            "{HEADER}qreg q[5];\ncreg c0[1];\ncreg c1[1];\ncreg c2[1];\ncreg c3[1];\n\
             creg c4[1];\nh q[0];\nh q[1];\nh q[2];\nh q[3];\nh q[4];\n\
             measure q[1] -> c1[0];\nmeasure q[3] -> c3[0];\nmeasure q[0] -> c0[0];\n\
             if (c1 == 1) x q[0];\nif (c3 == 1) cx q[0],q[2];\n"
        )
    );
    // A run of unread bits shares one register; sizes sum to the width.
    let wide = ParameterizedCircuit::new(1)
        .measure(0, 5)
        .if_bit(5, GateInstruction::X(0))
        .to_qasm2_with_params(&[])
        .unwrap();
    assert!(wide.contains("creg c0_5[5];\ncreg c5[1];\n"), "{wide}");
    assert!(wide.contains("measure q[0] -> c5[0];\n"), "{wide}");
}

#[test]
fn measure_all_on_dynamic_export() {
    let qasm = ParameterizedCircuit::new(3)
        .h(0)
        .measure_all()
        .if_bit(1, GateInstruction::X(2))
        .measure_all()
        .to_qasm2_with_params(&[])
        .unwrap();
    let split = "measure q[0] -> c0[0];\nmeasure q[1] -> c1[0];\nmeasure q[2] -> c2[0];\n";
    assert_eq!(
        qasm,
        format!(
            "{HEADER}qreg q[3];\ncreg c0[1];\ncreg c1[1];\ncreg c2[1];\nh q[0];\n{split}\
             if (c1 == 1) x q[2];\n{split}"
        )
    );
}

/// A declared gate named like a register stem pushes the register to the
/// next free name; the gate keeps its own.
#[test]
fn creg_name_avoids_declared_gate() {
    let src = format!("{HEADER}gate c1 a {{ x a; }}\nqreg q[2];\ncreg c[2];\nc1 q[0];\n");
    let qc = ParameterizedCircuit::from_qasm2(&src)
        .unwrap()
        .measure(0, 1)
        .if_bit(1, GateInstruction::X(1))
        .reset(0);
    let qasm = qc.to_qasm2_with_params(&[]).unwrap();
    assert!(qasm.contains("gate c1 a { x a; }\n"), "{qasm}");
    assert!(qasm.contains("creg c0[1];\ncreg c1_1[1];\n"), "{qasm}");
    assert!(qasm.contains("if (c1_1 == 1) x q[1];\n"), "{qasm}");
    let back = ParameterizedCircuit::from_qasm2(&qasm).unwrap();
    assert_eq!(back.gates(), qc.gates(), "{qasm}");
    // The gate called inside a condition is declared too.
    let conditioned = ParameterizedCircuit::from_qasm2(&src)
        .unwrap()
        .measure(1, 1);
    let call = conditioned.gates()[0].clone();
    let rebuilt = ParameterizedCircuit::new(2).measure(1, 1).if_bit(1, call);
    let conditioned_gates = rebuilt.gates().to_vec();
    let qasm = rebuilt.to_qasm2_with_params(&[]).unwrap();
    assert!(qasm.contains("gate c1 a { x a; }\n"), "{qasm}");
    assert!(qasm.contains("if (c1_1 == 1) c1 q[0];\n"), "{qasm}");
    let back = ParameterizedCircuit::from_qasm2(&qasm).unwrap();
    assert_eq!(back.gates(), conditioned_gates, "{qasm}");
}

/// Bound angles are written inside a condition.
#[test]
fn conditioned_angles_are_bound() {
    let qasm = ParameterizedCircuit::new(1)
        .measure(0, 0)
        .if_bit(
            0,
            GateInstruction::Rz {
                qubit: 0,
                theta: Param(0),
            },
        )
        .to_qasm2_with_params(&[0.5])
        .unwrap();
    assert!(qasm.contains("if (c0 == 1) rz(0.5) q[0];\n"), "{qasm}");
}

/// The program `tests/python/test_aer_dynamic_export.py` runs on Aer: a
/// condition on bit 2 of five, in the middle of the register.
#[test]
fn dynamic_export_matches_aer_fixture() {
    let qasm = ParameterizedCircuit::new(5)
        .x(0)
        .measure(0, 0)
        .x(1)
        .measure(1, 2)
        .if_bit(2, GateInstruction::X(3))
        .measure(3, 3)
        .measure(4, 4)
        .to_qasm2_with_params(&[])
        .unwrap();
    assert_eq!(
        qasm,
        format!(
            "{HEADER}qreg q[5];\ncreg c0_2[2];\ncreg c2[1];\ncreg c3_2[2];\nx q[0];\n\
             measure q[0] -> c0_2[0];\nx q[1];\nmeasure q[1] -> c2[0];\n\
             if (c2 == 1) x q[3];\nmeasure q[3] -> c3_2[0];\nmeasure q[4] -> c3_2[1];\n"
        )
    );
}

/// One qubit whose only bit is read: the one register is `c0`, and the
/// register-wide measure names it (not `c`).
#[test]
fn one_bit_register_read_by_a_condition_is_named_in_measure_all() {
    let expected = format!(
        "{HEADER}qreg q[1];\ncreg c0[1];\nh q[0];\nmeasure q -> c0;\nif (c0 == 1) x q[0];\n"
    );
    let measure = ParameterizedCircuit::new(1)
        .h(0)
        .measure(0, 0)
        .if_bit(0, GateInstruction::X(0))
        .to_qasm2_with_params(&[])
        .unwrap();
    assert_eq!(measure, expected);
    let all = ParameterizedCircuit::new(1)
        .h(0)
        .measure_all()
        .if_bit(0, GateInstruction::X(0))
        .to_qasm2_with_params(&[])
        .unwrap();
    assert_eq!(all, expected);
}

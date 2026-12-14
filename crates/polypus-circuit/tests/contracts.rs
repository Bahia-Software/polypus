//! Enforcement tests for the inter-layer contracts owned by `polypus-circuit`
//! (see `docs/CONTRACTS.md`):
//!
//! - **C-2 · Gate vocabulary symmetry.** Every gate in the vocabulary survives
//!   the export → import → export round-trip byte-for-byte, in OpenQASM 2.0
//!   and in the OpenQASM 3 profile, and the imported instruction sequence
//!   matches the original (in OpenQASM 3, an instruction `stdgates.inc` lacks
//!   comes back as a call of the gate the export defines for it). The
//!   QIR-vs-simulator unitary equivalence half of C-2, and the matrices of the
//!   OpenQASM 3 definitions, live in `crates/polypus-sim/tests` (they need the
//!   simulator). A barrier on every qubit in order and the measurements
//!   `q[k] -> c[k]` of every qubit in order are written, and read back, as
//!   `barrier q;` and `measure q -> c;` (the canonical form; `normalized`),
//!   in OpenQASM 2.0 as in OpenQASM 3; any other barrier or measurement is
//!   kept as built. A built-in gate's angles, as `GateInstruction::angles`
//!   numbers them (the order of `AngleRef`), are its OpenQASM 2.0 arguments
//!   in order.
//! - **C-4 · Dynamic circuits.** A gate acting on an already-measured qubit
//!   makes a circuit dynamic: the builder accepts it; the OpenQASM 2.0
//!   importer (until the export can write it, keeping C-2 symmetric) and the
//!   QIR exporter reject it (the simulator half lives in the `polypus-sim`
//!   tests).

use polypus_circuit::{
    CircuitError, ConcreteCircuit, GateInstruction, GateParam, Param, ParamExpr,
    ParameterizedCircuit,
};
use std::collections::BTreeSet;

// ─────────────────────────── C-2 · round-trip ─────────────────────────────

/// One circuit exercising the whole vocabulary, including `cp` (audit item C2)
/// and `swap` (native gate added alongside the QFT template).
/// Free parameters cover the `Param` path; everything else is fixed.
fn full_vocabulary() -> ParameterizedCircuit {
    ParameterizedCircuit::new(5)
        .h(0)
        .x(1)
        .y(2)
        .z(0)
        .s(1)
        .t(2)
        .sdg(0)
        .tdg(1)
        .id(2)
        .rx(0, 0.25)
        .ry(1, Param(0))
        .rz(2, -1.5)
        .u(0, 0.1, Param(1), 0.3)
        .cx(0, 1)
        .cz(1, 2)
        .swap(0, 2)
        .rzz(0, 2, Param(0))
        .rxx(1, 2, 2.0)
        .cp(0, 1, 0.75)
        .sx(1)
        .sxdg(2)
        .cy(2, 0)
        .ch(1, 2)
        .csx(0, 2)
        .ccx(2, 0, 1)
        .cswap(1, 2, 0)
        .crx(1, 0, Param(1))
        .cry(2, 1, -0.6)
        .crz(0, 2, 1.1)
        .cu1(2, 1, Param(0))
        .cu3(1, 0, 0.2, -0.4, Param(1))
        .cu(0, 2, 0.3, Param(0), -0.1, 0.9)
        .u0(3, Param(1))
        .rccx(4, 0, 2)
        .rc3x(3, 1, 4, 0)
        .c3x(2, 4, 0, 3)
        .c3sqrtx(4, 3, 1, 2)
        .c4x(1, 4, 0, 3, 2)
        .p(4, Param(0))
        .u1(3, 0.45)
        .u2(2, -0.2, Param(1))
        .push(GateInstruction::UGate {
            qubit: 1,
            theta: GateParam::Fixed(0.1),
            phi: GateParam::Param(0),
            lam: GateParam::Fixed(-0.7),
        })
        .push(declared_gate_call())
        .barrier()
        .barrier_on(&[0, 2])
        .measure(0, 0)
        .measure(2, 1)
}

/// One instruction of each dynamic kind (ADR 0011). `full_vocabulary` stays
/// terminal, so that it exports to every format; these cover the rest.
fn dynamic_kinds() -> [GateInstruction; 2] {
    [
        GateInstruction::Reset(3),
        GateInstruction::IfBit {
            cbit: 1,
            gate: Box::new(GateInstruction::Cu {
                control: 0,
                target: 2,
                theta: GateParam::Fixed(0.3),
                phi: GateParam::Param(0),
                lam: GateParam::Fixed(-0.1),
                gamma: GateParam::Fixed(0.9),
            }),
        },
    ]
}

/// A call of a gate declared with a `gate` block (only the importer creates
/// declarations): `g(0.25) q[2],q[0];`, whose body calls a second declared gate.
fn declared_gate_call() -> GateInstruction {
    let src = "OPENQASM 2.0;\ninclude \"qelib1.inc\";\n\
               gate inner(t) a { rz(t/2) a; }\n\
               gate g(t) a,b { inner(t) b; cx a,b; }\n\
               qreg q[3];\ng(0.25) q[2],q[0];\n";
    let imported = ParameterizedCircuit::from_qasm2(src).unwrap();
    assert_eq!(imported.gates().len(), 1);
    imported.gates()[0].clone()
}

#[test]
fn c2_full_vocabulary_covers_every_instruction() {
    // `kind_index` is an exhaustive match inside `polypus-circuit` (where
    // `#[non_exhaustive]` does not apply), so a new variant fails to build
    // until it is numbered; this test then fails until `full_vocabulary`
    // exercises it.
    let mut seen = [false; GateInstruction::KINDS];
    // `MeasureAll` has its own round-trip case below: `full_vocabulary` keeps a
    // partial measurement so the importer does not collapse it.
    for gate in full_vocabulary()
        .gates()
        .iter()
        .chain([&GateInstruction::MeasureAll])
        .chain(&dynamic_kinds())
    {
        seen[gate.kind_index()] = true;
    }
    let missing: Vec<usize> = (0..GateInstruction::KINDS).filter(|&k| !seen[k]).collect();
    assert!(
        missing.is_empty(),
        "instruction kinds missing from full_vocabulary: {missing:?}"
    );
}

#[test]
fn c2_full_vocabulary_roundtrip_is_byte_stable() {
    let c = full_vocabulary();
    let qasm1 = c.to_qasm2_with_params(&[0.4, -0.9]).unwrap();
    assert!(
        qasm1.contains("cp(0.75) q[0],q[1];"),
        "exporter must emit cp:\n{qasm1}"
    );

    let imported = ParameterizedCircuit::from_qasm2(&qasm1).unwrap();
    let qasm2 = imported.to_qasm2_with_params(&[]).unwrap();
    assert_eq!(
        qasm1, qasm2,
        "export → import → export must be a fixed point"
    );

    // The imported instruction sequence reproduces the (bound) original.
    let bound = c.assign_parameters(&[0.4, -0.9]).unwrap();
    assert_eq!(imported.gates(), bound.gates());
}

/// A builder circuit's OpenQASM 2.0 export is `expected` (the program after the
/// header), is a fixed point of export → import → export byte for byte, and
/// reads back as exactly `gates`, written by hand, not derived from the crate's
/// own canonicalisation.
fn assert_qasm2_canonical(qc: &ParameterizedCircuit, expected: &str, gates: &[GateInstruction]) {
    let expected = format!("OPENQASM 2.0;\ninclude \"qelib1.inc\";\n{expected}");
    let first = qc.to_qasm2_with_params(&[]).unwrap();
    assert_eq!(first, expected, "first export");
    let imported = ParameterizedCircuit::from_qasm2(&first).unwrap();
    assert_eq!(
        imported.to_qasm2_with_params(&[]).unwrap(),
        first,
        "export → import → export must be a fixed point:\n{first}"
    );
    assert_eq!(imported.gates(), gates, "reimported instructions:\n{first}");
}

/// A barrier that lists every qubit in order, and the measurements
/// `q[k] -> c[k]` of every qubit in order, are written (and read back) in their
/// canonical form, `barrier q;` and `measure q -> c;`; every other barrier and
/// measurement is kept as built. Pinned in #568.
#[test]
fn c2_full_in_order_barrier_and_measure_runs_are_canonical() {
    use GateInstruction::{Barrier, Measure, MeasureAll, H};

    // A barrier on every qubit in order, with 2 and with 3 qubits.
    assert_qasm2_canonical(
        &ParameterizedCircuit::new(2).barrier_on(&[0, 1]),
        "qreg q[2];\nbarrier q;\n",
        &[Barrier(vec![])],
    );
    assert_qasm2_canonical(
        &ParameterizedCircuit::new(3).barrier_on(&[0, 1, 2]),
        "qreg q[3];\nbarrier q;\n",
        &[Barrier(vec![])],
    );

    // A measure of every qubit in order, with 2 and with 3 qubits.
    assert_qasm2_canonical(
        &ParameterizedCircuit::new(2)
            .h(0)
            .measure(0, 0)
            .measure(1, 1),
        "qreg q[2];\ncreg c[2];\nh q[0];\nmeasure q -> c;\n",
        &[H(0), MeasureAll],
    );
    assert_qasm2_canonical(
        &ParameterizedCircuit::new(3)
            .h(0)
            .measure(0, 0)
            .measure(1, 1)
            .measure(2, 2),
        "qreg q[3];\ncreg c[3];\nh q[0];\nmeasure q -> c;\n",
        &[H(0), MeasureAll],
    );

    // Two full runs in a row are two `MeasureAll`.
    assert_qasm2_canonical(
        &ParameterizedCircuit::new(2)
            .measure(0, 0)
            .measure(1, 1)
            .measure(0, 0)
            .measure(1, 1),
        "qreg q[2];\ncreg c[2];\nmeasure q -> c;\nmeasure q -> c;\n",
        &[MeasureAll, MeasureAll],
    );

    // What is not a full run in order stays as built: a barrier out of order,
    // a partial barrier, measurements into permuted bits, an incomplete run.
    assert_qasm2_canonical(
        &ParameterizedCircuit::new(2).barrier_on(&[1, 0]),
        "qreg q[2];\nbarrier q[1],q[0];\n",
        &[Barrier(vec![1, 0])],
    );
    assert_qasm2_canonical(
        &ParameterizedCircuit::new(3).barrier_on(&[0, 1]),
        "qreg q[3];\nbarrier q[0],q[1];\n",
        &[Barrier(vec![0, 1])],
    );
    assert_qasm2_canonical(
        &ParameterizedCircuit::new(2).measure(0, 1).measure(1, 0),
        "qreg q[2];\ncreg c[2];\nmeasure q[0] -> c[1];\nmeasure q[1] -> c[0];\n",
        &[Measure { qubit: 0, cbit: 1 }, Measure { qubit: 1, cbit: 0 }],
    );
    assert_qasm2_canonical(
        &ParameterizedCircuit::new(3).measure(0, 0).measure(1, 1),
        "qreg q[3];\ncreg c[2];\nmeasure q[0] -> c[0];\nmeasure q[1] -> c[1];\n",
        &[Measure { qubit: 0, cbit: 0 }, Measure { qubit: 1, cbit: 1 }],
    );

    // A `creg` wider than the qubits: `measure q -> c;` would be invalid, so
    // the run is still written qubit by qubit (and is still a fixed point).
    assert_qasm2_canonical(
        &ParameterizedCircuit::new(2)
            .measure(0, 3)
            .measure(0, 0)
            .measure(1, 1),
        "qreg q[2];\ncreg c[4];\nmeasure q[0] -> c[3];\nmeasure q[0] -> c[0];\nmeasure q[1] -> c[1];\n",
        &[Measure { qubit: 0, cbit: 3 }, MeasureAll],
    );
}

/// `ConcreteCircuit::inverse` is an operation over the whole vocabulary: every
/// instruction kind is either inverted into instructions of the vocabulary
/// (which export and read back as themselves) or refused with the typed
/// `NotInvertible` — exactly the measurements and the calls of declared gates
/// — or, for the dynamic kinds, refused with `DynamicCircuit`.
/// The kinds are counted, so a new instruction fails here until
/// `full_vocabulary` exercises it; `push_inverse`'s exhaustive match fails the
/// build until it says how it is inverted. That each inverse undoes its gate is
/// `polypus-sim`'s `tests/inverse.rs`, against the reference simulator.
#[test]
fn c2_every_instruction_kind_is_inverted_or_refused() {
    let refused = [
        GateInstruction::Measure { qubit: 0, cbit: 0 }.kind_index(),
        GateInstruction::MeasureAll.kind_index(),
        declared_gate_call().kind_index(),
    ];
    let mut seen = [false; GateInstruction::KINDS];
    let bound = full_vocabulary().assign_parameters(&[0.4, -0.9]).unwrap();
    let dynamic = ParameterizedCircuit::new(5)
        .push(dynamic_kinds()[0].clone())
        .push(dynamic_kinds()[1].clone())
        .assign_parameters(&[0.4])
        .unwrap();
    let dynamic_kinds: Vec<usize> = dynamic.gates().iter().map(|g| g.kind_index()).collect();
    for gate in bound
        .gates()
        .iter()
        .chain([&GateInstruction::MeasureAll])
        .chain(dynamic.gates())
    {
        seen[gate.kind_index()] = true;
        let single = bound.try_with_gates(vec![gate.clone()]).unwrap();
        match single.inverse() {
            Ok(inverse) => {
                assert!(
                    !refused.contains(&gate.kind_index()),
                    "{gate:?} must be refused"
                );
                assert!(!inverse.gates().is_empty(), "{gate:?}: empty inverse");
                let qasm = inverse.try_to_qasm2().unwrap();
                let back = ParameterizedCircuit::from_qasm2(&qasm).unwrap();
                assert_eq!(back.gates(), inverse.gates(), "{gate:?}: {qasm}");
            }
            Err(CircuitError::NotInvertible { position: 0, .. }) => assert!(
                refused.contains(&gate.kind_index()),
                "{gate:?} must be inverted"
            ),
            Err(CircuitError::DynamicCircuit { .. }) => assert!(
                dynamic_kinds.contains(&gate.kind_index()),
                "{gate:?} is not dynamic"
            ),
            Err(e) => panic!("{gate:?}: {e}"),
        }
    }
    let missing: Vec<usize> = (0..GateInstruction::KINDS).filter(|&k| !seen[k]).collect();
    assert!(
        missing.is_empty(),
        "instruction kinds not inverted: {missing:?}"
    );
}

/// A built-in gate's angles, in the order `GateInstruction::angles` lists
/// them — the order of `AngleRef` — are its OpenQASM 2.0 arguments, in
/// order: with angle `k` set to `(k + 1) / 8` (exact, and written that way),
/// every exported statement reads `name(0.125, 0.25, …)`, as many as the gate
/// has angles, and a gate with none has no argument list. The exporter writes
/// each gate's fields by hand, so it is the reference the order is held to.
/// Every kind is exercised (the call of a declared gate, whose arguments are
/// not angles, is skipped), so a new instruction fails here until
/// `full_vocabulary` has it. The dynamic kinds, which this export does not
/// write yet, are checked against their angles alone: an `IfBit` has its
/// inner gate's, a reset none.
#[test]
fn c2_angles_follow_the_qasm_argument_order() {
    let declared = declared_gate_call().kind_index();
    let mut seen = [false; GateInstruction::KINDS];
    for gate in dynamic_kinds() {
        seen[gate.kind_index()] = true;
        let expected: Vec<GateParam> = match &gate {
            GateInstruction::IfBit { gate: inner, .. } => inner.angles().copied().collect(),
            _ => Vec::new(),
        };
        assert_eq!(gate.angles().copied().collect::<Vec<_>>(), expected);
    }
    for gate in full_vocabulary()
        .gates()
        .iter()
        .chain([&GateInstruction::MeasureAll])
    {
        seen[gate.kind_index()] = true;
        if gate.kind_index() == declared {
            assert_eq!(gate.angles().count(), 0, "{gate:?}");
            continue;
        }
        let mut gate = gate.clone();
        for (k, angle) in gate.angles_mut().enumerate() {
            *angle = GateParam::Fixed((k + 1) as f64 / 8.0);
        }
        let expected: Vec<f64> = (0..gate.angles().count())
            .map(|k| (k + 1) as f64 / 8.0)
            .collect();
        let qasm = ConcreteCircuit::try_new(5, vec![gate.clone()])
            .unwrap()
            .try_to_qasm2()
            .unwrap();
        let statement = qasm
            .lines()
            .rev()
            .find(|line| !line.trim().is_empty())
            .unwrap();
        let head = statement.split_whitespace().next().unwrap();
        let arguments: Vec<f64> = match head.split_once('(') {
            Some((_, rest)) => rest
                .trim_end_matches(')')
                .split(',')
                .map(|a| a.trim().parse().unwrap())
                .collect(),
            None => Vec::new(),
        };
        assert_eq!(arguments, expected, "{gate:?}: {statement}");
    }
    let missing: Vec<usize> = (0..GateInstruction::KINDS).filter(|&k| !seen[k]).collect();
    assert!(
        missing.is_empty(),
        "instruction kinds not checked: {missing:?}"
    );
}

/// The whole vocabulary, gate by gate: each single-gate circuit is a fixed
/// point under export → import → export. This is the "for each gate in the set"
/// half of the C-2 round-trip guarantee.
#[test]
fn c2_every_gate_roundtrips_individually() {
    let cases: Vec<(&str, ParameterizedCircuit)> = vec![
        ("h", ParameterizedCircuit::new(1).h(0)),
        ("x", ParameterizedCircuit::new(1).x(0)),
        ("y", ParameterizedCircuit::new(1).y(0)),
        ("z", ParameterizedCircuit::new(1).z(0)),
        ("s", ParameterizedCircuit::new(1).s(0)),
        ("t", ParameterizedCircuit::new(1).t(0)),
        ("sdg", ParameterizedCircuit::new(1).sdg(0)),
        ("tdg", ParameterizedCircuit::new(1).tdg(0)),
        ("id", ParameterizedCircuit::new(1).id(0)),
        ("rx", ParameterizedCircuit::new(1).rx(0, 0.3)),
        ("ry", ParameterizedCircuit::new(1).ry(0, 0.3)),
        ("rz", ParameterizedCircuit::new(1).rz(0, 0.3)),
        ("cx", ParameterizedCircuit::new(2).cx(0, 1)),
        ("cz", ParameterizedCircuit::new(2).cz(0, 1)),
        ("swap", ParameterizedCircuit::new(2).swap(0, 1)),
        ("rzz", ParameterizedCircuit::new(2).rzz(0, 1, 0.3)),
        ("rxx", ParameterizedCircuit::new(2).rxx(0, 1, 0.3)),
        ("cp", ParameterizedCircuit::new(2).cp(0, 1, 0.3)),
        ("u3", ParameterizedCircuit::new(1).u(0, 0.1, 0.2, 0.3)),
        ("sx", ParameterizedCircuit::new(1).sx(0)),
        ("sxdg", ParameterizedCircuit::new(1).sxdg(0)),
        // Operands deliberately out of ascending order: a swapped control and
        // target (or a re-sorted operand list) would change the instruction.
        ("cy", ParameterizedCircuit::new(2).cy(1, 0)),
        ("ch", ParameterizedCircuit::new(2).ch(1, 0)),
        ("csx", ParameterizedCircuit::new(2).csx(1, 0)),
        ("ccx", ParameterizedCircuit::new(3).ccx(2, 0, 1)),
        ("cswap", ParameterizedCircuit::new(3).cswap(1, 2, 0)),
        ("crx", ParameterizedCircuit::new(2).crx(1, 0, 0.3)),
        ("cry", ParameterizedCircuit::new(2).cry(1, 0, 0.3)),
        ("crz", ParameterizedCircuit::new(2).crz(1, 0, 0.3)),
        ("cu1", ParameterizedCircuit::new(2).cu1(1, 0, 0.3)),
        ("cu3", ParameterizedCircuit::new(2).cu3(1, 0, 0.1, 0.2, 0.3)),
        (
            "cu",
            ParameterizedCircuit::new(2).cu(1, 0, 0.1, 0.2, 0.3, 0.4),
        ),
        ("u0", ParameterizedCircuit::new(1).u0(0, 0.5)),
        ("rccx", ParameterizedCircuit::new(3).rccx(2, 0, 1)),
        ("rc3x", ParameterizedCircuit::new(4).rc3x(3, 1, 0, 2)),
        ("c3x", ParameterizedCircuit::new(4).c3x(2, 3, 0, 1)),
        ("c3sqrtx", ParameterizedCircuit::new(4).c3sqrtx(1, 3, 2, 0)),
        ("c4x", ParameterizedCircuit::new(5).c4x(4, 0, 3, 1, 2)),
        ("p", ParameterizedCircuit::new(1).p(0, 0.3)),
        ("u1", ParameterizedCircuit::new(1).u1(0, 0.3)),
        ("u2", ParameterizedCircuit::new(1).u2(0, 0.2, 0.3)),
        (
            "u",
            ParameterizedCircuit::new(1).push(GateInstruction::UGate {
                qubit: 0,
                theta: GateParam::Fixed(0.1),
                phi: GateParam::Fixed(0.2),
                lam: GateParam::Fixed(0.3),
            }),
        ),
        ("barrier", ParameterizedCircuit::new(2).h(0).barrier()),
        // A partial measurement (qubit 1 left unmeasured) so the importer does
        // not canonicalise a full q[k]->c[k] run into `measure_all`.
        ("measure", ParameterizedCircuit::new(2).h(0).measure(0, 0)),
        (
            "measure_all",
            ParameterizedCircuit::new(2).h(0).measure_all(),
        ),
    ];

    for (name, c) in cases {
        let qasm1 = c.to_qasm2_with_params(&[]).unwrap();
        let imported = ParameterizedCircuit::from_qasm2(&qasm1).unwrap();
        let qasm2 = imported.to_qasm2_with_params(&[]).unwrap();
        assert_eq!(
            qasm1, qasm2,
            "gate '{name}' is not a round-trip fixed point"
        );
        assert_eq!(
            imported.gates(),
            c.gates(),
            "gate '{name}' instruction sequence changed on round-trip"
        );
    }
}

/// The text-first direction, gate by gate: an OpenQASM statement in canonical
/// form parses into one instruction and is re-emitted byte-identically. This is
/// what keeps a benchmark file's circuit intact on its way to Aer: the same
/// names, the same operand order, no decomposition.
#[test]
fn c2_every_gate_statement_reemits_byte_identically() {
    let statements = [
        "h q[2];",
        "x q[0];",
        "y q[1];",
        "z q[2];",
        "s q[0];",
        "t q[1];",
        "sdg q[2];",
        "tdg q[0];",
        "id q[1];",
        "sx q[2];",
        "sxdg q[0];",
        "rx(0.25) q[1];",
        "ry(-1.5) q[2];",
        "rz(3.141592653589793) q[0];",
        "u3(0.1,0.2,0.3) q[1];",
        "cx q[2],q[0];",
        "cz q[1],q[2];",
        "cy q[2],q[1];",
        "ch q[0],q[2];",
        "csx q[2],q[0];",
        "swap q[1],q[0];",
        "ccx q[2],q[0],q[1];",
        "cswap q[1],q[2],q[0];",
        "rzz(0.4) q[2],q[1];",
        "rxx(-0.4) q[1],q[0];",
        "cp(0.75) q[2],q[0];",
        "cu1(0.75) q[2],q[0];",
        "crx(0.5) q[1],q[0];",
        "cry(-0.5) q[2],q[1];",
        "crz(1.25) q[0],q[2];",
        "cu3(0.1,-0.2,0.3) q[2],q[0];",
        "cu(0.1,0.2,-0.3,0.4) q[1],q[2];",
        "u0(0.5) q[4];",
        "rccx q[2],q[4],q[0];",
        "rc3x q[3],q[0],q[4],q[1];",
        "c3x q[1],q[4],q[0],q[2];",
        "c3sqrtx q[4],q[2],q[3],q[0];",
        "c4x q[3],q[0],q[4],q[2],q[1];",
        "p(0.25) q[3];",
        "u1(0.25) q[3];",
        "u2(0.1,-0.2) q[2];",
        "u(0.1,0.2,0.3) q[4];",
    ];
    for statement in statements {
        let src = format!("OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[5];\n{statement}\n");
        let imported = ParameterizedCircuit::from_qasm2(&src)
            .unwrap_or_else(|e| panic!("{statement}: failed to parse: {e}"));
        assert_eq!(
            imported.gates().len(),
            1,
            "{statement}: not one instruction"
        );
        assert_eq!(
            imported.to_qasm2_with_params(&[]).unwrap(),
            src,
            "{statement}: not re-emitted byte-identically"
        );
    }
}

/// The fuzz target's round-trip property (`fuzz/fuzz_targets/from_qasm2.rs`),
/// on its seed corpus — so it runs in every test build, not only under
/// `cargo fuzz`: whatever imports, exports to a fixed point. Mirrors the fuzz
/// target byte-for-byte: corpus entries are raw fuzzer bytes, not necessarily
/// valid UTF-8 (decoded lossily, same as the target) or even valid QASM (most
/// of a libFuzzer corpus is inputs that failed to parse but were still kept
/// for coverage — the target itself skips those rather than asserting on them).
#[test]
fn c2_export_is_a_fixed_point_on_the_fuzz_corpus() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fuzz/corpus/from_qasm2");
    let mut checked = 0;
    for entry in std::fs::read_dir(&dir).unwrap() {
        let path = entry.unwrap().path();
        let data = std::fs::read(&path).unwrap();
        let src = String::from_utf8_lossy(&data);
        let Ok(circuit) = ParameterizedCircuit::from_qasm2(&src) else {
            continue;
        };
        let exported = circuit.to_qasm2_with_params(&[]).unwrap();
        let again = ParameterizedCircuit::from_qasm2(&exported)
            .and_then(|c| c.to_qasm2_with_params(&[]))
            .unwrap_or_else(|e| panic!("{}: re-import failed: {e}", path.display()));
        assert_eq!(again, exported, "{}", path.display());
        checked += 1;
    }
    assert!(checked >= 9, "corpus not found in {}", dir.display());
}

/// The dynamic seeds of the OpenQASM 2.0 corpus import (ADR 0011).
#[test]
fn dynamic_fuzz_seeds_import() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fuzz/corpus/from_qasm2");
    for name in ["reset.qasm", "if_one_bit.qasm"] {
        let src = std::fs::read_to_string(dir.join(name)).unwrap();
        let qc = ParameterizedCircuit::from_qasm2(&src).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert!(qc.is_dynamic(), "{name}");
    }
    // One seed per rejected `if` form: each is an error and a dynamic program.
    let mut rejected = 0;
    for entry in std::fs::read_dir(&dir).unwrap() {
        let path = entry.unwrap().path();
        if !path
            .file_name()
            .unwrap()
            .to_string_lossy()
            .starts_with("if_reject_")
        {
            continue;
        }
        let src = std::fs::read_to_string(&path).unwrap();
        let err = ParameterizedCircuit::from_qasm2(&src).unwrap_err();
        assert!(err.is_dynamic_program(), "{}: {err}", path.display());
        rejected += 1;
    }
    assert_eq!(rejected, 5);
}

/// An imported program's classical width survives the round trip (issue
/// #279): the export writes one `creg` as wide as all the program's `creg`s
/// together — wider than the bits it writes, several registers, no
/// measurements at all, a full measurement into a wider register — the export
/// imports back to the same circuit, and it is a fixed point.
#[test]
fn c2_declared_classical_width_round_trips() {
    let header = "OPENQASM 2.0;\ninclude \"qelib1.inc\";\n";
    let cases = [
        (
            "qreg q[2];\ncreg c[3];\nx q[0];\nmeasure q[0] -> c[1];\n",
            3,
        ),
        (
            "qreg q[2];\ncreg a[2];\ncreg b[3];\nx q[1];\nmeasure q[1] -> a[1];\n",
            5,
        ),
        ("qreg q[3];\ncreg c[5];\nh q[0];\n", 5),
        (
            "qreg q[2];\ncreg c[4];\nh q[0];\nmeasure q[0] -> c[0];\nmeasure q[1] -> c[1];\n",
            4,
        ),
        ("qreg q[2];\ncreg c[1];\nmeasure q[1] -> c[0];\n", 1),
    ];
    for (body, width) in cases {
        let imported = ParameterizedCircuit::from_qasm2(&format!("{header}{body}")).unwrap();
        let exported = imported.to_qasm2_with_params(&[]).unwrap();
        assert!(
            exported.contains(&format!("\ncreg c[{width}];\n")),
            "{exported}"
        );
        assert_eq!(exported.matches("creg ").count(), 1, "{exported}");
        let again = ParameterizedCircuit::from_qasm2(&exported).unwrap();
        assert_eq!(again, imported, "{body:?}");
        assert_eq!(again.clbits_width(), width, "{body:?}");
        assert_eq!(
            again.to_qasm2_with_params(&[]).unwrap(),
            exported,
            "{body:?}"
        );
    }
}

/// The same for the OpenQASM 3 profile (C-10): `bit[<width>] c;`, the sum of
/// the program's `bit` registers, survives export, re-import and export.
#[test]
fn c2_qasm3_declared_classical_width_round_trips() {
    let header = "OPENQASM 3.0;\ninclude \"stdgates.inc\";\n";
    let cases = [
        ("qubit[2] q;\nbit[3] c;\nx q[0];\nc[1] = measure q[0];\n", 3),
        (
            "qubit[2] q;\nbit[2] a;\nbit b;\nbit[2] d;\nb = measure q[1];\n",
            5,
        ),
        ("qubit[3] q;\nbit[5] c;\nh q[0];\n", 5),
        (
            "qubit[2] q;\nbit[4] c;\nc[0] = measure q[0];\nc[1] = measure q[1];\n",
            4,
        ),
    ];
    for (body, width) in cases {
        let imported = ParameterizedCircuit::from_qasm3(&format!("{header}{body}")).unwrap();
        let exported = imported.to_qasm3().unwrap();
        assert!(
            exported.contains(&format!("\nbit[{width}] c;\n")),
            "{exported}"
        );
        let again = ParameterizedCircuit::from_qasm3(&exported).unwrap();
        assert_eq!(again, imported, "{body:?}");
        assert_eq!(again.clbits_width(), width, "{body:?}");
        assert_eq!(again.to_qasm3().unwrap(), exported, "{body:?}");
        // And across dialects: the OpenQASM 2.0 export keeps it too.
        let qasm2 = imported.to_qasm2_with_params(&[]).unwrap();
        assert!(qasm2.contains(&format!("\ncreg c[{width}];\n")), "{qasm2}");
    }
}

/// One instruction of every kind that takes angles (calls of declared gates
/// aside), with angle `k` computed by `angle(qc, k)`.
fn angled_vocabulary(
    mut angle: impl FnMut(&mut ParameterizedCircuit, usize) -> GateParam,
) -> ParameterizedCircuit {
    use GateInstruction as G;
    let mut qc = ParameterizedCircuit::new(3);
    let t: Vec<GateParam> = (0..28).map(|k| angle(&mut qc, k)).collect();
    let gates = [
        G::Rx {
            qubit: 0,
            theta: t[0],
        },
        G::Ry {
            qubit: 1,
            theta: t[1],
        },
        G::Rz {
            qubit: 2,
            theta: t[2],
        },
        G::Rzz {
            q0: 0,
            q1: 2,
            theta: t[3],
        },
        G::Rxx {
            q0: 1,
            q1: 2,
            theta: t[4],
        },
        G::Cp {
            q0: 0,
            q1: 1,
            theta: t[5],
        },
        G::U {
            qubit: 0,
            theta: t[6],
            phi: t[7],
            lam: t[8],
        },
        G::Crx {
            control: 1,
            target: 0,
            theta: t[9],
        },
        G::Cry {
            control: 2,
            target: 1,
            theta: t[10],
        },
        G::Crz {
            control: 0,
            target: 2,
            theta: t[11],
        },
        G::Cu1 {
            q0: 2,
            q1: 1,
            theta: t[12],
        },
        G::Cu3 {
            control: 1,
            target: 0,
            theta: t[13],
            phi: t[14],
            lam: t[15],
        },
        G::Cu {
            control: 0,
            target: 2,
            theta: t[16],
            phi: t[17],
            lam: t[18],
            gamma: t[19],
        },
        G::U0 {
            qubit: 1,
            gamma: t[20],
        },
        G::P {
            qubit: 2,
            lam: t[21],
        },
        G::U1 {
            qubit: 0,
            lam: t[22],
        },
        G::U2 {
            qubit: 1,
            phi: t[23],
            lam: t[24],
        },
        G::UGate {
            qubit: 2,
            theta: t[25],
            phi: t[26],
            lam: t[27],
        },
    ];
    for gate in gates {
        qc.try_push(gate).unwrap();
    }
    qc.measure(0, 0)
}

/// Angle expressions reach the exporters through every kind of angled gate
/// alike: with parameter values, the OpenQASM 2.0 and QIR exports of a circuit
/// whose angles are expressions are those of the same circuit with the
/// evaluated angles, and binding produces that circuit.
#[test]
fn c2_every_angled_gate_exports_expressions_by_value() {
    let values = [0.3, -0.7];
    // Angle k is (k+1)/10 · x_{k mod 2} − 1/2, as an expression and as the
    // same floating-point operations done here.
    let coefficient = |k: usize| (k as f64 + 1.0) * 0.1;
    let with_expressions = angled_vocabulary(|qc, k| {
        qc.add_expr(coefficient(k) * ParamExpr::param(k % 2) - 0.5)
            .unwrap()
    });
    let fixed = angled_vocabulary(|_, k| GateParam::Fixed(coefficient(k) * values[k % 2] - 0.5));

    // Every kind that takes angles, in `GateInstruction::kind_index`'s numbering (calls
    // of declared gates have their own tests).
    let kinds: BTreeSet<usize> = with_expressions
        .gates()
        .iter()
        .map(GateInstruction::kind_index)
        .collect();
    let angled = BTreeSet::from([
        9, 10, 11, 15, 16, 17, 18, 26, 27, 28, 29, 30, 31, 36, 42, 43, 44, 45,
    ]);
    assert!(angled.is_subset(&kinds), "missing: {:?}", &angled - &kinds);

    assert_eq!(with_expressions.num_params(), 2);
    assert_eq!(
        with_expressions.assign_parameters(&values).unwrap().gates(),
        fixed.gates()
    );
    let qasm = with_expressions.to_qasm2_with_params(&values).unwrap();
    assert_eq!(qasm, fixed.to_qasm2_with_params(&[]).unwrap());
    assert_eq!(
        ParameterizedCircuit::from_qasm2(&qasm)
            .unwrap()
            .to_qasm2_with_params(&[])
            .unwrap(),
        qasm
    );
    assert_eq!(
        with_expressions.to_qir_with_params(&values).unwrap(),
        fixed.to_qir_with_params(&[]).unwrap()
    );
}

/// An exported angle reads back as exactly the `f64` the circuit holds, for
/// every kind of angled gate: the export writes the shortest decimal that
/// round-trips, so a backend receives the circuit's angles, not approximations
/// of them (a rounded `pi/2` is not a Clifford angle to a simulator).
#[test]
fn c2_exported_angles_read_back_exactly() {
    use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI};
    let angles = [
        FRAC_PI_2,
        -PI,
        FRAC_PI_4,
        0.1 + 0.2,
        1.0 / 3.0,
        2.5e-9,
        -7.0e17,
        0.0,
        -0.0,
        f64::MIN_POSITIVE,
        f64::MAX,
        -f64::EPSILON,
    ];
    let original = angled_vocabulary(|_, k| GateParam::Fixed(angles[k % angles.len()]));
    let imported =
        ParameterizedCircuit::from_qasm2(&original.to_qasm2_with_params(&[]).unwrap()).unwrap();
    assert_eq!(imported.gates(), original.gates());
    // `==` takes `-0.0` for `0.0`; `Debug` prints every `f64` (its sign
    // included) as the shortest decimal that reads back as it.
    assert_eq!(
        format!("{:?}", imported.gates()),
        format!("{:?}", original.gates())
    );
}

/// `cu1` and `cp` are the same operator but distinct instructions: each keeps
/// its own spelling through import and export (the byte-identical round-trip
/// guarantee), rather than one being normalised into the other.
#[test]
fn c2_cu1_and_cp_keep_their_own_spelling() {
    let src = "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[2];\ncu1(0.5) q[0],q[1];\ncp(0.5) q[0],q[1];\n";
    let imported = ParameterizedCircuit::from_qasm2(src).unwrap();
    assert_eq!(
        imported.gates(),
        [
            GateInstruction::Cu1 {
                q0: 0,
                q1: 1,
                theta: GateParam::Fixed(0.5)
            },
            GateInstruction::Cp {
                q0: 0,
                q1: 1,
                theta: GateParam::Fixed(0.5)
            },
        ]
    );
    assert_eq!(imported.to_qasm2_with_params(&[]).unwrap(), src);
}

/// `cp` specifically must import back to a `Cp` instruction (audit item C2:
/// it used to be missing from the importer, so it round-tripped to nothing).
#[test]
fn c2_cp_imports_to_cp_instruction() {
    let qasm = ParameterizedCircuit::new(2)
        .cp(0, 1, std::f64::consts::FRAC_PI_2)
        .to_qasm2_with_params(&[])
        .unwrap();
    let imported = ParameterizedCircuit::from_qasm2(&qasm).unwrap();
    match imported.gates() {
        [GateInstruction::Cp {
            q0: 0,
            q1: 1,
            theta: GateParam::Fixed(v),
        }] => assert!((v - std::f64::consts::FRAC_PI_2).abs() < 1e-11),
        other => panic!("expected a single Cp, got {other:?}"),
    }
}

// ─────────────────── C-2 · OpenQASM 3 round-trip ──────────────────────────

/// The gate an OpenQASM 3 export defines for an instruction kind
/// `stdgates.inc` lacks (numbered as in [`GateInstruction::kind_index`]).
fn qasm3_helper(kind: usize) -> Option<&'static str> {
    Some(match kind {
        15 => "rzz",
        16 => "rxx",
        20 => "sxdg",
        23 => "csx",
        29 => "cu1",
        30 => "cu3",
        36 => "u0",
        37 => "rccx",
        38 => "rc3x",
        39 => "c3x",
        40 => "c3sqrtx",
        41 => "c4x",
        _ => return None,
    })
}

/// `imported` reads back `original`, instruction by instruction: the same
/// instruction; a call of its helper gate for an instruction `stdgates.inc`
/// lacks; for a declared gate, a call with the same name and arguments and
/// the same expansion. (Angles and operands of helper calls are pinned by the
/// byte-identical re-export; their matrices by `polypus-sim`.)
fn assert_reads_back(original: &[GateInstruction], imported: &[GateInstruction]) {
    assert_eq!(original.len(), imported.len());
    for (a, b) in original.iter().zip(imported) {
        match (qasm3_helper(a.kind_index()), a, b) {
            (Some(name), _, GateInstruction::Custom(call)) => assert_eq!(call.name(), name),
            (None, GateInstruction::Custom(declared), GateInstruction::Custom(call)) => {
                assert_eq!(call.name(), declared.name());
                assert_eq!(call.params(), declared.params());
                assert_eq!(call.qubits(), declared.qubits());
                assert_eq!(call.expand(&[]).unwrap(), declared.expand(&[]).unwrap());
            }
            (None, _, _) => assert_eq!(b, a),
            (Some(name), _, _) => panic!("{a:?} should come back as a call of {name}, got {b:?}"),
        }
    }
}

/// The whole vocabulary through the OpenQASM 3 profile, free parameters
/// included: a fixed point of export → import → export, whose import binds
/// to what the original binds to.
#[test]
fn c2_full_vocabulary_qasm3_roundtrip_is_a_fixed_point() {
    let c = full_vocabulary();
    let qasm1 = c.to_qasm3().unwrap();
    let imported = ParameterizedCircuit::from_qasm3(&qasm1).unwrap();
    assert_eq!(imported.to_qasm3().unwrap(), qasm1);
    assert_eq!(imported.param_names(), c.param_names());

    let values = [0.4, -0.9];
    assert_reads_back(
        c.assign_parameters(&values).unwrap().gates(),
        imported.assign_parameters(&values).unwrap().gates(),
    );

    // Bound first, the export has no inputs and is a fixed point too.
    let bound = c.to_qasm3_with_params(&values).unwrap();
    let reimported = ParameterizedCircuit::from_qasm3(&bound).unwrap();
    assert_eq!(reimported.num_params(), 0);
    assert_eq!(reimported.to_qasm3().unwrap(), bound);
}

/// The vocabulary gate by gate through the OpenQASM 3 profile.
#[test]
fn c2_every_gate_roundtrips_individually_through_qasm3() {
    let mut circuits: Vec<ParameterizedCircuit> = full_vocabulary()
        .assign_parameters(&[0.4, -0.9])
        .unwrap()
        .into_gates()
        .into_iter()
        .filter(|g| {
            !matches!(
                g,
                GateInstruction::Measure { .. } | GateInstruction::Barrier(_)
            )
        })
        .map(|g| ParameterizedCircuit::new(5).push(g))
        .collect();
    circuits.push(ParameterizedCircuit::new(2).h(0).barrier());
    circuits.push(ParameterizedCircuit::new(3).barrier_on(&[2, 0]));
    circuits.push(ParameterizedCircuit::new(2).h(0).measure(0, 0));
    circuits.push(ParameterizedCircuit::new(2).h(0).measure_all());
    assert!(circuits.len() > GateInstruction::KINDS - 4);
    for c in circuits {
        let qasm1 = c.to_qasm3().unwrap();
        let imported =
            ParameterizedCircuit::from_qasm3(&qasm1).unwrap_or_else(|e| panic!("{e}\n{qasm1}"));
        assert_eq!(imported.to_qasm3().unwrap(), qasm1, "not a fixed point");
        assert_reads_back(c.gates(), imported.gates());
    }
}

/// The text-first direction: each `stdgates.inc` statement (and `U`) in
/// canonical form imports as one instruction and is re-emitted as it was.
#[test]
fn c2_every_stdgates_statement_reemits_byte_identically() {
    let statements = [
        "p(0.25) q[3];",
        "x q[0];",
        "y q[1];",
        "z q[2];",
        "h q[2];",
        "s q[0];",
        "sdg q[2];",
        "t q[1];",
        "tdg q[0];",
        "sx q[2];",
        "rx(0.25) q[1];",
        "ry(-1.5) q[2];",
        "rz(3.141592653589793) q[0];",
        "cx q[2], q[0];",
        "cy q[2], q[1];",
        "cz q[1], q[2];",
        "cp(0.75) q[2], q[0];",
        "crx(0.5) q[1], q[0];",
        "cry(-0.5) q[2], q[1];",
        "crz(1.25) q[0], q[2];",
        "ch q[0], q[2];",
        "swap q[1], q[0];",
        "ccx q[2], q[0], q[1];",
        "cswap q[1], q[2], q[0];",
        "cu(0.1, 0.2, -0.3, 0.4) q[1], q[2];",
        "id q[1];",
        "u1(0.25) q[3];",
        "u2(0.1, -0.2) q[2];",
        "u3(0.1, 0.2, 0.3) q[1];",
        "U(0.1, 0.2, 0.3) q[4];",
    ];
    for statement in statements {
        let src = format!("OPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[5] q;\n{statement}\n");
        let imported = ParameterizedCircuit::from_qasm3(&src)
            .unwrap_or_else(|e| panic!("{statement}: failed to parse: {e}"));
        assert_eq!(
            imported.gates().len(),
            1,
            "{statement}: not one instruction"
        );
        assert!(
            !matches!(imported.gates()[0], GateInstruction::Custom(_)),
            "{statement}"
        );
        assert_eq!(imported.to_qasm3().unwrap(), src, "{statement}");
    }
}

/// The OpenQASM 3 fuzz target's round-trip property
/// (`fuzz/fuzz_targets/from_qasm3.rs`) on its seed corpus: whatever imports,
/// exports to a fixed point.
#[test]
fn c2_qasm3_export_is_a_fixed_point_on_the_fuzz_corpus() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fuzz/corpus/from_qasm3");
    let mut checked = 0;
    for entry in std::fs::read_dir(&dir).unwrap() {
        let path = entry.unwrap().path();
        let src = std::fs::read_to_string(&path).unwrap();
        // `reject_*` seeds are dynamic programs the OpenQASM 3 importer must
        // keep refusing (ADR 0011); the target returns early on them.
        if path
            .file_name()
            .unwrap()
            .to_string_lossy()
            .starts_with("reject_")
        {
            let err = ParameterizedCircuit::from_qasm3(&src).unwrap_err();
            assert!(err.is_dynamic_program(), "{}: {err}", path.display());
            continue;
        }
        let circuit = ParameterizedCircuit::from_qasm3(&src)
            .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let exported = circuit.to_qasm3().unwrap();
        let again = ParameterizedCircuit::from_qasm3(&exported)
            .and_then(|c| c.to_qasm3())
            .unwrap_or_else(|e| panic!("{}: re-import failed: {e}", path.display()));
        assert_eq!(again, exported, "{}", path.display());
        checked += 1;
    }
    assert!(checked >= 10, "corpus not found in {}", dir.display());
}

// ─────────────────────────── C-4 · dynamic circuits ───────────────────────

#[test]
fn c4_builder_accepts_gate_after_measure_as_dynamic() {
    let mut qc = ParameterizedCircuit::new(1);
    qc.try_push(GateInstruction::Measure { qubit: 0, cbit: 0 })
        .unwrap();
    assert!(!qc.is_dynamic());
    qc.try_push(GateInstruction::X(0)).unwrap();
    assert!(qc.is_dynamic());
}

#[test]
fn c4_two_qubit_gate_touching_measured_qubit_is_dynamic() {
    let mut qc = ParameterizedCircuit::new(2);
    qc.try_push(GateInstruction::Measure { qubit: 1, cbit: 0 })
        .unwrap();
    // cx control=0 (unmeasured), target=1 (measured).
    qc.try_push(GateInstruction::Cx(0, 1)).unwrap();
    assert!(qc.is_dynamic());
}

/// Composing a circuit gives the same instructions, and the same
/// classification, as pushing them one by one.
#[test]
fn c4_compose_classifies_like_push() {
    let target = ParameterizedCircuit::new(3).measure(2, 0);
    let mut pushed = target.clone();
    pushed.try_push(GateInstruction::H(1)).unwrap();
    pushed.try_push(GateInstruction::Cx(1, 2)).unwrap();
    let mut composed = target.clone();
    let sub = ParameterizedCircuit::new(2).h(0).cx(0, 1);
    composed.try_compose(&sub, &[1, 2]).unwrap();
    assert_eq!(composed, pushed);
    assert!(composed.is_dynamic() && pushed.is_dynamic());
}

#[test]
fn c4_fluent_builder_accepts_gate_after_measure() {
    let qc = ParameterizedCircuit::new(1).measure(0, 0).h(0);
    assert!(qc.is_dynamic());
}

/// The OpenQASM 2.0 importer reads a program with a gate after a measurement
/// as a dynamic circuit (ADR 0011).
fn assert_dynamic_imported(src: &str) {
    assert!(
        ParameterizedCircuit::from_qasm2(src).unwrap().is_dynamic(),
        "{src}"
    );
}

/// `id` is a unitary (the identity) like any gate: after a measurement of its
/// qubit the builder makes the circuit dynamic, and the importer reads the
/// program as dynamic.
#[test]
fn c4_id_after_measure_is_dynamic_in_builder_and_importer() {
    let mut qc = ParameterizedCircuit::new(1);
    qc.try_push(GateInstruction::Measure { qubit: 0, cbit: 0 })
        .unwrap();
    qc.try_push(GateInstruction::Id(0)).unwrap();
    assert!(qc.is_dynamic());

    let src = "OPENQASM 2.0;\nqreg q[1];\ncreg c[1];\nmeasure q[0] -> c[0];\nid q[0];\n";
    assert_dynamic_imported(src);
}

/// The classification holds at every arity: a three-qubit gate makes the
/// circuit dynamic if *any* of its operands was measured. The builder accepts
/// it and the importer reads it as dynamic; the QIR exporter (Base Profile)
/// rejects it.
#[test]
fn c4_three_qubit_gates_on_any_measured_operand_are_dynamic() {
    for (measured, gate) in [
        (2, GateInstruction::Ccx(0, 1, 2)), // the target
        (0, GateInstruction::Ccx(0, 1, 2)), // a control
        (1, GateInstruction::Cswap(0, 1, 2)),
        (2, GateInstruction::Cswap(2, 0, 1)),
    ] {
        let mut qc = ParameterizedCircuit::new(3);
        qc.try_push(GateInstruction::Measure {
            qubit: measured,
            cbit: 0,
        })
        .unwrap();
        qc.try_push(gate.clone()).unwrap();
        assert!(qc.is_dynamic(), "builder, {gate:?}");
        assert!(
            matches!(
                qc.to_qir_with_params(&[]),
                Err(CircuitError::DynamicCircuit { .. })
            ),
            "QIR exporter, {gate:?}"
        );
    }

    let src =
        "OPENQASM 2.0;\nqreg q[3];\ncreg c[1];\nmeasure q[1] -> c[0];\ncswap q[0],q[2],q[1];\n";
    assert_dynamic_imported(src);
}

#[test]
fn c4_barrier_and_remeasure_after_measure_stay_terminal() {
    // Barrier on a measured qubit and re-measuring it are both terminal.
    let qc = ParameterizedCircuit::new(2)
        .h(0)
        .measure(0, 0)
        .barrier()
        .measure(0, 0)
        .measure_all();
    assert_eq!(qc.num_qubits(), 2);
    assert!(!qc.is_dynamic());
}

/// The export writes dynamic circuits, so the importer reads them (C-2).
#[test]
fn c4_importer_reads_gate_after_measure() {
    let src = "OPENQASM 2.0;\nqreg q[1];\ncreg c[1];\nmeasure q[0] -> c[0];\nx q[0];\n";
    assert_dynamic_imported(src);
}

#[test]
fn c4_qir_exporter_rejects_dynamic_circuit() {
    let qc = ParameterizedCircuit::new(1).measure(0, 0).x(0);
    let err = qc.to_qir_with_params(&[]).unwrap_err();
    assert!(
        matches!(err, CircuitError::DynamicCircuit { .. }),
        "{err:?}"
    );
    // A hand-assembled circuit reaches the exporter's own check.
    let hand = ParameterizedCircuit::from_parts_unchecked(
        1,
        0,
        vec![
            GateInstruction::Measure { qubit: 0, cbit: 0 },
            GateInstruction::X(0),
        ],
    );
    assert_eq!(hand.to_qir_with_params(&[]), Err(err));
}

/// A terminal circuit must still export to QIR unchanged (the C-4 check is not
/// over-eager: measurements last are fine).
#[test]
fn c4_qir_accepts_terminal_measurement() {
    let ir = ParameterizedCircuit::new(2)
        .h(0)
        .cx(0, 1)
        .measure_all()
        .to_qir_with_params(&[])
        .unwrap();
    assert!(ir.contains("__quantum__qis__mz__body"));
}

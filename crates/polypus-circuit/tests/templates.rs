//! Integration tests for polypus-circuit circuit templates.

use polypus_circuit::templates::MAX_QFT_QUBITS;
use polypus_circuit::templates::{
    qft, qft_with_options, shor_order_finding, shor_order_finding_semiclassical,
};
use polypus_circuit::{
    CircuitError, GateInstruction, GateInstruction as G, GateParam, ParameterizedCircuit,
};
use std::f64::consts::PI;

/// Controlled-phase angle used by the QFT between target `j` and control `k`.
fn cp(k: usize, j: usize, sign: f64) -> GateInstruction {
    GateInstruction::Cp {
        q0: k,
        q1: j,
        theta: GateParam::Fixed(sign * PI / 2f64.powi((j - k) as i32)),
    }
}

#[test]
fn qft_three_qubits_matches_qiskit_convention() {
    let qc = qft(3).unwrap();

    // No free parameters, no measurements: directly exportable / composable.
    assert_eq!(qc.num_qubits(), 3);
    assert_eq!(qc.num_params(), 0);
    assert_eq!(qc.num_clbits(), 0);

    assert_eq!(
        qc.gates(),
        vec![
            GateInstruction::H(2),
            cp(1, 2, 1.0), // π/2
            cp(0, 2, 1.0), // π/4
            GateInstruction::H(1),
            cp(0, 1, 1.0), // π/2
            GateInstruction::H(0),
            GateInstruction::Swap(0, 2),
        ]
    );
}

#[test]
fn qft_inverse_is_the_adjoint_of_the_forward() {
    let inv = qft_with_options(3, true, true).unwrap();

    // Reverse of the forward circuit, phases negated, swaps first.
    assert_eq!(
        inv.gates(),
        vec![
            GateInstruction::Swap(0, 2),
            GateInstruction::H(0),
            cp(0, 1, -1.0), // −π/2
            GateInstruction::H(1),
            cp(0, 2, -1.0), // −π/4
            cp(1, 2, -1.0), // −π/2
            GateInstruction::H(2),
        ]
    );
}

#[test]
fn qft_without_swaps_omits_the_swap_network() {
    let qc = qft_with_options(3, false, false).unwrap();
    assert!(!qc
        .gates()
        .iter()
        .any(|g| matches!(g, GateInstruction::Swap(..))));
    // Same rotation block as the default, just without the trailing swap.
    assert_eq!(qc.gates().len(), 6);
}

#[test]
fn qft_single_qubit_is_a_lone_hadamard() {
    let qc = qft(1).unwrap();
    assert_eq!(qc.gates(), vec![GateInstruction::H(0)]);
}

#[test]
fn qft_zero_qubits_is_empty() {
    let qc = qft(0).unwrap();
    assert_eq!(qc.num_qubits(), 0);
    assert!(qc.gates().is_empty());
}

#[test]
fn qft_exports_to_qasm() {
    let qasm = qft(3)
        .unwrap()
        .measure_all()
        .to_qasm2_with_params(&[])
        .unwrap();
    assert!(qasm.contains("h q[2];"));
    assert!(qasm.contains("cp(1.5707963267948966) q[1],q[2];"));
    assert!(qasm.contains("swap q[0],q[2];"));
    assert!(qasm.contains("measure q -> c;"));
}

/// Its gate count grows quadratically: a QFT larger than the importers read
/// back is an error, not an allocation that exhausts memory (#356).
#[test]
fn qft_beyond_max_qft_qubits_is_an_error() {
    assert_eq!(MAX_QFT_QUBITS, 2827);
    for inverse in [false, true] {
        let err = qft_with_options(MAX_QFT_QUBITS + 1, inverse, true).unwrap_err();
        assert_eq!(
            err,
            CircuitError::TemplateTooLarge {
                template: "qft",
                num_qubits: MAX_QFT_QUBITS + 1,
                max_qubits: MAX_QFT_QUBITS,
            }
        );
    }
    assert!(qft(100_000).is_err());
    assert!(qft(usize::MAX).is_err());
}

#[test]
fn shor_order_finding_sizes_match_the_closed_form() {
    for (a, n, t, qubits, gates) in [
        (7, 15, None, 18, 8_561),
        (7, 15, Some(4), 14, 4_273),
        (2, 21, Some(6), 18, 10_165),
    ] {
        let qc = shor_order_finding(a, n, t).unwrap();
        assert_eq!((qc.num_qubits(), qc.gates().len()), (qubits, gates));
        assert_eq!((qc.num_params(), qc.num_clbits()), (0, 0));
    }
}

#[test]
fn shor_order_finding_uses_only_the_template_vocabulary() {
    let qc = shor_order_finding(7, 15, None).unwrap();
    assert!(qc.gates().iter().all(|g| matches!(
        g,
        G::H(_) | G::X(_) | G::P { .. } | G::Cp { .. } | G::Cx(..) | G::Swap(..) | G::Cswap(..)
    )));
}

#[test]
fn shor_order_finding_validates_its_arguments() {
    for (a, n, t, argument) in [
        (2, 2, None, "modulus"),
        (2, (1 << 24) + 1, None, "modulus"),
        (0, 15, None, "a"),
        (15, 15, None, "a"),
        (6, 15, None, "a"),
        (7, 15, Some(0), "counting_qubits"),
        (7, 15, Some(9), "counting_qubits"),
    ] {
        match shor_order_finding(a, n, t) {
            Err(CircuitError::InvalidTemplateArgument {
                template: "shor_order_finding",
                argument: got,
                ..
            }) => assert_eq!(got, argument),
            other => panic!("({a}, {n}, {t:?}): {other:?}"),
        }
    }
}

#[test]
#[ignore = "builds 3.7 million gates; run with --release -- --ignored"]
fn shor_order_finding_builds_the_largest_modulus() {
    let qc = shor_order_finding(2, 16_777_213, None).unwrap();
    assert_eq!((qc.num_qubits(), qc.gates().len()), (98, 3_716_641));
    assert!(matches!(
        qc.to_qasm3(),
        Err(CircuitError::ExportLimit {
            limit: "MAX_SOURCE_BYTES",
            ..
        })
    ));
}

#[test]
fn shor_order_finding_round_trips_through_openqasm_3() {
    let text = shor_order_finding(7, 15, Some(4))
        .unwrap()
        .to_qasm3()
        .unwrap();
    assert_eq!(
        ParameterizedCircuit::from_qasm3(&text)
            .unwrap()
            .to_qasm3()
            .unwrap(),
        text
    );
}

#[test]
fn semiclassical_qubit_count() {
    // 2n + 3 qubits whatever the number of rounds.
    for (a, n, rounds, qubits) in [
        (7, 15, None, 11),
        (7, 15, Some(1), 11),
        (2, 127, None, 17),
        (2, 127, Some(3), 17),
    ] {
        let qc = shor_order_finding_semiclassical(a, n, rounds).unwrap();
        assert_eq!(qc.num_qubits(), qubits, "({a}, {n}, {rounds:?})");
    }
}

#[test]
fn semiclassical_instruction_counts() {
    // The textbook circuit of the same size has 1 + t + t·c + t(t+1)/2 + ⌊t/2⌋
    // gates, c the gates of one multiplication. The semiclassical one has the
    // X, t multiplications, 2t Hadamards, t measurements and
    // t(t-1)/2 + t - 1 conditionals.
    for (a, n, t) in [(7, 15, 8), (7, 15, 1), (2, 21, 6), (2, 127, 14)] {
        let textbook = shor_order_finding(a, n, Some(t)).unwrap().gates().len();
        let multiplications = textbook - 1 - t - t * (t + 1) / 2 - t / 2;
        let conditionals = t * (t - 1) / 2 + t - 1;
        let qc = shor_order_finding_semiclassical(a, n, Some(t)).unwrap();
        let count = |f: fn(&G) -> bool| qc.gates().iter().filter(|g| f(g)).count();
        assert_eq!(count(|g| matches!(g, G::IfBit { .. })), conditionals);
        assert_eq!(count(|g| matches!(g, G::Measure { qubit: 0, .. })), t);
        assert_eq!(count(|g| matches!(g, G::H(0))), 2 * t);
        assert_eq!(
            qc.gates().len(),
            1 + multiplications + 3 * t + conditionals,
            "({a}, {n}, {t})"
        );
        assert_eq!(qc.num_clbits(), t);
        // One round ends at its measurement: no conditional, a terminal circuit.
        assert_eq!(qc.is_dynamic(), t > 1);
    }
    assert_eq!(48 * 47 / 2 + 47, 1_175);
}

#[test]
fn semiclassical_round_sequence() {
    // Round j: h(0), the multiplication, IfBit(k, p(0, -π/2^(j-k))) for k < j,
    // h(0), measure(0 -> j), then IfBit(j, x(0)) except after the last round.
    let t = 3;
    let qc = shor_order_finding_semiclassical(7, 15, Some(t)).unwrap();
    let gates = qc.gates();
    assert_eq!(gates[0], G::X(1));
    let mut rest = &gates[1..];
    for j in 0..t {
        assert_eq!(rest[0], G::H(0));
        let end = rest.iter().skip(1).position(|g| *g == G::H(0)).unwrap() + 1;
        let mut tail: Vec<G> = (0..j)
            .map(|k| G::IfBit {
                cbit: k,
                gate: Box::new(G::P {
                    qubit: 0,
                    lam: GateParam::Fixed(-PI / 2f64.powi((j - k) as i32)),
                }),
            })
            .collect();
        assert_eq!(&rest[end - j..end], &tail[..], "round {j}");
        tail = vec![G::H(0), G::Measure { qubit: 0, cbit: j }];
        if j < t - 1 {
            tail.push(G::IfBit {
                cbit: j,
                gate: Box::new(G::X(0)),
            });
        }
        assert_eq!(&rest[end..end + tail.len()], &tail[..], "round {j}");
        assert!(rest[1..end - j]
            .iter()
            .all(|g| !matches!(g, G::IfBit { .. } | G::Measure { .. } | G::H(0))));
        rest = &rest[end + tail.len()..];
    }
    assert!(rest.is_empty());
}

/// `g` with every qubit `q` replaced by `f(q)`, for the template vocabulary.
fn remap(g: &G, f: impl Fn(usize) -> usize) -> G {
    match g.clone() {
        G::H(q) => G::H(f(q)),
        G::X(q) => G::X(f(q)),
        G::P { qubit, lam } => G::P {
            qubit: f(qubit),
            lam,
        },
        G::Cp { q0, q1, theta } => G::Cp {
            q0: f(q0),
            q1: f(q1),
            theta,
        },
        G::Cx(c, x) => G::Cx(f(c), f(x)),
        G::Swap(a, b) => G::Swap(f(a), f(b)),
        G::Cswap(c, a, b) => G::Cswap(f(c), f(a), f(b)),
        other => panic!("outside the template vocabulary: {other:?}"),
    }
}

#[test]
fn semiclassical_multiplies_by_descending_powers() {
    // Round j multiplies by a^(2^(t-1-j)): its multiplication is the textbook's
    // block controlled by counting qubit t-1-j, moved onto the 2n + 3 layout.
    let (a, modulus, t) = (7, 15, 3);
    let textbook = shor_order_finding(a, modulus, Some(t)).unwrap();
    let c = (textbook.gates().len() - 1 - t - t * (t + 1) / 2 - t / 2) / t;
    let semi = shor_order_finding_semiclassical(a, modulus, Some(t)).unwrap();
    let mut start = 1;
    for j in 0..t {
        let k = t - 1 - j;
        let block = &textbook.gates()[1 + t + k * c..1 + t + (k + 1) * c];
        let moved: Vec<G> = block
            .iter()
            .map(|g| remap(g, |q| if q == k { 0 } else { q - t + 1 }))
            .collect();
        assert_eq!(semi.gates()[start], G::H(0));
        assert_eq!(
            &semi.gates()[start + 1..start + 1 + c],
            &moved[..],
            "round {j}"
        );
        start += 1 + c + j + 2 + usize::from(j < t - 1);
    }
    assert_eq!(start, semi.gates().len());
}

#[test]
fn rounds_validation_matches_textbook_template() {
    for (a, n, t, argument) in [
        (2, 2, None, "modulus"),
        (2, (1 << 24) + 1, None, "modulus"),
        (0, 15, None, "a"),
        (15, 15, None, "a"),
        (6, 15, None, "a"),
        (7, 15, Some(0), "rounds"),
        (7, 15, Some(9), "rounds"),
    ] {
        let textbook = shor_order_finding(a, n, t).unwrap_err().to_string();
        match shor_order_finding_semiclassical(a, n, t) {
            Err(CircuitError::InvalidTemplateArgument {
                template: "shor_order_finding_semiclassical",
                argument: got,
                ref reason,
            }) => {
                let reason: &str = reason;
                assert_eq!(got, argument);
                assert!(textbook.contains(reason), "{textbook} / {reason}");
            }
            other => panic!("({a}, {n}, {t:?}): {other:?}"),
        }
    }
    for rounds in [1, 8] {
        assert!(shor_order_finding_semiclassical(7, 15, Some(rounds)).is_ok());
    }
}

#[test]
#[ignore = "builds 3.7 million gates; run with --release -- --ignored"]
fn semiclassical_builds_the_largest_modulus() {
    let qc = shor_order_finding_semiclassical(2, 16_777_213, None).unwrap();
    assert_eq!((qc.num_qubits(), qc.gates().len()), (51, 3_716_712));
    let conditionals = qc
        .gates()
        .iter()
        .filter(|g| matches!(g, G::IfBit { .. }))
        .count();
    assert_eq!(conditionals, 1_175);
}

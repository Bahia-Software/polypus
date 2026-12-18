//! Each gate produces the expected amplitudes on basis states, including
//! phases. Conventions are Qiskit little-endian (qubit 0 = least-significant
//! bit of the amplitude index).

use polypus_circuit::GateInstruction as G;
use polypus_circuit::GateParam::Fixed;
use polypus_sim::{Statevector, C64};
use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_4, PI};

fn close(a: C64, b: C64) -> bool {
    (a - b).norm() < 1e-12
}

/// Build a state, apply one gate, return amplitudes.
fn after(n: usize, prep: &[G], gate: G) -> Vec<C64> {
    let mut sv = Statevector::new(n).unwrap();
    for g in prep {
        sv.apply(g).unwrap();
    }
    sv.apply(&gate).unwrap();
    sv.amplitudes().to_vec()
}

#[test]
fn hadamard_on_zero() {
    let a = after(1, &[], G::H(0));
    assert!(close(a[0], C64::new(FRAC_1_SQRT_2, 0.0)));
    assert!(close(a[1], C64::new(FRAC_1_SQRT_2, 0.0)));
}

#[test]
fn identity_leaves_every_amplitude_unchanged() {
    // A generic two-qubit state, so a mis-applied phase or swap would show.
    let prep = [
        G::H(0),
        G::Ry {
            qubit: 1,
            theta: Fixed(0.7),
        },
        G::Cx(0, 1),
        G::T(0),
    ];
    let mut before = Statevector::new(2).unwrap();
    for g in &prep {
        before.apply(g).unwrap();
    }
    for q in 0..2 {
        assert_eq!(after(2, &prep, G::Id(q)), before.amplitudes());
    }
}

#[test]
fn pauli_x_flips() {
    let a = after(1, &[], G::X(0));
    assert!(close(a[0], C64::new(0.0, 0.0)));
    assert!(close(a[1], C64::new(1.0, 0.0)));
}

#[test]
fn pauli_y_on_zero() {
    // Y|0> = i|1>
    let a = after(1, &[], G::Y(0));
    assert!(close(a[0], C64::new(0.0, 0.0)));
    assert!(close(a[1], C64::new(0.0, 1.0)));
}

#[test]
fn pauli_z_on_one() {
    // Z|1> = -|1>
    let a = after(1, &[G::X(0)], G::Z(0));
    assert!(close(a[1], C64::new(-1.0, 0.0)));
}

#[test]
fn s_gate_on_one() {
    // S|1> = i|1>
    let a = after(1, &[G::X(0)], G::S(0));
    assert!(close(a[1], C64::new(0.0, 1.0)));
}

#[test]
fn sdg_gate_on_one() {
    let a = after(1, &[G::X(0)], G::Sdg(0));
    assert!(close(a[1], C64::new(0.0, -1.0)));
}

#[test]
fn t_gate_on_one() {
    // T|1> = e^{iπ/4}|1>
    let a = after(1, &[G::X(0)], G::T(0));
    assert!(close(a[1], C64::from_polar(1.0, FRAC_PI_4)));
}

#[test]
fn tdg_gate_on_one() {
    let a = after(1, &[G::X(0)], G::Tdg(0));
    assert!(close(a[1], C64::from_polar(1.0, -FRAC_PI_4)));
}

#[test]
fn rz_applies_global_phase_pair() {
    // Rz(θ)|0> = e^{-iθ/2}|0>
    let theta = 0.7;
    let a = after(
        1,
        &[],
        G::Rz {
            qubit: 0,
            theta: Fixed(theta),
        },
    );
    assert!(close(a[0], C64::from_polar(1.0, -theta / 2.0)));
    assert!(close(a[1], C64::new(0.0, 0.0)));
}

#[test]
fn rx_pi_on_zero() {
    // Rx(π)|0> = -i|1>
    let a = after(
        1,
        &[],
        G::Rx {
            qubit: 0,
            theta: Fixed(PI),
        },
    );
    assert!(close(a[0], C64::new(0.0, 0.0)));
    assert!(close(a[1], C64::new(0.0, -1.0)));
}

#[test]
fn ry_pi_on_zero() {
    // Ry(π)|0> = |1>
    let a = after(
        1,
        &[],
        G::Ry {
            qubit: 0,
            theta: Fixed(PI),
        },
    );
    assert!(close(a[0], C64::new(0.0, 0.0)));
    assert!(close(a[1], C64::new(1.0, 0.0)));
}

#[test]
fn u_reproduces_x() {
    // U(π, 0, π) == X
    let a = after(
        1,
        &[],
        G::U {
            qubit: 0,
            theta: Fixed(PI),
            phi: Fixed(0.0),
            lam: Fixed(PI),
        },
    );
    assert!(close(a[0], C64::new(0.0, 0.0)));
    assert!(close(a[1], C64::new(1.0, 0.0)));
}

#[test]
fn u_reproduces_hadamard() {
    // U(π/2, 0, π) == H
    let a = after(
        1,
        &[],
        G::U {
            qubit: 0,
            theta: Fixed(std::f64::consts::FRAC_PI_2),
            phi: Fixed(0.0),
            lam: Fixed(PI),
        },
    );
    assert!(close(a[0], C64::new(FRAC_1_SQRT_2, 0.0)));
    assert!(close(a[1], C64::new(FRAC_1_SQRT_2, 0.0)));
}

#[test]
fn cx_flips_target_when_control_set() {
    // |00> --X(0)--> |01_idx1> --CX(0,1)--> q1 flips -> index 3
    let a = after(2, &[G::X(0)], G::Cx(0, 1));
    assert!(close(a[3], C64::new(1.0, 0.0)));
    for (i, amp) in a.iter().enumerate() {
        if i != 3 {
            assert!(close(*amp, C64::new(0.0, 0.0)));
        }
    }
}

#[test]
fn cx_leaves_target_when_control_clear() {
    // control q0 = 0 -> no flip; state stays |0...>
    let a = after(2, &[], G::Cx(0, 1));
    assert!(close(a[0], C64::new(1.0, 0.0)));
}

#[test]
fn swap_exchanges_the_two_qubits() {
    // |00> --X(0)--> |q1=0,q0=1> (index 1) --SWAP(0,1)--> |q1=1,q0=0> (index 2)
    let a = after(2, &[G::X(0)], G::Swap(0, 1));
    assert!(close(a[2], C64::new(1.0, 0.0)));
    for (i, amp) in a.iter().enumerate() {
        if i != 2 {
            assert!(close(*amp, C64::new(0.0, 0.0)));
        }
    }
}

#[test]
fn swap_is_symmetric_in_its_qubits() {
    // Same result regardless of argument order.
    let a = after(2, &[G::X(0)], G::Swap(0, 1));
    let b = after(2, &[G::X(0)], G::Swap(1, 0));
    assert!(a.iter().zip(&b).all(|(x, y)| close(*x, *y)));
}

#[test]
fn cz_phases_eleven() {
    // |11> -> -|11>
    let a = after(2, &[G::X(0), G::X(1)], G::Cz(0, 1));
    assert!(close(a[3], C64::new(-1.0, 0.0)));
}

#[test]
fn rzz_on_zero_zero_phase() {
    // Rzz(θ)|00> = e^{-iθ/2}|00> (bits equal)
    let theta = 0.9;
    let a = after(
        2,
        &[],
        G::Rzz {
            q0: 0,
            q1: 1,
            theta: Fixed(theta),
        },
    );
    assert!(close(a[0], C64::from_polar(1.0, -theta / 2.0)));
}

#[test]
fn rzz_on_zero_one_phase() {
    // |01> (q0=1, q1=0): bits differ -> e^{+iθ/2}
    let theta = 0.9;
    let a = after(
        2,
        &[G::X(0)],
        G::Rzz {
            q0: 0,
            q1: 1,
            theta: Fixed(theta),
        },
    );
    assert!(close(a[1], C64::from_polar(1.0, theta / 2.0)));
}

#[test]
fn rxx_on_zero_zero() {
    // Rxx(θ)|00> = cos(θ/2)|00> - i sin(θ/2)|11>
    let theta = 1.1;
    let a = after(
        2,
        &[],
        G::Rxx {
            q0: 0,
            q1: 1,
            theta: Fixed(theta),
        },
    );
    assert!(close(a[0], C64::new((theta / 2.0).cos(), 0.0)));
    assert!(close(a[3], C64::new(0.0, -(theta / 2.0).sin())));
}

#[test]
fn unbound_parameter_is_rejected() {
    use polypus_circuit::GateParam::Param;
    let mut sv = Statevector::new(1).unwrap();
    let err = sv
        .apply(&G::Rx {
            qubit: 0,
            theta: Param(0),
        })
        .unwrap_err();
    assert_eq!(err, polypus_sim::SimError::UnboundParameter { index: 0 });
}

/// An angle that is still an expression of free parameters (only possible in
/// a hand-assembled circuit) is rejected like an unbound parameter, on the
/// single-gate path and on the fused diagonal-run path alike; once bound it is
/// the fixed angle it evaluates to.
#[test]
fn unbound_expression_is_rejected() {
    use polypus_circuit::{ConcreteCircuit, ParamExpr, ParameterizedCircuit};
    use polypus_sim::{SimError, Simulator, StatevectorSimulator};

    let mut pc = ParameterizedCircuit::new(1);
    let angle = pc.add_expr(2.0 * ParamExpr::param(0)).unwrap();

    let mut sv = Statevector::new(1).unwrap();
    assert_eq!(
        sv.apply(&G::Rx {
            qubit: 0,
            theta: angle
        }),
        Err(SimError::UnboundExpression)
    );
    let hand_assembled = ConcreteCircuit::new_unchecked(
        1,
        vec![
            G::Rz {
                qubit: 0,
                theta: Fixed(0.1),
            },
            G::Rz {
                qubit: 0,
                theta: angle,
            },
        ],
    );
    assert_eq!(
        StatevectorSimulator::new().run(&hand_assembled),
        Err(SimError::UnboundExpression)
    );

    let bound = pc.rx(0, angle).assign_parameters(&[0.35]).unwrap();
    let fixed = ParameterizedCircuit::new(1)
        .rx(0, 0.7)
        .assign_parameters(&[])
        .unwrap();
    let sim = StatevectorSimulator::new();
    assert_eq!(sim.run(&bound).unwrap(), sim.run(&fixed).unwrap());
}

#[test]
fn non_finite_angle_is_rejected() {
    let mut sv = Statevector::new(1).unwrap();
    let err = sv
        .apply(&G::Rx {
            qubit: 0,
            theta: Fixed(f64::NAN),
        })
        .unwrap_err();
    assert_eq!(err, polypus_sim::SimError::NonFiniteAmplitude);
}

// ── Tier-1 qelib1.inc gates: full unitaries against independent references ──
//
// Each gate's unitary is read off the simulator column by column and compared,
// entry by entry and including phases, with a reference matrix built here from
// the gate's definition (Qiskit conventions, little-endian basis). Operands are
// deliberately not ascending, so a swapped control/target is caught.

/// A `2^n × 2^n` matrix stored column by column: `m[col][row]`, where column
/// `col` is the image of the basis state `|col⟩`.
type Matrix = Vec<Vec<C64>>;

/// The unitary the simulator realises for `gate`.
fn unitary_of(n: usize, gate: &G) -> Matrix {
    (0..1usize << n)
        .map(|col| {
            let prep: Vec<G> = (0..n).filter(|q| (col >> q) & 1 == 1).map(G::X).collect();
            after(n, &prep, gate.clone())
        })
        .collect()
}

/// A reference matrix whose column `col` is `column(col)`, a list of
/// `(row, amplitude)` entries (all other rows zero).
fn reference(n: usize, column: impl Fn(usize) -> Vec<(usize, C64)>) -> Matrix {
    let dim = 1usize << n;
    (0..dim)
        .map(|col| {
            let mut out = vec![C64::new(0.0, 0.0); dim];
            for (row, amp) in column(col) {
                out[row] = amp;
            }
            out
        })
        .collect()
}

/// Reference: apply the 2×2 `u` to `target` iff every qubit in `controls` is 1.
fn controlled_reference(n: usize, controls: &[usize], target: usize, u: [[C64; 2]; 2]) -> Matrix {
    reference(n, |col| {
        if controls.iter().any(|c| (col >> c) & 1 == 0) {
            return vec![(col, C64::new(1.0, 0.0))];
        }
        let bit = (col >> target) & 1;
        u.iter()
            .enumerate()
            .map(|(out_bit, u_row)| ((col & !(1 << target)) | (out_bit << target), u_row[bit]))
            .collect()
    })
}

/// Reference: exchange qubits `a` and `b` iff `control` is 1.
fn cswap_reference(n: usize, control: usize, a: usize, b: usize) -> Matrix {
    reference(n, |col| {
        let row = if (col >> control) & 1 == 1 && (col >> a) & 1 != (col >> b) & 1 {
            col ^ (1 << a) ^ (1 << b)
        } else {
            col
        };
        vec![(row, C64::new(1.0, 0.0))]
    })
}

/// Reference: a single-qubit `u` on `target` of an `n`-qubit register.
fn one_qubit_reference(n: usize, target: usize, u: [[C64; 2]; 2]) -> Matrix {
    controlled_reference(n, &[], target, u)
}

fn assert_matrix_eq(actual: &Matrix, expected: &Matrix, what: &str) {
    for (col, (ca, ce)) in actual.iter().zip(expected).enumerate() {
        for (row, (a, e)) in ca.iter().zip(ce).enumerate() {
            assert!(
                close(*a, *e),
                "{what}: entry [{row}][{col}] is {a}, expected {e}"
            );
        }
    }
}

fn c(re: f64, im: f64) -> C64 {
    C64::new(re, im)
}

/// Qiskit's `U(θ, φ, λ)`.
fn u_matrix(theta: f64, phi: f64, lam: f64) -> [[C64; 2]; 2] {
    let (co, si) = ((theta / 2.0).cos(), (theta / 2.0).sin());
    [
        [c(co, 0.0), -C64::from_polar(si, lam)],
        [C64::from_polar(si, phi), C64::from_polar(co, phi + lam)],
    ]
}

#[test]
fn sx_and_sxdg_match_their_matrices_and_compose_to_x() {
    let sx = [[c(0.5, 0.5), c(0.5, -0.5)], [c(0.5, -0.5), c(0.5, 0.5)]];
    let sxdg = [[c(0.5, -0.5), c(0.5, 0.5)], [c(0.5, 0.5), c(0.5, -0.5)]];
    assert_matrix_eq(
        &unitary_of(2, &G::Sx(1)),
        &one_qubit_reference(2, 1, sx),
        "sx",
    );
    assert_matrix_eq(
        &unitary_of(2, &G::Sxdg(0)),
        &one_qubit_reference(2, 0, sxdg),
        "sxdg",
    );
    // sx · sx = x (exactly, no phase).
    let mut sv = Statevector::new(1).unwrap();
    sv.apply(&G::Sx(0)).unwrap();
    sv.apply(&G::Sx(0)).unwrap();
    assert!(close(sv.amplitudes()[0], c(0.0, 0.0)));
    assert!(close(sv.amplitudes()[1], c(1.0, 0.0)));
}

#[test]
fn controlled_single_qubit_gates_match_their_references() {
    let s = FRAC_1_SQRT_2;
    let y = [[c(0.0, 0.0), c(0.0, -1.0)], [c(0.0, 1.0), c(0.0, 0.0)]];
    let h = [[c(s, 0.0), c(s, 0.0)], [c(s, 0.0), c(-s, 0.0)]];
    let sx = [[c(0.5, 0.5), c(0.5, -0.5)], [c(0.5, -0.5), c(0.5, 0.5)]];
    for (control, target) in [(2, 0), (0, 2), (1, 0)] {
        assert_matrix_eq(
            &unitary_of(3, &G::Cy(control, target)),
            &controlled_reference(3, &[control], target, y),
            "cy",
        );
        assert_matrix_eq(
            &unitary_of(3, &G::Ch(control, target)),
            &controlled_reference(3, &[control], target, h),
            "ch",
        );
        assert_matrix_eq(
            &unitary_of(3, &G::Csx(control, target)),
            &controlled_reference(3, &[control], target, sx),
            "csx",
        );
    }
}

#[test]
fn controlled_rotations_match_their_references() {
    for &theta in &[0.3, -1.7, PI] {
        let (co, si) = ((theta / 2.0).cos(), (theta / 2.0).sin());
        let rx = [[c(co, 0.0), c(0.0, -si)], [c(0.0, -si), c(co, 0.0)]];
        let ry = [[c(co, 0.0), c(-si, 0.0)], [c(si, 0.0), c(co, 0.0)]];
        let rz = [
            [C64::from_polar(1.0, -theta / 2.0), c(0.0, 0.0)],
            [c(0.0, 0.0), C64::from_polar(1.0, theta / 2.0)],
        ];
        let (control, target) = (2, 1);
        let t = Fixed(theta);
        assert_matrix_eq(
            &unitary_of(
                3,
                &G::Crx {
                    control,
                    target,
                    theta: t,
                },
            ),
            &controlled_reference(3, &[control], target, rx),
            "crx",
        );
        assert_matrix_eq(
            &unitary_of(
                3,
                &G::Cry {
                    control,
                    target,
                    theta: t,
                },
            ),
            &controlled_reference(3, &[control], target, ry),
            "cry",
        );
        assert_matrix_eq(
            &unitary_of(
                3,
                &G::Crz {
                    control,
                    target,
                    theta: t,
                },
            ),
            &controlled_reference(3, &[control], target, rz),
            "crz",
        );
    }
}

#[test]
fn cu1_is_exactly_cp() {
    for &theta in &[0.3, -2.1, FRAC_PI_4] {
        let cu1 = unitary_of(
            3,
            &G::Cu1 {
                q0: 2,
                q1: 0,
                theta: Fixed(theta),
            },
        );
        let cp = unitary_of(
            3,
            &G::Cp {
                q0: 2,
                q1: 0,
                theta: Fixed(theta),
            },
        );
        assert_matrix_eq(&cu1, &cp, "cu1 vs cp");
        let phase = [
            [c(1.0, 0.0), c(0.0, 0.0)],
            [c(0.0, 0.0), C64::from_polar(1.0, theta)],
        ];
        assert_matrix_eq(&cu1, &controlled_reference(3, &[2], 0, phase), "cu1");
    }
}

#[test]
fn cu3_and_cu_match_their_references_including_gamma() {
    for &(th, ph, la, ga) in &[(0.1, 0.2, 0.3, 0.4), (1.3, -0.7, 2.2, -1.1)] {
        let u = u_matrix(th, ph, la);
        let (control, target) = (0, 2);
        assert_matrix_eq(
            &unitary_of(
                3,
                &G::Cu3 {
                    control,
                    target,
                    theta: Fixed(th),
                    phi: Fixed(ph),
                    lam: Fixed(la),
                },
            ),
            &controlled_reference(3, &[control], target, u),
            "cu3",
        );
        // `cu` multiplies the controlled branch by e^{iγ}: a relative phase.
        let g = C64::from_polar(1.0, ga);
        let gu = u.map(|row| row.map(|e| e * g));
        assert_matrix_eq(
            &unitary_of(
                3,
                &G::Cu {
                    control,
                    target,
                    theta: Fixed(th),
                    phi: Fixed(ph),
                    lam: Fixed(la),
                    gamma: Fixed(ga),
                },
            ),
            &controlled_reference(3, &[control], target, gu),
            "cu",
        );
    }
}

#[test]
fn ccx_and_cswap_are_exact_permutations() {
    let x = [[c(0.0, 0.0), c(1.0, 0.0)], [c(1.0, 0.0), c(0.0, 0.0)]];
    for (a, b, t) in [(0, 1, 2), (2, 0, 1), (1, 2, 0)] {
        assert_matrix_eq(
            &unitary_of(3, &G::Ccx(a, b, t)),
            &controlled_reference(3, &[a, b], t, x),
            "ccx",
        );
        assert_matrix_eq(
            &unitary_of(3, &G::Cswap(a, b, t)),
            &cswap_reference(3, a, b, t),
            "cswap",
        );
    }
    // On a 4-qubit register, the untouched qubit stays untouched.
    assert_matrix_eq(
        &unitary_of(4, &G::Ccx(3, 1, 2)),
        &controlled_reference(4, &[3, 1], 2, x),
        "ccx on 4 qubits",
    );
}

#[test]
fn qelib1_gates_reject_unbound_and_non_finite_angles() {
    use polypus_circuit::GateParam::Param;
    let mut sv = Statevector::new(2).unwrap();
    assert_eq!(
        sv.apply(&G::Cu {
            control: 0,
            target: 1,
            theta: Fixed(0.1),
            phi: Fixed(0.2),
            lam: Fixed(0.3),
            gamma: Param(4),
        }),
        Err(polypus_sim::SimError::UnboundParameter { index: 4 })
    );
    assert_eq!(
        sv.apply(&G::Crz {
            control: 1,
            target: 0,
            theta: Fixed(f64::INFINITY),
        }),
        Err(polypus_sim::SimError::NonFiniteAmplitude)
    );
    // Nothing was applied: the state is still |00>.
    assert!(close(sv.amplitudes()[0], c(1.0, 0.0)));
}

// ── The multi-qubit qelib1.inc gates (rccx, rc3x, c3x, c3sqrtx, c4x, u0) ────

#[test]
fn multi_controlled_gates_match_their_references() {
    let x = [[c(0.0, 0.0), c(1.0, 0.0)], [c(1.0, 0.0), c(0.0, 0.0)]];
    let sx = [[c(0.5, 0.5), c(0.5, -0.5)], [c(0.5, -0.5), c(0.5, 0.5)]];
    for (a, b, cc, t) in [(0, 1, 2, 3), (3, 1, 0, 2), (2, 3, 1, 0)] {
        assert_matrix_eq(
            &unitary_of(4, &G::C3x(a, b, cc, t)),
            &controlled_reference(4, &[a, b, cc], t, x),
            "c3x",
        );
        assert_matrix_eq(
            &unitary_of(4, &G::C3sqrtx(a, b, cc, t)),
            &controlled_reference(4, &[a, b, cc], t, sx),
            "c3sqrtx",
        );
    }
    for (a, b, cc, d, t) in [(0, 1, 2, 3, 4), (4, 2, 0, 3, 1)] {
        assert_matrix_eq(
            &unitary_of(5, &G::C4x(a, b, cc, d, t)),
            &controlled_reference(5, &[a, b, cc, d], t, x),
            "c4x",
        );
    }
}

/// `rccx` is a Toffoli up to relative phases — Qiskit's `RCCXGate` matrix:
/// with controls `a`, `b` and target `c` (little-endian `a + 2b + 4c`),
/// |a b c⟩ = |1 1 0⟩ ↦ i|1 1 1⟩, |1 1 1⟩ ↦ −i|1 1 0⟩, |1 0 1⟩ ↦ −|1 0 1⟩, and
/// every other basis state is fixed.
#[test]
fn rccx_matches_qiskits_matrix_including_relative_phases() {
    for (a, b, t) in [(0, 1, 2), (2, 0, 1), (1, 2, 0)] {
        let reference = reference(3, |col| {
            let bit = |q: usize| (col >> q) & 1;
            match (bit(a), bit(b), bit(t)) {
                (1, 1, 0) => vec![(col | 1 << t, c(0.0, 1.0))],
                (1, 1, 1) => vec![(col & !(1 << t), c(0.0, -1.0))],
                (1, 0, 1) => vec![(col, c(-1.0, 0.0))],
                _ => vec![(col, c(1.0, 0.0))],
            }
        });
        assert_matrix_eq(&unitary_of(3, &G::Rccx(a, b, t)), &reference, "rccx");
    }
}

/// `rc3x` acts as a 3-controlled X on the |c0 c1 c2⟩ = |111⟩ subspace up to
/// relative phases: every basis state keeps its probability pattern of
/// `c3x` (unit modulus on the same entries). Its exact phases are checked
/// against Qiskit's `RC3XGate` in the Python equivalence tests.
#[test]
fn rc3x_has_the_permutation_structure_of_c3x() {
    let rc3x = unitary_of(4, &G::Rc3x(2, 0, 3, 1));
    let c3x = unitary_of(4, &G::C3x(2, 0, 3, 1));
    for (col_r, col_c) in rc3x.iter().zip(&c3x) {
        for (r, x) in col_r.iter().zip(col_c) {
            assert!((r.norm() - x.norm()).abs() < 1e-12);
        }
    }
}

/// The spellings of the generic single-qubit gate: `p`/`u1` are the phase
/// gate, `u2(φ,λ)` is `u3(π/2,φ,λ)`, and `u` is `u3` — each exactly.
#[test]
fn single_qubit_spellings_match_their_matrices() {
    let (th, ph, la) = (0.7, -1.3, 2.1);
    let phase = [
        [c(1.0, 0.0), c(0.0, 0.0)],
        [c(0.0, 0.0), C64::from_polar(1.0, la)],
    ];
    for gate in [
        G::P {
            qubit: 1,
            lam: Fixed(la),
        },
        G::U1 {
            qubit: 1,
            lam: Fixed(la),
        },
    ] {
        assert_matrix_eq(
            &unitary_of(2, &gate),
            &one_qubit_reference(2, 1, phase),
            "p/u1",
        );
    }
    assert_matrix_eq(
        &unitary_of(
            2,
            &G::U2 {
                qubit: 0,
                phi: Fixed(ph),
                lam: Fixed(la),
            },
        ),
        &one_qubit_reference(2, 0, u_matrix(std::f64::consts::FRAC_PI_2, ph, la)),
        "u2",
    );
    assert_matrix_eq(
        &unitary_of(
            2,
            &G::UGate {
                qubit: 1,
                theta: Fixed(th),
                phi: Fixed(ph),
                lam: Fixed(la),
            },
        ),
        &one_qubit_reference(2, 1, u_matrix(th, ph, la)),
        "u",
    );
}

#[test]
fn u0_is_the_identity() {
    let prep = [G::H(0), G::Cx(0, 1), G::T(1)];
    let mut before = Statevector::new(2).unwrap();
    for g in &prep {
        before.apply(g).unwrap();
    }
    let after_u0 = after(
        2,
        &prep,
        G::U0 {
            qubit: 1,
            gamma: Fixed(3.0),
        },
    );
    assert_eq!(after_u0, before.amplitudes());
}

/// `GateInstruction` is `#[non_exhaustive]`, so `Statevector::apply` ends in a
/// wildcard arm returning `UnsupportedInstruction`. This keeps the old
/// compile-time guarantee as a test: the list below must name every kind
/// (`kind_index` is an exhaustive match inside `polypus-circuit`), and the
/// simulator must apply every one of them.
#[test]
fn every_instruction_is_supported() {
    let declared = polypus_circuit::ParameterizedCircuit::from_qasm2(
        "OPENQASM 2.0;\ninclude \"qelib1.inc\";\n\
         gate g(t) a,b { rz(t) a; cx a,b; }\nqreg q[2];\ng(0.3) q[1],q[0];\n",
    )
    .unwrap()
    .gates()[0]
        .clone();
    let circuit = polypus_circuit::ParameterizedCircuit::new(5)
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
        .ry(1, 0.5)
        .rz(2, -1.5)
        .u(0, 0.1, 0.2, 0.3)
        .cx(0, 1)
        .cz(1, 2)
        .swap(0, 2)
        .rzz(0, 2, 0.4)
        .rxx(1, 2, 2.0)
        .cp(0, 1, 0.75)
        .sx(1)
        .sxdg(2)
        .cy(2, 0)
        .ch(1, 2)
        .csx(0, 2)
        .ccx(2, 0, 1)
        .cswap(1, 2, 0)
        .crx(1, 0, 0.6)
        .cry(2, 1, -0.6)
        .crz(0, 2, 1.1)
        .cu1(2, 1, 0.8)
        .cu3(1, 0, 0.2, -0.4, 0.9)
        .cu(0, 2, 0.3, 0.1, -0.1, 0.9)
        .u0(3, 0.7)
        .rccx(4, 0, 2)
        .rc3x(3, 1, 4, 0)
        .c3x(2, 4, 0, 3)
        .c3sqrtx(4, 3, 1, 2)
        .c4x(1, 4, 0, 3, 2)
        .p(4, 0.2)
        .u1(3, 0.45)
        .u2(2, -0.2, 0.6)
        .push(G::UGate {
            qubit: 1,
            theta: Fixed(0.1),
            phi: Fixed(0.2),
            lam: Fixed(-0.7),
        })
        .push(declared)
        .barrier()
        .measure(0, 0)
        .measure_all();
    let concrete = circuit.assign_parameters(&[]).unwrap();

    let mut seen = [false; G::KINDS];
    for gate in concrete.gates() {
        seen[gate.kind_index()] = true;
        let mut sv = Statevector::new(5).unwrap();
        assert_eq!(sv.apply(gate), Ok(()), "{gate:?}");
    }
    // The dynamic kinds have no single-statevector meaning: a typed error,
    // never a no-op (ADR 0011).
    for gate in [
        G::Reset(0),
        G::IfBit {
            cbit: 0,
            gate: Box::new(G::X(0)),
        },
    ] {
        seen[gate.kind_index()] = true;
        let mut sv = Statevector::new(5).unwrap();
        assert!(
            matches!(
                sv.apply(&gate),
                Err(polypus_sim::SimError::UnsupportedInstruction { .. })
            ),
            "{gate:?}"
        );
    }
    let missing: Vec<usize> = (0..G::KINDS).filter(|&k| !seen[k]).collect();
    assert!(
        missing.is_empty(),
        "instruction kinds not exercised: {missing:?}"
    );
}

// ── #425: the multi-controlled kernels equal the lowering they replace ──────

/// A pseudo-random normalised state of `n` qubits: two layers of `u` with
/// random angles on every qubit, entangled by a ring of `cx` (the simulator
/// has no constructor from amplitudes).
fn random_state(n: usize, seed: u64) -> Statevector {
    let mut rng = polypus_sim::SplitMix64::new(seed);
    let mut angle = || Fixed((2.0 * rng.next_f64() - 1.0) * PI);
    let mut sv = Statevector::new(n).unwrap();
    for _ in 0..2 {
        for q in 0..n {
            let gate = G::U {
                qubit: q,
                theta: angle(),
                phi: angle(),
                lam: angle(),
            };
            sv.apply(&gate).unwrap();
        }
        for q in 0..n {
            sv.apply(&G::Cx(q, (q + 1) % n)).unwrap();
        }
    }
    sv
}

/// Apply `gate` and, separately, `equivalent` part by part to the same
/// random state, and require every amplitude to agree to 1e-12.
fn assert_same_action(n: usize, gate: &G, equivalent: &[G]) {
    for seed in [3, 41] {
        let mut by_gate = random_state(n, seed);
        let mut by_parts = by_gate.clone();
        by_gate.apply(gate).unwrap();
        for part in equivalent {
            by_parts.apply(part).unwrap();
        }
        for (k, (a, b)) in by_gate
            .amplitudes()
            .iter()
            .zip(by_parts.amplitudes())
            .enumerate()
        {
            assert!(
                close(*a, *b),
                "{gate:?}, seed {seed}: amplitude {k} is {a}, expected {b}"
            );
        }
    }
}

/// The gates #425 moved from their `qelib1.inc` lowering to a kernel of their
/// own act as that lowering does, to rounding, wherever their operands sit
/// (a regression guard of the dispatch: on `main` `apply` *is* the lowering).
#[test]
fn multi_controlled_kernels_match_their_lowering() {
    let n = 6;
    let gates = [
        G::Ccx(0, 1, 2),
        G::Ccx(5, 0, 3),
        G::Ccx(2, 4, 0),
        G::Cswap(0, 1, 2),
        G::Cswap(4, 5, 0),
        G::Cswap(1, 0, 5),
        G::C3x(0, 1, 2, 3),
        G::C3x(5, 3, 0, 1),
        G::C3x(1, 4, 2, 5),
        G::C3sqrtx(0, 1, 2, 3),
        G::C3sqrtx(5, 0, 3, 2),
        G::C3sqrtx(2, 3, 4, 0),
        G::C4x(0, 1, 2, 3, 4),
        G::C4x(5, 1, 3, 0, 2),
        G::C4x(2, 4, 5, 1, 0),
    ];
    for gate in &gates {
        let lowering = gate.lowering().expect("a qelib1.inc gate has a lowering");
        assert_same_action(n, gate, &lowering);
    }
}

/// `x`, `cx` and `swap` (now exchanged by the multi-controlled walk) act as
/// the generic 2×2 / controlled 2×2 kernels do with their matrices:
/// `u(π, 0, π)` is X, and `cu(π, 0, π, 0)` is a controlled X.
#[test]
fn x_cx_and_swap_match_their_generic_matrices() {
    let n = 6;
    let generic_x = |qubit| G::U {
        qubit,
        theta: Fixed(PI),
        phi: Fixed(0.0),
        lam: Fixed(PI),
    };
    let generic_cx = |c, t| G::Cu {
        control: c,
        target: t,
        theta: Fixed(PI),
        phi: Fixed(0.0),
        lam: Fixed(PI),
        gamma: Fixed(0.0),
    };
    for q in [0, 3, 5] {
        assert_same_action(n, &G::X(q), &[generic_x(q)]);
    }
    for (c, t) in [(0, 1), (5, 0), (2, 4)] {
        assert_same_action(n, &G::Cx(c, t), &[generic_cx(c, t)]);
    }
    for (a, b) in [(0, 1), (5, 0), (2, 4)] {
        let three = [generic_cx(a, b), generic_cx(b, a), generic_cx(a, b)];
        assert_same_action(n, &G::Swap(a, b), &three);
    }
}

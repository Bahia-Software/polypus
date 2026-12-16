//! Simulator-side enforcement of the `polypus-circuit` contracts
//! (see `docs/CONTRACTS.md`):
//!
//! - **C-2 · Gate vocabulary symmetry (QIR half).** Each non-trivial QIR
//!   decomposition must realise the *same unitary* as the native gate up to a
//!   global phase, with the native simulator as the reference. The older
//!   decompositions (`swap`, `rzz`, `rxx`, `cp`, `u3`) are mirrored by hand
//!   below; `c2_every_gate_emitted_qir_matches_the_native_gate` covers the
//!   whole vocabulary by parsing the QIR `to_qir` actually emits.
//! - **C-4 · Terminal measurement placement (simulator half).** The simulator
//!   rejects a circuit that operates on an already-measured qubit rather than
//!   silently treating the measurement as a no-op.
//! - **C-3 · Last measurement wins.** When several measurements write the same
//!   classical bit, the counts report the value of the last one in program
//!   order (OpenQASM 2.0 register semantics, as Qiskit/Aer do) — each write
//!   overwrites the bit, it is never OR-ed into it.

use polypus_circuit::{ConcreteCircuit, GateInstruction as G, GateParam::Fixed};
use polypus_sim::{SimError, Simulator, Statevector, StatevectorSimulator, C64};
use std::collections::HashMap;
use std::f64::consts::{FRAC_PI_3, PI};

// ─────────────────── C-2 · QIR-vs-simulator equivalence ───────────────────

/// Column `k` of the unitary realised by `gates` on `n` qubits: prepare the
/// basis state |k> (via `x` gates), evolve, read the amplitudes.
fn column(n: usize, k: usize, gates: &[G]) -> Vec<C64> {
    let mut sv = Statevector::new(n).unwrap();
    for q in 0..n {
        if (k >> q) & 1 == 1 {
            sv.apply(&G::X(q)).unwrap();
        }
    }
    for g in gates {
        sv.apply(g).unwrap();
    }
    sv.amplitudes().to_vec()
}

/// Assert two gate sequences realise the same `n`-qubit unitary up to one
/// global phase (tolerance 1e-12). The native gate is the reference (C-2).
fn assert_equiv_up_to_global_phase(n: usize, native: &[G], decomposed: &[G]) {
    let dim = 1usize << n;
    let mut u_native = Vec::with_capacity(dim * dim);
    let mut u_decomp = Vec::with_capacity(dim * dim);
    for k in 0..dim {
        u_native.extend(column(n, k, native));
        u_decomp.extend(column(n, k, decomposed));
    }
    // Pin the global phase from the first sizeable native amplitude.
    let i = u_native
        .iter()
        .position(|z| z.norm() > 1e-9)
        .expect("native unitary is entirely zero");
    let phase = u_decomp[i] / u_native[i];
    assert!(
        (phase.norm() - 1.0).abs() < 1e-9,
        "phase factor is not unit-modulus ({})",
        phase.norm()
    );
    for (a, b) in u_native.iter().zip(&u_decomp) {
        assert!(
            (b - a * phase).norm() < 1e-12,
            "decomposition differs from the native gate by more than a global phase"
        );
    }
}

const ANGLES: [f64; 5] = [0.3, 0.7, 1.25, -2.0, FRAC_PI_3];

#[test]
fn c2_qir_swap_decomposition_matches_native() {
    // swap a,b = cnot a,b; cnot b,a; cnot a,b (no swap intrinsic in QIR base).
    let native = [G::Swap(0, 1)];
    let decomp = [G::Cx(0, 1), G::Cx(1, 0), G::Cx(0, 1)];
    assert_equiv_up_to_global_phase(2, &native, &decomp);
}

#[test]
fn c2_qir_rzz_decomposition_matches_native() {
    // rzz(θ) = cnot · rz(θ) · cnot
    for &t in &ANGLES {
        let native = [G::Rzz {
            q0: 0,
            q1: 1,
            theta: Fixed(t),
        }];
        let decomp = [
            G::Cx(0, 1),
            G::Rz {
                qubit: 1,
                theta: Fixed(t),
            },
            G::Cx(0, 1),
        ];
        assert_equiv_up_to_global_phase(2, &native, &decomp);
    }
}

#[test]
fn c2_qir_rxx_decomposition_matches_native() {
    // rxx(θ) = (h⊗h) · cnot · rz(θ) · cnot · (h⊗h)
    for &t in &ANGLES {
        let native = [G::Rxx {
            q0: 0,
            q1: 1,
            theta: Fixed(t),
        }];
        let decomp = [
            G::H(0),
            G::H(1),
            G::Cx(0, 1),
            G::Rz {
                qubit: 1,
                theta: Fixed(t),
            },
            G::Cx(0, 1),
            G::H(0),
            G::H(1),
        ];
        assert_equiv_up_to_global_phase(2, &native, &decomp);
    }
}

#[test]
fn c2_qir_cp_decomposition_matches_native() {
    // cp(θ) = rz(θ/2) q0; cnot; rz(−θ/2) q1; cnot; rz(θ/2) q1
    // (audit item C3: the old `cz; rz; cz` collapsed to rz(θ) and was wrong).
    for &t in &ANGLES {
        let native = [G::Cp {
            q0: 0,
            q1: 1,
            theta: Fixed(t),
        }];
        let decomp = [
            G::Rz {
                qubit: 0,
                theta: Fixed(t / 2.0),
            },
            G::Cx(0, 1),
            G::Rz {
                qubit: 1,
                theta: Fixed(-t / 2.0),
            },
            G::Cx(0, 1),
            G::Rz {
                qubit: 1,
                theta: Fixed(t / 2.0),
            },
        ];
        assert_equiv_up_to_global_phase(2, &native, &decomp);
    }
}

#[test]
fn c2_qir_u3_decomposition_matches_native() {
    // u3(θ,φ,λ) applied left-to-right is rz(λ), ry(θ), rz(φ).
    for &(th, ph, la) in &[(0.1, 0.2, 0.3), (1.0, -0.5, 2.0), (PI / 2.0, 0.0, PI)] {
        let native = [G::U {
            qubit: 0,
            theta: Fixed(th),
            phi: Fixed(ph),
            lam: Fixed(la),
        }];
        let decomp = [
            G::Rz {
                qubit: 0,
                theta: Fixed(la),
            },
            G::Ry {
                qubit: 0,
                theta: Fixed(th),
            },
            G::Rz {
                qubit: 0,
                theta: Fixed(ph),
            },
        ];
        assert_equiv_up_to_global_phase(1, &native, &decomp);
    }
}

// ─────────────────────── C-4 · terminal measurement ───────────────────────

#[test]
fn c4_simulator_rejects_gate_after_measure() {
    let cc = ConcreteCircuit::new_unchecked(1, vec![G::Measure { qubit: 0, cbit: 0 }, G::X(0)]);
    let err = StatevectorSimulator::new().run(&cc).unwrap_err();
    assert_eq!(err, SimError::GateAfterMeasure { qubit: 0 });
}

#[test]
fn c4_simulator_accepts_terminal_measurement() {
    let cc = ConcreteCircuit::new(2, vec![G::H(0), G::Cx(0, 1), G::MeasureAll]);
    let sv = StatevectorSimulator::new().run(&cc).unwrap();
    assert!((sv.norm() - 1.0).abs() < 1e-12);
}

#[test]
fn c4_simulator_rejects_three_qubit_gate_on_measured_operand() {
    let cc =
        ConcreteCircuit::new_unchecked(3, vec![G::Measure { qubit: 1, cbit: 0 }, G::Ccx(0, 1, 2)]);
    let err = StatevectorSimulator::new().run(&cc).unwrap_err();
    assert_eq!(err, SimError::GateAfterMeasure { qubit: 1 });
}

// ─────────────────────── C-3 · last measurement wins ───────────────────────

const SHOTS: usize = 200;

/// Counts of `gates` on `num_qubits` qubits, keyed by classical register.
fn sample(num_qubits: usize, gates: Vec<G>, seed: u64) -> HashMap<usize, u64> {
    let cc = ConcreteCircuit::new(num_qubits, gates);
    StatevectorSimulator::new()
        .run_and_sample(&cc, SHOTS, seed)
        .unwrap()
}

/// The issue #205 evidence circuit: `q[0]` is 1, `q[1]` is 0, and both are
/// measured into `c[0]` — the second measurement must overwrite the first
/// (Aer reports `{'0': shots}`; OR-ing the writes reported `{'1': shots}`).
#[test]
fn c3_repeated_measure_into_one_cbit_matches_the_evidence_circuit() {
    let src = "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[2];\ncreg c[1];\n\
               x q[0];\nmeasure q[0] -> c[0];\nmeasure q[1] -> c[0];\n";
    let cc = polypus_circuit::ParameterizedCircuit::from_qasm2(src)
        .unwrap()
        .assign_parameters(&[])
        .unwrap();
    let counts = StatevectorSimulator::new()
        .run_and_sample(&cc, SHOTS, 7)
        .unwrap();
    assert_eq!(counts, HashMap::from([(0, SHOTS as u64)]));
}

/// Two qubits with different values written to the same classical bit: the
/// later write decides the bit, in either order.
#[test]
fn c3_last_of_two_measures_into_one_cbit_wins_in_either_order() {
    let one_then_zero = vec![
        G::X(0),
        G::Measure { qubit: 0, cbit: 0 },
        G::Measure { qubit: 1, cbit: 0 },
    ];
    assert_eq!(
        sample(2, one_then_zero, 1),
        HashMap::from([(0, SHOTS as u64)])
    );

    let zero_then_one = vec![
        G::X(0),
        G::Measure { qubit: 1, cbit: 0 },
        G::Measure { qubit: 0, cbit: 0 },
    ];
    assert_eq!(
        sample(2, zero_then_one, 1),
        HashMap::from([(1, SHOTS as u64)])
    );
}

/// One qubit measured twice into distinct classical bits reports the same
/// value in both, whatever the order of the two writes — also when that value
/// is random (a qubit in superposition).
#[test]
fn c3_one_qubit_measured_into_two_cbits_agrees_in_both() {
    let forward = vec![
        G::H(0),
        G::Measure { qubit: 0, cbit: 0 },
        G::Measure { qubit: 0, cbit: 1 },
    ];
    let backward = vec![
        G::H(0),
        G::Measure { qubit: 0, cbit: 1 },
        G::Measure { qubit: 0, cbit: 0 },
    ];
    let counts = sample(1, forward, 3);
    assert!(counts.keys().all(|&k| k == 0b00 || k == 0b11), "{counts:?}");
    assert_eq!(counts.len(), 2, "both outcomes must appear: {counts:?}");
    assert_eq!(counts.values().sum::<u64>(), SHOTS as u64);
    assert_eq!(sample(1, backward, 3), counts);
}

/// `MeasureAll` writes every classical bit where it appears in the program: an
/// explicit `Measure` after it overwrites its bit, and one before it is
/// overwritten by it.
#[test]
fn c3_measure_all_orders_against_explicit_measures_by_program_position() {
    // q0 = 1, q1 = 0.
    let explicit_after = vec![G::X(0), G::MeasureAll, G::Measure { qubit: 1, cbit: 0 }];
    assert_eq!(
        sample(2, explicit_after, 5),
        HashMap::from([(0b00, SHOTS as u64)])
    );

    let explicit_before = vec![G::X(0), G::Measure { qubit: 1, cbit: 0 }, G::MeasureAll];
    assert_eq!(
        sample(2, explicit_before, 5),
        HashMap::from([(0b01, SHOTS as u64)])
    );
}

// ──────────── C-2 · every gate's emitted QIR vs. the native gate ─────────────
//
// The hand-mirrored decompositions above pin the older gates. This check needs
// no mirroring: it parses the QIR that `to_qir` *actually emits* back into the
// base gate set, and compares that sequence's unitary with the native gate's,
// for every instruction of the vocabulary. A wrong decomposition — or a
// control/target swap in one — fails here.

/// Qubit index of a QIR `%Qubit*` operand (`null` or `inttoptr (i64 k …)`).
fn qir_qubit(operand: &str) -> usize {
    let operand = operand.trim();
    if operand == "%Qubit* null" {
        return 0;
    }
    let digits = operand
        .strip_prefix("%Qubit* inttoptr (i64 ")
        .and_then(|rest| rest.split(' ').next())
        .unwrap_or_else(|| panic!("unexpected qubit operand {operand:?}"));
    digits.parse().unwrap()
}

/// The `double` angle of a QIR rotation (hexadecimal IEEE-754 literal).
fn qir_angle(operand: &str) -> f64 {
    let hex = operand
        .trim()
        .strip_prefix("double 0x")
        .unwrap_or_else(|| panic!("unexpected angle operand {operand:?}"));
    f64::from_bits(u64::from_str_radix(hex, 16).unwrap())
}

/// Parse the quantum-instruction calls of a QIR module back into base gates.
fn qir_to_gates(ir: &str) -> Vec<G> {
    let mut gates = Vec::new();
    for line in ir.lines().map(str::trim) {
        let Some(call) = line.strip_prefix("call void @__quantum__qis__") else {
            continue;
        };
        let (name, args) = call.split_once('(').unwrap();
        let args: Vec<&str> = args.trim_end_matches(')').split(", ").collect();
        let gate = match name {
            "h__body" => G::H(qir_qubit(args[0])),
            "x__body" => G::X(qir_qubit(args[0])),
            "y__body" => G::Y(qir_qubit(args[0])),
            "z__body" => G::Z(qir_qubit(args[0])),
            "s__body" => G::S(qir_qubit(args[0])),
            "s__adj" => G::Sdg(qir_qubit(args[0])),
            "t__body" => G::T(qir_qubit(args[0])),
            "t__adj" => G::Tdg(qir_qubit(args[0])),
            "rx__body" => G::Rx {
                qubit: qir_qubit(args[1]),
                theta: Fixed(qir_angle(args[0])),
            },
            "ry__body" => G::Ry {
                qubit: qir_qubit(args[1]),
                theta: Fixed(qir_angle(args[0])),
            },
            "rz__body" => G::Rz {
                qubit: qir_qubit(args[1]),
                theta: Fixed(qir_angle(args[0])),
            },
            "cnot__body" => G::Cx(qir_qubit(args[0]), qir_qubit(args[1])),
            "cz__body" => G::Cz(qir_qubit(args[0]), qir_qubit(args[1])),
            "mz__body" => continue,
            other => panic!("unexpected QIR intrinsic {other:?}"),
        };
        gates.push(gate);
    }
    gates
}

/// The four- and five-qubit gates of `qelib1.inc` (and `u0`), on 5 qubits with
/// operands in non-ascending order: their emitted QIR realises the native gate.
#[test]
fn c2_multi_qubit_gates_emitted_qir_matches_the_native_gate() {
    let vocabulary = [
        G::U0 {
            qubit: 3,
            gamma: Fixed(0.5),
        },
        G::Rccx(4, 0, 2),
        G::Rc3x(3, 1, 4, 0),
        G::C3x(2, 4, 0, 3),
        G::C3sqrtx(4, 3, 1, 2),
        G::C4x(1, 4, 0, 3, 2),
    ];
    for gate in vocabulary {
        let ir = ConcreteCircuit::new(5, vec![gate.clone()])
            .try_to_qir()
            .unwrap();
        let lowered = qir_to_gates(&ir);
        assert_equiv_up_to_global_phase(5, std::slice::from_ref(&gate), &lowered);
    }
}

/// A call of a gate declared with a `gate` block (only the importer creates
/// declarations): `g(0.37) q[2],q[0],q[1];`, whose body mixes built-in gates,
/// a nested declared gate and parameter expressions.
fn declared_gate_call() -> G {
    let src = "OPENQASM 2.0;\ninclude \"qelib1.inc\";\n\
               gate inner(t) a,b { crz(2*t) a,b; sx b; }\n\
               gate g(t) a,b,c { h a; inner(t) a,c; ccx a,b,c; ry(-t/3) b; }\n\
               qreg q[3];\ng(0.37) q[2],q[0],q[1];\n";
    polypus_circuit::ParameterizedCircuit::from_qasm2(src)
        .unwrap()
        .gates()[0]
        .clone()
}

/// The simulator applies a call exactly as its expanded body, and the call
/// counts as one unitary on all its qubits for C-4.
#[test]
fn c2_simulator_applies_a_call_as_its_expanded_body() {
    let call = declared_gate_call();
    let expanded = match &call {
        G::Custom(c) => c.expand(&[]).unwrap(),
        other => panic!("expected a call, got {other:?}"),
    };
    assert_equiv_up_to_global_phase(3, std::slice::from_ref(&call), &expanded);
    // Exactly equal, not only up to a phase: same gates, same order.
    for k in 0..8 {
        let a = column(3, k, std::slice::from_ref(&call));
        let b = column(3, k, &expanded);
        for (x, y) in a.iter().zip(&b) {
            assert!((x - y).norm() < 1e-14);
        }
    }

    let cc = ConcreteCircuit::new_unchecked(3, vec![G::Measure { qubit: 1, cbit: 0 }, call]);
    assert_eq!(
        StatevectorSimulator::new().run(&cc).unwrap_err(),
        SimError::GateAfterMeasure { qubit: 1 }
    );
}

#[test]
fn c2_every_gate_emitted_qir_matches_the_native_gate() {
    let (a, b, c) = (0.37, -1.21, 2.03);
    // Every unitary instruction, on 3 qubits, operands in non-ascending order.
    let vocabulary = [
        G::H(1),
        G::X(2),
        G::Y(0),
        G::Z(1),
        G::S(2),
        G::T(0),
        G::Sdg(1),
        G::Tdg(2),
        G::Id(0),
        G::Sx(1),
        G::Sxdg(2),
        G::Rx {
            qubit: 0,
            theta: Fixed(a),
        },
        G::Ry {
            qubit: 1,
            theta: Fixed(b),
        },
        G::Rz {
            qubit: 2,
            theta: Fixed(c),
        },
        G::U {
            qubit: 1,
            theta: Fixed(a),
            phi: Fixed(b),
            lam: Fixed(c),
        },
        G::Cx(2, 0),
        G::Cz(1, 2),
        G::Swap(2, 1),
        G::Cy(2, 0),
        G::Ch(1, 0),
        G::Csx(0, 2),
        G::Ccx(2, 0, 1),
        G::Cswap(1, 2, 0),
        G::Rzz {
            q0: 2,
            q1: 0,
            theta: Fixed(a),
        },
        G::Rxx {
            q0: 1,
            q1: 2,
            theta: Fixed(b),
        },
        G::Cp {
            q0: 2,
            q1: 1,
            theta: Fixed(c),
        },
        G::Cu1 {
            q0: 0,
            q1: 2,
            theta: Fixed(a),
        },
        G::Crx {
            control: 2,
            target: 1,
            theta: Fixed(a),
        },
        G::Cry {
            control: 1,
            target: 0,
            theta: Fixed(b),
        },
        G::Crz {
            control: 0,
            target: 2,
            theta: Fixed(c),
        },
        G::Cu3 {
            control: 2,
            target: 0,
            theta: Fixed(a),
            phi: Fixed(b),
            lam: Fixed(c),
        },
        G::Cu {
            control: 1,
            target: 2,
            theta: Fixed(a),
            phi: Fixed(b),
            lam: Fixed(c),
            gamma: Fixed(0.61),
        },
        G::P {
            qubit: 0,
            lam: Fixed(a),
        },
        G::U1 {
            qubit: 2,
            lam: Fixed(b),
        },
        G::U2 {
            qubit: 1,
            phi: Fixed(b),
            lam: Fixed(c),
        },
        G::UGate {
            qubit: 2,
            theta: Fixed(a),
            phi: Fixed(b),
            lam: Fixed(c),
        },
        declared_gate_call(),
    ];
    for gate in vocabulary {
        let ir = ConcreteCircuit::new(3, vec![gate.clone()])
            .try_to_qir()
            .unwrap();
        let lowered = qir_to_gates(&ir);
        assert_equiv_up_to_global_phase(3, std::slice::from_ref(&gate), &lowered);
    }
}

// ─────────────── Issue #345 · classical bits beyond the counts key ───────────────

/// `qreg q[1]; creg c[71]; x q[0]; measure q[0] -> c[70];` used to shift the bit
/// out of the `usize` key: a wrong key (64) without overflow checks, a panic
/// with them. Both entry points now return a typed error instead.
#[test]
fn a_cbit_beyond_the_counts_key_is_a_typed_error() {
    let cc = ConcreteCircuit::new(1, vec![G::X(0), G::Measure { qubit: 0, cbit: 70 }]);
    let expected = SimError::ClbitOutOfRange {
        cbit: 70,
        max: polypus_sim::MAX_CLBITS,
    };
    let sim = StatevectorSimulator::new();
    assert_eq!(sim.run_and_sample(&cc, SHOTS, 7), Err(expected.clone()));
    let sv = sim.run(&cc).unwrap();
    assert_eq!(
        polypus_sim::sample_projected(&cc, &sv, SHOTS, 7),
        Err(expected)
    );
}

/// The widest classical bit the key holds still lands at its own position.
#[test]
fn the_last_cbit_the_counts_key_holds_is_sampled_in_place() {
    let last = polypus_sim::MAX_CLBITS - 1;
    let counts = sample(
        1,
        vec![
            G::X(0),
            G::Measure {
                qubit: 0,
                cbit: last,
            },
        ],
        7,
    );
    assert_eq!(counts, HashMap::from([(1usize << last, SHOTS as u64)]));
}

// ─────────────── Issue #429 · counts as ascending runs ───────────────

/// `StatevectorSimulator::run_and_sample_runs`, checked against the map of the
/// same seed: the same counts, each value once, in strictly ascending order.
fn sample_runs(n: usize, gates: Vec<G>, seed: u64) -> Vec<(usize, u64)> {
    let cc = ConcreteCircuit::new(n, gates);
    let sim = StatevectorSimulator::new();
    let runs = sim.run_and_sample_runs(&cc, SHOTS, seed).unwrap();
    assert!(
        runs.windows(2).all(|pair| pair[0].0 < pair[1].0),
        "not strictly ascending: {runs:?}"
    );
    assert_eq!(
        runs.iter().copied().collect::<HashMap<_, _>>(),
        sim.run_and_sample(&cc, SHOTS, seed).unwrap()
    );
    let sv = sim.run(&cc).unwrap();
    assert_eq!(
        polypus_sim::sample_projected_runs(&cc, &sv, SHOTS, seed),
        Ok(runs.clone())
    );
    runs
}

/// Two qubits in superposition, one of them measured: four basis states fall on
/// two register values, which must be added up.
#[test]
fn runs_merge_the_states_a_partial_measurement_joins() {
    let gates = |measured: Vec<G>| [vec![G::H(0), G::H(1)], measured].concat();
    let full = sample_runs(2, gates(vec![]), 7);
    assert_eq!(full.len(), 4, "every basis state is observed: {full:?}");
    let of = |state: usize| full[state].1;

    // Qubit 0 alone: states 0 and 2 read 0, states 1 and 3 read 1.
    let qubit_0 = sample_runs(2, gates(vec![G::Measure { qubit: 0, cbit: 0 }]), 7);
    assert_eq!(qubit_0, [(0, of(0) + of(2)), (1, of(1) + of(3))]);
}

/// Crossed wires send ascending states to values that are not ascending.
#[test]
fn runs_stay_ascending_when_the_wires_cross() {
    let prepare = vec![G::H(0), G::H(1)];
    let full = sample_runs(2, prepare.clone(), 7);
    let crossed = [
        prepare,
        vec![
            G::Measure { qubit: 0, cbit: 1 },
            G::Measure { qubit: 1, cbit: 0 },
        ],
    ]
    .concat();
    // State 1 (qubit 0 set) reads 2, and state 2 reads 1.
    assert_eq!(
        sample_runs(2, crossed, 7),
        [
            (0, full[0].1),
            (1, full[2].1),
            (2, full[1].1),
            (3, full[3].1)
        ]
    );
}

/// Two writes to one classical bit: the last one wins (C-3), in runs too.
#[test]
fn runs_keep_the_last_write_to_a_classical_bit() {
    let gates = vec![
        G::X(1),
        G::Measure { qubit: 1, cbit: 0 },
        G::Measure { qubit: 0, cbit: 0 },
    ];
    assert_eq!(sample_runs(2, gates, 7), [(0, SHOTS as u64)]);
}

/// The entry points that return runs reject what the ones that return maps do.
#[test]
fn runs_reject_a_cbit_beyond_the_counts_key() {
    let cc = ConcreteCircuit::new(1, vec![G::X(0), G::Measure { qubit: 0, cbit: 70 }]);
    let expected = SimError::ClbitOutOfRange {
        cbit: 70,
        max: polypus_sim::MAX_CLBITS,
    };
    let sim = StatevectorSimulator::new();
    assert_eq!(
        sim.run_and_sample_runs(&cc, SHOTS, 7),
        Err(expected.clone())
    );
    let sv = sim.run(&cc).unwrap();
    assert_eq!(
        polypus_sim::sample_projected_runs(&cc, &sv, SHOTS, 7),
        Err(expected)
    );
}

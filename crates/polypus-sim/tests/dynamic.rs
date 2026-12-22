//! Dynamic circuits on the native simulator (ADR 0011): mid-circuit
//! measurement, reset and `IfBit` feedforward run by branch splitting through
//! `run_and_sample`. Distributions are checked with a chi-squared test against
//! the analytic probabilities at p = 1e-6; determinism is checked byte for byte.

use polypus_circuit::{ConcreteCircuit, GateInstruction as G, GateParam::Fixed};
use polypus_sim::{sample_projected, SimError, Simulator, StatevectorSimulator, MAX_QUBITS};
use std::collections::HashMap;

mod common;
use common::gamma_q;

const SHOTS: usize = 4000;

fn sim() -> StatevectorSimulator {
    StatevectorSimulator::new()
}

fn circuit(num_qubits: usize, gates: Vec<G>) -> ConcreteCircuit {
    ConcreteCircuit::try_new(num_qubits, gates).expect("a valid circuit")
}

fn m(qubit: usize, cbit: usize) -> G {
    G::Measure { qubit, cbit }
}

fn if_bit(cbit: usize, gate: G) -> G {
    G::IfBit {
        cbit,
        gate: Box::new(gate),
    }
}

fn ry(qubit: usize, theta: f64) -> G {
    G::Ry {
        qubit,
        theta: Fixed(theta),
    }
}

fn counts(c: &ConcreteCircuit, shots: usize, seed: u64) -> HashMap<usize, u64> {
    sim()
        .run_and_sample(c, shots, seed)
        .expect("a runnable circuit")
}

// ── chi-squared ────────────────────────────────────────────────────────────

/// Assert `counts` (keys outside `expected` count as a failure) fit
/// `expected` (key -> probability) at significance `p`; returns the statistic.
fn assert_chi2(
    counts: &HashMap<usize, u64>,
    expected: &[(usize, f64)],
    shots: usize,
    p: f64,
) -> f64 {
    let total: u64 = counts.values().sum();
    assert_eq!(total, shots as u64, "shots lost: {counts:?}");
    for key in counts.keys() {
        assert!(
            expected.iter().any(|&(k, q)| k == *key && q > 0.0),
            "impossible outcome {key:#b} in {counts:?}"
        );
    }
    let cells: Vec<(usize, f64)> = expected.iter().copied().filter(|&(_, q)| q > 0.0).collect();
    let stat: f64 = cells
        .iter()
        .map(|&(k, q)| {
            let e = q * shots as f64;
            let o = counts.get(&k).copied().unwrap_or(0) as f64;
            (o - e).powi(2) / e
        })
        .sum();
    let df = cells.len() - 1;
    if df == 0 {
        return 0.0;
    }
    let p_value = gamma_q(df as f64 / 2.0, stat / 2.0);
    eprintln!("chi2 = {stat:.4}, df = {df}, p = {p_value:.4}");
    assert!(
        p_value > p,
        "chi2 = {stat}, df = {df}, p-value {p_value} <= {p}: {counts:?}"
    );
    stat
}

#[test]
fn chi2_helper_matches_known_quantiles() {
    // Upper tail of chi2(1) at 3.841 is 0.05; of chi2(4) at 9.488 is 0.05.
    assert!((gamma_q(0.5, 3.841_459 / 2.0) - 0.05).abs() < 1e-5);
    assert!((gamma_q(2.0, 9.487_729 / 2.0) - 0.05).abs() < 1e-5);
}

// ── distributions ─────────────────────────────────────────────────────────

#[test]
fn teleportation_distribution() {
    let gates = vec![
        ry(0, 1.2),
        G::H(1),
        G::Cx(1, 2),
        G::Cx(0, 1),
        G::H(0),
        m(0, 0),
        m(1, 1),
        if_bit(1, G::X(2)),
        if_bit(0, G::Z(2)),
        m(2, 2),
    ];
    let c = circuit(3, gates);
    assert!(c.is_dynamic());
    let p1 = 0.6f64.sin().powi(2);
    let expected: Vec<(usize, f64)> = (0..8)
        .map(|k| (k, 0.25 * if k & 0b100 != 0 { p1 } else { 1.0 - p1 }))
        .collect();
    assert_chi2(&counts(&c, SHOTS, 11), &expected, SHOTS, 1e-6);
}

#[test]
fn reset_returns_to_zero() {
    let c = circuit(1, vec![G::H(0), G::Reset(0), m(0, 0)]);
    assert_eq!(counts(&c, SHOTS, 3), HashMap::from([(0, SHOTS as u64)]));
}

#[test]
fn active_reset_via_ifbit() {
    let c = circuit(1, vec![G::H(0), m(0, 0), if_bit(0, G::X(0)), m(0, 1)]);
    assert_chi2(
        &counts(&c, SHOTS, 5),
        &[(0b00, 0.5), (0b01, 0.5)],
        SHOTS,
        1e-6,
    );
}

#[test]
fn conditional_rotation_distribution() {
    // c0 ~ sin²(0.35). ry(0.4) on the collapsed q0 gives c1 = 1 with sin²(0.2)
    // from |0> and cos²(0.2) from |1>. q1 is rotated only when c0 = 1.
    let gates = vec![
        ry(0, 0.7),
        m(0, 0),
        if_bit(0, ry(1, 1.1)),
        ry(0, 0.4),
        m(0, 1),
        m(1, 2),
    ];
    let c = circuit(2, gates);
    let a = 0.35f64.sin().powi(2);
    let (s, co) = (0.2f64.sin().powi(2), 0.2f64.cos().powi(2));
    let r = 0.55f64.sin().powi(2);
    let expected = [
        (0b000, (1.0 - a) * (1.0 - s)),
        (0b010, (1.0 - a) * s),
        (0b001, a * (1.0 - co) * (1.0 - r)),
        (0b011, a * co * (1.0 - r)),
        (0b101, a * (1.0 - co) * r),
        (0b111, a * co * r),
    ];
    assert_chi2(&counts(&c, 20_000, 17), &expected, 20_000, 1e-6);
}

// ── leaf deferral, end to end (the three plan cases) ──────────────────────

#[test]
fn reset_after_measure_keeps_the_measured_bit_random() {
    let c = circuit(2, vec![G::H(0), m(0, 0), G::Reset(0), G::H(1), m(1, 1)]);
    let expected = [(0b00, 0.25), (0b01, 0.25), (0b10, 0.25), (0b11, 0.25)];
    assert_chi2(&counts(&c, SHOTS, 21), &expected, SHOTS, 1e-6);
}

#[test]
fn overwritten_bit_is_read_by_the_later_ifbit() {
    let gates = vec![
        G::H(0),
        m(0, 0),
        G::X(1),
        m(1, 0),
        if_bit(0, G::X(2)),
        m(2, 1),
    ];
    let c = circuit(3, gates);
    assert_eq!(counts(&c, SHOTS, 23), HashMap::from([(0b11, SHOTS as u64)]));
}

#[test]
fn mid_circuit_measure_all_then_ifbit() {
    // c0 = q0 random, c1 = q1 = 0; then q1 = c0 is measured into c1.
    let c = circuit(2, vec![G::H(0), G::MeasureAll, if_bit(0, G::X(1)), m(1, 1)]);
    assert_chi2(
        &counts(&c, SHOTS, 29),
        &[(0b00, 0.5), (0b11, 0.5)],
        SHOTS,
        1e-6,
    );
}

#[test]
fn if_bit_after_measure_all_reads_the_measured_bit() {
    // MeasureAll writes c0 = 1 (not an explicit Measure); the IfBit must read it.
    let c = circuit(2, vec![G::X(0), G::MeasureAll, if_bit(0, G::X(1)), m(1, 2)]);
    assert_eq!(
        counts(&c, SHOTS, 31),
        HashMap::from([(0b101, SHOTS as u64)])
    );
}

#[test]
fn an_unwritten_bit_reads_zero() {
    let c = circuit(1, vec![if_bit(3, G::X(0)), m(0, 0)]);
    assert_eq!(counts(&c, 100, 1), HashMap::from([(0, 100)]));
}

#[test]
fn a_dynamic_circuit_without_measurements_reports_the_basis_state() {
    // Same convention as a terminal circuit that measures nothing.
    let c = circuit(2, vec![G::H(0), G::Reset(0), G::X(1)]);
    assert_eq!(counts(&c, 100, 1), HashMap::from([(0b10, 100)]));
}

#[test]
fn dynamic_zero_and_one_shot() {
    let c = circuit(2, vec![G::H(0), m(0, 0), if_bit(0, G::X(1)), m(1, 1)]);
    assert_eq!(counts(&c, 0, 1), HashMap::new());
    for seed in 0..20 {
        let one = counts(&c, 1, seed);
        assert_eq!(one.len(), 1, "{one:?}");
        let (&key, &n) = one.iter().next().unwrap();
        assert_eq!(n, 1);
        assert!(key == 0b00 || key == 0b11, "{key:#b}");
    }
}

// ── determinism ───────────────────────────────────────────────────────────

/// Many splits, feedforward and resets on a few qubits: a tree with dozens of
/// leaves.
fn busy_circuit(n: usize, rounds: usize) -> ConcreteCircuit {
    let mut gates = Vec::new();
    let mut cbit = 0;
    for r in 0..rounds {
        for q in 0..n {
            gates.push(ry(q, 0.3 + 0.17 * (r * n + q) as f64));
        }
        for q in 0..n - 1 {
            gates.push(G::Cx(q, q + 1));
        }
        for q in 0..n {
            gates.push(m(q, cbit));
            gates.push(if_bit(cbit, ry((q + 1) % n, 0.9)));
            cbit += 1;
        }
        gates.push(G::Reset(r % n));
    }
    for q in 0..n {
        gates.push(m(q, cbit + q));
    }
    circuit(n, gates)
}

#[test]
fn dynamic_counts_are_seed_deterministic_and_seed_sensitive() {
    let c = busy_circuit(4, 3);
    let a = counts(&c, 2000, 99);
    assert_eq!(a, counts(&c, 2000, 99));
    assert_ne!(a, counts(&c, 2000, 100));
    assert!(a.len() > 20, "a busy tree: {} keys", a.len());
}

#[cfg(feature = "parallel")]
#[test]
fn counts_independent_of_threads() {
    let c = busy_circuit(6, 3);
    let run = |threshold: usize| {
        StatevectorSimulator {
            parallel_threshold: threshold,
            ..sim()
        }
        .run_and_sample(&c, 3000, 4242)
        .unwrap()
    };
    let sequential = run(MAX_QUBITS + 1);
    for threads in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("a small thread pool");
        let parallel = pool.install(|| run(0));
        assert_eq!(parallel, sequential, "{threads} threads");
    }
}

// ── terminal circuits keep their path ─────────────────────────────────────

#[test]
fn terminal_counts_unchanged() {
    // The C-3 cases of tests/contracts.rs plus a random terminal circuit: the
    // dispatcher must give exactly evolve-once-then-sample.
    let cases = vec![
        (2, vec![G::X(0), m(0, 0), m(1, 0)]),
        (2, vec![G::X(0), m(1, 0), m(0, 0)]),
        (1, vec![G::H(0), m(0, 0), m(0, 1)]),
        (1, vec![G::H(0), m(0, 1), m(0, 0)]),
        (2, vec![G::X(0), G::MeasureAll, m(1, 0)]),
        (2, vec![G::X(0), m(1, 0), G::MeasureAll]),
        (
            3,
            vec![
                ry(0, 0.4),
                G::H(1),
                G::Cx(1, 2),
                ry(2, 1.3),
                G::Barrier(vec![]),
                m(0, 2),
                m(1, 0),
                m(2, 1),
            ],
        ),
    ];
    // Literal counts captured on main (3c8ccfa7), before dynamic circuits, for
    // seeds 1, 3, 5 and 7 at 200 shots: both paths below could change together.
    let deterministic = |key: usize| vec![vec![(key, 200)]; 4];
    let coin = vec![
        vec![(0, 102), (3, 98)],
        vec![(0, 106), (3, 94)],
        vec![(0, 104), (3, 96)],
        vec![(0, 94), (3, 106)],
    ];
    let pins: Vec<Vec<Vec<(usize, u64)>>> = vec![
        deterministic(0),
        deterministic(1),
        coin.clone(),
        coin,
        deterministic(0),
        deterministic(1),
        vec![
            vec![
                (0, 62),
                (1, 36),
                (2, 34),
                (3, 59),
                (4, 3),
                (5, 1),
                (6, 2),
                (7, 3),
            ],
            vec![(0, 57), (1, 44), (2, 32), (3, 62), (4, 5)],
            vec![
                (0, 53),
                (1, 46),
                (2, 29),
                (3, 62),
                (4, 3),
                (5, 2),
                (6, 3),
                (7, 2),
            ],
            vec![(0, 53), (1, 39), (2, 43), (3, 61), (4, 1), (5, 1), (7, 2)],
        ],
    ];
    assert_eq!(pins.len(), cases.len());
    for ((n, gates), pins) in cases.into_iter().zip(pins) {
        let c = circuit(n, gates);
        assert!(!c.is_dynamic());
        for (seed, pin) in [1, 3, 5, 7].into_iter().zip(pins) {
            let sv = sim().run(&c).unwrap();
            let reference = sample_projected(&c, &sv, 200, seed).unwrap();
            let got = counts(&c, 200, seed);
            assert_eq!(got, reference, "{:?}", c.gates());
            assert_eq!(
                got,
                pin.into_iter().collect(),
                "main's counts: {:?}",
                c.gates()
            );
        }
    }
}

// ── errors and cancellation ───────────────────────────────────────────────

#[test]
fn evolve_once_paths_still_reject_dynamic() {
    let c = circuit(2, vec![G::H(0), m(0, 0), if_bit(0, G::X(1))]);
    assert!(matches!(
        sim().run(&c),
        Err(SimError::DynamicCircuit { .. })
    ));
    assert!(matches!(
        sim().run_cancellable(&c, None),
        Err(SimError::DynamicCircuit { .. })
    ));
}

#[test]
fn a_dynamic_circuit_above_the_ceiling_is_refused_before_allocating() {
    let simulator = StatevectorSimulator {
        max_qubits: 3,
        ..sim()
    };
    let c = circuit(4, vec![G::H(0), G::Reset(0)]);
    assert_eq!(
        simulator.run_and_sample(&c, 10, 1),
        Err(SimError::TooManyQubits {
            requested: 4,
            max: 3
        })
    );
}

#[test]
fn an_error_in_a_branch_is_returned_with_no_counts() {
    let c = ConcreteCircuit::new_unchecked(
        1,
        vec![
            G::H(0),
            m(0, 0),
            if_bit(
                0,
                G::Rx {
                    qubit: 0,
                    theta: Fixed(f64::NAN),
                },
            ),
        ],
    );
    assert_eq!(
        sim().run_and_sample(&c, 100, 1),
        Err(SimError::NonFiniteAmplitude)
    );
}

/// A dynamic circuit that would take far longer than the cancellation
/// interval and ends in a poisoned rotation: `Cancelled` proves it stopped
/// early (see tests/cancellation.rs).
#[test]
fn a_cancelled_dynamic_run_returns_cancelled() {
    const N: usize = 14;
    let mut gates = vec![G::H(0), m(0, 0), if_bit(0, G::X(1))];
    for i in 0..60_000 {
        gates.push(G::Rx {
            qubit: i % N,
            theta: Fixed(0.1),
        });
        gates.push(G::Rz {
            qubit: i % N,
            theta: Fixed(0.1),
        });
    }
    gates.push(G::Rx {
        qubit: 0,
        theta: Fixed(f64::NAN),
    });
    let c = ConcreteCircuit::new_unchecked(N, gates);
    let simulator = StatevectorSimulator {
        parallel_threshold: MAX_QUBITS + 1,
        ..sim()
    };
    let mut calls = 0usize;
    let mut stop = || {
        calls += 1;
        true
    };
    assert_eq!(
        simulator.run_and_sample_cancellable(&c, 100, 1, Some(&mut stop)),
        Err(SimError::Cancelled)
    );
    assert_eq!(calls, 1);
}

#[test]
fn run_and_sample_within_counts_do_not_depend_on_max_live() {
    let gates = vec![
        ry(0, 1.2),
        G::H(1),
        G::Cx(1, 2),
        G::Cx(0, 1),
        G::H(0),
        m(0, 0),
        m(1, 1),
        if_bit(1, G::X(2)),
        if_bit(0, G::Z(2)),
        m(2, 2),
    ];
    let c = circuit(3, gates);
    let reference = counts(&c, SHOTS, 17);
    for max_live in [0, 1, 2, usize::MAX] {
        let within = sim()
            .run_and_sample_within(&c, SHOTS, 17, None, max_live)
            .unwrap();
        assert_eq!(within, reference, "max_live {max_live}");
    }
    // A terminal circuit ignores it.
    let bell = circuit(2, vec![G::H(0), G::Cx(0, 1), G::MeasureAll]);
    assert_eq!(
        sim()
            .run_and_sample_within(&bell, SHOTS, 4, None, 1)
            .unwrap(),
        counts(&bell, SHOTS, 4)
    );
}

// ── declared gates in a dynamic circuit (#425) ────────────────────────────

/// T9: calls are expanded after planning, so an operand a call names but its
/// body never uses still counts for the plan: `g q[0],q[1]` with `gate g a,b
/// { h a; }` acts on q[1] after its measurement, which therefore splits the
/// branch. Expanding before planning would defer that measurement (3
/// statevectors instead of 4) and change the seeded counts. Literal values
/// captured on main (2f57c1c8), before #425.
#[test]
fn expanding_calls_keeps_the_plan_and_the_seeded_counts() {
    let src = "OPENQASM 2.0;\ninclude \"qelib1.inc\";\ngate g a,b { h a; }\n\
               qreg q[3];\ncreg c[3];\nh q[1];\nh q[2];\nmeasure q[1] -> c[1];\n\
               measure q[2] -> c[2];\nx q[2];\ng q[0],q[1];\nmeasure q[0] -> c[0];\n";
    let c = polypus_circuit::ParameterizedCircuit::from_qasm2(src)
        .and_then(|c| c.assign_parameters(&[]))
        .unwrap();
    assert_eq!(polypus_sim::statevectors_per_circuit(&c, 1024), 4);
    let mut got: Vec<(usize, u64)> = counts(&c, 1000, 7).into_iter().collect();
    got.sort_unstable();
    assert_eq!(
        got,
        vec![
            (0, 126),
            (1, 137),
            (2, 115),
            (3, 133),
            (4, 110),
            (5, 141),
            (6, 126),
            (7, 112)
        ]
    );
}

/// A call whose angle is an unbound parameter cannot be expanded: it is kept
/// as a call and fails, when applied, with the same error at the same point
/// as before #425 — before the non-finite `rx` after it, which a run that
/// skipped or reordered the call would report instead. Under an `IfBit` that
/// is never taken it never fails. Only a hand-assembled circuit holds such a
/// call (`try_new` refuses a free parameter), so these circuits are built
/// unchecked; the simulator validates the rest itself.
#[test]
fn an_unexpandable_call_fails_where_it_did_and_not_in_an_untaken_branch() {
    let src = "OPENQASM 3.0;\ninclude \"stdgates.inc\";\ninput float theta;\n\
               gate g(a) x, y { ry(a) x; cx x, y; }\nqubit[2] q;\ng(theta) q[0], q[1];\n";
    let call = polypus_circuit::ParameterizedCircuit::from_qasm3(src)
        .unwrap()
        .gates()[0]
        .clone();
    assert!(matches!(call, G::Custom(_)), "{call:?}");

    // 8 qubits, so that the fused path (which only composes from 8) runs too.
    let terminal = ConcreteCircuit::new_unchecked(
        8,
        vec![
            G::H(0),
            call.clone(),
            G::Rx {
                qubit: 1,
                theta: Fixed(f64::INFINITY),
            },
        ],
    );
    for fusion in [false, true] {
        let sim = StatevectorSimulator {
            fusion,
            ..StatevectorSimulator::new()
        };
        assert_eq!(
            sim.run(&terminal).unwrap_err(),
            SimError::UnboundParameter { index: 0 },
            "fusion {fusion}"
        );
    }

    // q[0] is |0⟩, so c[0] is always 0 and the call is never applied.
    let untaken = ConcreteCircuit::new_unchecked(2, vec![m(0, 0), if_bit(0, call), m(1, 1)]);
    let got = counts(&untaken, 100, 3);
    assert_eq!(got.into_iter().collect::<Vec<_>>(), vec![(0, 100)]);
}

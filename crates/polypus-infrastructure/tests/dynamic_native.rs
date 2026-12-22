//! Dynamic circuits (mid-circuit measurement, reset, `IfBit`; ADR 0011) on
//! the native backend's sampling paths: `run_circuits` and
//! `run_shots_distributed` run them on the branch engine, the planner watches
//! their waves, and their counts are the simulator's for the backend's seeds.

use std::collections::HashMap;

use polypus_circuit::{ConcreteCircuit, GateInstruction as G, GateParam::Fixed};
use polypus_infrastructure::{
    BoundCircuit, CircuitTask, NativeStatevectorBackend, OptLevel, QuantumBackend, RunParams,
};
use polypus_sim::StatevectorSimulator;

const SEED: u64 = 5;

fn params(shots: u32) -> RunParams {
    RunParams {
        id: "dynamic-native".to_string(),
        shots,
        seed: Some(3),
        opt_level: OptLevel::default(),
    }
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

/// Teleport `ry(1.2)|0>` from q0 to q2, then read q2 into c2.
fn teleportation() -> ConcreteCircuit {
    let gates = vec![
        G::Ry {
            qubit: 0,
            theta: Fixed(1.2),
        },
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
    let c = ConcreteCircuit::try_new(3, gates).unwrap();
    assert!(c.is_dynamic());
    c
}

/// Raw simulator counts as the backend keys them: `width` bits, highest
/// classical bit on the left.
fn keyed(raw: HashMap<usize, u64>, width: usize) -> HashMap<String, u64> {
    raw.into_iter()
        .map(|(k, n)| (format!("{k:0width$b}"), n))
        .collect()
}

#[test]
fn native_backend_runs_dynamic_end_to_end() {
    let backend = NativeStatevectorBackend::new(SEED);
    let circuit = BoundCircuit::Native(teleportation());
    let counts = backend
        .run_circuits(std::slice::from_ref(&circuit), &params(1000))
        .expect("a dynamic circuit runs on the native backend");
    assert_eq!(counts.len(), 1);
    assert_eq!(counts[0].values().sum::<u64>(), 1000);
    assert!(counts[0].keys().all(|k| k.len() == 3), "{:?}", counts[0]);
    // The teleported qubit reads 1 with sin²(0.6), whatever c0 and c1 read.
    let ones: u64 = counts[0]
        .iter()
        .filter(|(k, _)| k.starts_with('1'))
        .map(|(_, n)| n)
        .sum();
    let expected = 1000.0 * 0.6f64.sin().powi(2);
    assert!((ones as f64 - expected).abs() < 5.0 * (expected * 0.68).sqrt());
    // Circuit 0 of the call: the simulator's counts for its seed.
    let sim = StatevectorSimulator::new();
    let raw = sim
        .run_and_sample(
            &teleportation(),
            1000,
            polypus_backend::stream_seed(SEED, 0),
        )
        .unwrap();
    assert_eq!(counts[0], keyed(raw, 3));
}

/// A batch mixing terminal and dynamic circuits gives the same counts on any
/// number of threads (the engine's `p1` is summed in a fixed order).
#[test]
fn dynamic_batch_counts_do_not_depend_on_the_thread_count() {
    let bell = ConcreteCircuit::try_new(2, vec![G::H(0), G::Cx(0, 1), G::MeasureAll]).unwrap();
    let batch = [
        BoundCircuit::Native(teleportation()),
        BoundCircuit::Native(bell),
        BoundCircuit::Native(teleportation()),
    ];
    let run = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                NativeStatevectorBackend::new(SEED)
                    .run_circuits(&batch, &params(512))
                    .unwrap()
            })
    };
    let one = run(1);
    assert_ne!(one[0], one[2], "each circuit has its own seed");
    assert_eq!(run(2), one);
    assert_eq!(run(8), one);
}

#[test]
fn interrupts_mid_wave_true_for_dynamic() {
    let backend = NativeStatevectorBackend::new(SEED);
    let dynamic = BoundCircuit::Native(teleportation());
    // The same gates without the feedforward: a tiny terminal circuit is
    // not worth a watcher thread.
    let terminal = BoundCircuit::Native(
        ConcreteCircuit::try_new(3, vec![G::H(1), G::Cx(1, 2), G::MeasureAll]).unwrap(),
    );
    let task = |circuit| CircuitTask { circuit, shots: 8 };
    assert!(!backend.interrupts_mid_wave(&[task(&terminal)]));
    // Its gate count does not bound the work of its tree.
    assert!(backend.interrupts_mid_wave(&[task(&dynamic)]));
    assert!(backend.interrupts_mid_wave(&[task(&terminal), task(&dynamic)]));
}

#[test]
fn distributed_dynamic_runs_one_tree_per_batch() {
    let backend = NativeStatevectorBackend::new(SEED);
    let circuit = BoundCircuit::Native(teleportation());
    let batches = [300, 0, 41];
    let out = backend
        .run_shots_distributed(&circuit, &batches, &params(1))
        .expect("a dynamic circuit runs in shot batches");
    // One `run_dynamic` per batch, with the batch's seed from the block the
    // call reserved (the backend's first call: indices 0, 1, 2).
    let sim = StatevectorSimulator::new();
    let expected: Vec<HashMap<String, u64>> = batches
        .iter()
        .enumerate()
        .map(|(i, &shots)| {
            let seed = polypus_backend::stream_seed(SEED, i as u64);
            keyed(
                sim.run_and_sample(&teleportation(), shots as usize, seed)
                    .unwrap(),
                3,
            )
        })
        .collect();
    assert_eq!(out, expected);
    assert!(out[1].is_empty(), "a zero-shot batch samples nothing");
    assert_eq!(out[0].values().sum::<u64>(), 300);
    assert_eq!(out[2].values().sum::<u64>(), 41);
    // A second call reserves the next seeds, so it grows a different tree.
    let again = backend
        .run_shots_distributed(&circuit, &[300], &params(1))
        .unwrap();
    assert_ne!(again[0], out[0]);
}

/// A dynamic circuit with an out-of-range qubit, assembled without
/// validation: planning its memory does not panic, and the run fails with the
/// simulator's typed error.
#[test]
fn out_of_range_dynamic_circuit_is_a_typed_error() {
    let circuit = BoundCircuit::Native(ConcreteCircuit::new_unchecked(
        2,
        vec![G::H(0), m(0, 0), G::X(0), m(5, 1), if_bit(0, G::X(6))],
    ));
    let backend = NativeStatevectorBackend::new(SEED);
    backend
        .capabilities_for(&[CircuitTask {
            circuit: &circuit,
            shots: 64,
        }])
        .expect("capabilities are always reported");
    let err = backend
        .run_circuits(std::slice::from_ref(&circuit), &params(64))
        .unwrap_err();
    assert!(err.to_string().contains("qubit 5"), "{err:?}");
}

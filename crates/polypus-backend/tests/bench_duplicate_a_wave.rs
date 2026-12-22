//! Timings for #430: what the planner's per-wave `duplicate()` of a whole
//! wave costs now that a native clone shares its instruction list, against
//! the copy of the list it made before (rebuilt here with `to_vec`).
//! Assertion-free and ignored by default; run with
//! ```text
//! cargo test --release -p polypus-backend --test bench_duplicate_a_wave \
//!   -- --ignored --nocapture
//! ```
//! It lives in `tests/` rather than next to `BoundCircuit` because it only
//! needs the public API, and a benchmark that never runs would count as
//! uncovered library code.

use std::hint::black_box;
use std::time::Instant;

use polypus_backend::BoundCircuit;
use polypus_circuit::{ConcreteCircuit, ParameterizedCircuit};

#[test]
#[ignore = "perf micro-benchmark: prints timings, run explicitly with --ignored --nocapture"]
fn bench_duplicate_a_wave() {
    // `bench_batching.py`'s two ansatzes: 8 qubits and 23 instructions,
    // and the deep narrow one (4 qubits, 200 layers of 11).
    let layered = |qubits: usize, layers: usize| {
        let mut qc = ParameterizedCircuit::new(qubits);
        for _ in 0..layers {
            for q in 0..qubits {
                qc = qc.ry(q, 0.1);
            }
            for q in 0..qubits - 1 {
                qc = qc.cx(q, q + 1);
            }
            for q in 0..qubits {
                qc = qc.rz(q, 0.2);
            }
        }
        qc.measure_all().assign_parameters(&[]).unwrap()
    };
    for (name, circuit, wave) in [
        ("8q x 1 layer, wave of 32", layered(8, 1), 32),
        ("4q x 200 layers, wave of 64", layered(4, 200), 64),
    ] {
        let batch: Vec<BoundCircuit> = (0..wave)
            .map(|_| BoundCircuit::Native(circuit.clone()))
            .collect();
        let time = |copy: bool| {
            let rounds = 2000;
            let start = Instant::now();
            for _ in 0..rounds {
                let duplicated: Vec<BoundCircuit> = if copy {
                    batch
                        .iter()
                        .map(|qc| match qc {
                            BoundCircuit::Native(cc) => {
                                BoundCircuit::Native(ConcreteCircuit::new_unchecked(
                                    cc.num_qubits(),
                                    cc.gates().to_vec(),
                                ))
                            }
                            other => other.duplicate(),
                        })
                        .collect()
                } else {
                    batch.iter().map(BoundCircuit::duplicate).collect()
                };
                black_box(duplicated);
            }
            start.elapsed().as_secs_f64() / rounds as f64 * 1e6
        };
        time(true);
        time(false);
        let (copied, shared) = (time(true), time(false));
        println!(
            "{name} ({} instructions each): copying the lists {copied:9.2} us/wave, \
             sharing them {shared:7.2} us/wave",
            circuit.gates().len()
        );
    }
}

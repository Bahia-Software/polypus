//! Timings behind `PARALLEL_BINDING_MIN_INSTRUCTIONS` (`src/vqc_oracle.rs`,
//! #430): binding a batch of native candidates on one thread and on rayon's
//! pool, for the benchmarks' ansatzes. Assertion-free and ignored by default;
//! run with
//! ```text
//! LD_LIBRARY_PATH=~/miniconda3/lib cargo test --release -p polypus-evaluation \
//!   --test bench_native_binding -- --ignored --nocapture
//! ```
//! It lives in `tests/` rather than next to the oracle because it only needs
//! the public API, and a benchmark that never runs would count as uncovered
//! library code.

use std::hint::black_box;
use std::time::Instant;

use polypus_circuit::{GateParam, ParameterizedCircuit};
use polypus_evaluation::CircuitSource;
use polypus_infrastructure::BoundCircuit;
use rayon::prelude::*;

#[test]
#[ignore = "perf micro-benchmark: prints timings, run explicitly with --ignored --nocapture"]
fn bench_native_binding() {
    // `bench_native_vs_qiskit.py`'s QAOA (4 qubits) and `bench_batching.py`'s
    // ansatz (8 qubits), both with two angles.
    let ring = |n: usize, edges: &[(usize, usize)]| {
        let mut qc = ParameterizedCircuit::new(n);
        for q in 0..n {
            qc = qc.h(q);
        }
        for &(a, b) in edges {
            qc = qc.rzz(a, b, GateParam::Param(0));
        }
        for q in 0..n {
            qc = qc.rx(q, GateParam::Param(1));
        }
        CircuitSource::Native(qc.measure_all())
    };
    let chain: Vec<(usize, usize)> = (0..7).map(|q| (q, q + 1)).collect();
    // A deeper one: 16 qubits, the 8-qubit chain's layer repeated 8 times.
    let deep: Vec<(usize, usize)> = (0..8).flat_map(|_| (0..15).map(|q| (q, q + 1))).collect();
    let templates = [
        ("qaoa 4q", ring(4, &[(0, 1), (1, 2), (2, 3), (3, 0)])),
        ("chain 8q", ring(8, &chain)),
        ("deep 16q", ring(16, &deep)),
    ];
    println!("threads: {}", rayon::current_num_threads());
    for (name, template) in &templates {
        for n in [2usize, 4, 8, 16, 32, 64, 128, 256, 1024] {
            let candidates: Vec<Vec<f64>> = (0..n)
                .map(|i| vec![0.01 * i as f64, 0.02 * i as f64])
                .collect();
            let time = |parallel: bool| {
                let rounds = (20_000 / n).max(20);
                let start = Instant::now();
                for _ in 0..rounds {
                    let bound: Vec<BoundCircuit> = if parallel {
                        candidates
                            .par_iter()
                            .map(|p| template.bind(p).unwrap())
                            .collect()
                    } else {
                        candidates
                            .iter()
                            .map(|p| template.bind(p).unwrap())
                            .collect()
                    };
                    black_box(bound);
                }
                start.elapsed().as_secs_f64() / rounds as f64 * 1e6
            };
            // Warm the pool and the allocator before timing.
            time(true);
            time(false);
            let (serial, parallel) = (time(false), time(true));
            let CircuitSource::Native(circuit) = template else {
                unreachable!("native templates")
            };
            println!(
                "{name} n={n:>4} ({:>6} instructions): serial {serial:8.2} us  \
                 parallel {parallel:8.2} us  ratio {:5.2}",
                n * circuit.gates().len(),
                serial / parallel
            );
        }
    }
}

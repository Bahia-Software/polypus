//! What the `String`-keyed counts cost on the native training path (issue
//! #429), measured phase by phase beside an integer-keyed prototype.
//!
//! It was written as the "before" of that issue, and describes the path as it
//! was then. Since the change, the native backend keeps integer keys,
//! `Statevector::sample` counts by runs and `expectation_batch` packs a map
//! before reading it. So here the real generation is the integer path, (b) is
//! close to (g), and (f) includes the packing. The string copy is not the old
//! path either: it writes and reads bitstrings around the new sampler and
//! reducer. To time the old path, run this program on a commit before the
//! change.
//!
//! ```text
//! cargo run --release -p polypus-evaluation --example counts_overhead
//! cargo run --release -p polypus-evaluation --example counts_overhead -- --quick
//! cargo run --release -p polypus-evaluation --example counts_overhead -- --json out.json
//! cargo run --release -p polypus-evaluation --example counts_overhead -- \
//!     --qubits 4,8 --shots 100,1000 --repeats 7 --population 32
//! ```
//!
//! (Like the crate's tests, it links libpython: run it with the conda
//! environment's `lib` on `LD_LIBRARY_PATH`.)
//!
//! A training generation on the native backend with a `polypus.Qubo` cost ran
//! `SequentialPlanner::evaluate`: the backend evolved each candidate's circuit,
//! sampled it, keyed the outcomes as bitstrings, the planner validated the
//! maps, and the observable reduced each map to a fitness. The issue was found
//! by review, not measured; this program times each step apart, per circuit,
//! over a population of candidates (one circuit each, `h` on every qubit, a
//! chain of `rzz`, `rx` on every qubit, `measure_all`, angles drawn with a
//! fixed seed):
//!
//! - (a) evolution, `StatevectorSimulator::run`;
//! - (b) sampling, `Statevector::sample`;
//! - (c) projection onto the classical register: `sample_projected`'s second
//!   half, copied and timed alone (`sample_projected` minus (b), a difference
//!   of two medians that the sampler's noise swamps when the projection is
//!   small, is kept in the JSON as `c_difference`);
//! - (d) keying, a copy of the backend's private `format_counts`/`bitstring`;
//! - (e) `validate_run_results` over the population's maps;
//! - (f) `QuboObservable::expectation_batch` over them;
//!
//! and the prototype of an integer-keyed path, written here only:
//!
//! - (g) the same inverse-CDF draws as `sample`, counted by runs (a sorted
//!   sweep below `2^n` shots, a dense tally at or above) instead of one
//!   `HashMap` update per shot;
//! - (h) the projection onto the classical register as `(u64, u64)` pairs in
//!   ascending key order;
//! - (i) the Qubo reduction with bit tests on the integer key, in that order.
//!
//! The phases run in a pool of `--phase-threads` threads (1 by default, so a
//! phase's time is its CPU cost), each repeated `--repeats` times over the
//! whole population; the tables give the median per circuit. The whole
//! generation, `SequentialPlanner::evaluate` on `NativeStatevectorBackend`,
//! is then timed in a pool of `--batch-threads` threads (the global pool's
//! size by default, which `RAYON_NUM_THREADS` sets), and beside it the
//! prototype as a whole generation in the same pool: each circuit evolved,
//! sampled with (g) and projected with (h) inside one `par_iter`, then (i).
//! A third generation, the string path in that same shape (evolution,
//! `sample_projected` and the copied keying per circuit, then
//! `validate_run_results` and `expectation_batch`), separates the two things
//! the real generation adds to the prototype: the backend's and planner's
//! plumbing (real minus string copy) and the keys and sampler (string copy
//! minus prototype). The latter is a measured wall-clock ceiling of the
//! saving at that thread count, where the per-phase ceiling below is a
//! CPU-time one: the evolution does not scale with the threads as the key
//! handling does.
//!
//! The prototype is only worth timing if it computes what the real path does,
//! so before timing each point the program checks, and aborts otherwise:
//! (g) gives the very map `Statevector::sample` gives with the same seed; the
//! copied projection of (c) gives `sample_projected`'s map; (d)
//! gives the very keys `NativeStatevectorBackend::run_circuits` returns, its
//! per-circuit seeds copied from `polypus_backend::stream_seed`; (h) gives the
//! very counts `sample_projected` gives; (i) gives `expectation_batch`'s value
//! bit for bit (`f64::to_bits`), the ascending summation order of contract C-3
//! and #401; and the first `SequentialPlanner::evaluate` of the batch run,
//! and the two copied generations, give that value too.
//!
//! The ceiling of what an integer path could save, per circuit, is
//! `(b − g) + (c + d) + e + (f − h − i)`: the string path costs
//! `a + b + c + d + e + f`, the prototype `a + g + h + i`.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::hint::black_box;
use std::time::Instant;

use polypus_circuit::{ConcreteCircuit, GateInstruction, ParameterizedCircuit};
use polypus_infrastructure::{
    validate_run_results, BoundCircuit, CancelToken, CircuitTask, NativeStatevectorBackend,
    OptLevel, Planner, QuantumBackend, RunParams, SequentialPlanner,
};
use polypus_observable::{CostObservable, QuboObservable};
use polypus_sim::{
    sample_projected, Simulator, SplitMix64, Statevector, StatevectorSimulator, C64,
};
use rayon::prelude::*;

/// The base seed of every point: the backend's, and the circuits' and Qubo's
/// generators are derived from it.
const BASE_SEED: u64 = 429;

/// The phases timed per circuit, in the order of the tables.
const PHASES: [&str; 9] = ["a", "b", "c", "d", "e", "f", "g", "h", "i"];

struct Settings {
    qubits: Vec<usize>,
    shots: Vec<u32>,
    repeats: usize,
    population: usize,
    phase_threads: usize,
    batch_threads: usize,
    min_rep_secs: f64,
    json: Option<String>,
}

fn parse_list<T: std::str::FromStr>(name: &str, value: &str) -> Vec<T> {
    value
        .split(',')
        .map(|v| {
            v.trim()
                .parse()
                .unwrap_or_else(|_| panic!("{name}: a comma-separated list of integers"))
        })
        .collect()
}

fn settings() -> Settings {
    let mut settings = Settings {
        qubits: vec![4, 8, 12, 16, 20, 24],
        shots: vec![100, 1_000, 10_000, 100_000],
        repeats: 5,
        population: 32,
        phase_threads: 1,
        batch_threads: rayon::current_num_threads(),
        min_rep_secs: 0.02,
        json: None,
    };
    let mut quick = false;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = |name: &str| {
            args.next()
                .unwrap_or_else(|| panic!("{name} needs a value"))
        };
        match arg.as_str() {
            "--qubits" => settings.qubits = parse_list("--qubits", &value("--qubits")),
            "--shots" => settings.shots = parse_list("--shots", &value("--shots")),
            "--repeats" => {
                settings.repeats = value("--repeats").parse().expect("--repeats: an integer")
            }
            "--population" => {
                settings.population = value("--population")
                    .parse()
                    .expect("--population: an integer")
            }
            "--phase-threads" => {
                settings.phase_threads = value("--phase-threads")
                    .parse()
                    .expect("--phase-threads: an integer")
            }
            "--batch-threads" => {
                settings.batch_threads = value("--batch-threads")
                    .parse()
                    .expect("--batch-threads: an integer")
            }
            "--min-rep-ms" => {
                let ms: f64 = value("--min-rep-ms")
                    .parse()
                    .expect("--min-rep-ms: a number");
                settings.min_rep_secs = ms / 1e3;
            }
            "--json" => settings.json = Some(value("--json")),
            "--quick" => quick = true,
            other => panic!(
                "unknown argument {other} (--qubits N,.. --shots N,.. --repeats N \
                 --population N --phase-threads N --batch-threads N --min-rep-ms MS \
                 --json FILE --quick)"
            ),
        }
    }
    if quick {
        // Both sampling strategies: n = 4 takes the CDF (shots ≥ 2^n), n = 12
        // with 100 shots the sorted sweep.
        settings.qubits = vec![4, 8, 12];
        settings.shots = vec![100, 10_000];
        settings.repeats = 3;
    }
    assert!(settings.repeats >= 1, "--repeats: at least 1");
    assert!(settings.population >= 1, "--population: at least 1");
    assert!(settings.phase_threads >= 1, "--phase-threads: at least 1");
    assert!(settings.batch_threads >= 1, "--batch-threads: at least 1");
    assert!(
        settings
            .qubits
            .iter()
            .all(|&n| (2..=polypus_sim::MAX_QUBITS).contains(&n)),
        "--qubits: between 2 and {}",
        polypus_sim::MAX_QUBITS
    );
    assert!(
        settings.shots.iter().all(|&s| s >= 1),
        "--shots: at least 1"
    );
    assert!(
        settings.min_rep_secs.is_finite() && settings.min_rep_secs >= 0.0,
        "--min-rep-ms: a non-negative number"
    );
    settings
}

// ── The workload ─────────────────────────────────────────────────────────────

/// The ansatz: `h` on every qubit, `rzz(θ_q)` on `(q, q + 1)`, `rx(φ_q)` on
/// every qubit, `measure_all`. `2n − 1` parameters.
fn ansatz(n: usize) -> ParameterizedCircuit {
    let mut circuit = ParameterizedCircuit::new(n);
    for q in 0..n {
        circuit = circuit.h(q);
    }
    for q in 0..n - 1 {
        circuit = circuit.rzz(q, q + 1, polypus_circuit::Param(q));
    }
    for q in 0..n {
        circuit = circuit.rx(q, polypus_circuit::Param(n - 1 + q));
    }
    circuit.measure_all()
}

/// The population's bound circuits, angles uniform in `[0, 2π)`.
fn population(n: usize, size: usize) -> Vec<ConcreteCircuit> {
    let template = ansatz(n);
    let mut rng = SplitMix64::new(BASE_SEED ^ (n as u64).rotate_left(32));
    (0..size)
        .map(|_| {
            let angles: Vec<f64> = (0..template.num_params())
                .map(|_| rng.next_f64() * std::f64::consts::TAU)
                .collect();
            template
                .assign_parameters(&angles)
                .expect("the ansatz binds its own parameter count")
        })
        .collect()
}

/// A dense Qubo over `n` variables: every linear and every pair weight
/// uniform in `[−1, 1)`, `scale = −1` (a minimisation problem, as the guide
/// builds them). Returned with the integer prototype built from the same
/// coefficients.
fn qubo(n: usize) -> (QuboObservable, IntegerQubo) {
    let mut rng = SplitMix64::new(BASE_SEED ^ 0x5155_424f ^ n as u64);
    let mut weight = || 2.0 * rng.next_f64() - 1.0;
    let linear: Vec<(usize, f64)> = (0..n).map(|i| (i, weight())).collect();
    let mut quadratic = Vec::new();
    for i in 0..n {
        for j in i + 1..n {
            quadratic.push((i, j, weight()));
        }
    }
    let constant = 0.0;
    let scale = -1.0;
    let observable = QuboObservable::new(n, linear.clone(), quadratic.clone(), constant, scale)
        .expect("a finite, bounded Qubo");
    // What `QuboObservable::new` stores: a dense linear vector accumulated from
    // 0.0 (one entry per index here) and the pairs in input order.
    let mut dense = vec![0.0f64; n];
    for (i, c) in linear {
        dense[i] += c;
    }
    let prototype = IntegerQubo {
        num_vars: n,
        linear: dense,
        quadratic: quadratic
            .into_iter()
            .map(|(i, j, w)| (i as u32, j as u32, w))
            .collect(),
        constant,
        scale,
    };
    (observable, prototype)
}

// ── Copies of private pieces of the real path ────────────────────────────────

/// `polypus_backend::stream_seed`: the seed the native backend gives circuit
/// `index` of a run whose base seed is `base`. `polypus-evaluation` does not
/// depend on `polypus-backend`, and `polypus-infrastructure` does not
/// re-export it; if this copy drifted, the key check of every point would
/// fail.
fn stream_seed(base: u64, index: u64) -> u64 {
    let state = SplitMix64::mix(base);
    SplitMix64::mix(state.wrapping_add(index.wrapping_add(1).wrapping_mul(SplitMix64::GAMMA)))
}

/// The native backend's `counts_width` for a circuit without declared
/// registers (`declared_clbits = None`, a builder circuit).
fn counts_width(circuit: &ConcreteCircuit) -> usize {
    match circuit.num_clbits() {
        0 => circuit.num_qubits(),
        c => c,
    }
}

/// The native backend's `bitstring`, character by character.
fn bitstring(state: usize, width: usize) -> String {
    (0..width)
        .rev()
        .map(|i| {
            if i < polypus_sim::MAX_CLBITS && (state >> i) & 1 == 1 {
                '1'
            } else {
                '0'
            }
        })
        .collect()
}

/// The native backend's `format_counts`.
fn format_counts(circuit: &ConcreteCircuit, raw: HashMap<usize, u64>) -> HashMap<String, u64> {
    let width = counts_width(circuit);
    raw.into_iter()
        .map(|(state, count)| (bitstring(state, width), count))
        .collect()
}

// ── The integer-keyed prototype ──────────────────────────────────────────────

/// (g): `Statevector::sample`'s draws, counted by runs. Returns the observed
/// basis states with their counts, in ascending order.
///
/// The draws, the cumulative sums and the index each draw lands on are
/// `sample`'s own (`runs_with_cdf` at or above `2^n` shots, `runs_sorted`
/// below, `measure.rs`), and so is the counting since #429: a dense tally over
/// the `2^n` states (the same size as the CDF already held) or, over the sorted
/// draws, one push per run of equal indices.
fn sample_runs(amplitudes: &[C64], shots: usize, rng: &mut SplitMix64) -> Vec<(usize, u64)> {
    if shots == 0 || amplitudes.is_empty() {
        return Vec::new();
    }
    let last = amplitudes.len() - 1;
    if shots >= amplitudes.len() {
        let mut cdf = Vec::with_capacity(amplitudes.len());
        let mut acc = 0.0;
        for amp in amplitudes {
            acc += amp.norm_sqr();
            cdf.push(acc);
        }
        let total = acc;
        let mut tally = vec![0u64; amplitudes.len()];
        for _ in 0..shots {
            let r = rng.next_f64() * total;
            tally[cdf.partition_point(|&c| c < r).min(last)] += 1;
        }
        return tally
            .into_iter()
            .enumerate()
            .filter(|&(_, count)| count != 0)
            .collect();
    }

    let mut total = 0.0;
    for amp in amplitudes {
        total += amp.norm_sqr();
    }
    let mut draws: Vec<f64> = (0..shots).map(|_| rng.next_f64() * total).collect();
    draws.sort_unstable_by(f64::total_cmp);

    let mut runs: Vec<(usize, u64)> = Vec::new();
    let mut amps = amplitudes.iter();
    let mut idx = 0usize;
    let mut acc = match amps.next() {
        Some(first) => 0.0 + first.norm_sqr(),
        None => return runs,
    };
    // `runs_sorted` sends a NaN draw to state 0.
    let mut nan = 0u64;
    let mut run = (0usize, 0u64);
    for r in draws {
        if r.is_nan() {
            nan += 1;
            continue;
        }
        while acc < r && idx < last {
            match amps.next() {
                Some(amp) => {
                    acc += amp.norm_sqr();
                    idx += 1;
                }
                None => break,
            }
        }
        if run.1 > 0 && run.0 == idx {
            run.1 += 1;
        } else {
            if run.1 > 0 {
                runs.push(run);
            }
            run = (idx, 1);
        }
    }
    if run.1 > 0 {
        runs.push(run);
    }
    if nan > 0 {
        match runs.first_mut() {
            Some(first) if first.0 == 0 => first.1 += nan,
            _ => runs.insert(0, (0, nan)),
        }
    }
    runs
}

/// `sample_projected`'s classical writes: `(qubit, cbit)` in program order,
/// `MeasureAll` expanded where it appears.
fn measured_bits(circuit: &ConcreteCircuit) -> Vec<(usize, usize)> {
    let mut measured: Vec<(usize, usize)> = Vec::new();
    for gate in circuit.gates() {
        match gate {
            GateInstruction::Measure { qubit, cbit } => measured.push((*qubit, *cbit)),
            GateInstruction::MeasureAll => {
                measured.extend((0..circuit.num_qubits()).map(|q| (q, q)))
            }
            _ => {}
        }
    }
    measured
}

/// (c): the projection half of `sample_projected`, copied, over the map
/// `Statevector::sample` returned. Timed by itself because `sample_projected`
/// minus `sample` is the difference of two medians, which the sampler's
/// noise swamps when the projection is small (few distinct states).
fn project_map(circuit: &ConcreteCircuit, raw: HashMap<usize, u64>) -> HashMap<usize, u64> {
    let measured = measured_bits(circuit);
    if measured.is_empty() {
        return raw;
    }
    let mut counts = HashMap::new();
    for (state, c) in raw {
        let mut key = 0usize;
        for &(qubit, cbit) in &measured {
            let bit = (state >> qubit) & 1;
            key = (key & !(1usize << cbit)) | (bit << cbit);
        }
        *counts.entry(key).or_insert(0) += c;
    }
    counts
}

/// (h): project the sampled states onto `circuit`'s classical register, as
/// `sample_projected` does (writes in program order, the last one wins),
/// and return `(key, count)` in ascending key order.
fn project_sorted(circuit: &ConcreteCircuit, runs: Vec<(usize, u64)>) -> Vec<(u64, u64)> {
    let measured = measured_bits(circuit);
    if measured.is_empty() {
        return runs.into_iter().map(|(s, c)| (s as u64, c)).collect();
    }
    let mut keyed: Vec<(u64, u64)> = runs
        .into_iter()
        .map(|(state, count)| {
            let mut key = 0usize;
            for &(qubit, cbit) in &measured {
                let bit = (state >> qubit) & 1;
                key = (key & !(1usize << cbit)) | (bit << cbit);
            }
            (key as u64, count)
        })
        .collect();
    // A projection can send several states to one key and reorder them.
    keyed.sort_unstable_by_key(|&(key, _)| key);
    keyed.dedup_by(|later, kept| {
        if later.0 == kept.0 {
            kept.1 += later.1;
            true
        } else {
            false
        }
    });
    keyed
}

/// (i): `QuboObservable` over integer keys. The arithmetic is
/// `QuboObservable::eval_bits` / `expectation_one`'s, operation for operation,
/// so the value is the same `f64`: a bit test gives the same `0.0`/`1.0` as
/// reading the key's byte.
struct IntegerQubo {
    num_vars: usize,
    linear: Vec<f64>,
    quadratic: Vec<(u32, u32, f64)>,
    constant: f64,
    scale: f64,
}

impl IntegerQubo {
    fn eval(&self, state: u64) -> f64 {
        let mut acc = self.constant;
        for (i, &coefficient) in self.linear.iter().enumerate() {
            let xi = ((state >> i) & 1) as f64;
            acc += coefficient * xi;
        }
        for &(i, j, wq) in &self.quadratic {
            let xi = ((state >> i) & 1) as f64;
            let xj = ((state >> j) & 1) as f64;
            acc += wq * xi * xj;
        }
        acc * self.scale
    }

    /// One candidate's count-weighted mean, its counts in ascending key order
    /// (C-3, #401). `None` when the key width is narrower than the problem or
    /// the total overflows `u64`, the observable's two errors.
    fn expectation_one(&self, width: usize, counts: &[(u64, u64)]) -> Option<f64> {
        if width < self.num_vars {
            return None;
        }
        let mut num = 0.0f64;
        let mut den = 0u64;
        for &(key, n) in counts {
            num += self.eval(key) * n as f64;
            den = den.checked_add(n)?;
        }
        Some(if den == 0 { 0.0 } else { num / den as f64 })
    }

    fn expectation_batch(&self, width: usize, counts: &[Vec<(u64, u64)>]) -> Vec<f64> {
        counts
            .par_iter()
            .map(|c| {
                self.expectation_one(width, c)
                    .expect("keys as wide as the problem, a total within u64")
            })
            .collect()
    }
}

// ── Timing ───────────────────────────────────────────────────────────────────

/// Median and coefficient of variation (sample standard deviation over the
/// mean) of a set of times.
#[derive(Clone, Copy, Default)]
struct Stat {
    median: f64,
    cv: f64,
}

fn stat(samples: &[f64]) -> Stat {
    let mut sorted = samples.to_vec();
    sorted.sort_unstable_by(f64::total_cmp);
    let len = sorted.len();
    let median = if len % 2 == 1 {
        sorted[len / 2]
    } else {
        0.5 * (sorted[len / 2 - 1] + sorted[len / 2])
    };
    let mean = sorted.iter().sum::<f64>() / len as f64;
    let cv = if len < 2 || mean == 0.0 {
        0.0
    } else {
        let var = sorted.iter().map(|t| (t - mean).powi(2)).sum::<f64>() / (len - 1) as f64;
        var.sqrt() / mean
    };
    Stat { median, cv }
}

/// Time `repeats` repetitions of `body`, returning the seconds of one call in
/// each. Each call consumes an input made beforehand, untimed, by `prepare`
/// (a clone the timed step would otherwise have to make).
///
/// A first, untimed call warms up and sizes the repetitions: a repetition
/// runs `body` as many times as fit in `min_secs` (at least once) and
/// reports their mean, so that a step of a few microseconds is not timed
/// against the clock's own resolution and jitter. The outputs are dropped
/// after the clock stops, so no repetition times a deallocation.
fn time<P, F, R>(
    repeats: usize,
    min_secs: f64,
    mut prepare: impl FnMut() -> P,
    mut body: F,
) -> Vec<f64>
where
    F: FnMut(P) -> R,
{
    let input = prepare();
    let start = Instant::now();
    let out = body(input);
    let once = start.elapsed().as_secs_f64();
    drop(black_box(out));
    let inner = if once >= min_secs {
        1
    } else {
        ((min_secs / once.max(1e-9)).ceil() as usize).clamp(1, 1_000_000)
    };
    (0..repeats)
        .map(|_| {
            let inputs: Vec<P> = (0..inner).map(|_| prepare()).collect();
            let mut outs = Vec::with_capacity(inner);
            let start = Instant::now();
            for input in inputs {
                outs.push(body(input));
            }
            let elapsed = start.elapsed().as_secs_f64();
            drop(black_box(outs));
            elapsed / inner as f64
        })
        .collect()
}

// ── One point of the sweep ───────────────────────────────────────────────────

/// One `(n, shots)` point: per-circuit medians of every phase, in seconds.
struct Point {
    qubits: usize,
    shots: u32,
    /// `PHASES[k]`'s median per circuit and its spread across repetitions.
    phases: [Stat; 9],
    /// `sample_projected` minus `sample`, median from median: (c) as the
    /// difference of the two timings, beside the direct one in `phases`.
    c_difference: f64,
    /// Distinct keys per circuit, averaged over the population.
    distinct_keys: f64,
    /// One whole `SequentialPlanner::evaluate` of the population.
    batch: Stat,
    /// The string path's whole generation without the backend and planner,
    /// in the same pool and shape as `integer_batch`.
    string_batch: Stat,
    /// The integer prototype's whole generation in the same pool.
    integer_batch: Stat,
}

impl Point {
    fn phase(&self, name: &str) -> f64 {
        let k = PHASES
            .iter()
            .position(|&p| p == name)
            .expect("a phase name");
        self.phases[k].median
    }

    /// `a + b + c + d + e + f`, the string path per circuit.
    fn string_path(&self) -> f64 {
        ["a", "b", "c", "d", "e", "f"]
            .iter()
            .map(|p| self.phase(p))
            .sum()
    }

    /// `(b − g) + (c + d) + e + (f − h − i)`.
    fn ceiling(&self) -> f64 {
        (self.phase("b") - self.phase("g"))
            + (self.phase("c") + self.phase("d"))
            + self.phase("e")
            + (self.phase("f") - self.phase("h") - self.phase("i"))
    }
}

/// The checks that make the prototype's times meaningful (see the module
/// docs). Panics, before anything is timed, on the first mismatch.
fn check_point(
    n: usize,
    shots: u32,
    circuits: &[ConcreteCircuit],
    states: &[Statevector],
    seeds: &[u64],
    observable: &QuboObservable,
    prototype: &IntegerQubo,
    batch_pool: &rayon::ThreadPool,
) -> Vec<f64> {
    let s = shots as usize;
    let backend_counts = batch_pool.install(|| {
        let backend = NativeStatevectorBackend::new(BASE_SEED);
        let bound: Vec<BoundCircuit> = circuits
            .iter()
            .map(|c| BoundCircuit::Native(c.clone()))
            .collect();
        backend
            .run_circuits(&bound, &run_params(shots))
            .expect("the native backend runs the population")
    });
    let mut keyed = Vec::with_capacity(circuits.len());
    let mut integer = Vec::with_capacity(circuits.len());
    for (k, ((circuit, sv), &seed)) in circuits.iter().zip(states).zip(seeds).enumerate() {
        let raw = sample_projected(circuit, sv, s, seed).expect("a measure_all circuit");

        assert!(
            project_map(circuit, sv.sample(s, &mut SplitMix64::new(seed))) == raw,
            "n={n} shots={shots} circuit {k}: the copied projection does not give \
             sample_projected's map"
        );

        let keys = format_counts(circuit, raw.clone());
        assert!(
            keys == backend_counts[k],
            "n={n} shots={shots} circuit {k}: the copied keying does not give the backend's keys"
        );

        let runs = sample_runs(sv.amplitudes(), s, &mut SplitMix64::new(seed));
        let as_map: HashMap<usize, u64> = runs.iter().copied().collect();
        assert!(
            as_map == sv.sample(s, &mut SplitMix64::new(seed)),
            "n={n} shots={shots} circuit {k}: the run-length sampler does not give sample's map"
        );
        assert!(
            runs.windows(2).all(|w| w[0].0 < w[1].0),
            "n={n} shots={shots} circuit {k}: the run-length sampler is not ascending"
        );

        let projected = project_sorted(circuit, runs);
        let mut expected: Vec<(u64, u64)> = raw.iter().map(|(&k, &c)| (k as u64, c)).collect();
        expected.sort_unstable();
        assert!(
            projected == expected,
            "n={n} shots={shots} circuit {k}: the integer projection does not give \
             sample_projected's counts"
        );

        keyed.push(keys);
        integer.push(projected);
    }
    validate_run_results(&keyed, circuits.len(), shots)
        .expect("the copied keys pass the planner's validation");

    let real = observable
        .expectation_batch(&keyed)
        .expect("the Qubo reduces the keys");
    let ours = prototype.expectation_batch(counts_width(&circuits[0]), &integer);
    for (k, (r, o)) in real.iter().zip(&ours).enumerate() {
        assert!(
            r.to_bits() == o.to_bits(),
            "n={n} shots={shots} circuit {k}: integer Qubo {o:e} is not the observable's {r:e} \
             bit for bit"
        );
    }
    real
}

fn run_params(shots: u32) -> RunParams {
    RunParams {
        id: "counts-overhead".to_string(),
        shots,
        seed: Some(BASE_SEED),
        opt_level: OptLevel::default(),
    }
}

/// Every point of one qubit count. After (a) is timed, the population is
/// evolved once more, untimed, and those statevectors feed every shot count.
fn measure_qubits(
    settings: &Settings,
    n: usize,
    phase_pool: &rayon::ThreadPool,
    batch_pool: &rayon::ThreadPool,
) -> Vec<Point> {
    let circuits = population(n, settings.population);
    let (observable, prototype) = qubo(n);
    let width = counts_width(&circuits[0]);
    let p = circuits.len() as f64;
    // The backend's simulator inside a population batch: gate kernels off,
    // the across-circuit `par_iter` owns the cores (`gate_parallel_threshold`).
    let simulator = StatevectorSimulator {
        parallel_threshold: usize::MAX,
        ..StatevectorSimulator::new()
    };

    let r = settings.repeats;
    let m = settings.min_rep_secs;
    let evolve = || -> Vec<Statevector> {
        circuits
            .iter()
            .map(|c| simulator.run(c).expect("the ansatz simulates"))
            .collect()
    };
    let (evolution, states) = phase_pool.install(|| (time(r, m, || (), |()| evolve()), evolve()));

    let seeds: Vec<u64> = (0..circuits.len() as u64)
        .map(|k| stream_seed(BASE_SEED, k))
        .collect();

    let mut measured = Vec::new();
    for &shots in &settings.shots {
        let s = shots as usize;
        let reference = check_point(
            n,
            shots,
            &circuits,
            &states,
            &seeds,
            &observable,
            &prototype,
            batch_pool,
        );

        let per_circuit = |times: Vec<f64>| -> Vec<f64> { times.iter().map(|t| t / p).collect() };
        let timed = phase_pool.install(|| {
            let sample = time(
                r,
                m,
                || (),
                |()| {
                    states
                        .iter()
                        .zip(&seeds)
                        .map(|(sv, &seed)| sv.sample(s, &mut SplitMix64::new(seed)))
                        .collect::<Vec<_>>()
                },
            );
            let projected = time(
                r,
                m,
                || (),
                |()| {
                    circuits
                        .iter()
                        .zip(&states)
                        .zip(&seeds)
                        .map(|((c, sv), &seed)| {
                            sample_projected(c, sv, s, seed).expect("a measure_all circuit")
                        })
                        .collect::<Vec<_>>()
                },
            );
            let sampled: Vec<HashMap<usize, u64>> = states
                .iter()
                .zip(&seeds)
                .map(|(sv, &seed)| sv.sample(s, &mut SplitMix64::new(seed)))
                .collect();
            let projection_alone = time(
                r,
                m,
                || sampled.clone(),
                |sampled| {
                    circuits
                        .iter()
                        .zip(sampled)
                        .map(|(c, raw)| project_map(c, raw))
                        .collect::<Vec<_>>()
                },
            );
            let raws: Vec<HashMap<usize, u64>> = circuits
                .iter()
                .zip(&states)
                .zip(&seeds)
                .map(|((c, sv), &seed)| {
                    sample_projected(c, sv, s, seed).expect("a measure_all circuit")
                })
                .collect();
            let keying = time(
                r,
                m,
                || raws.clone(),
                |raws| {
                    circuits
                        .iter()
                        .zip(raws)
                        .map(|(c, raw)| format_counts(c, raw))
                        .collect::<Vec<_>>()
                },
            );
            let keyed: Vec<HashMap<String, u64>> = circuits
                .iter()
                .zip(raws)
                .map(|(c, raw)| format_counts(c, raw))
                .collect();
            let validation = time(
                r,
                m,
                || (),
                |()| validate_run_results(&keyed, circuits.len(), shots).expect("valid counts"),
            );
            let reduction = time(
                r,
                m,
                || (),
                |()| {
                    observable
                        .expectation_batch(&keyed)
                        .expect("the Qubo reduces the keys")
                },
            );
            let runs_sample = time(
                r,
                m,
                || (),
                |()| {
                    states
                        .iter()
                        .zip(&seeds)
                        .map(|(sv, &seed)| {
                            sample_runs(sv.amplitudes(), s, &mut SplitMix64::new(seed))
                        })
                        .collect::<Vec<_>>()
                },
            );
            let runs: Vec<Vec<(usize, u64)>> = states
                .iter()
                .zip(&seeds)
                .map(|(sv, &seed)| sample_runs(sv.amplitudes(), s, &mut SplitMix64::new(seed)))
                .collect();
            let projection = time(
                r,
                m,
                || runs.clone(),
                |runs| {
                    circuits
                        .iter()
                        .zip(runs)
                        .map(|(c, run)| project_sorted(c, run))
                        .collect::<Vec<_>>()
                },
            );
            let integer: Vec<Vec<(u64, u64)>> = circuits
                .iter()
                .zip(runs)
                .map(|(c, run)| project_sorted(c, run))
                .collect();
            let integer_reduction = time(
                r,
                m,
                || (),
                |()| prototype.expectation_batch(width, &integer),
            );
            let distinct = keyed.iter().map(HashMap::len).sum::<usize>() as f64 / p;
            (
                [
                    sample,
                    projected,
                    projection_alone,
                    keying,
                    validation,
                    reduction,
                    runs_sample,
                    projection,
                    integer_reduction,
                ],
                distinct,
            )
        });
        let ([b, bc, c, d, e, f, g, h, i], distinct) = timed;

        // The brief's (c), `sample_projected` minus `sample`, median from
        // median: kept beside the direct timing as a cross-check.
        let b_stat = stat(&per_circuit(b));
        let c_difference = stat(&per_circuit(bc)).median - b_stat.median;

        let phases = [
            stat(&per_circuit(evolution.clone())),
            b_stat,
            stat(&per_circuit(c)),
            stat(&per_circuit(d)),
            stat(&per_circuit(e)),
            stat(&per_circuit(f)),
            stat(&per_circuit(g)),
            stat(&per_circuit(h)),
            stat(&per_circuit(i)),
        ];
        measured.push((shots, phases, c_difference, distinct, reference));
    }
    // The batch runs allocate their own statevectors: free these first.
    drop(states);

    let mut points = Vec::new();
    for (shots, phases, c_difference, distinct_keys, reference) in measured {
        // The whole generation, as training runs it. A fresh backend's first
        // call seeds circuit `k` with `stream_seed(BASE_SEED, k)`, the seeds
        // above, so its fitness must be the checked reference.
        let batch = batch_pool.install(|| {
            let backend = NativeStatevectorBackend::new(BASE_SEED);
            let bound: Vec<BoundCircuit> = circuits
                .iter()
                .map(|c| BoundCircuit::Native(c.clone()))
                .collect();
            let tasks: Vec<CircuitTask<'_>> = bound
                .iter()
                .map(|circuit| CircuitTask { circuit, shots })
                .collect();
            let params = run_params(shots);
            let cancel = CancelToken::default();
            let first = SequentialPlanner
                .evaluate(&backend, &tasks, &observable, &params, &cancel)
                .expect("the population evaluates");
            assert!(
                first
                    .iter()
                    .zip(&reference)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "n={n} shots={shots}: SequentialPlanner::evaluate does not give the checked \
                 fitness"
            );
            // The timed calls reuse this backend, whose seed stream has moved
            // past the first call's block: they sample other draws of the same
            // distributions than the checked reference and the two copies
            // below. The distinct keys per call, and so the work, vary around
            // the same mean; the medians are comparable.
            let real = time(
                r,
                m,
                || (),
                |()| {
                    SequentialPlanner
                        .evaluate(&backend, &tasks, &observable, &params, &cancel)
                        .expect("the population evaluates")
                },
            );

            // The integer prototype as a whole generation in the same pool:
            // (a) + (g) + (h) + (i), one circuit per task as the backend's
            // `par_iter` runs them. It must give the same fitness.
            let s = shots as usize;
            let integer_generation = || {
                let counts: Vec<Vec<(u64, u64)>> = circuits
                    .par_iter()
                    .zip(&seeds)
                    .map(|(c, &seed)| {
                        let sv = simulator.run(c).expect("the ansatz simulates");
                        let runs = sample_runs(sv.amplitudes(), s, &mut SplitMix64::new(seed));
                        drop(sv);
                        project_sorted(c, runs)
                    })
                    .collect();
                prototype.expectation_batch(width, &counts)
            };
            assert!(
                integer_generation()
                    .iter()
                    .zip(&reference)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "n={n} shots={shots}: the integer generation does not give the checked fitness"
            );
            let integer = time(r, m, || (), |()| integer_generation());

            // The string path in that same shape: (a) + `sample_projected` +
            // (d) per circuit, then (e) and (f) over the population. Against
            // the real generation it isolates the backend's and the planner's
            // plumbing; against the integer one, what the keys and the sampler
            // cost in the same shape.
            let string_generation = || {
                let counts: Vec<HashMap<String, u64>> = circuits
                    .par_iter()
                    .zip(&seeds)
                    .map(|(c, &seed)| {
                        let sv = simulator.run(c).expect("the ansatz simulates");
                        let raw = sample_projected(c, &sv, s, seed).expect("a measure_all circuit");
                        drop(sv);
                        format_counts(c, raw)
                    })
                    .collect();
                validate_run_results(&counts, circuits.len(), shots).expect("valid counts");
                observable
                    .expectation_batch(&counts)
                    .expect("the Qubo reduces the keys")
            };
            assert!(
                string_generation()
                    .iter()
                    .zip(&reference)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "n={n} shots={shots}: the string generation does not give the checked fitness"
            );
            let string = time(r, m, || (), |()| string_generation());
            (real, string, integer)
        });
        let (batch, string_batch, integer_batch) = batch;

        let point = Point {
            qubits: n,
            shots,
            phases,
            c_difference,
            distinct_keys,
            batch: stat(&batch),
            string_batch: stat(&string_batch),
            integer_batch: stat(&integer_batch),
        };
        eprintln!(
            "n={n:>2} shots={shots:>6}: string path {:>10.2} µs/circuit, ceiling {:>6.2} %, \
             batch {:>9.3} ms",
            point.string_path() * 1e6,
            100.0 * point.ceiling() / point.string_path(),
            point.batch.median * 1e3
        );
        points.push(point);
    }
    points
}

// ── Output ───────────────────────────────────────────────────────────────────

fn report(settings: &Settings, points: &[Point]) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "# counts_overhead: population {}, {} repetitions of at least {} ms, phases on {} \
         thread(s), batch on {}",
        settings.population,
        settings.repeats,
        settings.min_rep_secs * 1e3,
        settings.phase_threads,
        settings.batch_threads
    );
    let _ = writeln!(
        out,
        "# per circuit, median, µs (in parentheses: % of the string path a+b+c+d+e+f)"
    );
    let _ = writeln!(
        out,
        "{:>3} {:>7} {:>8} | {:>20} {:>18} {:>18} {:>18} {:>18} {:>18} | {:>10} {:>10} {:>10} | {:>10} {:>16} | {:>11} {:>11} {:>11} {:>7}",
        "n", "shots", "keys", "a evol", "b sample", "c project", "d keys", "e validate", "f qubo",
        "g runs", "h int key", "i int qubo", "string", "ceiling", "batch ms", "str ms", "int ms", "saved"
    );
    for pt in points {
        let total = pt.string_path();
        let cell = |p: &str| {
            let v = pt.phase(p);
            format!("{:.2} ({:.1}%)", v * 1e6, 100.0 * v / total)
        };
        let _ = writeln!(
            out,
            "{:>3} {:>7} {:>8.0} | {:>20} {:>18} {:>18} {:>18} {:>18} {:>18} | {:>10.2} {:>10.2} {:>10.2} | {:>10.2} {:>16} | {:>11.3} {:>11.3} {:>11.3} {:>7}",
            pt.qubits,
            pt.shots,
            pt.distinct_keys,
            cell("a"),
            cell("b"),
            cell("c"),
            cell("d"),
            cell("e"),
            cell("f"),
            pt.phase("g") * 1e6,
            pt.phase("h") * 1e6,
            pt.phase("i") * 1e6,
            total * 1e6,
            format!(
                "{:.2} ({:.1}%)",
                pt.ceiling() * 1e6,
                100.0 * pt.ceiling() / total
            ),
            pt.batch.median * 1e3,
            pt.string_batch.median * 1e3,
            pt.integer_batch.median * 1e3,
            format!(
                "{:.1}%",
                100.0 * (1.0 - pt.integer_batch.median / pt.string_batch.median)
            ),
        );
    }
    let spreads: Vec<(f64, &str, usize, u32)> = points
        .iter()
        .flat_map(|pt| {
            PHASES
                .iter()
                .zip(&pt.phases)
                .map(move |(name, s)| (s.cv, *name, pt.qubits, pt.shots))
                .chain(std::iter::once((pt.batch.cv, "batch", pt.qubits, pt.shots)))
                .chain(std::iter::once((
                    pt.string_batch.cv,
                    "string batch",
                    pt.qubits,
                    pt.shots,
                )))
                .chain(std::iter::once((
                    pt.integer_batch.cv,
                    "integer batch",
                    pt.qubits,
                    pt.shots,
                )))
        })
        .collect();
    if let Some((cv, name, n, shots)) = spreads.iter().max_by(|a, b| a.0.total_cmp(&b.0)) {
        let _ = writeln!(
            out,
            "# largest coefficient of variation: {:.1} % (phase {name}, n={n}, shots={shots})",
            100.0 * cv
        );
    }
    for (cv, name, n, shots) in spreads.iter().filter(|s| s.0 > 0.10) {
        let _ = writeln!(
            out,
            "# coefficient of variation above 10 %: {:.1} % (phase {name}, n={n}, shots={shots})",
            100.0 * cv
        );
    }
    out
}

fn json(settings: &Settings, points: &[Point]) -> String {
    let mut out = String::new();
    let _ = write!(
        out,
        "{{\"population\": {}, \"repeats\": {}, \"phase_threads\": {}, \"batch_threads\": {}, \
         \"min_rep_secs\": {}, \"base_seed\": {BASE_SEED}, \"unit\": \"seconds per circuit \
         (phases), seconds per population (batch)\", \"points\": [",
        settings.population,
        settings.repeats,
        settings.phase_threads,
        settings.batch_threads,
        settings.min_rep_secs
    );
    for (k, pt) in points.iter().enumerate() {
        if k > 0 {
            out.push_str(", ");
        }
        let _ = write!(
            out,
            "{{\"qubits\": {}, \"shots\": {}, \"distinct_keys\": {}, \"c_difference\": {:e}, ",
            pt.qubits, pt.shots, pt.distinct_keys, pt.c_difference
        );
        for (name, s) in PHASES.iter().zip(&pt.phases) {
            let _ = write!(
                out,
                "\"{name}\": {{\"median\": {:e}, \"cv\": {}}}, ",
                s.median, s.cv
            );
        }
        let _ = write!(
            out,
            "\"string_path\": {:e}, \"ceiling\": {:e}, \"batch\": {{\"median\": {:e}, \"cv\": {}}}, \
             \"string_batch\": {{\"median\": {:e}, \"cv\": {}}}, \
             \"integer_batch\": {{\"median\": {:e}, \"cv\": {}}}}}",
            pt.string_path(),
            pt.ceiling(),
            pt.batch.median,
            pt.batch.cv,
            pt.string_batch.median,
            pt.string_batch.cv,
            pt.integer_batch.median,
            pt.integer_batch.cv
        );
    }
    out.push_str("]}\n");
    out
}

fn main() {
    let settings = settings();
    let phase_pool = rayon::ThreadPoolBuilder::new()
        .num_threads(settings.phase_threads)
        .build()
        .expect("a phase thread pool");
    let batch_pool = rayon::ThreadPoolBuilder::new()
        .num_threads(settings.batch_threads)
        .build()
        .expect("a batch thread pool");
    let started = Instant::now();
    let mut points = Vec::new();
    for &n in &settings.qubits {
        points.extend(measure_qubits(&settings, n, &phase_pool, &batch_pool));
    }
    print!("{}", report(&settings, &points));
    println!(
        "# every check passed; {:.1} s",
        started.elapsed().as_secs_f64()
    );
    if let Some(path) = &settings.json {
        std::fs::write(path, json(&settings, &points)).expect("the JSON file is writable");
    }
}

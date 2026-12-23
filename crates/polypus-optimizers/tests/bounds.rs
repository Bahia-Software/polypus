//! Per-parameter bounds, the `parameter_bounds` field every optimizer takes
//! (contract C-5).
//!
//! The oracles record every batch, so a test can check what an optimizer
//! actually evaluated: with a box, every candidate (finite-difference, SPSA
//! and Rotosolve probes included) lies inside it, `Wrap` keeps it in the
//! half-open box and wraps a starting point, `Clip` refuses a starting point
//! outside it and searches up to its edges, and a box of the wrong length or a
//! refused point reaches no oracle. Without a box nothing changes: the pinned
//! outcomes of the other test files run with `parameter_bounds: None`.

use polypus_circuit::rng::SplitMix64;
use polypus_optimizers::{
    AdamRule, AlgorithmAdam, AlgorithmAdamArgs, AlgorithmCmaEs, AlgorithmCmaEsArgs,
    AlgorithmDifferentialEvolution, AlgorithmDifferentialEvolutionArgs, AlgorithmExternal,
    AlgorithmExternalArgs, AlgorithmPSO, AlgorithmPSOArgs, AlgorithmQNG, AlgorithmQNGArgs,
    AlgorithmRotosolve, AlgorithmRotosolveArgs, AlgorithmSPSA, AlgorithmSPSAArgs, AskTell,
    AskTellError, Bounds, BoundsMode, DeStrategy, EvaluationOracle, FiniteDifferenceGradient,
    GradientOracle, OptimizationOutcome, Optimizer, OptimizerError, VarianceOracle,
};
use std::f64::consts::PI;
use std::sync::{Arc, Mutex};

const LOWER: [f64; 3] = [0.2, -3.0, 5.0];
const UPPER: [f64; 3] = [0.9, -2.5, 7.0];
/// Where `pull` peaks: outside the box in every coordinate, so the search
/// presses against its edges.
const TARGET: [f64; 3] = [2.0, 0.0, 4.0];
/// The best point of the box for `pull`.
const CORNER: [f64; 3] = [0.9, -2.5, 5.0];

const ALL: [&str; 10] = [
    "rand1bin",
    "shade",
    "lshade",
    "pso",
    "cmaes",
    "qng",
    "adam",
    "spsa",
    "rotosolve",
    "external",
];
const MODES: [BoundsMode; 2] = [BoundsMode::Wrap, BoundsMode::Clip];

/// `-Σ (xᵢ − TARGETᵢ)²`.
fn pull(x: &[f64]) -> f64 {
    -x.iter()
        .zip(TARGET)
        .map(|(v, t)| (v - t) * (v - t))
        .sum::<f64>()
}

fn the_box(mode: BoundsMode) -> Bounds {
    Bounds::new(LOWER.to_vec(), UPPER.to_vec(), mode).expect("a valid box")
}

/// [`the_box`], except for Rotosolve under `Wrap`, whose box must span whole
/// periods (2π) of its parameters.
fn box_for(name: &str, mode: BoundsMode) -> Bounds {
    if name != "rotosolve" || mode != BoundsMode::Wrap {
        return the_box(mode);
    }
    let upper = LOWER.iter().map(|lo| lo + 2.0 * PI).collect();
    Bounds::new(LOWER.to_vec(), upper, mode).expect("a valid box")
}

type Batches = Arc<Mutex<Vec<Vec<Vec<f64>>>>>;

/// Scores `fitness` and records every batch.
struct Recorder {
    fitness: fn(&[f64]) -> f64,
    batches: Batches,
}

impl EvaluationOracle for Recorder {
    fn evaluate_batch(&self, candidates: &[Vec<f64>]) -> Vec<f64> {
        self.batches.lock().unwrap().push(candidates.to_vec());
        candidates.iter().map(|c| (self.fitness)(c)).collect()
    }
}

struct ConstVariance;

impl VarianceOracle for ConstVariance {
    fn variance(&self, _theta: &[f64], _param_index: usize) -> f64 {
        1.0
    }
}

/// A random search proposing three batches of four points in `[-10, 10)³`,
/// well outside the box, then nothing; it records what it is told.
struct WideSearch {
    rng: SplitMix64,
    asks: usize,
    told: Arc<Mutex<Vec<Vec<f64>>>>,
}

impl AskTell for WideSearch {
    fn ask(&mut self) -> Result<Option<Vec<Vec<f64>>>, AskTellError> {
        if self.asks == 3 {
            return Ok(None);
        }
        self.asks += 1;
        let batch = (0..4)
            .map(|_| (0..3).map(|_| -10.0 + 20.0 * self.rng.next_f64()).collect())
            .collect();
        Ok(Some(batch))
    }

    fn tell(&mut self, candidates: &[Vec<f64>], _values: &[f64]) -> Result<(), AskTellError> {
        self.told.lock().unwrap().extend(candidates.iter().cloned());
        Ok(())
    }
}

/// One small run of the optimizer `name` over `fitness`, with the given box
/// and starting point, and every batch its oracle was handed.
fn run(
    name: &str,
    fitness: fn(&[f64]) -> f64,
    bounds: Option<Bounds>,
    point: Option<Vec<f64>>,
    seed: u64,
) -> (Result<OptimizationOutcome, OptimizerError>, Batches) {
    run_sized(name, fitness, bounds, point, seed, 3, 8)
}

fn run_sized(
    name: &str,
    fitness: fn(&[f64]) -> f64,
    bounds: Option<Bounds>,
    point: Option<Vec<f64>>,
    seed: u64,
    dims: u32,
    budget: u32,
) -> (Result<OptimizationOutcome, OptimizerError>, Batches) {
    let batches = Batches::default();
    let recorder = Arc::new(Recorder {
        fitness,
        batches: Arc::clone(&batches),
    });
    let oracle: Box<dyn EvaluationOracle> = Box::new(Arc::clone(&recorder));
    let result = match name {
        "rand1bin" | "shade" | "lshade" => AlgorithmDifferentialEvolution.optimize_with_strategy(
            name.parse::<DeStrategy>().expect("a strategy name"),
            AlgorithmDifferentialEvolutionArgs {
                oracle,
                population_size: 8,
                generations: budget,
                dimensions: dims,
                tolerance: 0.0,
                patience: 1_000,
                seed: Some(seed),
                initial_point: point,
                mutation_factor: None,
                crossover_rate: None,
                parameter_bounds: bounds,
            },
        ),
        "pso" => AlgorithmPSO.optimize(AlgorithmPSOArgs {
            oracle,
            // A swarm of 8 can stall short of the corner, box or no box.
            population_size: 20,
            generations: budget,
            dimensions: dims,
            bounds: (-PI, PI),
            inertia_weight: 0.5,
            cognitive_weight: 1.0,
            social_weight: 1.0,
            tolerance: 0.0,
            seed: Some(seed),
            initial_point: point,
            parameter_bounds: bounds,
        }),
        "cmaes" => AlgorithmCmaEs.optimize(AlgorithmCmaEsArgs {
            oracle,
            population_size: Some(8),
            generations: budget,
            dimensions: dims,
            sigma0: 0.5,
            tolerance: 0.0,
            patience: 1_000,
            restarts: 0,
            seed: Some(seed),
            initial_point: point,
            parameter_bounds: bounds,
        }),
        "qng" => AlgorithmQNG.optimize(AlgorithmQNGArgs {
            oracle,
            max_iters: budget,
            learning_rate: 0.3,
            finite_difference_step: 0.2,
            bounds: (-PI, PI),
            dimensions: dims,
            variance_oracle: Box::new(ConstVariance),
            tikhonov_reg: 0.0,
            seed: Some(seed),
            initial_point: point,
            parameter_bounds: bounds,
        }),
        "adam" => {
            let difference =
                FiniteDifferenceGradient::new(Arc::clone(&recorder), 0.2).expect("a valid step");
            let gradient_oracle: Box<dyn GradientOracle> = match &bounds {
                Some(b) => Box::new(difference.with_bounds(b.clone())),
                None => Box::new(difference),
            };
            AlgorithmAdam.optimize(AlgorithmAdamArgs {
                oracle,
                gradient_oracle,
                max_iters: budget,
                learning_rate: 0.3,
                beta1: 0.9,
                beta2: 0.999,
                epsilon: 1e-8,
                bounds: (-PI, PI),
                dimensions: dims,
                tolerance: 0.0,
                patience: 1_000,
                rule: AdamRule::Adam,
                seed: Some(seed),
                initial_point: point,
                parameter_bounds: bounds,
            })
        }
        "spsa" => AlgorithmSPSA.optimize(AlgorithmSPSAArgs {
            oracle,
            max_iters: budget,
            resamplings: 2,
            perturbation: 0.3,
            target_step: 0.3,
            alpha: AlgorithmSPSA::DEFAULT_ALPHA,
            gamma: AlgorithmSPSA::DEFAULT_GAMMA,
            stability_constant: 0.0,
            eval_interval: 1,
            dimensions: dims,
            seed: Some(seed),
            initial_point: point,
            parameter_bounds: bounds,
        }),
        "rotosolve" => AlgorithmRotosolve.optimize(AlgorithmRotosolveArgs {
            oracle,
            sweeps: budget,
            reevaluate_every: 2,
            tolerance: 0.0,
            patience: 1_000,
            dimensions: dims,
            seed: Some(seed),
            initial_point: point,
            parameter_bounds: bounds,
        }),
        "external" => {
            assert!(point.is_none(), "External takes no initial_point");
            AlgorithmExternal.optimize(AlgorithmExternalArgs {
                oracle,
                optimizer: Box::new(WideSearch {
                    rng: SplitMix64::new(seed),
                    asks: 0,
                    told: Arc::default(),
                }),
                max_evaluations: 100,
                dimensions: dims,
                parameter_bounds: bounds,
            })
        }
        other => panic!("unknown optimizer {other}"),
    };
    (result, batches)
}

fn candidates(batches: &Batches) -> Vec<Vec<f64>> {
    batches.lock().unwrap().iter().flatten().cloned().collect()
}

/// Inside the box: the closed box under `Clip`, the half-open one under
/// `Wrap`.
fn inside(bounds: &Bounds, x: &[f64]) -> bool {
    bounds.contains(x)
        && (bounds.mode() == BoundsMode::Clip || x.iter().zip(bounds.upper()).all(|(v, u)| v < u))
}

#[test]
fn every_candidate_lies_in_the_box() {
    for name in ALL {
        for mode in MODES {
            for seed in [1, 2, 3] {
                let b = box_for(name, mode);
                let (result, batches) = run(name, pull, Some(b.clone()), None, seed);
                let outcome = result.unwrap_or_else(|e| panic!("{name} {mode}: {e}"));
                let seen = candidates(&batches);
                assert!(!seen.is_empty(), "{name} {mode}");
                for c in &seen {
                    assert!(inside(&b, c), "{name} {mode} seed {seed}: {c:?}");
                }
                assert!(inside(&b, &outcome.best_params), "{name} {mode}");
                assert_eq!(
                    outcome.best_fitness,
                    pull(&outcome.best_params),
                    "{name} {mode}: best_fitness is the value of best_params"
                );
            }
        }
    }
}

#[test]
fn a_start_on_a_clip_bound_stays_inside_and_finite() {
    for name in ALL.iter().filter(|n| **n != "external") {
        for corner in [LOWER, UPPER] {
            let b = the_box(BoundsMode::Clip);
            let (result, batches) = run(name, pull, Some(b.clone()), Some(corner.to_vec()), 4);
            let outcome = result.unwrap_or_else(|e| panic!("{name}: {e}"));
            for c in candidates(&batches) {
                assert!(inside(&b, &c), "{name}: {c:?}");
                assert!(pull(&c).is_finite(), "{name}: {c:?}");
            }
            assert!(outcome.best_fitness.is_finite(), "{name}");
        }
    }
}

#[test]
fn a_narrow_box_stays_inside() {
    let b = Bounds::new(
        vec![1.0, 1.0, 1.0],
        vec![1.0 + 1e-6, 1.0 + 1e-6, 1.0 + 1e-6],
        BoundsMode::Clip,
    )
    .expect("a valid box");
    for name in ALL {
        let (result, batches) = run(name, pull, Some(b.clone()), None, 5);
        let outcome = result.unwrap_or_else(|e| panic!("{name}: {e}"));
        for c in candidates(&batches) {
            assert!(inside(&b, &c), "{name}: {c:?}");
        }
        assert!(outcome.best_fitness.is_finite(), "{name}");
    }
}

#[test]
fn a_box_of_the_wrong_length_is_refused_before_any_call() {
    let short = Bounds::new(vec![0.0, 0.0], vec![1.0, 1.0], BoundsMode::Clip).unwrap();
    for name in ALL {
        let (result, batches) = run(name, pull, Some(short.clone()), None, 1);
        assert_eq!(
            result,
            Err(OptimizerError::InvalidConfig {
                parameter: "bounds",
                reason: "must have one interval per dimension (3), got 2".to_string(),
            }),
            "{name}"
        );
        assert!(batches.lock().unwrap().is_empty(), "{name}");
    }
}

#[test]
fn a_point_outside_a_clip_box_is_refused_before_any_call() {
    for name in ALL.iter().filter(|n| **n != "external") {
        let (result, batches) = run(
            name,
            pull,
            Some(the_box(BoundsMode::Clip)),
            Some(vec![0.5, -2.0, 6.0]),
            1,
        );
        assert_eq!(
            result,
            Err(OptimizerError::InvalidConfig {
                parameter: "initial_point",
                reason: "every value must lie within bounds [-3, -2.5], got -2 at index 1"
                    .to_string(),
            }),
            "{name}"
        );
        assert!(batches.lock().unwrap().is_empty(), "{name}");
    }
}

#[test]
fn a_point_outside_a_wrap_box_is_wrapped() {
    // 1.1 is 0.2 past 0.9 in a box of width 0.7; -3.25 is 0.25 below -3 in a
    // box of width 0.5; 9.5 is 2.5 past 7 in a box of width 2.
    let point = vec![1.1, -3.25, 9.5];
    let wrapped = [0.4, -2.75, 5.5];
    let close = |x: &[f64]| x.iter().zip(wrapped).all(|(v, w)| (v - w).abs() < 1e-12);
    // The optimizers whose first candidate is the point itself (Rotosolve
    // needs a wider box under `Wrap`).
    for name in ["rand1bin", "shade", "lshade", "pso", "adam"] {
        let (result, batches) = run(
            name,
            pull,
            Some(the_box(BoundsMode::Wrap)),
            Some(point.clone()),
            1,
        );
        result.unwrap_or_else(|e| panic!("{name}: {e}"));
        let first = batches.lock().unwrap()[0][0].clone();
        assert!(close(&first), "{name}: {first:?}");
    }
}

/// A finite point so far away that its distance to the box overflows.
#[test]
fn a_point_whose_offset_overflows_is_wrapped() {
    let b = Bounds::new(vec![-1e308], vec![0.0], BoundsMode::Wrap).unwrap();
    for name in ["rand1bin", "shade", "lshade", "pso", "adam"] {
        let start = Some(vec![1e308]);
        let (result, batches) = run_sized(name, |_| 0.0, Some(b.clone()), start, 1, 1, 2);
        result.unwrap_or_else(|e| panic!("{name}: {e}"));
        for c in candidates(&batches) {
            assert!(inside(&b, &c), "{name}: {c:?}");
        }
    }
}

#[test]
fn clip_searches_up_to_the_edges() {
    for name in ["rand1bin", "pso", "cmaes"] {
        let (result, _) = run_sized(name, pull, Some(the_box(BoundsMode::Clip)), None, 7, 3, 80);
        let best = result.unwrap_or_else(|e| panic!("{name}: {e}")).best_params;
        for (v, c) in best.iter().zip(CORNER) {
            assert!((v - c).abs() < 1e-2, "{name}: {best:?}");
        }
    }
}

/// `3·x₀ − 2·x₁ + x₂`: a finite difference of it is exact up to rounding.
fn linear(x: &[f64]) -> f64 {
    3.0 * x[0] - 2.0 * x[1] + x[2]
}

#[test]
fn a_finite_difference_is_one_sided_at_a_clip_bound() {
    let batches = Batches::default();
    let oracle = Recorder {
        fitness: linear,
        batches: Arc::clone(&batches),
    };
    let b = the_box(BoundsMode::Clip);
    let difference = FiniteDifferenceGradient::new(oracle, 0.2)
        .unwrap()
        .with_bounds(b.clone());
    for theta in [UPPER, LOWER, [0.5, -2.75, 6.0]] {
        let gradient = difference.gradient_batch(&theta, 3);
        for (g, want) in gradient.iter().zip([3.0, -2.0, 1.0]) {
            assert!((g - want).abs() < 1e-9, "{theta:?}: {gradient:?}");
        }
    }
    for c in candidates(&batches) {
        assert!(b.contains(&c), "{c:?}");
    }
}

/// `cos(x − 2)`, a single-frequency sinusoid peaking at `x = 2`.
fn cosine(x: &[f64]) -> f64 {
    (x[0] - 2.0).cos()
}

#[test]
fn rotosolve_moves_to_the_best_point_of_a_clip_interval() {
    // (interval, start, where the sinusoid peaks within the interval)
    for (lo, hi, start, peak) in [
        (0.0, 1.0, 0.5, 1.0),
        (0.0, 1.0, 1.0, 1.0),
        (0.0, 1.0, 0.0, 1.0),
        (1.5, 2.5, 1.6, 2.0),
        (2.5, 4.0, 3.9, 2.5),
    ] {
        let b = Bounds::new(vec![lo], vec![hi], BoundsMode::Clip).unwrap();
        let (result, batches) = run_sized(
            "rotosolve",
            cosine,
            Some(b.clone()),
            Some(vec![start]),
            1,
            1,
            1,
        );
        let outcome = result.unwrap_or_else(|e| panic!("[{lo}, {hi}] from {start}: {e}"));
        assert!(
            (outcome.best_params[0] - peak).abs() < 1e-9,
            "[{lo}, {hi}] from {start}: {:?}",
            outcome.best_params
        );
        for c in candidates(&batches) {
            assert!(b.contains(&c), "{c:?}");
        }
    }
}

#[test]
fn rotosolve_under_wrap_needs_whole_periods() {
    for width in [PI, 0.7, 3.0 * PI, 2.0 * PI + 1e-6] {
        let b = Bounds::new(vec![0.0], vec![width], BoundsMode::Wrap).unwrap();
        let (result, batches) = run_sized("rotosolve", cosine, Some(b), None, 1, 1, 1);
        assert_eq!(
            result,
            Err(OptimizerError::InvalidConfig {
                parameter: "bounds",
                reason: format!(
                    "under wrap every width must be a multiple of 2π, Rotosolve's period, got \
                     {width} at index 0; use clip for a narrower interval"
                ),
            }),
            "{width}"
        );
        assert!(batches.lock().unwrap().is_empty(), "{width}");
    }
}

#[test]
fn rotosolve_under_wrap_moves_to_the_peak_as_without_a_box() {
    // (lower, upper, start); cos(x − 2) peaks at 2 + 2πk.
    for (lo, hi, start) in [(-PI, PI, 0.0), (0.0, 4.0 * PI, 7.0), (-PI, PI, 9.0)] {
        let b = Bounds::new(vec![lo], vec![hi], BoundsMode::Wrap).unwrap();
        let (result, batches) = run_sized(
            "rotosolve",
            cosine,
            Some(b.clone()),
            Some(vec![start]),
            1,
            1,
            1,
        );
        let outcome = result.unwrap_or_else(|e| panic!("[{lo}, {hi}) from {start}: {e}"));
        assert!(
            (outcome.best_fitness - 1.0).abs() < 1e-12,
            "[{lo}, {hi}) from {start}: {outcome:?}"
        );
        for c in candidates(&batches) {
            assert!(inside(&b, &c), "{c:?}");
        }
    }
}

#[test]
fn external_scores_the_asked_points_brought_into_the_box_and_tells_the_asked_ones() {
    for mode in MODES {
        let b = the_box(mode);
        let batches = Batches::default();
        let told = Arc::new(Mutex::new(Vec::new()));
        let outcome = AlgorithmExternal
            .optimize(AlgorithmExternalArgs {
                oracle: Box::new(Recorder {
                    fitness: pull,
                    batches: Arc::clone(&batches),
                }),
                optimizer: Box::new(WideSearch {
                    rng: SplitMix64::new(9),
                    asks: 0,
                    told: Arc::clone(&told),
                }),
                max_evaluations: 100,
                dimensions: 3,
                parameter_bounds: Some(b.clone()),
            })
            .expect("the search runs");
        let scored = candidates(&batches);
        let told = told.lock().unwrap().clone();
        assert_eq!(scored.len(), told.len());
        for (s, t) in scored.iter().zip(&told) {
            let mut brought = t.clone();
            b.apply(&mut brought);
            assert_eq!(s, &brought, "{mode}");
        }
        assert!(
            told.iter().any(|t| !b.contains(t)),
            "the search asks outside"
        );
        assert!(inside(&b, &outcome.best_params));
    }
}

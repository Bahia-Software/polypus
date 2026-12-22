//! Behavioural tests for the pure-Rust optimizers.
//!
//! These run in a plain `cargo test` binary with **no Python interpreter**: the
//! crate has no PyO3 dependency at all, so any accidental attempt to touch a
//! GIL could not even compile. Passing tests are therefore structural proof of
//! Python-freedom (the same guarantee `polypus`'s `native_circuit_path.rs`
//! documents), and they exercise the optimizers in complete isolation from the
//! Python extension — evidence a future pure-Rust consumer can reuse them.

use polypus_optimizers::{
    AlgorithmDifferentialEvolution, AlgorithmDifferentialEvolutionArgs, AlgorithmPSO,
    AlgorithmPSOArgs, AlgorithmQNG, AlgorithmQNGArgs, EvaluationOracle, OptimizationOutcome,
    Optimizer, OptimizerError, StopReason, VarianceOracle,
};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

/// Concave test objective: fitness `= -Σ(xᵢ - target)²`, maximised (value 0)
/// exactly at `xᵢ = target`. The optimizers maximise, so this has a unique,
/// analytically known optimum.
struct Quadratic {
    target: f64,
}

impl EvaluationOracle for Quadratic {
    fn evaluate_batch(&self, candidates: &[Vec<f64>]) -> Vec<f64> {
        candidates
            .iter()
            .map(|c| -c.iter().map(|x| (x - self.target).powi(2)).sum::<f64>())
            .collect()
    }
}

/// Rough (non-convex) test objective: a quadratic bowl overlaid with a bounded
/// sinusoidal ripple, so the landscape has many local optima and frequent
/// near-ties. Unlike [`Quadratic`], which is smooth and unimodal — the easy
/// case where a stale champion pointer stays within floating-point noise of the
/// true best — this surface is where a desynced `best`/`best_fitness` diverges
/// arbitrarily, so it is the landscape the C-5 invariant most needs to hold on.
/// Deterministic (a pure function of the parameters), like every oracle here,
/// so a fresh instance re-evaluates any candidate bit-for-bit identically.
struct Multimodal {
    target: f64,
}

impl EvaluationOracle for Multimodal {
    fn evaluate_batch(&self, candidates: &[Vec<f64>]) -> Vec<f64> {
        candidates
            .iter()
            .map(|c| {
                c.iter()
                    .map(|x| -(x - self.target).powi(2) + (5.0 * x).sin())
                    .sum::<f64>()
            })
            .collect()
    }
}

/// Oracle that always returns NaN — used to prove the NaN-safe `max_by`
/// comparator (`partial_cmp(..).unwrap_or(Equal)`) never panics.
struct NanOracle;

impl EvaluationOracle for NanOracle {
    fn evaluate_batch(&self, candidates: &[Vec<f64>]) -> Vec<f64> {
        candidates.iter().map(|_| f64::NAN).collect()
    }
}

/// Oracle that violates the length contract: it returns one *fewer* fitness
/// value than the candidates it was handed (mirroring a Python
/// `expectation_function` that returns a short list). Used to prove the
/// optimizers surface a typed [`OptimizerError::OracleLengthMismatch`] instead
/// of panicking with an out-of-bounds index deep in the loop.
struct ShortOracle;

impl EvaluationOracle for ShortOracle {
    fn evaluate_batch(&self, candidates: &[Vec<f64>]) -> Vec<f64> {
        let short = candidates.len().saturating_sub(1);
        candidates.iter().take(short).map(|_| 0.0).collect()
    }
}

/// Constant diagonal QFIM, the simplest [`VarianceOracle`] for exercising QNG.
struct ConstVariance(f64);

impl VarianceOracle for ConstVariance {
    fn variance(&self, _theta: &[f64], _param_index: usize) -> f64 {
        self.0
    }
}

/// [`Quadratic`] around 1, counting the `evaluate_batch` calls it receives.
struct CountingOracle(Arc<AtomicUsize>);

impl EvaluationOracle for CountingOracle {
    fn evaluate_batch(&self, candidates: &[Vec<f64>]) -> Vec<f64> {
        self.0.fetch_add(1, Ordering::Relaxed);
        Quadratic { target: 1.0 }.evaluate_batch(candidates)
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Convergence on a known analytic optimum (deterministic via a fixed seed)
// ─────────────────────────────────────────────────────────────────────────────

#[test]
fn de_converges_to_known_optimum() {
    let outcome = AlgorithmDifferentialEvolution
        .optimize(AlgorithmDifferentialEvolutionArgs {
            oracle: Box::new(Quadratic { target: 1.0 }),
            population_size: 40,
            generations: 300,
            dimensions: 3,
            tolerance: 1e-9,
            patience: 20,
            seed: Some(42),
            initial_point: None,
            mutation_factor: None,
            crossover_rate: None,
        })
        .expect("valid DE args optimize successfully");

    assert!(
        outcome.best_fitness > -1e-3,
        "fitness = {}",
        outcome.best_fitness
    );
    for x in &outcome.best_params {
        assert!((x - 1.0).abs() < 0.05, "param off target: {x}");
    }
}

#[test]
fn pso_converges_to_known_optimum() {
    let outcome = AlgorithmPSO
        .optimize(AlgorithmPSOArgs {
            oracle: Box::new(Quadratic { target: 1.0 }),
            population_size: 40,
            generations: 300,
            dimensions: 3,
            bounds: (-std::f64::consts::PI, std::f64::consts::PI),
            inertia_weight: 0.5,
            cognitive_weight: 1.0,
            social_weight: 1.0,
            tolerance: 1e-9,
            seed: Some(42),
            initial_point: None,
        })
        .expect("valid PSO args optimize successfully");

    assert!(
        outcome.best_fitness > -1e-3,
        "fitness = {}",
        outcome.best_fitness
    );
    for x in &outcome.best_params {
        assert!((x - 1.0).abs() < 0.05, "param off target: {x}");
    }
}

#[test]
fn qng_converges_to_known_optimum() {
    let outcome = AlgorithmQNG
        .optimize(AlgorithmQNGArgs {
            oracle: Box::new(Quadratic { target: 1.0 }),
            max_iters: 200,
            learning_rate: 0.1,
            finite_difference_step: 0.1,
            bounds: (0.0, 2.0),
            dimensions: 3,
            variance_oracle: Box::new(ConstVariance(1.0)),
            tikhonov_reg: 0.05,
            seed: Some(42),
            initial_point: None,
        })
        .expect("valid QNG args optimize successfully");

    assert!(
        outcome.best_fitness > -1e-3,
        "fitness = {}",
        outcome.best_fitness
    );
    for x in &outcome.best_params {
        assert!((x - 1.0).abs() < 0.05, "param off target: {x}");
    }
    // QNG runs a fixed iteration budget with no early-stopping test.
    assert_eq!(outcome.iterations_run, 200);
    assert!(!outcome.converged);
}

// ─────────────────────────────────────────────────────────────────────────────
// Determinism: a fixed seed reproduces the trajectory exactly
// ─────────────────────────────────────────────────────────────────────────────

#[test]
fn de_is_deterministic_for_a_fixed_seed() {
    let make = || {
        AlgorithmDifferentialEvolution
            .optimize(AlgorithmDifferentialEvolutionArgs {
                oracle: Box::new(Quadratic { target: 0.7 }),
                population_size: 20,
                generations: 50,
                dimensions: 4,
                tolerance: 1e-9,
                patience: 20,
                seed: Some(123),
                initial_point: None,
                mutation_factor: None,
                crossover_rate: None,
            })
            .expect("valid DE args optimize successfully")
    };
    // OptimizationOutcome derives PartialEq — same seed ⇒ identical outcome.
    assert_eq!(make(), make());
}

#[test]
fn pso_is_deterministic_for_a_fixed_seed() {
    let make = || {
        AlgorithmPSO
            .optimize(AlgorithmPSOArgs {
                oracle: Box::new(Quadratic { target: 0.7 }),
                population_size: 20,
                generations: 50,
                dimensions: 4,
                bounds: (-1.0, 2.0),
                inertia_weight: 0.5,
                cognitive_weight: 1.0,
                social_weight: 1.0,
                tolerance: 1e-9,
                seed: Some(123),
                initial_point: None,
            })
            .expect("valid PSO args optimize successfully")
    };
    assert_eq!(make(), make());
}

// ─────────────────────────────────────────────────────────────────────────────
// Early-stopping bookkeeping (iterations_run / converged) is reproducible
// ─────────────────────────────────────────────────────────────────────────────

#[test]
fn de_early_stops_on_fitness_stagnation() {
    // DE now stops on *fitness stagnation*: the best fitness improving by less
    // than `tolerance` over the last `patience` generations. On the concave
    // Quadratic the best fitness climbs fast, then plateaus near the optimum
    // (fitness → 0), so with a modest tolerance the stagnation test fires well
    // before the 500-generation budget — but never before generation `patience`,
    // which alone guarantees the run does more than the ~5 generations the old
    // population-std collapse test would stop after.
    let patience = 20u32;
    let make = || {
        AlgorithmDifferentialEvolution
            .optimize(AlgorithmDifferentialEvolutionArgs {
                oracle: Box::new(Quadratic { target: 1.0 }),
                population_size: 30,
                generations: 500,
                dimensions: 3,
                tolerance: 1e-3,
                patience,
                seed: Some(7),
                initial_point: None,
                mutation_factor: None,
                crossover_rate: None,
            })
            .expect("valid DE args optimize successfully")
    };
    let outcome = make();
    assert!(
        outcome.converged,
        "expected early convergence by stagnation"
    );
    // Earliest possible stop is generation `patience` (iterations_run ==
    // patience + 1), so the run always exceeds the ~5 generations the old std
    // criterion produced — and it still stops before exhausting the budget.
    assert!(
        outcome.iterations_run > patience as usize,
        "iterations_run = {} should exceed patience = {patience}",
        outcome.iterations_run
    );
    assert!(
        outcome.iterations_run < 500,
        "iterations_run = {}",
        outcome.iterations_run
    );
    // fitness_history has one entry per executed generation and its last value
    // equals the reported best_fitness.
    assert_eq!(outcome.fitness_history.len(), outcome.iterations_run);
    assert_eq!(
        *outcome.fitness_history.last().unwrap(),
        outcome.best_fitness
    );
    // The recorded iteration count (and the whole outcome) is identical across
    // runs with the same seed.
    assert_eq!(outcome, make());
}

#[test]
fn de_large_patience_never_stops_early() {
    // A `patience` at least as large as the generation budget can never gather a
    // full look-back window, so the stagnation test can never fire and DE must
    // exhaust its budget. This isolates the guarantee that `patience` alone
    // gates early stopping — even a fully converged, flat run keeps going.
    let outcome = AlgorithmDifferentialEvolution
        .optimize(AlgorithmDifferentialEvolutionArgs {
            oracle: Box::new(Quadratic { target: 1.0 }),
            population_size: 30,
            generations: 50,
            dimensions: 3,
            tolerance: 1e9, // huge: any improvement is "below" it, yet patience blocks the stop
            patience: 1_000,
            seed: Some(7),
            initial_point: None,
            mutation_factor: None,
            crossover_rate: None,
        })
        .expect("valid DE args optimize successfully");
    assert!(!outcome.converged, "large patience must prevent early stop");
    assert_eq!(outcome.iterations_run, 50);
    assert_eq!(outcome.fitness_history.len(), 50);
}

#[test]
fn pso_early_stops_on_collapse_with_symmetric_bounds() {
    // Regression test for the dimensionally-incoherent convergence criterion.
    // With PSO's *real* default symmetric bounds (-π, π) and an optimum at 0,
    // the swarm collapses around 0, so every per-dimension mean → 0. The old
    // criterion `std < tolerance * mean` then reduced to `std < 0`, which
    // (std ≥ 0) can *never* fire — early stopping was dead on arrival for the
    // most common configuration. The per-dimension absolute test `std_i <
    // tolerance` fires as designed. This is the acceptance-criterion test.
    let make = || {
        AlgorithmPSO
            .optimize(AlgorithmPSOArgs {
                oracle: Box::new(Quadratic { target: 0.0 }),
                population_size: 40,
                generations: 2000,
                dimensions: 3,
                bounds: (-std::f64::consts::PI, std::f64::consts::PI),
                inertia_weight: 0.5,
                cognitive_weight: 1.0,
                social_weight: 1.0,
                tolerance: 0.05,
                seed: Some(42),
                initial_point: None,
            })
            .expect("valid PSO args optimize successfully")
    };
    let outcome = make();
    assert!(
        outcome.converged,
        "expected early convergence under symmetric bounds (-π, π)"
    );
    assert!(
        outcome.iterations_run < 2000,
        "iterations_run = {}",
        outcome.iterations_run
    );
    // Reproducible across runs with the same seed.
    assert_eq!(outcome.iterations_run, make().iterations_run);
}

// ─────────────────────────────────────────────────────────────────────────────
// Edge cases
// ─────────────────────────────────────────────────────────────────────────────

#[test]
fn de_handles_zero_dimensions() {
    let outcome = AlgorithmDifferentialEvolution
        .optimize(AlgorithmDifferentialEvolutionArgs {
            oracle: Box::new(Quadratic { target: 1.0 }),
            population_size: 10,
            generations: 5,
            dimensions: 0,
            tolerance: 1e-9,
            patience: 20,
            seed: Some(1),
            initial_point: None,
            mutation_factor: None,
            crossover_rate: None,
        })
        .expect("valid DE args optimize successfully");
    assert!(outcome.best_params.is_empty());
}

#[test]
fn de_handles_minimum_population() {
    // DE needs population_size >= 4 to sample 3 distinct other members.
    let outcome = AlgorithmDifferentialEvolution
        .optimize(AlgorithmDifferentialEvolutionArgs {
            oracle: Box::new(Quadratic { target: 1.0 }),
            population_size: 4,
            generations: 10,
            dimensions: 2,
            tolerance: 1e-9,
            patience: 20,
            seed: Some(1),
            initial_point: None,
            mutation_factor: None,
            crossover_rate: None,
        })
        .expect("valid DE args optimize successfully");
    assert_eq!(outcome.best_params.len(), 2);
}

#[test]
fn de_rejects_population_below_four() {
    // Precondition: sampling 3 distinct other members needs population_size >= 4.
    // Sizes 0..=3 previously panicked with an out-of-bounds `sel[2]` inside the
    // trial loop; they must now return a typed error before any RNG draw.
    for popsize in 0..4u32 {
        let result = AlgorithmDifferentialEvolution.optimize(AlgorithmDifferentialEvolutionArgs {
            oracle: Box::new(Quadratic { target: 1.0 }),
            population_size: popsize,
            generations: 10,
            dimensions: 2,
            tolerance: 1e-9,
            patience: 20,
            seed: Some(1),
            initial_point: None,
            mutation_factor: None,
            crossover_rate: None,
        });
        assert!(
            matches!(
                result,
                Err(OptimizerError::PopulationTooSmall { got, min: 4 }) if got == popsize as usize
            ),
            "population_size {popsize} should be rejected, got {result:?}"
        );
    }
}

#[test]
fn de_nan_fitness_does_not_panic() {
    let outcome = AlgorithmDifferentialEvolution
        .optimize(AlgorithmDifferentialEvolutionArgs {
            oracle: Box::new(NanOracle),
            population_size: 6,
            generations: 5,
            dimensions: 2,
            tolerance: 1e-9,
            patience: 20,
            seed: Some(1),
            initial_point: None,
            mutation_factor: None,
            crossover_rate: None,
        })
        .expect("valid DE args optimize successfully");
    assert_eq!(outcome.best_params.len(), 2);
    assert!(outcome.best_fitness.is_nan());
}

#[test]
fn de_short_oracle_returns_error_not_panic() {
    // An oracle that returns fewer fitness values than candidates would make the
    // selection loop index out of bounds; it must surface a typed error instead.
    let result = AlgorithmDifferentialEvolution.optimize(AlgorithmDifferentialEvolutionArgs {
        oracle: Box::new(ShortOracle),
        population_size: 6,
        generations: 5,
        dimensions: 2,
        tolerance: 1e-9,
        patience: 20,
        seed: Some(1),
        initial_point: None,
        mutation_factor: None,
        crossover_rate: None,
    });
    assert!(
        matches!(
            result,
            Err(OptimizerError::OracleLengthMismatch {
                expected: 6,
                got: 5
            })
        ),
        "expected OracleLengthMismatch, got {result:?}"
    );
}

#[test]
fn pso_nan_fitness_does_not_panic() {
    let outcome = AlgorithmPSO
        .optimize(AlgorithmPSOArgs {
            oracle: Box::new(NanOracle),
            population_size: 6,
            generations: 5,
            dimensions: 2,
            bounds: (-1.0, 1.0),
            inertia_weight: 0.5,
            cognitive_weight: 1.0,
            social_weight: 1.0,
            tolerance: 1e-9,
            seed: Some(1),
            initial_point: None,
        })
        .expect("valid PSO args optimize successfully");
    assert_eq!(outcome.best_params.len(), 2);
}

#[test]
fn pso_short_oracle_returns_error_not_panic() {
    let result = AlgorithmPSO.optimize(AlgorithmPSOArgs {
        oracle: Box::new(ShortOracle),
        population_size: 6,
        generations: 5,
        dimensions: 2,
        bounds: (-1.0, 1.0),
        inertia_weight: 0.5,
        cognitive_weight: 1.0,
        social_weight: 1.0,
        tolerance: 1e-9,
        seed: Some(1),
        initial_point: None,
    });
    assert!(
        matches!(
            result,
            Err(OptimizerError::OracleLengthMismatch {
                expected: 6,
                got: 5
            })
        ),
        "expected OracleLengthMismatch, got {result:?}"
    );
}

#[test]
fn qng_tikhonov_avoids_division_blowup_when_qfim_is_zero() {
    // A zero variance would make the raw QFIM diagonal 0; the Tikhonov term
    // keeps the denominator at 0.05 so the update stays finite instead of
    // producing inf/NaN from a divide-by-zero.
    let outcome = AlgorithmQNG
        .optimize(AlgorithmQNGArgs {
            oracle: Box::new(Quadratic { target: 1.0 }),
            max_iters: 1,
            learning_rate: 0.1,
            finite_difference_step: 0.1,
            bounds: (0.0, 2.0),
            dimensions: 2,
            variance_oracle: Box::new(ConstVariance(0.0)),
            tikhonov_reg: 0.05,
            seed: Some(1),
            initial_point: None,
        })
        .expect("valid QNG args optimize successfully");
    for x in &outcome.best_params {
        assert!(x.is_finite(), "non-finite parameter: {x}");
    }
}

#[test]
fn qng_short_oracle_returns_error_not_panic() {
    // The gradient batch submits 2·dims = 4 shifted candidates; ShortOracle
    // returns 3, so the positional indexing in the gradient assembly would panic
    // — it must return a typed error instead.
    let result = AlgorithmQNG.optimize(AlgorithmQNGArgs {
        oracle: Box::new(ShortOracle),
        max_iters: 5,
        learning_rate: 0.1,
        finite_difference_step: 0.1,
        bounds: (0.0, 2.0),
        dimensions: 2,
        variance_oracle: Box::new(ConstVariance(1.0)),
        tikhonov_reg: 0.05,
        seed: Some(1),
        initial_point: None,
    });
    assert!(
        matches!(
            result,
            Err(OptimizerError::OracleLengthMismatch {
                expected: 4,
                got: 3
            })
        ),
        "expected OracleLengthMismatch, got {result:?}"
    );
}

/// PSO with `population_size` particles and nothing else out of range, and the
/// oracle calls it makes.
fn run_pso_with_population(
    population_size: u32,
    tolerance: f64,
) -> (Result<OptimizationOutcome, OptimizerError>, usize) {
    let calls = Arc::new(AtomicUsize::new(0));
    let result = AlgorithmPSO.optimize(AlgorithmPSOArgs {
        oracle: Box::new(CountingOracle(Arc::clone(&calls))),
        population_size,
        generations: 5,
        dimensions: 2,
        bounds: (-1.0, 2.0),
        inertia_weight: 0.5,
        cognitive_weight: 1.0,
        social_weight: 1.0,
        tolerance,
        seed: Some(1),
        initial_point: None,
    });
    (result, calls.load(Ordering::Relaxed))
}

#[test]
fn pso_rejects_an_empty_swarm_before_any_oracle_call() {
    // An empty swarm previously panicked looking up its best particle, after
    // the oracle had already been called.
    let (result, calls) = run_pso_with_population(0, 1e-9);
    let error = result.expect_err("an empty swarm is rejected");
    assert!(
        matches!(
            error,
            OptimizerError::InvalidConfig {
                parameter: "population_size",
                ..
            }
        ),
        "got {error:?}"
    );
    assert!(
        error
            .to_string()
            .starts_with("invalid population_size: must be at least 1"),
        "got {error}"
    );
    assert_eq!(calls, 0, "the oracle was called");
}

#[test]
fn pso_runs_with_a_single_particle() {
    // The smallest swarm. One particle has no spread, so any positive
    // tolerance stops it after its first generation (two batches: the initial
    // one and that generation's); a zero tolerance lets it run them all.
    let (stopped, calls) = run_pso_with_population(1, 1e-9);
    let stopped = stopped.expect("one particle is a valid swarm");
    assert_eq!(stopped.iterations_run, 1);
    assert_eq!(stopped.stop_reason, StopReason::ParameterTolerance);
    assert_eq!(calls, 2);

    let (full, calls) = run_pso_with_population(1, 0.0);
    let full = full.expect("one particle is a valid swarm");
    assert_eq!(full.iterations_run, 5);
    assert_eq!(full.stop_reason, StopReason::IterationBudget);
    assert_eq!(calls, 6);
}

#[test]
fn pso_checks_the_population_first() {
    let empty = |bounds, point: Option<&[f64]>| {
        let checked = AlgorithmPSO::check_preconditions(0, 2, bounds, point);
        assert!(
            matches!(
                checked,
                Err(OptimizerError::InvalidConfig {
                    parameter: "population_size",
                    ..
                })
            ),
            "bounds {bounds:?}, point {point:?}: got {checked:?}"
        );
    };
    empty((-1.0, 1.0), None);
    empty((1.0, 0.0), None);
    empty((-1.0, 1.0), Some(&[0.5]));

    // One particle is enough, and the bounds come before the point.
    assert_eq!(
        AlgorithmPSO::check_preconditions(1, 2, (-1.0, 1.0), None),
        Ok(())
    );
    assert_eq!(
        AlgorithmPSO::check_preconditions(1, 2, (1.0, 0.0), Some(&[0.5])),
        Err(OptimizerError::InvalidBounds { lb: 1.0, ub: 0.0 })
    );
}

#[test]
fn pso_rejects_empty_bounds() {
    // Precondition: bounds must be a non-empty interval (lb < ub). An empty
    // (lb == ub) or inverted (lb > ub) range previously panicked inside the
    // uniform sampler; both must now return a typed error before any RNG draw.
    for bounds in [(1.0, 1.0), (2.0, 1.0)] {
        let result = AlgorithmPSO.optimize(AlgorithmPSOArgs {
            oracle: Box::new(Quadratic { target: 1.0 }),
            population_size: 10,
            generations: 5,
            dimensions: 2,
            bounds,
            inertia_weight: 0.5,
            cognitive_weight: 1.0,
            social_weight: 1.0,
            tolerance: 1e-9,
            seed: Some(1),
            initial_point: None,
        });
        assert!(
            matches!(result, Err(OptimizerError::InvalidBounds { .. })),
            "bounds {bounds:?} should be rejected, got {result:?}"
        );
    }
}

#[test]
fn pso_rejects_non_finite_bounds() {
    // An ordered but unbounded interval (an infinite endpoint) or a `NaN`
    // endpoint previously slipped past the ordering-only check and panicked
    // inside the uniform sampler; all must now return a typed error before any
    // RNG draw.
    for bounds in [
        (0.0, f64::INFINITY),
        (f64::NEG_INFINITY, 1.0),
        (f64::NAN, 1.0),
    ] {
        let result = AlgorithmPSO.optimize(AlgorithmPSOArgs {
            oracle: Box::new(Quadratic { target: 1.0 }),
            population_size: 10,
            generations: 5,
            dimensions: 2,
            bounds,
            inertia_weight: 0.5,
            cognitive_weight: 1.0,
            social_weight: 1.0,
            tolerance: 1e-9,
            seed: Some(1),
            initial_point: None,
        });
        assert!(
            matches!(result, Err(OptimizerError::InvalidBounds { .. })),
            "bounds {bounds:?} should be rejected, got {result:?}"
        );
    }
}

/// PSO over `bounds` with nothing else out of range, and the oracle calls it
/// makes.
fn run_pso_with_bounds(bounds: (f64, f64)) -> (Result<OptimizationOutcome, OptimizerError>, usize) {
    let calls = Arc::new(AtomicUsize::new(0));
    let result = AlgorithmPSO.optimize(AlgorithmPSOArgs {
        oracle: Box::new(CountingOracle(Arc::clone(&calls))),
        population_size: 4,
        generations: 2,
        dimensions: 2,
        bounds,
        inertia_weight: 0.5,
        cognitive_weight: 1.0,
        social_weight: 1.0,
        tolerance: 0.0,
        seed: Some(1),
        initial_point: None,
    });
    (result, calls.load(Ordering::Relaxed))
}

#[test]
fn pso_rejects_bounds_whose_width_overflows() {
    // Both ends are finite and ordered, but `ub - lb` is not: the position
    // sampler panicked with `NonFinite` before the first oracle call.
    let (result, calls) = run_pso_with_bounds((-1.7e308, 1.7e308));
    let error = result.expect_err("a width that overflows is rejected");
    assert!(
        matches!(
            error,
            OptimizerError::InvalidConfig {
                parameter: "bounds",
                ..
            }
        ),
        "got {error:?}"
    );
    assert_eq!(
        error.to_string(),
        "invalid bounds: upper - lower must be finite, got [-1.7e308, 1.7e308]"
    );
    assert_eq!(calls, 0, "the oracle was called");
}

#[test]
fn pso_rejects_bounds_too_narrow_for_a_velocity_range() {
    // A width of 1 to 4 ulp of the smallest subnormal makes the velocity
    // range, a tenth of it, round to 0: the velocity sampler panicked with
    // "cannot sample empty range" before the first oracle call.
    for (bounds, shown) in [
        ((0.0, 5e-324), "[0.0, 5e-324]"),
        ((0.0, f64::from_bits(4)), "[0.0, 2e-323]"),
    ] {
        let (result, calls) = run_pso_with_bounds(bounds);
        let error = result.expect_err("no velocity range is rejected");
        assert!(
            matches!(
                error,
                OptimizerError::InvalidConfig {
                    parameter: "bounds",
                    ..
                }
            ),
            "{bounds:?}: got {error:?}"
        );
        let message = error.to_string();
        assert!(
            message.contains("(upper - lower) * 0.1 must be > 0"),
            "{bounds:?}: got {message}"
        );
        assert!(message.ends_with(&format!("got {shown}")), "got {message}");
        assert_eq!(calls, 0, "{bounds:?}: the oracle was called");
    }
}

#[test]
fn pso_runs_on_the_edges_of_its_bounds() {
    // The narrowest width with a velocity range (5 ulp, whose tenth rounds up
    // to the smallest subnormal) and a wide interval whose width is finite.
    for bounds in [(0.0, f64::from_bits(5)), (-8e307, 8e307)] {
        let (result, calls) = run_pso_with_bounds(bounds);
        let outcome = result.unwrap_or_else(|e| panic!("{bounds:?} must run, got {e}"));
        assert_eq!(outcome.iterations_run, 2, "{bounds:?}");
        assert_eq!(calls, 3, "{bounds:?}");
    }
}

#[test]
fn qng_rejects_empty_bounds() {
    // QNG draws θ from [lb, ub) exactly like PSO, so an empty interval is the
    // same panic risk and must likewise return a typed error, not panic.
    let result = AlgorithmQNG.optimize(AlgorithmQNGArgs {
        oracle: Box::new(Quadratic { target: 1.0 }),
        max_iters: 5,
        learning_rate: 0.1,
        finite_difference_step: 0.1,
        bounds: (1.0, 1.0),
        dimensions: 2,
        variance_oracle: Box::new(ConstVariance(1.0)),
        tikhonov_reg: 0.05,
        seed: Some(1),
        initial_point: None,
    });
    assert!(
        matches!(result, Err(OptimizerError::InvalidBounds { .. })),
        "empty QNG bounds should be rejected, got {result:?}"
    );
}

// ─────────────────────────────────────────────────────────────────────────────
// C-5 invariant: the reported best_fitness must describe the reported
// best_params. In a correct run both come from the *same* `evaluate_batch`
// call, so re-evaluating the (deterministic) oracle at best_params reproduces
// best_fitness *bit-for-bit* — the contract is exact equality, not "close
// enough". These guard the DE champion-self-improvement ordering bug, where
// best_idx/best were left pointing at a stale, arbitrarily worse vector.
// ─────────────────────────────────────────────────────────────────────────────

/// Re-evaluate a fresh instance of the same oracle at `outcome.best_params` and
/// assert it equals `outcome.best_fitness` exactly. A fresh instance is used
/// (not the one moved into the optimizer) because every oracle here is a pure,
/// deterministic function of its input, so the recheck must return identical
/// bits — anything else means the optimizer reported a fitness that does not
/// belong to the parameters it returned.
fn assert_reported_fitness_matches_params(
    label: &str,
    seed: u64,
    outcome: &OptimizationOutcome,
    recheck: &dyn EvaluationOracle,
) {
    let recomputed = recheck.evaluate_batch(std::slice::from_ref(&outcome.best_params))[0];
    assert_eq!(
        recomputed, outcome.best_fitness,
        "{label} seed {seed}: f(best_params) = {recomputed} != best_fitness = {}",
        outcome.best_fitness,
    );
}

#[test]
fn de_best_params_fitness_invariant_holds_across_seeds() {
    for seed in 0..20 {
        // The smooth Quadratic is the easy case: even the buggy ordering left
        // only a tiny gap here, which is exactly why the bug survived. The
        // rough Multimodal surface — many local optima, frequent argmax
        // near-ties — is where a stale champion diverges, so both are checked.
        let quad = AlgorithmDifferentialEvolution
            .optimize(AlgorithmDifferentialEvolutionArgs {
                oracle: Box::new(Quadratic { target: 1.0 }),
                population_size: 30,
                generations: 120,
                dimensions: 4,
                tolerance: 1e-9,
                patience: 20,
                seed: Some(seed),
                initial_point: None,
                mutation_factor: None,
                crossover_rate: None,
            })
            .expect("valid DE args optimize successfully");
        assert_reported_fitness_matches_params(
            "de/quadratic",
            seed,
            &quad,
            &Quadratic { target: 1.0 },
        );

        let multi = AlgorithmDifferentialEvolution
            .optimize(AlgorithmDifferentialEvolutionArgs {
                oracle: Box::new(Multimodal { target: 1.0 }),
                population_size: 30,
                generations: 120,
                dimensions: 4,
                tolerance: 1e-9,
                patience: 20,
                seed: Some(seed),
                initial_point: None,
                mutation_factor: None,
                crossover_rate: None,
            })
            .expect("valid DE args optimize successfully");
        assert_reported_fitness_matches_params(
            "de/multimodal",
            seed,
            &multi,
            &Multimodal { target: 1.0 },
        );
    }
}

#[test]
fn pso_best_params_fitness_invariant_holds_across_seeds() {
    // PSO already recomputes its global best via argmax after updating every
    // personal best, so this should pass — but C-5 requires the invariant
    // proven for all three optimizers, not assumed. Multimodal exercises the
    // same argmax near-ties DE hits.
    for seed in 0..20 {
        let outcome = AlgorithmPSO
            .optimize(AlgorithmPSOArgs {
                oracle: Box::new(Multimodal { target: 1.0 }),
                population_size: 30,
                generations: 120,
                dimensions: 4,
                bounds: (-std::f64::consts::PI, std::f64::consts::PI),
                inertia_weight: 0.5,
                cognitive_weight: 1.0,
                social_weight: 1.0,
                tolerance: 1e-9,
                seed: Some(seed),
                initial_point: None,
            })
            .expect("valid PSO args optimize successfully");
        assert_reported_fitness_matches_params(
            "pso/multimodal",
            seed,
            &outcome,
            &Multimodal { target: 1.0 },
        );
    }
}

#[test]
fn qng_best_params_fitness_invariant_holds_across_seeds() {
    // QNG updates best_params/best_fitness atomically from the same evaluation,
    // so this should pass — asserted here so all three optimizers are covered.
    for seed in 0..20 {
        let outcome = AlgorithmQNG
            .optimize(AlgorithmQNGArgs {
                oracle: Box::new(Multimodal { target: 1.0 }),
                max_iters: 120,
                learning_rate: 0.1,
                finite_difference_step: 0.1,
                bounds: (0.0, 2.0),
                dimensions: 4,
                variance_oracle: Box::new(ConstVariance(1.0)),
                tikhonov_reg: 0.05,
                seed: Some(seed),
                initial_point: None,
            })
            .expect("valid QNG args optimize successfully");
        assert_reported_fitness_matches_params(
            "qng/multimodal",
            seed,
            &outcome,
            &Multimodal { target: 1.0 },
        );
    }
}

#[test]
fn every_optimizer_names_and_describes_itself() {
    use polypus_optimizers::{
        AlgorithmAdam, AlgorithmCmaEs, AlgorithmExternal, AlgorithmRotosolve, AlgorithmSPSA,
    };
    // (name, description, the name, a phrase its description must carry)
    let cases = [
        (
            AlgorithmAdam.name(),
            AlgorithmAdam.description(),
            "Adam",
            "with Adam",
        ),
        (
            AlgorithmCmaEs.name(),
            AlgorithmCmaEs.description(),
            "CMA-ES",
            "(CMA-ES)",
        ),
        (
            AlgorithmDifferentialEvolution.name(),
            AlgorithmDifferentialEvolution.description(),
            "Differential Evolution",
            "Differential Evolution",
        ),
        (
            AlgorithmExternal.name(),
            AlgorithmExternal.description(),
            "External",
            "ask/tell",
        ),
        (
            AlgorithmPSO.name(),
            AlgorithmPSO.description(),
            "Particle Swarm Optimization",
            "(PSO)",
        ),
        (
            AlgorithmQNG.name(),
            AlgorithmQNG.description(),
            "Quantum Natural Gradient",
            "(QNG)",
        ),
        (
            AlgorithmRotosolve.name(),
            AlgorithmRotosolve.description(),
            "Rotosolve",
            "with Rotosolve",
        ),
        (
            AlgorithmSPSA.name(),
            AlgorithmSPSA.description(),
            "SPSA",
            "(SPSA)",
        ),
    ];
    for (name, description, want_name, phrase) in cases {
        assert_eq!(name, want_name);
        assert!(description.contains(phrase), "{name}: {description}");
    }
}

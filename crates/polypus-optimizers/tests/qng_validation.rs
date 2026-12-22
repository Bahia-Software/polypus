//! Configuration-validation guards for the QNG optimizer.
//!
//! An out-of-domain configuration — zero iterations, a non-positive
//! finite-difference step, a negative or non-finite Tikhonov term, a non-finite
//! learning rate, an infinite bound or bounds whose width overflows — and a
//! variance oracle that returns a wrong-length diagonal must all surface a
//! typed [`OptimizerError`] *before or at the seam*, never a silent `-inf`
//! result, a `NaN`, or an out-of-bounds panic deep in the optimization loop.

use polypus_optimizers::{
    AlgorithmQNG, AlgorithmQNGArgs, EvaluationOracle, OptimizationOutcome, Optimizer,
    OptimizerError, VarianceOracle,
};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

/// Concave objective maximised at the origin; deterministic.
struct Quadratic;
impl EvaluationOracle for Quadratic {
    fn evaluate_batch(&self, candidates: &[Vec<f64>]) -> Vec<f64> {
        candidates
            .iter()
            .map(|c| -c.iter().map(|x| x * x).sum::<f64>())
            .collect()
    }
}

/// Constant diagonal QFIM.
struct ConstVariance(f64);
impl VarianceOracle for ConstVariance {
    fn variance(&self, _theta: &[f64], _param_index: usize) -> f64 {
        self.0
    }
}

/// Returns a diagonal one element short of `dims`. Only a custom Rust
/// `VarianceOracle` can do this (the Python `PyVarianceOracle` maps over
/// `0..dims`), so this is the defense-in-depth path the length check guards.
struct ShortVariance;
impl VarianceOracle for ShortVariance {
    fn variance(&self, _theta: &[f64], _param_index: usize) -> f64 {
        1.0
    }
    fn variance_diagonal(&self, _theta: &[f64], dims: usize) -> Vec<f64> {
        vec![1.0; dims.saturating_sub(1)]
    }
}

fn valid_args() -> AlgorithmQNGArgs {
    AlgorithmQNGArgs {
        oracle: Box::new(Quadratic),
        max_iters: 5,
        learning_rate: 0.1,
        finite_difference_step: 1e-3,
        bounds: (-1.0, 1.0),
        dimensions: 2,
        variance_oracle: Box::new(ConstVariance(1.0)),
        tikhonov_reg: 1e-3,
        seed: Some(42),
        initial_point: None,
    }
}

#[test]
fn valid_config_still_runs() {
    let out = AlgorithmQNG
        .optimize(valid_args())
        .expect("a valid config runs");
    assert_eq!(out.iterations_run, 5);
    assert!(out.best_fitness.is_finite());
}

#[test]
fn rejects_zero_max_iters() {
    // 0 iterations never evaluates the objective and used to report -inf.
    let args = AlgorithmQNGArgs {
        max_iters: 0,
        ..valid_args()
    };
    match AlgorithmQNG.optimize(args) {
        Err(OptimizerError::InvalidConfig { parameter, .. }) => assert_eq!(parameter, "max_iters"),
        other => panic!("expected InvalidConfig(max_iters), got {other:?}"),
    }
}

#[test]
fn rejects_nonpositive_finite_difference_step() {
    for step in [0.0, -1e-3] {
        let args = AlgorithmQNGArgs {
            finite_difference_step: step,
            ..valid_args()
        };
        assert!(
            matches!(
                AlgorithmQNG.optimize(args),
                Err(OptimizerError::InvalidConfig {
                    parameter: "finite_difference_step",
                    ..
                })
            ),
            "step {step} must be rejected"
        );
    }
}

#[test]
fn rejects_negative_or_nonfinite_tikhonov() {
    for reg in [-1e-6, f64::NAN, f64::INFINITY] {
        let args = AlgorithmQNGArgs {
            tikhonov_reg: reg,
            ..valid_args()
        };
        assert!(
            matches!(
                AlgorithmQNG.optimize(args),
                Err(OptimizerError::InvalidConfig {
                    parameter: "tikhonov_reg",
                    ..
                })
            ),
            "tikhonov_reg {reg} must be rejected"
        );
    }
}

#[test]
fn rejects_nonfinite_learning_rate() {
    for lr in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let args = AlgorithmQNGArgs {
            learning_rate: lr,
            ..valid_args()
        };
        assert!(
            matches!(
                AlgorithmQNG.optimize(args),
                Err(OptimizerError::InvalidConfig {
                    parameter: "learning_rate",
                    ..
                })
            ),
            "learning_rate {lr} must be rejected"
        );
    }
}

#[test]
fn rejects_infinite_bounds() {
    // `lb < ub` holds for (0, +inf), so the old partial_cmp check let it through;
    // an infinite interval must be rejected before the sampler sees it.
    let args = AlgorithmQNGArgs {
        bounds: (0.0, f64::INFINITY),
        ..valid_args()
    };
    assert!(matches!(
        AlgorithmQNG.optimize(args),
        Err(OptimizerError::InvalidBounds { .. })
    ));
}

/// [`Quadratic`], counting the `evaluate_batch` calls it receives.
struct CountingQuadratic(Arc<AtomicUsize>);
impl EvaluationOracle for CountingQuadratic {
    fn evaluate_batch(&self, candidates: &[Vec<f64>]) -> Vec<f64> {
        self.0.fetch_add(1, Ordering::Relaxed);
        Quadratic.evaluate_batch(candidates)
    }
}

/// QNG over `bounds` with nothing else out of range, and the oracle calls it
/// makes.
fn run_with_bounds(bounds: (f64, f64)) -> (Result<OptimizationOutcome, OptimizerError>, usize) {
    let calls = Arc::new(AtomicUsize::new(0));
    let result = AlgorithmQNG.optimize(AlgorithmQNGArgs {
        oracle: Box::new(CountingQuadratic(Arc::clone(&calls))),
        bounds,
        ..valid_args()
    });
    (result, calls.load(Ordering::Relaxed))
}

#[test]
fn rejects_bounds_whose_width_overflows() {
    // Finite and ordered, but `ub - lb` is not finite: the draw of θ panicked
    // with `NonFinite`.
    let (result, calls) = run_with_bounds((-1.7e308, 1.7e308));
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
fn wide_or_narrow_bounds_with_a_finite_width_run() {
    // QNG has no velocity range: the narrowest interval is drawn from too.
    for bounds in [(-8e307, 8e307), (0.0, 5e-324)] {
        let (result, calls) = run_with_bounds(bounds);
        let outcome = result.unwrap_or_else(|e| panic!("{bounds:?} must run, got {e}"));
        assert_eq!(outcome.iterations_run, 5, "{bounds:?}");
        assert!(calls > 0, "{bounds:?}: the oracle was not called");
    }
}

#[test]
fn rejects_short_variance_diagonal() {
    let args = AlgorithmQNGArgs {
        variance_oracle: Box::new(ShortVariance),
        ..valid_args()
    };
    assert!(matches!(
        AlgorithmQNG.optimize(args),
        Err(OptimizerError::OracleLengthMismatch {
            expected: 2,
            got: 1
        })
    ));
}

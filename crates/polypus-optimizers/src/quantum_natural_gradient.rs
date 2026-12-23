//! Quantum Natural Gradient (QNG) optimizer.

use crate::bounds::{slope, Bounds};
use crate::error::OptimizerError;
use crate::objective::{EvaluationOracle, VarianceOracle};
use crate::observer::{IterationObserver, IterationReport};
use crate::outcome::{OptimizationOutcome, Optimizer, StopReason};
use crate::rng::with_seeded_rng;
use crate::util::{check_oracle_len, check_start};
use rand::{Rng, RngExt};

/// Quantum Natural Gradient optimizer.
pub struct AlgorithmQNG;

/// Arguments for the Quantum Natural Gradient optimizer.
///
/// The algorithm is completely decoupled from circuits and infrastructure:
/// gradient circuit evaluation is delegated to
/// [`oracle`](AlgorithmQNGArgs::oracle) and the QFIM diagonal to
/// [`variance_oracle`](AlgorithmQNGArgs::variance_oracle). The latter stays a
/// separate contract because computing `Var[H_a | θ]` is an algorithm-specific
/// mathematical concept, not a circuit-execution concern.
///
/// # Preconditions
///
/// `bounds` must be a non-empty interval (`lb < ub`); the initial `θ` is drawn
/// uniformly from it. `parameter_bounds`, when given, has one interval per
/// dimension. `initial_point`, when given, holds `dimensions` finite values,
/// inside the box when `parameter_bounds` clips.
pub struct AlgorithmQNGArgs {
    /// Oracle that maps parameter vectors → fitness values (used for gradient + energy eval).
    pub oracle: Box<dyn EvaluationOracle>,
    pub max_iters: u32,
    pub learning_rate: f64,
    pub finite_difference_step: f64,
    pub bounds: (f64, f64),
    pub dimensions: u32,
    /// Returns `Var[H_a | θ]`, the diagonal QFIM element for parameter index `a`.
    pub variance_oracle: Box<dyn VarianceOracle>,
    /// Tikhonov regularisation added to each QFIM element to avoid near-zero division.
    pub tikhonov_reg: f64,
    /// Optional RNG seed. `None` (the default) uses [`rand::rng`];
    /// `Some(seed)` makes the run reproducible.
    pub seed: Option<u64>,
    /// Optional initial `θ`, one value per dimension, all finite; it may lie
    /// outside `bounds`, which only shape the random draw (θ is never clamped).
    /// The first gradient batch is the finite-difference stencil around it.
    /// `None` draws `θ` uniformly from `bounds`.
    pub initial_point: Option<Vec<f64>>,
    /// Optional per-parameter box (see [`Bounds`]) that replaces `bounds`:
    /// `θ` is drawn from it, brought back into it after every step, and the
    /// finite-difference stencil is brought into it too, one-sided at a bound
    /// under [`Clip`](crate::BoundsMode::Clip). `initial_point` is wrapped into
    /// it, or must lie in it under `Clip`. `bounds` is still checked. `None`
    /// runs exactly as before: `θ` drawn from `bounds` and never moved back.
    pub parameter_bounds: Option<Bounds>,
}

// ─────────────────────────────────────────────────────────────────────────────
// Internal helpers
// ─────────────────────────────────────────────────────────────────────────────

/// Estimate the gradient of **−E(θ)** with a **central finite-difference**
/// stencil, using the caller-supplied step `h` (`finite_difference_step`).
///
/// This is an *approximation* whose accuracy depends on `h`; it is deliberately
/// **not** the parameter-shift rule, which would use a fixed ±π/2 shift and
/// yield an exact analytic gradient with no step to tune. The tunable step is
/// exactly what makes this a finite difference — see
/// [`AlgorithmQNGArgs::finite_difference_step`].
///
/// Builds a flat list of 2·dims shifted candidates and submits them to the
/// oracle in one batch call, then assembles the gradient from the results.
/// Returns [`OptimizerError::OracleLengthMismatch`] if the oracle does not
/// return exactly one value per shifted candidate (2·dims), since the assembly
/// below indexes the result positionally.
///
/// With `bounds`, the stencil comes from [`Bounds::stencil`] and each
/// component divides by its probes' spacing.
fn central_difference_gradient(
    oracle: &dyn EvaluationOracle,
    theta: &[f64],
    h: f64,
    bounds: Option<&Bounds>,
) -> Result<Vec<f64>, OptimizerError> {
    let dims = theta.len();
    if let Some(bounds) = bounds {
        let (candidates, spacing) = bounds.stencil(theta, 0..dims, h);
        let expectations = oracle.evaluate_batch(&candidates);
        check_oracle_len(candidates.len(), expectations.len())?;
        // ∇(−E), as below.
        return Ok(expectations
            .chunks_exact(2)
            .zip(spacing)
            .map(|(pair, spacing)| slope(pair[1], pair[0], spacing))
            .collect());
    }
    // Layout: [θ+h·e₀, θ−h·e₀, θ+h·e₁, θ−h·e₁, …]
    let candidates: Vec<Vec<f64>> = (0..dims)
        .flat_map(|i| {
            let mut tp = theta.to_vec();
            let mut tm = theta.to_vec();
            tp[i] += h;
            tm[i] -= h;
            [tp, tm]
        })
        .collect();

    let expectations = oracle.evaluate_batch(&candidates);
    check_oracle_len(candidates.len(), expectations.len())?;

    // grad[i] = [E(θ−h·eᵢ) − E(θ+h·eᵢ)] / (2h)  →  ∇(−E); the update descends
    // this (θ ← θ − η·G⁻¹·∇(−E)), i.e. ascends E, maximising the expectation.
    let mut grad = vec![0.0f64; dims];
    for i in 0..dims {
        let e_plus = expectations[2 * i];
        let e_minus = expectations[2 * i + 1];
        grad[i] = (e_minus - e_plus) / (2.0 * h);
    }
    Ok(grad)
}

/// Compute the diagonal of the Fubini–Study metric (QFIM) via `variance_oracle`,
/// adding the Tikhonov regularisation term to every element.
///
/// The whole diagonal is requested in a single
/// [`VarianceOracle::variance_diagonal`] call so that runtime-backed oracles
/// (e.g. a Python callback) can amortise their setup cost across all
/// dimensions — preserving the "acquire the runtime once, loop over `0..dims`"
/// semantics of the original implementation.
fn compute_qfim_diagonal(
    variance_oracle: &dyn VarianceOracle,
    theta: &[f64],
    dims: usize,
    tikhonov_reg: f64,
) -> Result<Vec<f64>, OptimizerError> {
    let mut diag = variance_oracle.variance_diagonal(theta, dims);
    // The QNG update indexes `qfim_diag[0..dims]` positionally, so a diagonal of
    // the wrong length would panic out of bounds deep in the loop. Reject it as a
    // length-contract violation instead. Only a custom Rust `VarianceOracle` can
    // trip this — the Python `PyVarianceOracle` maps over `0..dims` by
    // construction — but the check keeps the trait contract honest.
    check_oracle_len(dims, diag.len())?;
    for v in diag.iter_mut() {
        *v += tikhonov_reg;
    }
    Ok(diag)
}

// ─────────────────────────────────────────────────────────────────────────────
// Optimizer implementation
// ─────────────────────────────────────────────────────────────────────────────

impl AlgorithmQNG {
    /// Check the preconditions of [`AlgorithmQNGArgs`] that
    /// [`optimize`](Optimizer::optimize) checks before any RNG draw or oracle
    /// call, in the same order, without running anything: `max_iters`,
    /// `finite_difference_step`, `tikhonov_reg`, `learning_rate`, `bounds`,
    /// `parameter_bounds` (one interval per dimension), then `initial_point`
    /// (`dimensions` finite values, inside `bounds` or not, but inside a
    /// clipping box). `train` and `qml.train` call it before any backend
    /// exists.
    pub fn check_preconditions(
        max_iters: u32,
        learning_rate: f64,
        finite_difference_step: f64,
        bounds: (f64, f64),
        tikhonov_reg: f64,
        dimensions: u32,
        initial_point: Option<&[f64]>,
        parameter_bounds: Option<&Bounds>,
    ) -> Result<(), OptimizerError> {
        // The scalar configuration first, so a bad config surfaces a typed
        // error at the seam instead of a silent `-inf` outcome, a `NaN`/`inf`
        // update, or a panic in the sampler.
        if max_iters == 0 {
            return Err(OptimizerError::InvalidConfig {
                parameter: "max_iters",
                reason: "must be at least 1 (0 iterations never evaluates the objective)"
                    .to_string(),
            });
        }
        if !finite_difference_step.is_finite() || finite_difference_step <= 0.0 {
            return Err(OptimizerError::InvalidConfig {
                parameter: "finite_difference_step",
                reason: format!("must be finite and > 0, got {finite_difference_step}"),
            });
        }
        if !tikhonov_reg.is_finite() || tikhonov_reg < 0.0 {
            return Err(OptimizerError::InvalidConfig {
                parameter: "tikhonov_reg",
                reason: format!("must be finite and >= 0, got {tikhonov_reg}"),
            });
        }
        if !learning_rate.is_finite() {
            return Err(OptimizerError::InvalidConfig {
                parameter: "learning_rate",
                reason: format!("must be finite, got {learning_rate}"),
            });
        }

        let (lb, ub) = bounds;
        // θ is drawn from the half-open interval [lb, ub); reject an empty or
        // unbounded interval before the sampler sees it. `lb >= ub` covers the
        // empty case; the finiteness checks reject `NaN` (which fails every
        // comparison) and an infinite bound (which would make `random_range` draw
        // from an unbounded interval — a panic in the `Uniform` sampler).
        if !lb.is_finite() || !ub.is_finite() || lb >= ub {
            return Err(OptimizerError::InvalidBounds { lb, ub });
        }
        // The bounds only shape the random draw, so the point may lie outside.
        check_start(initial_point, dimensions as usize, parameter_bounds, None)
    }

    /// The optimizer's human-readable name.
    pub fn name(&self) -> String {
        String::from("Quantum Natural Gradient")
    }

    /// A short description of the optimizer.
    pub fn description(&self) -> String {
        String::from(
            "Trains a variational quantum circuit using the Quantum Natural Gradient (QNG) \
             optimizer. Gradients are estimated via a central finite-difference stencil and \
             preconditioned by the diagonal Fubini-Study metric (QFIM).",
        )
    }

    fn run_with_rng<R: Rng>(
        args: AlgorithmQNGArgs,
        rng: &mut R,
        observer: &mut dyn IterationObserver,
    ) -> Result<OptimizationOutcome, OptimizerError> {
        let AlgorithmQNGArgs {
            oracle,
            max_iters,
            learning_rate,
            finite_difference_step,
            bounds,
            dimensions,
            variance_oracle,
            tikhonov_reg,
            seed: _,
            initial_point,
            parameter_bounds,
        } = args;

        let dims = dimensions as usize;

        // Preconditions (documented on the struct), before any RNG draw or
        // oracle call.
        Self::check_preconditions(
            max_iters,
            learning_rate,
            finite_difference_step,
            bounds,
            tikhonov_reg,
            dimensions,
            initial_point.as_deref(),
            parameter_bounds.as_ref(),
        )?;
        if let Some(b) = &parameter_bounds {
            b.warn_if_too_narrow_for_step(finite_difference_step);
        }
        let (lb, ub) = bounds;

        // Initialise θ uniformly in [lb, ub), or in the box, or at the
        // caller's point: θ is drawn either way, so the RNG stream does not
        // depend on it.
        let drawn: Vec<f64> = match &parameter_bounds {
            None => (0..dims).map(|_| rng.random_range(lb..ub)).collect(),
            Some(b) => b.sample(rng),
        };
        let mut theta = initial_point.unwrap_or(drawn);
        if let Some(b) = &parameter_bounds {
            b.apply(&mut theta);
        }
        let mut best_energy = f64::NEG_INFINITY;
        let mut best_theta = theta.clone();
        let mut iterations_run = 0usize;
        let mut stop_reason = StopReason::IterationBudget;
        // Best energy at the end of each iteration (see
        // `OptimizationOutcome::fitness_history`).
        let mut fitness_history: Vec<f64> = Vec::with_capacity(max_iters as usize);

        for iteration in 0..max_iters as usize {
            iterations_run = iteration + 1;

            // ── 1. Gradient of −E via central finite differences ─────────────
            let grad = central_difference_gradient(
                oracle.as_ref(),
                &theta,
                finite_difference_step,
                parameter_bounds.as_ref(),
            )?;

            // ── 2. Diagonal QFIM with Tikhonov regularisation ────────────────
            let qfim_diag =
                compute_qfim_diagonal(variance_oracle.as_ref(), &theta, dims, tikhonov_reg)?;

            // ── 3. QNG update: θ ← θ − η · G⁻¹ · ∇(−E) ─────────────────────
            //    Equivalent to θ ← θ + η · G⁻¹ · ∇E  (maximise expectation)
            for i in 0..dims {
                theta[i] -= learning_rate * grad[i] / qfim_diag[i];
            }
            if let Some(b) = &parameter_bounds {
                b.apply(&mut theta);
            }

            // ── 4. Evaluate energy and track best solution ────────────────────
            let energy_batch = oracle.evaluate_batch(&[theta.clone()]);
            check_oracle_len(1, energy_batch.len())?;
            let energy = energy_batch[0];
            log::debug!("Iteration {iteration}: Energy: {energy:.4}");

            if energy > best_energy {
                best_energy = energy;
                best_theta = theta.clone();
            }

            fitness_history.push(best_energy);

            let report = IterationReport {
                iteration: iterations_run,
                best_fitness: best_energy,
                best_params: &best_theta,
            };
            if observer.observe(&report).is_break() {
                stop_reason = StopReason::Callback;
                break;
            }
        }

        Ok(OptimizationOutcome {
            best_params: best_theta,
            best_fitness: best_energy,
            iterations_run,
            // QNG runs a fixed iteration budget; it has no early-stopping test.
            converged: false,
            fitness_history,
            stop_reason,
        })
    }
}

impl Optimizer for AlgorithmQNG {
    type Args = AlgorithmQNGArgs;

    fn optimize_observed(
        &self,
        args: Self::Args,
        observer: &mut dyn IterationObserver,
    ) -> Result<OptimizationOutcome, OptimizerError> {
        with_seeded_rng(args.seed, |rng| Self::run_with_rng(args, rng, observer))
    }
}

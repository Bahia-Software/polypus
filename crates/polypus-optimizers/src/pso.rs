//! Particle Swarm Optimization (PSO) optimizer.

use crate::error::OptimizerError;
use crate::objective::EvaluationOracle;
use crate::observer::{IterationObserver, IterationReport};
use crate::outcome::{OptimizationOutcome, Optimizer, StopReason};
use crate::rng::with_seeded_rng;
use crate::util::{
    argmax, check_initial_point, check_oracle_len, check_scalar_bounds, population_converged,
    rows_to_candidates,
};
use ndarray::Array2;
use rand::{Rng, RngExt};
use std::cmp::Ordering;

/// Particle Swarm Optimization optimizer.
pub struct AlgorithmPSO;

/// The fraction of the width `ub - lb` that bounds the initial velocities,
/// drawn uniformly from `[-velocity_range, velocity_range)`.
const VELOCITY_RANGE_FRACTION: f64 = 0.1;

/// The bound of the initial velocities for `bounds` `(lb, ub)`: the one value
/// both [`AlgorithmPSO::check_preconditions`] checks and the run draws from.
fn velocity_range(lb: f64, ub: f64) -> f64 {
    (ub - lb) * VELOCITY_RANGE_FRACTION
}

/// Arguments for the Particle Swarm Optimization optimizer.
///
/// The algorithm is completely decoupled from circuits and infrastructure:
/// all evaluation is delegated to [`oracle`](AlgorithmPSOArgs::oracle).
///
/// # Preconditions
///
/// `population_size` must be at least 1: an empty swarm has no particle to
/// evaluate. `bounds` must be a non-empty interval with finite ends
/// (`lb < ub`, else [`OptimizerError::InvalidBounds`]) and a finite width
/// `ub - lb`, and its velocity range `(ub - lb) * 0.1` must be `> 0` (each
/// [`OptimizerError::InvalidConfig`] for `bounds`); positions are drawn
/// uniformly from `[lb, ub)` and velocities from
/// `[-velocity range, velocity range)`. `initial_point`, when given, holds
/// `dimensions` finite values within `[lb, ub]`.
pub struct AlgorithmPSOArgs {
    /// Oracle that maps parameter vectors → fitness values.
    pub oracle: Box<dyn EvaluationOracle>,
    pub population_size: u32,
    pub generations: u32,
    pub dimensions: u32,
    pub bounds: (f64, f64),
    pub inertia_weight: f64,
    pub cognitive_weight: f64,
    pub social_weight: f64,
    pub tolerance: f64,
    /// Optional RNG seed. `None` (the default) uses [`rand::rng`];
    /// `Some(seed)` makes the run reproducible.
    pub seed: Option<u64>,
    /// Optional starting point, one value per dimension, all finite and within
    /// `[lb, ub]`: positions are clamped to `bounds`, so a point outside them
    /// would be moved, and it is rejected instead. The swarm is drawn as usual
    /// and the first particle's position replaced with it (its velocity is the
    /// drawn one), so it is the first candidate of the initial batch while the
    /// other particles, and the RNG stream, are the same as without it. `None`
    /// draws every position.
    pub initial_point: Option<Vec<f64>>,
}

impl AlgorithmPSO {
    /// Check the preconditions of [`AlgorithmPSOArgs`] that
    /// [`optimize`](Optimizer::optimize) checks before any RNG draw or oracle
    /// call, in the same order, without running anything: `population_size` (at
    /// least 1), `bounds` (finite ends with `lb < ub`, a finite width, then a
    /// positive velocity range), then `initial_point` (`dimensions` finite
    /// values within `bounds`). `train` and `qml.train` call it before any
    /// backend exists.
    pub fn check_preconditions(
        population_size: u32,
        dimensions: u32,
        bounds: (f64, f64),
        initial_point: Option<&[f64]>,
    ) -> Result<(), OptimizerError> {
        // The first best-particle lookup indexes row 0 of the swarm, which an
        // empty one does not have: rejected with a typed error instead of that
        // out-of-bounds panic.
        if population_size == 0 {
            return Err(OptimizerError::InvalidConfig {
                parameter: "population_size",
                reason: "must be at least 1 (an empty swarm has no particle to evaluate)"
                    .to_string(),
            });
        }
        let (lb, ub) = bounds;
        // Positions are drawn from the half-open interval [lb, ub), which must
        // be non-empty, with finite ends and a finite width: otherwise the
        // `Uniform` sampler panics, for the position draw or for the derived
        // velocity draw.
        check_scalar_bounds(lb, ub)?;
        // Velocities are drawn from [-velocity_range, velocity_range), empty
        // when the range rounds to 0 (a width of a few subnormals). Last, since
        // an infinite width would give an infinite, positive range. Anything
        // but a positive range is refused, a `NaN` included.
        if velocity_range(lb, ub).partial_cmp(&0.0) != Some(Ordering::Greater) {
            return Err(OptimizerError::InvalidConfig {
                parameter: "bounds",
                reason: format!(
                    "the interval is too narrow for PSO's velocity range ((upper - lower) * \
                     {VELOCITY_RANGE_FRACTION:?} must be > 0), got [{lb:?}, {ub:?}]"
                ),
            });
        }
        // Every position is clamped to [lb, ub], so a point outside would be
        // silently moved: it is rejected.
        check_initial_point(initial_point, dimensions as usize, Some(bounds))
    }

    /// The optimizer's human-readable name.
    pub fn name(&self) -> String {
        String::from("Particle Swarm Optimization")
    }

    /// A short description of the optimizer.
    pub fn description(&self) -> String {
        String::from(
            "Trains a variational quantum circuit using Particle Swarm Optimization (PSO).",
        )
    }

    fn run_with_rng<R: Rng>(
        args: AlgorithmPSOArgs,
        rng: &mut R,
        observer: &mut dyn IterationObserver,
    ) -> Result<OptimizationOutcome, OptimizerError> {
        let AlgorithmPSOArgs {
            oracle,
            population_size,
            generations,
            dimensions,
            bounds,
            inertia_weight,
            cognitive_weight,
            social_weight,
            tolerance,
            seed: _,
            initial_point,
        } = args;

        let popsize = population_size as usize;
        let max_gen = generations as usize;
        let dims = dimensions as usize;
        Self::check_preconditions(
            population_size,
            dimensions,
            bounds,
            initial_point.as_deref(),
        )?;
        let (lb, ub) = bounds;
        let max_vel = (ub - lb) * 0.2;
        let vel_range = velocity_range(lb, ub);

        // Initialise positions uniformly in [lb, ub)
        let mut positions = Array2::<f64>::zeros((popsize, dims));
        for mut row in positions.outer_iter_mut() {
            for e in row.iter_mut() {
                *e = rng.random_range(lb..ub);
            }
        }

        // Initialise velocities uniformly in [-vel_range, vel_range)
        let mut velocities = Array2::<f64>::zeros((popsize, dims));
        for mut row in velocities.outer_iter_mut() {
            for e in row.iter_mut() {
                *e = rng.random_range(-vel_range..vel_range);
            }
        }

        // The caller's point replaces the first particle's position once the
        // swarm is drawn, so the other particles and the RNG stream are unchanged.
        if let (Some(point), Some(mut first)) = (&initial_point, positions.outer_iter_mut().next())
        {
            for (e, &x) in first.iter_mut().zip(point) {
                *e = x;
            }
        }

        // Evaluate initial population
        let init_candidates = rows_to_candidates(&positions);
        let mut personal_best_fitness = oracle.evaluate_batch(&init_candidates);
        check_oracle_len(init_candidates.len(), personal_best_fitness.len())?;
        let mut personal_best_positions = positions.clone();

        let mut global_best_idx = argmax(&personal_best_fitness);
        let mut global_best_pos = personal_best_positions.row(global_best_idx).to_vec();

        let mut iterations_run = 0usize;
        let mut converged = false;
        let mut stop_reason = StopReason::IterationBudget;
        // Global best fitness at the end of each generation (see
        // `OptimizationOutcome::fitness_history`).
        let mut fitness_history: Vec<f64> = Vec::with_capacity(max_gen);

        for generation in 0..max_gen {
            iterations_run = generation + 1;

            // Update velocities and positions
            let mut new_positions = Array2::<f64>::zeros((popsize, dims));
            let mut new_velocities = Array2::<f64>::zeros((popsize, dims));

            for i in 0..popsize {
                for d in 0..dims {
                    let r1: f64 = rng.random();
                    let r2: f64 = rng.random();
                    let new_vel = inertia_weight * velocities[[i, d]]
                        + cognitive_weight
                            * r1
                            * (personal_best_positions[[i, d]] - positions[[i, d]])
                        + social_weight * r2 * (global_best_pos[d] - positions[[i, d]]);
                    let new_vel = new_vel.max(-max_vel).min(max_vel);
                    let new_pos = (positions[[i, d]] + new_vel).max(lb).min(ub);
                    new_velocities[[i, d]] = new_vel;
                    new_positions[[i, d]] = new_pos;
                }
            }

            // Evaluate new positions in a single oracle call
            let candidates = rows_to_candidates(&new_positions);
            let new_fitness = oracle.evaluate_batch(&candidates);
            check_oracle_len(candidates.len(), new_fitness.len())?;

            // Update personal bests
            for i in 0..popsize {
                if new_fitness[i] > personal_best_fitness[i] {
                    personal_best_fitness[i] = new_fitness[i];
                    personal_best_positions
                        .row_mut(i)
                        .assign(&new_positions.row(i));
                }
            }

            // Recompute global best after all personal bests are updated
            global_best_idx = argmax(&personal_best_fitness);
            global_best_pos = personal_best_positions.row(global_best_idx).to_vec();

            positions = new_positions;
            velocities = new_velocities;

            fitness_history.push(personal_best_fitness[global_best_idx]);

            // A stop asked for here wins over the convergence stop below.
            let report = IterationReport {
                iteration: iterations_run,
                best_fitness: personal_best_fitness[global_best_idx],
                best_params: &global_best_pos,
            };
            if observer.observe(&report).is_break() {
                stop_reason = StopReason::Callback;
                break;
            }
            if population_converged(&positions, tolerance, generation) {
                converged = true;
                stop_reason = StopReason::ParameterTolerance;
                break;
            }
        }

        Ok(OptimizationOutcome {
            best_fitness: personal_best_fitness[global_best_idx],
            best_params: global_best_pos,
            iterations_run,
            converged,
            fitness_history,
            stop_reason,
        })
    }
}

impl Optimizer for AlgorithmPSO {
    type Args = AlgorithmPSOArgs;

    fn optimize_observed(
        &self,
        args: Self::Args,
        observer: &mut dyn IterationObserver,
    ) -> Result<OptimizationOutcome, OptimizerError> {
        with_seeded_rng(args.seed, |rng| Self::run_with_rng(args, rng, observer))
    }
}

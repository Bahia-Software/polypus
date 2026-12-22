//! Particle Swarm Optimization (PSO) optimizer.

use crate::bounds::{Bounds, BoundsMode};
use crate::error::OptimizerError;
use crate::objective::EvaluationOracle;
use crate::observer::{IterationObserver, IterationReport};
use crate::outcome::{OptimizationOutcome, Optimizer, StopReason};
use crate::rng::with_seeded_rng;
use crate::util::{
    argmax, check_oracle_len, check_start, population_converged, rows_to_candidates,
};
use ndarray::Array2;
use rand::{Rng, RngExt};

/// Particle Swarm Optimization optimizer.
pub struct AlgorithmPSO;

/// Arguments for the Particle Swarm Optimization optimizer.
///
/// The algorithm is completely decoupled from circuits and infrastructure:
/// all evaluation is delegated to [`oracle`](AlgorithmPSOArgs::oracle).
///
/// # Preconditions
///
/// `population_size` must be at least 1: an empty swarm has no particle to
/// evaluate. `bounds` must be a non-empty interval (`lb < ub`); positions and
/// velocities are drawn uniformly from ranges derived from it.
/// `parameter_bounds`, when given, has one interval per dimension.
/// `initial_point`, when given, holds `dimensions` finite values within
/// `[lb, ub]`, or within the box when `parameter_bounds` clips.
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
    /// Optional per-parameter box (see [`Bounds`]) that replaces `bounds`:
    /// positions are drawn from it, each coordinate's velocities scale with
    /// its own interval as they do with `bounds`, and each new position is
    /// brought back into it, clamped under [`Clip`](BoundsMode::Clip) as with
    /// `bounds`, or wrapped under [`Wrap`](BoundsMode::Wrap), where the pull
    /// towards the personal and global bests and the spread of the
    /// convergence test take the shortest arc. `initial_point` is wrapped into
    /// it, or must lie in it under `Clip`. `bounds` is still checked. `None`
    /// uses `bounds` exactly as before.
    pub parameter_bounds: Option<Bounds>,
}

impl AlgorithmPSO {
    /// Check the preconditions of [`AlgorithmPSOArgs`] that
    /// [`optimize`](Optimizer::optimize) checks before any RNG draw or oracle
    /// call, in the same order, without running anything: `population_size` (at
    /// least 1), `bounds`, then `parameter_bounds` (one interval per
    /// dimension), then `initial_point` (`dimensions` finite values within
    /// `bounds`, or within a clipping box). `train` and `qml.train` call it
    /// before any backend exists.
    pub fn check_preconditions(
        population_size: u32,
        dimensions: u32,
        bounds: (f64, f64),
        initial_point: Option<&[f64]>,
        parameter_bounds: Option<&Bounds>,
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
        // Positions are drawn from the half-open interval [lb, ub); reject an
        // empty or unbounded interval. `lb >= ub` covers the empty case; the
        // finiteness checks reject `NaN` (which fails every comparison) and an
        // infinite bound (which would make `random_range` draw from an unbounded
        // interval — a panic in the `Uniform` sampler, either for the position
        // draw or for the derived infinite `vel_range` velocity draw).
        if !lb.is_finite() || !ub.is_finite() || lb >= ub {
            return Err(OptimizerError::InvalidBounds { lb, ub });
        }
        // Every position is clamped to [lb, ub], so a point outside would be
        // silently moved: it is rejected.
        check_start(
            initial_point,
            dimensions as usize,
            parameter_bounds,
            Some(bounds),
        )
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
            parameter_bounds,
        } = args;

        let popsize = population_size as usize;
        let max_gen = generations as usize;
        let dims = dimensions as usize;
        Self::check_preconditions(
            population_size,
            dimensions,
            bounds,
            initial_point.as_deref(),
            parameter_bounds.as_ref(),
        )?;
        let (lb, ub) = bounds;
        // Each coordinate's interval: the box's, or `bounds` for all.
        let (lower, upper) = match &parameter_bounds {
            Some(b) => (b.lower().to_vec(), b.upper().to_vec()),
            None => (vec![lb; dims], vec![ub; dims]),
        };
        let max_vel: Vec<f64> = lower
            .iter()
            .zip(&upper)
            .map(|(l, u)| (u - l) * 0.2)
            .collect();
        let vel_range: Vec<f64> = lower
            .iter()
            .zip(&upper)
            .map(|(l, u)| (u - l) * 0.1)
            .collect();
        // The pull towards a best: the shortest arc in a wrapping box.
        let towards = |d: usize, delta: f64| match &parameter_bounds {
            Some(b) => b.difference(d, delta),
            None => delta,
        };

        // Initialise positions uniformly in [lb, ub)
        let mut positions = Array2::<f64>::zeros((popsize, dims));
        for mut row in positions.outer_iter_mut() {
            for (d, e) in row.iter_mut().enumerate() {
                *e = rng.random_range(lower[d]..upper[d]);
            }
        }

        // Initialise velocities uniformly in [-vel_range, vel_range)
        let mut velocities = Array2::<f64>::zeros((popsize, dims));
        for mut row in velocities.outer_iter_mut() {
            for (d, e) in row.iter_mut().enumerate() {
                *e = rng.random_range(-vel_range[d]..vel_range[d]);
            }
        }

        // The caller's point replaces the first particle's position once the
        // swarm is drawn, so the other particles and the RNG stream are unchanged.
        if let (Some(point), Some(mut first)) = (&initial_point, positions.outer_iter_mut().next())
        {
            for (d, (e, &x)) in first.iter_mut().zip(point).enumerate() {
                *e = match &parameter_bounds {
                    Some(b) => b.apply_coordinate(d, x),
                    None => x,
                };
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
                            * towards(d, personal_best_positions[[i, d]] - positions[[i, d]])
                        + social_weight * r2 * towards(d, global_best_pos[d] - positions[[i, d]]);
                    let new_vel = new_vel.max(-max_vel[d]).min(max_vel[d]);
                    let new_pos = match &parameter_bounds {
                        Some(b) => b.apply_coordinate(d, positions[[i, d]] + new_vel),
                        None => (positions[[i, d]] + new_vel).max(lb).min(ub),
                    };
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
            // In a wrapping box the spread is measured around the global best,
            // so a swarm gathered across the seam counts as gathered.
            let around_best;
            let spread = match &parameter_bounds {
                Some(b) if b.mode() == BoundsMode::Wrap => {
                    around_best = Array2::from_shape_fn((popsize, dims), |(i, d)| {
                        b.difference(d, positions[[i, d]] - global_best_pos[d])
                    });
                    &around_best
                }
                _ => &positions,
            };
            if population_converged(spread, tolerance, generation) {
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

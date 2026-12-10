//! Stop criteria a training run applies on top of its optimizer's own rule
//! (contract C-5): the [`StopCriteria`] of a [`TrainFlow`](crate::TrainFlow),
//! checked at the end of every iteration by a [`StopWatch`] around the run's
//! observer.

use std::collections::VecDeque;
use std::ops::ControlFlow;

use polypus_optimizers::{OptimizationOutcome, OptimizerError, StopReason};

use crate::dispatch::Method;
use crate::progress::{TrainObserver, TrainProgress};

/// The iterations a tolerance looks back over when `patience` is unset: 20,
/// the default `patience` of DE, CMA-ES and Adam.
pub const DEFAULT_PATIENCE: u32 = 20;

/// When a training run stops besides its optimizer's own rule, checked at the
/// end of every iteration: the run stops at the first iteration that meets a
/// criterion, and its outcome's `stop_reason` names that criterion. A field
/// left unset never stops the run.
///
/// - `fitness_tolerance` (in the fitness's units): the best fitness improved
///   by less than it over the last `patience` iterations
///   ([`StopReason::FitnessTolerance`]).
/// - `parameter_tolerance` (in the parameters' units, radians for rotation
///   angles): every coordinate of the best parameters stayed within a range
///   narrower than it over the last `patience` iterations
///   ([`StopReason::ParameterTolerance`]).
/// - `max_evaluations`: the candidates scored so far, as
///   [`TrainProgress::evaluations`] counts them, reached it
///   ([`StopReason::EvaluationBudget`]). It is checked after each iteration,
///   so a run can pass it by up to that iteration's evaluations (the first
///   iteration of DE and PSO also scores the initial population, SPSA's its
///   calibration batch).
///
/// A tolerance needs `patience + 1` iterations before it can stop the run;
/// with SPSA, `patience` must be at least its `eval_interval`
/// ([`check_method`](Self::check_method)), which a [`TrainFlow`](crate::TrainFlow)
/// checks before anything runs.
/// When several criteria are met at the same iteration, the first in the
/// order above names the stop.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StopCriteria {
    fitness_tolerance: Option<f64>,
    parameter_tolerance: Option<f64>,
    patience: u32,
    max_evaluations: Option<u64>,
}

impl StopCriteria {
    /// The criteria, or [`OptimizerError::InvalidConfig`] naming the first
    /// invalid field: a tolerance that is negative or not finite, a `patience`
    /// of 0 or without a tolerance, or a `max_evaluations` of 0. `patience`
    /// defaults to [`DEFAULT_PATIENCE`].
    pub fn new(
        fitness_tolerance: Option<f64>,
        patience: Option<u32>,
        parameter_tolerance: Option<f64>,
        max_evaluations: Option<u64>,
    ) -> Result<Self, OptimizerError> {
        let invalid = |parameter: &'static str, reason: String| {
            Err(OptimizerError::InvalidConfig { parameter, reason })
        };
        for (parameter, tolerance) in [
            ("fitness_tolerance", fitness_tolerance),
            ("parameter_tolerance", parameter_tolerance),
        ] {
            if let Some(t) = tolerance {
                if !t.is_finite() || t < 0.0 {
                    return invalid(parameter, format!("must be finite and >= 0, got {t}"));
                }
            }
        }
        if patience == Some(0) {
            return invalid("patience", "must be at least 1, got 0".to_string());
        }
        if patience.is_some() && fitness_tolerance.is_none() && parameter_tolerance.is_none() {
            return invalid(
                "patience",
                "needs fitness_tolerance or parameter_tolerance".to_string(),
            );
        }
        if max_evaluations == Some(0) {
            return invalid("max_evaluations", "must be at least 1, got 0".to_string());
        }
        Ok(StopCriteria {
            fitness_tolerance,
            parameter_tolerance,
            patience: patience.unwrap_or(DEFAULT_PATIENCE),
            max_evaluations,
        })
    }

    /// The fitness tolerance, if set.
    pub fn fitness_tolerance(&self) -> Option<f64> {
        self.fitness_tolerance
    }

    /// The parameter tolerance, if set.
    pub fn parameter_tolerance(&self) -> Option<f64> {
        self.parameter_tolerance
    }

    /// The iterations a tolerance looks back over.
    pub fn patience(&self) -> u32 {
        self.patience
    }

    /// The evaluation budget, if set.
    pub fn max_evaluations(&self) -> Option<u64> {
        self.max_evaluations
    }

    /// Whether the criteria suit `method`, or [`OptimizerError::InvalidConfig`]
    /// naming the field that does not: SPSA measures its parameters, and so
    /// can change its best, only every `eval_interval` iterations, so a
    /// tolerance needs a `patience` of at least `eval_interval`, or it would
    /// stop the run between two measurements.
    pub fn check_method(&self, method: &Method) -> Result<(), OptimizerError> {
        let tolerance = self.fitness_tolerance.is_some() || self.parameter_tolerance.is_some();
        match method {
            Method::Spsa(config) if tolerance && self.patience < config.eval_interval => {
                Err(OptimizerError::InvalidConfig {
                    parameter: "patience",
                    reason: format!(
                        "SPSA measures its best every eval_interval ({every}) iterations, so \
                         a tolerance needs patience >= {every}, got {}",
                        self.patience,
                        every = config.eval_interval,
                    ),
                })
            }
            _ => Ok(()),
        }
    }
}

/// The observer of a run with [`StopCriteria`]: it shows each iteration to the
/// run's own observer first, whose stop wins, then checks the criteria, and
/// remembers which one stopped the run.
pub(crate) struct StopWatch {
    criteria: StopCriteria,
    inner: Option<Box<dyn TrainObserver>>,
    fitness: VecDeque<f64>,
    params: VecDeque<Vec<f64>>,
    fired: Option<StopReason>,
}

impl StopWatch {
    pub(crate) fn new(criteria: StopCriteria, inner: Option<Box<dyn TrainObserver>>) -> Self {
        StopWatch {
            criteria,
            inner,
            fitness: VecDeque::new(),
            params: VecDeque::new(),
            fired: None,
        }
    }

    /// The criterion that stopped the run, if one did.
    pub(crate) fn fired(&self) -> Option<StopReason> {
        self.fired
    }

    /// Name the criterion that stopped the run in its `outcome`, where the
    /// optimizer reported [`StopReason::Callback`], and set `converged` for a
    /// tolerance, as for the optimizers' own.
    pub(crate) fn settle(&self, outcome: &mut OptimizationOutcome) {
        if let (Some(reason), StopReason::Callback) = (self.fired(), outcome.stop_reason) {
            outcome.stop_reason = reason;
            outcome.converged = reason != StopReason::EvaluationBudget;
        }
    }

    fn check(&mut self, progress: &TrainProgress<'_>) -> Option<StopReason> {
        // `patience + 1` values: the window's two ends are `patience` apart.
        let window = usize::try_from(self.criteria.patience)
            .map_or(usize::MAX, |patience| patience.saturating_add(1));
        let mut met = None;
        if let Some(tolerance) = self.criteria.fitness_tolerance {
            push_within(&mut self.fitness, progress.best_fitness, window);
            if let (Some(first), Some(last)) = (self.fitness.front(), self.fitness.back()) {
                if self.fitness.len() == window && last - first < tolerance {
                    met = Some(StopReason::FitnessTolerance);
                }
            }
        }
        if let Some(tolerance) = self.criteria.parameter_tolerance {
            push_within(&mut self.params, progress.best_params.to_vec(), window);
            if met.is_none() && self.params.len() == window && widest_span(&self.params) < tolerance
            {
                met = Some(StopReason::ParameterTolerance);
            }
        }
        if let Some(budget) = self.criteria.max_evaluations {
            if met.is_none() && progress.evaluations >= budget {
                met = Some(StopReason::EvaluationBudget);
            }
        }
        met
    }
}

/// The widest range a coordinate of `points` spans; `NaN` if a coordinate is
/// `NaN`, so that it never meets a tolerance.
fn widest_span(points: &VecDeque<Vec<f64>>) -> f64 {
    let dims = points.front().map_or(0, Vec::len);
    let mut widest = 0.0_f64;
    for j in 0..dims {
        let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
        for point in points {
            if point[j].is_nan() {
                return f64::NAN;
            }
            lo = lo.min(point[j]);
            hi = hi.max(point[j]);
        }
        widest = widest.max(hi - lo);
    }
    widest
}

/// Push `value`, keeping the last `window` values.
fn push_within<T>(values: &mut VecDeque<T>, value: T, window: usize) {
    values.push_back(value);
    while values.len() > window {
        values.pop_front();
    }
}

impl TrainObserver for StopWatch {
    fn observe(&mut self, progress: &TrainProgress<'_>) -> ControlFlow<()> {
        if let Some(inner) = self.inner.as_deref_mut() {
            inner.observe(progress)?;
        }
        match self.check(progress) {
            Some(reason) => {
                self.fired = Some(reason);
                ControlFlow::Break(())
            }
            None => ControlFlow::Continue(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SpsaConfig;

    fn invalid(parameter: &'static str, reason: &str) -> OptimizerError {
        OptimizerError::InvalidConfig {
            parameter,
            reason: reason.to_string(),
        }
    }

    #[test]
    fn new_rejects_each_invalid_field_by_name() {
        let cases = [
            (
                StopCriteria::new(Some(-0.1), None, None, None),
                invalid("fitness_tolerance", "must be finite and >= 0, got -0.1"),
            ),
            (
                StopCriteria::new(Some(f64::NAN), None, None, None),
                invalid("fitness_tolerance", "must be finite and >= 0, got NaN"),
            ),
            (
                StopCriteria::new(None, None, Some(f64::INFINITY), None),
                invalid("parameter_tolerance", "must be finite and >= 0, got inf"),
            ),
            (
                StopCriteria::new(Some(0.1), Some(0), None, None),
                invalid("patience", "must be at least 1, got 0"),
            ),
            (
                StopCriteria::new(None, Some(3), None, Some(10)),
                invalid("patience", "needs fitness_tolerance or parameter_tolerance"),
            ),
            (
                StopCriteria::new(None, None, None, Some(0)),
                invalid("max_evaluations", "must be at least 1, got 0"),
            ),
        ];
        for (got, want) in cases {
            assert_eq!(got, Err(want));
        }
    }

    #[test]
    fn patience_defaults_to_twenty() {
        let c = StopCriteria::new(Some(0.0), None, None, None).unwrap();
        assert_eq!(c.patience(), DEFAULT_PATIENCE);
        assert_eq!(DEFAULT_PATIENCE, 20);
    }

    /// Feed `(best_fitness, best_params, evaluations)` per iteration; the
    /// iteration (from 1) at which the watch stops and why.
    fn stops_at(
        criteria: StopCriteria,
        iterations: &[(f64, Vec<f64>, u64)],
    ) -> Option<(usize, StopReason)> {
        let mut watch = StopWatch::new(criteria, None);
        for (i, (best_fitness, best_params, evaluations)) in iterations.iter().enumerate() {
            let progress = TrainProgress {
                iteration: i + 1,
                best_fitness: *best_fitness,
                best_params,
                evaluations: *evaluations,
            };
            if watch.observe(&progress).is_break() {
                return Some((i + 1, watch.fired().expect("a criterion fired")));
            }
        }
        assert_eq!(watch.fired(), None);
        None
    }

    fn flat(n: usize) -> Vec<(f64, Vec<f64>, u64)> {
        (0..n)
            .map(|i| (1.0, vec![0.5], 10 * (i as u64 + 1)))
            .collect()
    }

    #[test]
    fn a_fitness_tolerance_needs_patience_plus_one_iterations() {
        let c = StopCriteria::new(Some(0.1), Some(3), None, None).unwrap();
        assert_eq!(stops_at(c, &flat(3)), None);
        assert_eq!(
            stops_at(c, &flat(5)),
            Some((4, StopReason::FitnessTolerance))
        );
    }

    #[test]
    fn a_fitness_tolerance_compares_the_ends_of_its_window() {
        // Improves by 0.05 per iteration, 0.15 over a window of 3
        // iterations, until it stalls: 0.09 over the window ending at
        // iteration 7.
        let fitness = [0.0, 0.05, 0.10, 0.15, 0.20, 0.24, 0.24];
        let iterations: Vec<_> = fitness.iter().map(|&f| (f, vec![0.0], 1)).collect();
        let c = StopCriteria::new(Some(0.1), Some(3), None, None).unwrap();
        assert_eq!(
            stops_at(c, &iterations),
            Some((7, StopReason::FitnessTolerance))
        );
    }

    #[test]
    fn a_parameter_tolerance_takes_the_widest_coordinate_span() {
        let iterations = vec![
            (0.0, vec![0.0, 1.0], 1),
            (0.5, vec![0.0, 1.3], 2),
            (0.6, vec![0.0, 1.35], 3),
            (0.7, vec![0.01, 1.36], 4),
        ];
        let c = StopCriteria::new(None, Some(2), Some(0.1), None).unwrap();
        // Window 1..=3 spans 0.35; window 2..=4 spans 0.06.
        assert_eq!(
            stops_at(c, &iterations),
            Some((4, StopReason::ParameterTolerance))
        );
    }

    #[test]
    fn a_parameter_tolerance_sees_a_move_that_came_back() {
        // Iterations 1..=3 end where they started, but went 0.5 away.
        let iterations = vec![
            (0.0, vec![0.0], 1),
            (0.5, vec![0.5], 2),
            (0.6, vec![0.0], 3),
            (0.7, vec![0.0], 4),
            (0.8, vec![0.0], 5),
        ];
        let c = StopCriteria::new(None, Some(2), Some(0.1), None).unwrap();
        assert_eq!(
            stops_at(c, &iterations),
            Some((5, StopReason::ParameterTolerance))
        );
    }

    #[test]
    fn a_nan_parameter_never_meets_a_tolerance() {
        let iterations: Vec<_> = (0..5).map(|_| (0.0, vec![0.0, f64::NAN], 1)).collect();
        let c = StopCriteria::new(None, Some(1), Some(0.1), None).unwrap();
        assert_eq!(stops_at(c, &iterations), None);
    }

    fn spsa(eval_interval: u32) -> Method {
        Method::Spsa(SpsaConfig {
            max_iters: 10,
            resamplings: 1,
            perturbation: 0.1,
            target_step: 0.63,
            alpha: 0.602,
            gamma: 0.101,
            stability_constant: 0.0,
            eval_interval,
        })
    }

    /// SPSA's best changes only every `eval_interval` iterations, so a
    /// shorter window would see a stall that is not one.
    #[test]
    fn a_tolerance_needs_spsas_eval_interval_as_patience() {
        let tolerance = |patience| StopCriteria::new(Some(0.1), Some(patience), None, None);
        let parameters = |patience| StopCriteria::new(None, Some(patience), Some(0.1), None);
        for c in [tolerance(4).unwrap(), parameters(4).unwrap()] {
            assert_eq!(
                c.check_method(&spsa(5)),
                Err(invalid(
                    "patience",
                    "SPSA measures its best every eval_interval (5) iterations, so a \
                     tolerance needs patience >= 5, got 4"
                ))
            );
            assert_eq!(c.check_method(&spsa(4)), Ok(()));
        }
        let budget = StopCriteria::new(None, None, None, Some(10)).unwrap();
        assert_eq!(budget.check_method(&spsa(50)), Ok(()));
    }

    #[test]
    fn an_evaluation_budget_stops_once_reached() {
        let c = StopCriteria::new(None, None, None, Some(25)).unwrap();
        assert_eq!(
            stops_at(c, &flat(5)),
            Some((3, StopReason::EvaluationBudget))
        );
    }

    #[test]
    fn criteria_met_together_name_the_first() {
        // At iteration 2 every tolerance and the budget of 20 are met.
        let all = StopCriteria::new(Some(0.1), Some(1), Some(0.1), Some(20)).unwrap();
        assert_eq!(
            stops_at(all, &flat(3)),
            Some((2, StopReason::FitnessTolerance))
        );
        let params = StopCriteria::new(None, Some(1), Some(0.1), Some(20)).unwrap();
        assert_eq!(
            stops_at(params, &flat(3)),
            Some((2, StopReason::ParameterTolerance))
        );
    }

    #[test]
    fn a_nan_fitness_never_meets_a_tolerance() {
        let iterations: Vec<_> = (0..5).map(|_| (f64::NAN, vec![0.0], 1)).collect();
        let c = StopCriteria::new(Some(0.1), Some(1), None, None).unwrap();
        assert_eq!(stops_at(c, &iterations), None);
    }

    #[test]
    fn the_runs_own_observer_sees_every_iteration_first_and_its_stop_wins() {
        use std::sync::{Arc, Mutex};
        let seen = Arc::new(Mutex::new(Vec::new()));
        let log = Arc::clone(&seen);
        let inner = move |p: &TrainProgress<'_>| {
            log.lock().unwrap().push(p.iteration);
            if p.iteration == 2 {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        };
        // The budget is met at iteration 2 too.
        let c = StopCriteria::new(None, None, None, Some(2)).unwrap();
        let mut watch = StopWatch::new(c, Some(Box::new(inner)));
        let params = [0.0];
        let at = |iteration| TrainProgress {
            iteration,
            best_fitness: 0.0,
            best_params: &params,
            evaluations: iteration as u64,
        };
        assert!(watch.observe(&at(1)).is_continue());
        assert!(watch.observe(&at(2)).is_break());
        assert_eq!(watch.fired(), None, "the run's observer stopped it");
        assert_eq!(*seen.lock().unwrap(), vec![1, 2]);
    }
}

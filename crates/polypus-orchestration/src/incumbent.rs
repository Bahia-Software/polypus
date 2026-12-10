//! The best a training run had reached when it failed (#436).
//!
//! Every [`TrainFlow`](crate::TrainFlow) run is observed through a
//! [`KeepIncumbent`], which keeps the last iteration the run ended and then
//! shows it to the run's own observer, if it has one. Once the run's
//! [`OracleErrorSlot`](crate::OracleErrorSlot) holds a failure, the run stops
//! at the end of that iteration without calling its observer (see
//! [`TrainObserver`]), so the iteration kept is the last one scored without a
//! failed batch: the sentinel values a failing oracle returns never reach it.

use std::ops::ControlFlow;

use polypus_optimizers::{OptimizationOutcome, StopReason};

use crate::flow::TrainOutcome;
use crate::progress::{TrainObserver, TrainProgress};

/// The end of one iteration, as kept.
struct Iteration {
    iteration: usize,
    best_fitness: f64,
    best_params: Vec<f64>,
    evaluations: u64,
}

/// Keeps the last iteration of a run, then shows it to `inner`.
pub(crate) struct KeepIncumbent {
    inner: Option<Box<dyn TrainObserver>>,
    last: Option<Iteration>,
    fitness_history: Vec<f64>,
}

impl KeepIncumbent {
    /// Observe a run for `inner`, which sees every iteration after it is kept.
    pub(crate) fn new(inner: Option<Box<dyn TrainObserver>>) -> Self {
        Self {
            inner,
            last: None,
            fitness_history: Vec::new(),
        }
    }

    /// What the run had reached at the end of the last iteration kept, as the
    /// outcome of a run that failed after it: [`StopReason::Failed`], not
    /// converged, no final evaluation. `None` before an iteration ended.
    pub(crate) fn partial(&self) -> Option<TrainOutcome> {
        let last = self.last.as_ref()?;
        Some(TrainOutcome {
            optimization: OptimizationOutcome {
                best_params: last.best_params.clone(),
                best_fitness: last.best_fitness,
                iterations_run: last.iteration,
                converged: false,
                fitness_history: self.fitness_history.clone(),
                stop_reason: StopReason::Failed,
            },
            final_evaluation: None,
            n_evaluations: last.evaluations,
        })
    }
}

impl TrainObserver for KeepIncumbent {
    fn observe(&mut self, progress: &TrainProgress<'_>) -> ControlFlow<()> {
        self.fitness_history.push(progress.best_fitness);
        let last = self.last.get_or_insert_with(|| Iteration {
            iteration: 0,
            best_fitness: 0.0,
            best_params: Vec::with_capacity(progress.best_params.len()),
            evaluations: 0,
        });
        last.iteration = progress.iteration;
        last.best_fitness = progress.best_fitness;
        last.best_params.clear();
        last.best_params.extend_from_slice(progress.best_params);
        last.evaluations = progress.evaluations;
        match &mut self.inner {
            Some(inner) => inner.observe(progress),
            None => ControlFlow::Continue(()),
        }
    }
}

//! Minimising a fitness (contract C-5): a [`TrainFlow`](crate::TrainFlow) with
//! `minimize` hands its optimizer, which always maximises, the negated fitness
//! and gradient, and reports every value back in the caller's sign: the
//! observer's and the trace's `best_fitness`, the outcome's `best_fitness` and
//! `fitness_history`, and the final batch.

use std::ops::ControlFlow;

use polypus_optimizers::{EvaluationOracle, GradientOracle, OptimizationOutcome};

use crate::dispatch::Oracles;
use crate::flow::FinalEvaluation;
use crate::progress::{TrainObserver, TrainProgress};

fn negate(values: Vec<f64>) -> Vec<f64> {
    values.into_iter().map(|v| -v).collect()
}

/// An evaluation oracle whose values are negated, final batch included.
struct Negated(Box<dyn EvaluationOracle>);

impl EvaluationOracle for Negated {
    fn evaluate_batch(&self, candidates: &[Vec<f64>]) -> Vec<f64> {
        negate(self.0.evaluate_batch(candidates))
    }

    fn evaluate_batch_with_shots(&self, candidates: &[Vec<f64>], shots: u32) -> Vec<f64> {
        negate(self.0.evaluate_batch_with_shots(candidates, shots))
    }
}

/// An exact gradient of the negated fitness: every value and gradient
/// negated; [`scores_theta`](GradientOracle::scores_theta) forwarded.
struct NegatedGradient(Box<dyn GradientOracle>);

impl GradientOracle for NegatedGradient {
    fn gradient(&self, theta: &[f64], param_index: usize) -> f64 {
        -self.0.gradient(theta, param_index)
    }

    fn gradient_batch(&self, theta: &[f64], dims: usize) -> Vec<f64> {
        negate(self.0.gradient_batch(theta, dims))
    }

    fn value_and_gradient(&self, theta: &[f64], dims: usize) -> Option<(f64, Vec<f64>)> {
        self.0
            .value_and_gradient(theta, dims)
            .map(|(value, gradient)| (-value, negate(gradient)))
    }

    fn scores_theta(&self) -> bool {
        self.0.scores_theta()
    }
}

/// `oracles` scoring the negated fitness.
pub(crate) fn negated(oracles: Oracles) -> Oracles {
    let Oracles {
        evaluation,
        gradient,
        full_evaluation,
    } = oracles;
    Oracles {
        evaluation: Box::new(Negated(evaluation)),
        gradient: gradient
            .map(|exact| -> Box<dyn GradientOracle> { Box::new(NegatedGradient(exact)) }),
        full_evaluation: full_evaluation
            .map(|full| -> Box<dyn EvaluationOracle> { Box::new(Negated(full)) }),
    }
}

/// Shows the run's observer each iteration in the caller's sign.
pub(crate) struct CallerSign(pub(crate) Box<dyn TrainObserver>);

impl TrainObserver for CallerSign {
    fn observe(&mut self, progress: &TrainProgress<'_>) -> ControlFlow<()> {
        self.0.observe(&TrainProgress {
            best_fitness: -progress.best_fitness,
            ..*progress
        })
    }
}

/// The optimizer's outcome in the caller's sign.
pub(crate) fn outcome_in_caller_sign(outcome: &mut OptimizationOutcome) {
    outcome.best_fitness = -outcome.best_fitness;
    for value in &mut outcome.fitness_history {
        *value = -*value;
    }
}

/// The final batch in the caller's sign.
pub(crate) fn final_in_caller_sign(evaluation: &mut FinalEvaluation) {
    evaluation.fitness = -evaluation.fitness;
    for value in &mut evaluation.values {
        *value = -*value;
    }
}

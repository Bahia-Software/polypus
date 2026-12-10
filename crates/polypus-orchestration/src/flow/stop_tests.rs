//! [`TrainFlow::stop`] and [`TrainFlow::minimize`] (contract C-5): the
//! criteria stop a run as its own observer would, and a minimising run is the
//! maximising run of the negated fitness, reported in the caller's sign.

use std::ops::ControlFlow;
use std::sync::{Arc, Mutex};

use polypus_optimizers::{GradientOracle, StopReason};

use super::tests::every_method;
use super::*;
use crate::trace::test_support::{params, sink_tracer, HashBackend, SharedSink};
use crate::{Scheduler, TrainProgress};

type Calls = Arc<Mutex<Vec<Vec<Vec<f64>>>>>;

/// `sign · Σ (xᵢ − 1)²`; it records every batch it scores.
struct SignedBowl {
    sign: f64,
    calls: Calls,
}

fn bowl(sign: f64, x: &[f64]) -> f64 {
    sign * x.iter().map(|xi| (xi - 1.0).powi(2)).sum::<f64>()
}

impl EvaluationOracle for SignedBowl {
    fn evaluate_batch(&self, candidates: &[Vec<f64>]) -> Vec<f64> {
        self.calls.lock().unwrap().push(candidates.to_vec());
        candidates.iter().map(|c| bowl(self.sign, c)).collect()
    }
}

/// The exact gradient of [`SignedBowl`], which also scores `θ` when
/// `scores_theta`; otherwise Adam scores `θ` itself and asks for the
/// gradient alone.
struct SignedBowlGradient {
    sign: f64,
    scores_theta: bool,
}

impl GradientOracle for SignedBowlGradient {
    fn gradient(&self, theta: &[f64], param_index: usize) -> f64 {
        self.sign * 2.0 * (theta[param_index] - 1.0)
    }

    fn value_and_gradient(&self, theta: &[f64], dims: usize) -> Option<(f64, Vec<f64>)> {
        self.scores_theta
            .then(|| (bowl(self.sign, theta), self.gradient_batch(theta, dims)))
    }

    fn scores_theta(&self) -> bool {
        self.scores_theta
    }
}

struct BowlFactory {
    sign: f64,
    scores_theta: bool,
    calls: Calls,
}

impl OracleFactory for BowlFactory {
    fn build(self, _: &Resources, _: &CancelToken, _: &OracleErrorSlot) -> Oracles {
        Oracles {
            evaluation: Box::new(SignedBowl {
                sign: self.sign,
                calls: self.calls,
            }),
            gradient: Some(Box::new(SignedBowlGradient {
                sign: self.sign,
                scores_theta: self.scores_theta,
            })),
            full_evaluation: None,
        }
    }
}

/// An iteration as the run's observer saw it: its number, best fitness, best
/// parameters and evaluations.
type Seen = (usize, f64, Vec<f64>, u64);

#[derive(Default)]
struct Setup {
    stop: Option<StopCriteria>,
    minimize: bool,
    final_shots: Option<u32>,
    /// Whether the run has an observer, which records what it is shown.
    observed: bool,
    /// The iteration at which that observer stops the run.
    observer_stops_at: Option<usize>,
    trace: Option<Arc<CallTracer>>,
    /// Whether the exact gradient scores `θ` itself (the default).
    gradient_only: bool,
}

struct Run {
    outcome: TrainOutcome,
    seen: Vec<Seen>,
    calls: Vec<Vec<Vec<f64>>>,
}

/// Trains `method` over two parameters with seed 7: a maximising run on
/// `-Σ (xᵢ − 1)²`, or a minimising one on `Σ (xᵢ − 1)²`.
fn run(method: Method, setup: Setup) -> Run {
    match try_run(method, setup) {
        Ok(run) => run,
        // `OracleError` does not implement `Debug`, so match rather than `.expect`.
        Err(_) => panic!("the train flow must run"),
    }
}

/// [`run`], or the run's error.
fn try_run(method: Method, setup: Setup) -> Result<Run, OracleError> {
    let sign = if setup.minimize { 1.0 } else { -1.0 };
    let calls = Calls::default();
    let seen = Arc::new(Mutex::new(Vec::new()));
    let record = Arc::clone(&seen);
    let stops_at = setup.observer_stops_at;
    let observer = setup.observed.then(|| {
        Box::new(move |p: &TrainProgress<'_>| {
            record.lock().unwrap().push((
                p.iteration,
                p.best_fitness,
                p.best_params.to_vec(),
                p.evaluations,
            ));
            if stops_at == Some(p.iteration) {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        }) as Box<dyn TrainObserver>
    });
    let resources = Resources::new(
        Arc::new(HashBackend { max_concurrency: 4 }),
        None,
        Arc::new(params()),
    )
    .unwrap();
    let flow = TrainFlow {
        factory: BowlFactory {
            sign,
            scores_theta: !setup.gradient_only,
            calls: Arc::clone(&calls),
        },
        method,
        dimensions: 2,
        seed: 7,
        initial_point: None,
        bounds: None,
        final_shots: setup.final_shots,
        observer,
        errors: OracleErrorSlot::new(),
        trace: setup.trace,
        stop: setup.stop,
        minimize: setup.minimize,
    };
    let outcome = Scheduler::ephemeral(resources).run(flow)?;
    let seen = seen.lock().unwrap().clone();
    let calls = calls.lock().unwrap().clone();
    Ok(Run {
        outcome,
        seen,
        calls,
    })
}

fn labels() -> Vec<&'static str> {
    every_method().into_iter().map(|(label, _)| label).collect()
}

/// The run of [`every_method`] named `label`, with SPSA measuring its
/// parameters every iteration, so that a tolerance with any `patience`
/// suits it.
fn method(label: &str) -> Method {
    let method = every_method()
        .into_iter()
        .find(|(l, _)| *l == label)
        .map(|(_, method)| method)
        .unwrap();
    match method {
        Method::Spsa(config) => Method::Spsa(crate::SpsaConfig {
            eval_interval: 1,
            ..config
        }),
        method => method,
    }
}

/// A tolerance with a `patience` below SPSA's `eval_interval` is refused.
#[test]
fn a_tolerance_spsa_cannot_see_is_refused_before_anything_runs() {
    let spsa = every_method()
        .into_iter()
        .find(|(label, _)| *label == "spsa")
        .map(|(_, method)| method)
        .unwrap();
    let Method::Spsa(config) = &spsa else {
        unreachable!()
    };
    assert_eq!(config.eval_interval, 2);
    let stop = StopCriteria::new(Some(0.1), Some(1), None, None).unwrap();
    let error = try_run(
        spsa,
        Setup {
            stop: Some(stop),
            ..Setup::default()
        },
    );
    match error {
        Err(OracleError::Config(OptimizerError::InvalidConfig { parameter, .. })) => {
            assert_eq!(parameter, "patience")
        }
        _ => panic!("refused"),
    }
}

/// Criteria that never stop a run change nothing in it, observed or not.
#[test]
fn criteria_that_never_fire_change_nothing() {
    let never = StopCriteria::new(None, None, None, Some(u64::MAX)).unwrap();
    for label in labels() {
        let plain = run(method(label), Setup::default());
        let watched = run(
            method(label),
            Setup {
                stop: Some(never),
                ..Setup::default()
            },
        );
        assert_eq!(watched.outcome, plain.outcome, "{label}");
        assert_eq!(watched.calls, plain.calls, "{label}");
    }
}

/// Each criterion, set to be met at the second iteration, stops the run
/// there and names itself; the run is the same up to the stop.
#[test]
fn each_criterion_stops_the_run_at_the_iteration_that_meets_it() {
    for label in labels() {
        let full = run(
            method(label),
            Setup {
                observed: true,
                ..Setup::default()
            },
        );
        assert!(full.seen.len() >= 3, "{label}: runs 3 iterations");
        let (first, second) = (full.seen[0].3, full.seen[1].3);
        assert!(second > first, "{label}: iteration 2 scores a candidate");
        let cases = [
            // Any finite improvement is below the largest finite tolerance.
            (
                StopCriteria::new(Some(f64::MAX), Some(1), None, None),
                StopReason::FitnessTolerance,
                true,
            ),
            (
                StopCriteria::new(None, Some(1), Some(f64::MAX), None),
                StopReason::ParameterTolerance,
                true,
            ),
            // Passed by iteration 2's batch, then reached by it exactly.
            (
                StopCriteria::new(None, None, None, Some(first + 1)),
                StopReason::EvaluationBudget,
                false,
            ),
            (
                StopCriteria::new(None, None, None, Some(second)),
                StopReason::EvaluationBudget,
                false,
            ),
        ];
        for (criteria, reason, converged) in cases {
            let stopped = run(
                method(label),
                Setup {
                    stop: Some(criteria.unwrap()),
                    observed: true,
                    ..Setup::default()
                },
            );
            let outcome = &stopped.outcome.optimization;
            assert_eq!(outcome.stop_reason, reason, "{label}");
            assert_eq!(outcome.converged, converged, "{label}: {reason}");
            assert_eq!(stopped.seen, full.seen[..2], "{label}: {reason}");
            assert_eq!(
                outcome.fitness_history,
                full.outcome.optimization.fitness_history[..2],
                "{label}: {reason}"
            );
        }
    }
}

/// The run's own observer, shown each iteration first, wins a stop at the
/// same iteration.
#[test]
fn the_runs_observer_wins_a_tie() {
    for label in labels() {
        let full = run(
            method(label),
            Setup {
                observed: true,
                ..Setup::default()
            },
        );
        let budget = StopCriteria::new(None, None, None, Some(full.seen[1].3)).unwrap();
        let stopped = run(
            method(label),
            Setup {
                stop: Some(budget),
                observed: true,
                observer_stops_at: Some(2),
                ..Setup::default()
            },
        );
        let outcome = &stopped.outcome.optimization;
        assert_eq!(outcome.stop_reason, StopReason::Callback, "{label}");
        assert!(!outcome.converged, "{label}");
        assert_eq!(stopped.seen, full.seen[..2], "{label}");
    }
}

fn negated(values: &[f64]) -> Vec<f64> {
    values.iter().map(|v| -v).collect()
}

/// Minimising `Σ (xᵢ − 1)²` runs exactly as maximising `-Σ (xᵢ − 1)²`, with
/// or without stop criteria and a final batch, and reports every value in
/// the caller's sign: the outcome, the final batch and what the observer is
/// shown.
#[test]
fn a_minimising_run_is_the_maximising_run_of_the_negated_fitness() {
    let criteria = StopCriteria::new(Some(1e-3), Some(2), Some(1e-3), None).unwrap();
    for label in labels() {
        for (stop, final_shots) in [
            (None, Some(100)),
            (Some(criteria), Some(100)),
            (Some(criteria), None),
        ] {
            let setup = |minimize| Setup {
                stop,
                minimize,
                final_shots,
                observed: true,
                ..Setup::default()
            };
            let max = run(method(label), setup(false));
            let min = run(method(label), setup(true));
            assert_eq!(min.calls, max.calls, "{label}: the same candidates");
            let (a, b) = (&max.outcome.optimization, &min.outcome.optimization);
            assert_eq!(b.best_params, a.best_params, "{label}");
            assert_eq!(b.best_fitness, -a.best_fitness, "{label}");
            assert_eq!(b.fitness_history, negated(&a.fitness_history), "{label}");
            assert_eq!(
                (b.iterations_run, b.converged, b.stop_reason),
                (a.iterations_run, a.converged, a.stop_reason),
                "{label}"
            );
            assert_eq!(min.outcome.n_evaluations, max.outcome.n_evaluations);
            match (&max.outcome.final_evaluation, &min.outcome.final_evaluation) {
                (Some(fa), Some(fb)) => {
                    assert_eq!(
                        (&fb.params, &fb.candidates, fb.shots),
                        (&fa.params, &fa.candidates, fa.shots),
                        "{label}"
                    );
                    assert_eq!(fb.fitness, -fa.fitness, "{label}");
                    assert_eq!(fb.values, negated(&fa.values), "{label}");
                }
                (None, None) => assert_eq!(final_shots, None),
                _ => panic!("{label}: one final batch"),
            }
            let flipped: Vec<Seen> = max
                .seen
                .iter()
                .map(|(i, f, p, e)| (*i, -f, p.clone(), *e))
                .collect();
            assert_eq!(min.seen, flipped, "{label}: the observer");
        }
    }
}

/// A minimising run's trace writes each iteration's best in the caller's
/// sign: the maximising run's of the negated fitness, negated.
#[test]
fn a_minimising_runs_trace_is_in_the_callers_sign() {
    let written = |label: &str, minimize: bool| {
        let sink = SharedSink::default();
        run(
            method(label),
            Setup {
                minimize,
                trace: Some(sink_tracer(&sink, label)),
                ..Setup::default()
            },
        );
        sink.lines()
            .iter()
            .filter(|line| line["ev"] == "iter")
            .map(|line| line["best"].as_f64().unwrap())
            .collect::<Vec<f64>>()
    };
    for label in labels() {
        let max = written(label, false);
        assert!(!max.is_empty(), "{label}");
        assert_eq!(written(label, true), negated(&max), "{label}");
    }
}

/// Adam's exact gradient, without the `θ` it scores itself, is negated too.
#[test]
fn a_minimising_adam_negates_a_gradient_alone() {
    let setup = |minimize| Setup {
        minimize,
        observed: true,
        gradient_only: true,
        ..Setup::default()
    };
    let max = run(method("adam"), setup(false));
    let min = run(method("adam"), setup(true));
    assert_eq!(min.calls, max.calls);
    assert_eq!(
        min.outcome.optimization.best_params,
        max.outcome.optimization.best_params
    );
    assert_eq!(
        min.outcome.optimization.fitness_history,
        negated(&max.outcome.optimization.fitness_history)
    );
}

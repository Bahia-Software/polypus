//! What a failed [`TrainFlow`] run gives back with its error: the best it had
//! reached at the end of its last iteration before the failure (#436).

use std::ops::ControlFlow;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use polypus_optimizers::{DeStrategy, OptimizerError, StopReason};

use super::*;
use crate::trace::test_support::{params, HashBackend};
use crate::{dispatch_optimizer, DeConfig, Scheduler, TrainProgress};

/// The error an oracle of these tests records.
#[derive(Debug)]
struct Down;

impl std::fmt::Display for Down {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("the backend is down")
    }
}

impl std::error::Error for Down {}

/// Scores every candidate `-1 - |x|²`, a value below zero, until its call
/// `fail_at` (counted from 0, a final batch included): from then on it records
/// [`Down`] in the run's slot and returns the `0.0` sentinel, which beats every
/// real value.
struct FailsAt {
    calls: Arc<AtomicUsize>,
    fail_at: usize,
    errors: OracleErrorSlot,
}

impl FailsAt {
    fn score(&self, candidates: &[Vec<f64>]) -> Vec<f64> {
        if self.calls.fetch_add(1, Ordering::SeqCst) >= self.fail_at {
            self.errors.record(Box::new(Down), "partial-test");
            return vec![0.0; candidates.len()];
        }
        candidates
            .iter()
            .map(|c| -1.0 - c.iter().map(|x| x * x).sum::<f64>())
            .collect()
    }
}

impl EvaluationOracle for FailsAt {
    fn evaluate_batch(&self, candidates: &[Vec<f64>]) -> Vec<f64> {
        self.score(candidates)
    }

    fn evaluate_batch_with_shots(&self, candidates: &[Vec<f64>], _shots: u32) -> Vec<f64> {
        self.score(candidates)
    }
}

/// Builds a [`FailsAt`] that fails from call `fail_at` on and counts its
/// calls in `calls`.
struct FailsAtFactory {
    fail_at: usize,
    calls: Arc<AtomicUsize>,
}

impl OracleFactory for FailsAtFactory {
    fn build(
        self,
        _resources: &Resources,
        _cancel: &CancelToken,
        errors: &OracleErrorSlot,
    ) -> Oracles {
        Box::new(FailsAt {
            calls: self.calls,
            fail_at: self.fail_at,
            errors: errors.clone(),
        })
        .into()
    }
}

/// DE over two parameters for `generations` generations of 6: one batch for
/// the first population, then one per generation.
fn de(generations: u32, population_size: u32) -> Method {
    Method::De(DeConfig {
        generations,
        population_size,
        tolerance: 0.0,
        patience: 100,
        strategy: DeStrategy::Rand1Bin,
        mutation_factor: None,
        crossover_rate: None,
    })
}

/// Train `method` with seed 7 through a [`FailsAt`] that fails from its call
/// `fail_at` on, with `observer` and `final_shots`.
fn train(
    method: Method,
    fail_at: usize,
    observer: Option<Box<dyn TrainObserver>>,
    final_shots: Option<u32>,
) -> Result<TrainOutcome, TrainFailure> {
    train_counting(
        method,
        fail_at,
        observer,
        final_shots,
        Arc::new(AtomicUsize::new(0)),
    )
}

/// [`train`], counting the oracle's calls in `calls`.
fn train_counting(
    method: Method,
    fail_at: usize,
    observer: Option<Box<dyn TrainObserver>>,
    final_shots: Option<u32>,
    calls: Arc<AtomicUsize>,
) -> Result<TrainOutcome, TrainFailure> {
    let resources = Resources::new(
        Arc::new(HashBackend { max_concurrency: 4 }),
        None,
        Arc::new(params()),
    )
    .unwrap();
    Scheduler::ephemeral(resources).run(TrainFlow {
        factory: FailsAtFactory { fail_at, calls },
        method,
        dimensions: 2,
        seed: 7,
        initial_point: None,
        final_shots,
        observer,
        errors: OracleErrorSlot::new(),
        trace: None,
    })
}

/// What an observer saw at the end of one iteration.
#[derive(Debug, Clone, PartialEq)]
struct Seen {
    iteration: usize,
    best_fitness: f64,
    best_params: Vec<f64>,
    evaluations: u64,
}

/// The iterations of a run that never fails, as an observer sees them.
fn iterations_of_an_unfailing_run(method: Method) -> Vec<Seen> {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let record = Arc::clone(&seen);
    let observer = move |progress: &TrainProgress<'_>| {
        record.lock().unwrap().push(Seen {
            iteration: progress.iteration,
            best_fitness: progress.best_fitness,
            best_params: progress.best_params.to_vec(),
            evaluations: progress.evaluations,
        });
        ControlFlow::Continue(())
    };
    assert!(train(method, usize::MAX, Some(Box::new(observer)), None).is_ok());
    let seen = seen.lock().unwrap().clone();
    seen
}

/// The partial outcome of a run that failed, which must have one.
fn partial(result: Result<TrainOutcome, TrainFailure>) -> TrainOutcome {
    match result {
        Ok(_) => panic!("the run must fail"),
        Err(failure) => {
            assert!(
                matches!(&failure.error, OracleError::Evaluation(e) if e.to_string() == "the backend is down"),
                "the oracle's error is the run's"
            );
            *failure
                .partial
                .expect("an iteration ended before the failure")
        }
    }
}

#[test]
fn a_run_that_fails_gives_back_its_last_iteration_before_the_failure() {
    // Calls 0 (the first population), 1 and 2 (generations 1 and 2) are
    // scored; generation 3's batch fails.
    let reached = partial(train(de(6, 6), 3, None, None));
    let seen = iterations_of_an_unfailing_run(de(6, 6));
    let last = &seen[1];
    assert_eq!(last.iteration, 2);
    let optimization = &reached.optimization;
    assert_eq!(optimization.iterations_run, 2);
    assert_eq!(optimization.best_params, last.best_params);
    assert_eq!(optimization.best_fitness, last.best_fitness);
    assert_eq!(
        optimization.fitness_history,
        [seen[0].best_fitness, seen[1].best_fitness]
    );
    assert_eq!(optimization.stop_reason, StopReason::Failed);
    assert!(!optimization.converged);
    assert_eq!(reached.final_evaluation, None);
    assert_eq!(reached.n_evaluations, last.evaluations);
}

#[test]
fn the_sentinel_of_a_failed_batch_never_becomes_the_best() {
    // Every real value is below zero and the failed batch scores 0.0, so an
    // incumbent taken after the failure would be the sentinel's.
    let reached = partial(train(de(6, 6), 2, None, None));
    assert_eq!(reached.optimization.iterations_run, 1);
    assert!(reached.optimization.best_fitness < -1.0);
    assert!(reached
        .optimization
        .fitness_history
        .iter()
        .all(|&f| f < -1.0));
}

#[test]
fn a_run_that_fails_before_its_first_iteration_ends_gives_back_nothing() {
    for fail_at in [0, 1] {
        match train(de(6, 6), fail_at, None, None) {
            Ok(_) => panic!("the run must fail"),
            Err(failure) => {
                assert!(matches!(failure.error, OracleError::Evaluation(_)));
                assert!(failure.partial.is_none(), "fail_at {fail_at}");
            }
        }
    }
}

#[test]
fn a_rejected_configuration_gives_back_nothing() {
    match train(de(6, 3), usize::MAX, None, None) {
        Ok(_) => panic!("DE refuses a population of 3"),
        Err(failure) => {
            assert!(matches!(
                failure.error,
                OracleError::Config(OptimizerError::PopulationTooSmall { .. })
            ));
            assert!(failure.partial.is_none());
        }
    }
}

#[test]
fn a_failed_final_batch_gives_back_the_optimizers_outcome() {
    let finished = match train(de(3, 6), usize::MAX, None, Some(100)) {
        Ok(outcome) => outcome,
        Err(_) => panic!("an unfailing run succeeds"),
    };
    // The first population and three generations, then the final batch.
    let reached = partial(train(de(3, 6), 4, None, Some(100)));
    let mut expected = finished.optimization.clone();
    expected.stop_reason = StopReason::Failed;
    assert_eq!(reached.optimization, expected);
    assert_eq!(reached.final_evaluation, None);
    assert_eq!(reached.n_evaluations, finished.n_evaluations);
}

#[test]
fn a_run_that_does_not_fail_is_unchanged() {
    let outcome = match train(de(6, 6), usize::MAX, None, None) {
        Ok(outcome) => outcome,
        Err(_) => panic!("an unfailing run succeeds"),
    };
    let errors = OracleErrorSlot::new();
    let oracle = FailsAt {
        calls: Arc::new(AtomicUsize::new(0)),
        fail_at: usize::MAX,
        errors: errors.clone(),
    };
    let unobserved = match dispatch_optimizer(de(6, 6), Box::new(oracle), 2, &errors, 7, None) {
        Ok(outcome) => outcome,
        Err(_) => panic!("an unfailing run succeeds"),
    };
    assert_eq!(outcome.optimization, unobserved);
}

/// The method of [`every_method`](super::tests::every_method) named `name`.
fn method_named(name: &str) -> Method {
    super::tests::every_method()
        .into_iter()
        .find(|(n, _)| *n == name)
        .map(|(_, method)| method)
        .expect("a method of every_method")
}

/// Every optimizer gives back the second iteration when a batch of the third
/// fails, as an observer of the same run without the failure saw it, and
/// makes no call after the end of the third: every run stops at the end of
/// the iteration in which a failure was recorded, traced or not.
#[test]
fn every_optimizer_gives_back_its_last_iteration_and_stops_after_the_failing_one() {
    for (name, _) in super::tests::every_method() {
        let calls = Arc::new(AtomicUsize::new(0));
        let seen = Arc::new(Mutex::new(Vec::new()));
        let (record, counted) = (Arc::clone(&seen), Arc::clone(&calls));
        let observer = move |progress: &TrainProgress<'_>| {
            let at = counted.load(Ordering::SeqCst);
            record.lock().unwrap().push((
                Seen {
                    iteration: progress.iteration,
                    best_fitness: progress.best_fitness,
                    best_params: progress.best_params.to_vec(),
                    evaluations: progress.evaluations,
                },
                at,
            ));
            ControlFlow::Continue(())
        };
        let unfailing = train_counting(
            method_named(name),
            usize::MAX,
            Some(Box::new(observer)),
            None,
            calls,
        );
        assert!(unfailing.is_ok(), "{name}: an unfailing run succeeds");
        let seen = seen.lock().unwrap().clone();
        assert!(seen.len() >= 3, "{name}: at least three iterations");
        // The first call after the second iteration fails.
        let calls = Arc::new(AtomicUsize::new(0));
        let reached = partial(train_counting(
            method_named(name),
            seen[1].1,
            None,
            None,
            Arc::clone(&calls),
        ));
        let optimization = &reached.optimization;
        let (first, second) = (&seen[0].0, &seen[1].0);
        assert_eq!(optimization.iterations_run, 2, "{name}");
        assert_eq!(optimization.best_params, second.best_params, "{name}");
        assert_eq!(optimization.best_fitness, second.best_fitness, "{name}");
        assert_eq!(
            optimization.fitness_history,
            [first.best_fitness, second.best_fitness],
            "{name}"
        );
        assert_eq!(reached.n_evaluations, second.evaluations, "{name}");
        assert_eq!(optimization.stop_reason, StopReason::Failed, "{name}");
        assert!(
            calls.load(Ordering::SeqCst) <= seen[2].1,
            "{name}: no call after the end of the third iteration"
        );
    }
}

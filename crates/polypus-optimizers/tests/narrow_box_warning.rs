//! The warning for a wrapped box too narrow for the finite-difference step
//! (contract C-5): under `Wrap`, an interval at most two steps wide gives a
//! gradient that is zero or can point the wrong way.
//!
//! `log::set_logger` is global per process, so this lives in its own test
//! binary. The logger keeps each thread's records apart, and the optimizers
//! log on the caller's thread, so every test reads only its own.

use std::cell::RefCell;
use std::f64::consts::TAU;
use std::sync::Once;

use polypus_optimizers::{
    AlgorithmQNG, AlgorithmQNGArgs, Bounds, BoundsMode, EvaluationOracle, FiniteDifferenceGradient,
    Optimizer, VarianceOracle,
};

struct Capture;

thread_local! {
    static WARNINGS: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
}

impl log::Log for Capture {
    fn enabled(&self, metadata: &log::Metadata<'_>) -> bool {
        metadata.level() <= log::Level::Warn
    }

    fn log(&self, record: &log::Record<'_>) {
        if self.enabled(record.metadata()) {
            WARNINGS.with(|w| w.borrow_mut().push(record.args().to_string()));
        }
    }

    fn flush(&self) {}
}

/// The warnings `body` logs on this thread.
fn warnings(body: impl FnOnce()) -> Vec<String> {
    static INSTALL: Once = Once::new();
    INSTALL.call_once(|| {
        log::set_logger(&Capture).expect("the only logger this test binary installs");
        log::set_max_level(log::LevelFilter::Warn);
    });
    WARNINGS.with(|w| w.borrow_mut().clear());
    body();
    WARNINGS.with(|w| w.borrow_mut().split_off(0))
}

struct Flat;

impl EvaluationOracle for Flat {
    fn evaluate_batch(&self, candidates: &[Vec<f64>]) -> Vec<f64> {
        vec![0.0; candidates.len()]
    }
}

impl VarianceOracle for Flat {
    fn variance(&self, _theta: &[f64], _param_index: usize) -> f64 {
        1.0
    }
}

/// A box whose first interval is a full period and whose second is `[lo, hi]`.
fn with_second(lo: f64, hi: f64, mode: BoundsMode) -> Bounds {
    Bounds::new(vec![0.0, lo], vec![TAU, hi], mode).expect("a valid box")
}

/// What building Adam's finite difference of step 0.2 with `bounds` logs.
fn adam_warnings(bounds: Bounds) -> Vec<String> {
    warnings(|| {
        FiniteDifferenceGradient::new(Flat, 0.2)
            .expect("a valid step")
            .with_bounds(bounds);
    })
}

fn message(lo: f64, hi: f64) -> String {
    format!(
        "finite_difference_step 0.2 is at least half the width of the bounds interval \
         [{lo}, {hi}] at index 1: under wrap the two probes of a finite difference meet or \
         pass each other there, so that gradient is zero or can point the wrong way; use a \
         smaller step, or clip if the parameter is not periodic"
    )
}

#[test]
fn a_wrapped_interval_at_most_two_steps_wide_is_warned_about() {
    // 1.1 − 0.7 is a rounding above 0.4: still two steps.
    for (lo, hi) in [(0.0, 0.3), (0.0, 0.4), (0.7, 1.1), (0.0, 0.05)] {
        assert_eq!(
            adam_warnings(with_second(lo, hi, BoundsMode::Wrap)),
            [message(lo, hi)]
        );
    }
}

#[test]
fn a_wider_or_a_clipping_box_logs_nothing() {
    let none: [String; 0] = [];
    assert_eq!(
        adam_warnings(with_second(0.0, 0.41, BoundsMode::Wrap)),
        none
    );
    assert_eq!(adam_warnings(with_second(0.0, 0.3, BoundsMode::Clip)), none);
}

#[test]
fn a_qng_run_warns_once() {
    let logged = warnings(|| {
        AlgorithmQNG
            .optimize(AlgorithmQNGArgs {
                oracle: Box::new(Flat),
                max_iters: 3,
                learning_rate: 0.1,
                finite_difference_step: 0.2,
                bounds: (-1.0, 1.0),
                dimensions: 2,
                variance_oracle: Box::new(Flat),
                tikhonov_reg: 0.0,
                seed: Some(1),
                initial_point: None,
                parameter_bounds: Some(with_second(0.0, 0.3, BoundsMode::Wrap)),
            })
            .expect("a narrow box still runs");
    });
    assert_eq!(logged, [message(0.0, 0.3)]);
}

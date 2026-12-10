//! What a training run gives back when it fails or is interrupted (#436).
//!
//! The error of a run carries `partial_result`: the [`TrainResult`] of what the
//! run had reached at the end of its last iteration before the failure, or
//! `None`. With `on_failure="return"`, `train` and `qml.train` return that
//! result instead of raising, with the error in its `error` field.

use pyo3::exceptions::{PyException, PyKeyboardInterrupt};
use pyo3::intern;
use pyo3::prelude::*;

use super::results::{train_result, TrainResult};
use crate::exceptions::configuration_error;
use crate::orchestration::TrainOutcome;
use polypus_optimizers::StopReason;

/// What `train` and `qml.train` do when the run fails.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OnFailure {
    /// Raise the error, which carries `partial_result` (the default).
    Raise,
    /// Return the error's `partial_result`; raise when it is `None`, and
    /// raise an error that asks the program to end ([`OnFailure::apply`]).
    Return,
}

/// Check `on_failure` before anything runs: `"raise"` or `"return"`, else a
/// `polypus.ConfigurationError`.
pub(crate) fn validate_on_failure(on_failure: &str) -> PyResult<OnFailure> {
    match on_failure {
        "raise" => Ok(OnFailure::Raise),
        "return" => Ok(OnFailure::Return),
        other => Err(configuration_error(format!(
            "on_failure must be \"raise\" or \"return\", got {other:?}"
        ))),
    }
}

impl OnFailure {
    /// What the entry point gives back for `out`, the run's outcome as raised:
    /// with [`Return`](Self::Return), an error that carries a partial result
    /// becomes that result. Only an `Exception` or a `KeyboardInterrupt` does:
    /// any other `BaseException`, such as `SystemExit`, asks the program to
    /// end, and is raised, still carrying `partial_result`.
    pub(crate) fn apply(self, py: Python<'_>, out: PyResult<Py<PyAny>>) -> PyResult<Py<PyAny>> {
        match (self, out) {
            (Self::Return, Err(err))
                if err.is_instance_of::<PyException>(py)
                    || err.is_instance_of::<PyKeyboardInterrupt>(py) =>
            {
                match err.value(py).getattr(intern!(py, "partial_result")) {
                    Ok(partial) if partial.is_instance_of::<TrainResult>() => Ok(partial.unbind()),
                    _ => Err(err),
                }
            }
            (_, out) => out,
        }
    }
}

/// `err`, the error a run raises, with its `partial_result` set: the
/// [`TrainResult`] of `partial`, with `error` set to `err` and `stop_reason`
/// `"interrupted"` for a `KeyboardInterrupt` (`"failed"` otherwise), or `None`
/// without one. An error whose own `__setattr__` refuses the attribute (a
/// frozen dataclass) gets it through `object.__setattr__`, as a frozen
/// dataclass sets its own fields; should that fail too, it is raised without
/// it, after a warning.
pub(crate) fn with_partial_result(
    py: Python<'_>,
    err: PyErr,
    partial: Option<Box<TrainOutcome>>,
    seed: u64,
    id: String,
) -> PyErr {
    let value = err.value(py).clone();
    let run_id = id.clone();
    let result = match partial {
        None => Ok(py.None()),
        Some(outcome) => {
            let stop_reason = if err.is_instance_of::<PyKeyboardInterrupt>(py) {
                StopReason::Interrupted
            } else {
                StopReason::Failed
            };
            let TrainOutcome {
                mut optimization,
                n_evaluations,
                ..
            } = *outcome;
            optimization.stop_reason = stop_reason;
            let result = TrainResult {
                error: Some(value.clone().into_any().unbind()),
                ..train_result(optimization, None, n_evaluations, seed, id)
            };
            Py::new(py, result).map(Py::into_any)
        }
    };
    let attached = result.and_then(|result| {
        let name = intern!(py, "partial_result");
        value.setattr(name, &result).or_else(|_| {
            py.import(intern!(py, "builtins"))?
                .getattr(intern!(py, "object"))?
                .call_method1(intern!(py, "__setattr__"), (&value, name, &result))
                .map(drop)
        })
    });
    if let Err(refused) = attached {
        log::warn!("run {run_id}: the run's error carries no partial_result: {refused}");
    }
    err
}

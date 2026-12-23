//! `polypus.StopCriteria`: the `stop` of `train` and `qml.train` (contract
//! C-5), checked on top of the optimizer's own stopping rule.

use polypus_orchestration::StopCriteria as Criteria;
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;

use super::callback::shown;
use super::extract::{real_arg, UnsignedArg};
use crate::exceptions::configuration_error;

/// When a training run stops, besides its optimizer's own rule. Pass it as
/// `train(..., stop=...)` or `qml.train(..., stop=...)`; each criterion is
/// checked at the end of every iteration, the first one met stops the run, and
/// `result.stop_reason` names it. A criterion left `None` never stops the run.
///
/// - `fitness_tolerance`, in the fitness's units: the best fitness improved by
///   less than it over the last `patience` iterations (`"fitness_tolerance"`).
/// - `parameter_tolerance`, in the parameters' units (radians for rotation
///   angles): every value of the best parameters stayed within a range
///   narrower than it over the last `patience` iterations
///   (`"parameter_tolerance"`).
/// - `patience`: the iterations both tolerances look back over, at least 1;
///   20 when unset with a tolerance, `None` without one. A tolerance stops a
///   run no earlier than iteration `patience + 1`. With `SPSA`, which
///   measures its best every `eval_interval` iterations, it must be at least
///   `eval_interval`.
/// - `max_evaluations`: the candidates scored so far, as
///   `TrainProgress.evaluations` counts them, reached it
///   (`"evaluation_budget"`). It is checked after each iteration, so a run can
///   pass it by up to that iteration's evaluations (the first iteration of
///   `DE` and `PSO` also scores the initial population, `SPSA`'s its
///   calibration batch).
///
/// A negative or non-finite tolerance, a `patience` or `max_evaluations`
/// below 1 or too large, and a `patience` without a tolerance raise
/// `ConfigurationError`; a `patience` or `max_evaluations` that is not an
/// integer (a `bool` too) raises `TypeError`.
#[pyclass(
    module = "polypus",
    name = "StopCriteria",
    frozen,
    eq,
    skip_from_py_object
)]
#[derive(Clone, Copy, PartialEq)]
pub struct StopCriteria {
    pub(crate) inner: Criteria,
}

#[pymethods]
impl StopCriteria {
    #[new]
    #[pyo3(signature = (*, fitness_tolerance = None, patience = None, parameter_tolerance = None, max_evaluations = None))]
    fn new(
        #[pyo3(from_py_with = real_arg::fitness_tolerance)] fitness_tolerance: Option<f64>,
        patience: Option<UnsignedArg<u32>>,
        #[pyo3(from_py_with = real_arg::parameter_tolerance)] parameter_tolerance: Option<f64>,
        max_evaluations: Option<UnsignedArg<u64>>,
    ) -> PyResult<Self> {
        // Read as every integer of the binding is (contract C-11).
        let patience = patience
            .map(|p| p.at_least_one("patience", u32::MAX))
            .transpose()
            .map_err(configuration_error)?;
        let max_evaluations = max_evaluations
            .map(|m| m.at_least_one("max_evaluations", u64::MAX))
            .transpose()
            .map_err(configuration_error)?;
        Criteria::new(
            fitness_tolerance,
            patience,
            parameter_tolerance,
            max_evaluations,
        )
        .map(|inner| StopCriteria { inner })
        .map_err(|e| configuration_error(e.to_string()))
    }

    /// The fitness tolerance, or `None`.
    #[getter]
    fn fitness_tolerance(&self) -> Option<f64> {
        self.inner.fitness_tolerance()
    }

    /// The iterations the tolerances look back over (20 when not given), or
    /// `None` without a tolerance.
    #[getter]
    fn patience(&self) -> Option<u32> {
        let tolerance =
            self.inner.fitness_tolerance().is_some() || self.inner.parameter_tolerance().is_some();
        tolerance.then(|| self.inner.patience())
    }

    /// The parameter tolerance, or `None`.
    #[getter]
    fn parameter_tolerance(&self) -> Option<f64> {
        self.inner.parameter_tolerance()
    }

    /// The evaluation budget, or `None`.
    #[getter]
    fn max_evaluations(&self) -> Option<u64> {
        self.inner.max_evaluations()
    }

    fn __repr__(&self) -> String {
        let show = |value: Option<String>| value.unwrap_or_else(|| "None".to_string());
        format!(
            "StopCriteria(fitness_tolerance={}, patience={}, parameter_tolerance={}, \
             max_evaluations={})",
            show(self.inner.fitness_tolerance().map(|v| format!("{v:?}"))),
            show(self.patience().map(|v| v.to_string())),
            show(self.inner.parameter_tolerance().map(|v| format!("{v:?}"))),
            show(self.inner.max_evaluations().map(|v| v.to_string())),
        )
    }
}

/// The `stop` of `train` or `qml.train`: a [`StopCriteria`] or `None`, else a
/// `TypeError` before anything runs.
pub(crate) fn validate_stop(stop: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Criteria>> {
    match stop.filter(|stop| !stop.is_none()) {
        None => Ok(None),
        Some(stop) => match stop.cast::<StopCriteria>() {
            Ok(criteria) => Ok(Some(criteria.get().inner)),
            Err(_) => Err(PyTypeError::new_err(format!(
                "stop must be a polypus.StopCriteria or None, got {}",
                shown(stop)
            ))),
        },
    }
}

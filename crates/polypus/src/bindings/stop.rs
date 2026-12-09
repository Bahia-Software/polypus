//! `polypus.StopCriteria`: the `stop` of `train` and `qml.train` (contract
//! C-5), checked on top of the optimizer's own stopping rule.

use polypus_orchestration::StopCriteria as Criteria;
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;

use super::callback::shown;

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
///   20 when unset. A tolerance stops a run no earlier than iteration
///   `patience + 1`.
/// - `max_evaluations`: the candidates scored so far, as
///   `TrainProgress.evaluations` counts them, reached it
///   (`"evaluation_budget"`). It is checked after each iteration, so a run
///   can pass it by up to one iteration's batch.
///
/// A negative or non-finite tolerance, a `patience` of 0 or without a
/// tolerance, and a `max_evaluations` of 0 raise `ConfigurationError`.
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
        fitness_tolerance: Option<f64>,
        patience: Option<u32>,
        parameter_tolerance: Option<f64>,
        max_evaluations: Option<u64>,
    ) -> PyResult<Self> {
        Criteria::new(
            fitness_tolerance,
            patience,
            parameter_tolerance,
            max_evaluations,
        )
        .map(|inner| StopCriteria { inner })
        .map_err(|e| crate::exceptions::configuration_error(e.to_string()))
    }

    /// The fitness tolerance, or `None`.
    #[getter]
    fn fitness_tolerance(&self) -> Option<f64> {
        self.inner.fitness_tolerance()
    }

    /// The iterations the tolerances look back over (20 when not given).
    #[getter]
    fn patience(&self) -> u32 {
        self.inner.patience()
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
            self.inner.patience(),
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

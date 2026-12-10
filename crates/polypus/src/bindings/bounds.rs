//! The `bounds` and `bounds_mode` arguments of `train` and `qml.train`
//! (issue #431): read into the run's [`Bounds`] and checked against the
//! method's own scalar `bounds` before anything runs.

use std::f64::consts::PI;

use polypus_optimizers::{Bounds, BoundsMode, OptimizerError};
use pyo3::prelude::*;

use super::adam::Adam;
use super::pso::PSO;
use super::qng::QNG;
use crate::exceptions::configuration_error;

/// The scalar `bounds` of `PSO`, `QNG` and `Adam` when it is not set.
pub(crate) const DEFAULT_SCALAR_BOUNDS: (f64, f64) = (-PI, PI);

/// Read `bounds` (one `(lower, upper)` pair per parameter) and `bounds_mode`
/// (`"wrap"` or `"clip"`) into the run's box; `None` without `bounds`.
///
/// A `bounds_mode` that is neither name, `"clip"` without `bounds`, a pair that
/// is not two values, `lower >= upper` or a non-finite end is a
/// `polypus.ConfigurationError`. Whether the box has one interval per
/// dimension is the optimizer's own check, made by `validate_method`.
pub(super) fn parse_bounds(
    bounds: Option<Vec<Vec<f64>>>,
    bounds_mode: &str,
) -> PyResult<Option<Bounds>> {
    let mode: BoundsMode = bounds_mode
        .parse()
        .map_err(|e: OptimizerError| configuration_error(e.to_string()))?;
    let Some(pairs) = bounds else {
        return match mode {
            BoundsMode::Clip => Err(configuration_error(
                "invalid bounds_mode: \"clip\" needs bounds",
            )),
            BoundsMode::Wrap => Ok(None),
        };
    };
    let mut lower = Vec::with_capacity(pairs.len());
    let mut upper = Vec::with_capacity(pairs.len());
    for (index, pair) in pairs.iter().enumerate() {
        let [lo, hi] = pair.as_slice() else {
            return Err(configuration_error(format!(
                "invalid bounds: every interval must be a (lower, upper) pair, got {} values \
                 at index {index}",
                pair.len()
            )));
        };
        lower.push(*lo);
        upper.push(*hi);
    }
    Bounds::new(lower, upper, mode)
        .map(Some)
        .map_err(|e| configuration_error(e.to_string()))
}

/// The per-parameter `bounds` replace the scalar `bounds` of `PSO`, `QNG` and
/// `Adam`, so one set explicitly next to them is a
/// `polypus.ConfigurationError`; an unset one, or another method, passes.
pub(super) fn check_scalar_bounds(
    method: &Bound<'_, PyAny>,
    bounds: Option<&Bounds>,
) -> PyResult<()> {
    if bounds.is_none() {
        return Ok(());
    }
    let explicit = if let Ok(pso) = method.extract::<PyRef<PSO>>() {
        pso.bounds.is_some().then_some("PSO")
    } else if let Ok(qng) = method.extract::<PyRef<QNG>>() {
        qng.bounds.is_some().then_some("QNG")
    } else if let Ok(adam) = method.extract::<PyRef<Adam>>() {
        adam.bounds.is_some().then_some("Adam")
    } else {
        None
    };
    match explicit {
        Some(name) => Err(configuration_error(format!(
            "invalid bounds: {name}'s bounds and the per-parameter bounds cannot both be set; \
             leave {name}'s bounds unset"
        ))),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn message(result: PyResult<Option<Bounds>>) -> String {
        Python::initialize();
        match result {
            Err(err) => Python::attach(|py| err.value(py).to_string()),
            Ok(_) => panic!("expected an error"),
        }
    }

    #[test]
    fn pairs_become_the_box_in_the_mode_given() {
        let bounds = parse_bounds(Some(vec![vec![0.0, 1.0], vec![-2.0, 3.5]]), "clip")
            .unwrap()
            .unwrap();
        assert_eq!(bounds.lower(), [0.0, -2.0]);
        assert_eq!(bounds.upper(), [1.0, 3.5]);
        assert_eq!(bounds.mode(), BoundsMode::Clip);
        assert!(parse_bounds(None, "wrap").unwrap().is_none());
    }

    #[test]
    fn a_bad_mode_or_pair_is_a_configuration_error() {
        assert_eq!(
            message(parse_bounds(None, "clip")),
            "invalid bounds_mode: \"clip\" needs bounds"
        );
        assert_eq!(
            message(parse_bounds(None, "Wrap")),
            "invalid bounds_mode: must be \"wrap\" or \"clip\", got \"Wrap\""
        );
        assert_eq!(
            message(parse_bounds(Some(vec![vec![0.0, 1.0], vec![]]), "wrap")),
            "invalid bounds: every interval must be a (lower, upper) pair, got 0 values at \
             index 1"
        );
        assert_eq!(
            message(parse_bounds(Some(vec![vec![1.0, 1.0]]), "wrap")),
            "invalid bounds: lower must be below upper, got [1, 1] at index 0"
        );
    }
}

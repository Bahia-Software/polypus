use pyo3::prelude::*;

use super::bounds::DEFAULT_SCALAR_BOUNDS;
use super::extract::{assign, assign_optional, optional_setting, real_arg, setting, UnsignedArg};

/// Quantum Natural Gradient optimizer configuration.
///
/// Its integer settings are integers from 0 to their type's largest value
/// (2³² − 1, 2⁶⁴ − 1 for `seed`), checked whenever they are passed or set:
/// another one raises `polypus.ConfigurationError` (a `ValueError`) naming it,
/// and a value that is not an integer (a `bool`, NumPy's `bool_` or a `float`
/// too) `TypeError` (contract C-11, **Builder integers**). A setting's own
/// minimum, where it has one, is checked when `train` starts (contract C-5).
#[pyclass(module = "polypus")]
#[allow(clippy::upper_case_acronyms)]
pub struct QNG {
    /// Iterations to run, an integer up to 2³² − 1; at least 1, checked when
    /// `train` starts.
    #[pyo3(get)]
    pub max_iters: u32,
    /// The scalar bounds, `None` until set (see the `bounds` property).
    pub bounds: Option<(f64, f64)>,
    #[pyo3(get)]
    pub learning_rate: f64,
    #[pyo3(get)]
    pub finite_difference_step: f64,
    #[pyo3(get)]
    pub tikhonov_reg: f64,
    #[pyo3(get, set)]
    pub variance_function: Py<PyAny>,
    /// Optional RNG seed pinned on the optimizer object, `None` or an integer
    /// from 0 to 2⁶⁴ − 1. Consumed by `train`/`qml.train` per the precedence
    /// rule (contract C-7): the explicit `seed` kwarg passed to the call wins;
    /// this field is the fallback; a fresh OS-entropy value is used when
    /// neither is set. `None` by default.
    #[pyo3(get)]
    pub seed: Option<u64>,
}

#[pymethods]
impl QNG {
    #[new]
    #[pyo3(
        signature = (variance_function, max_iters = UnsignedArg::of(100), bounds = None, learning_rate = 0.1, finite_difference_step = 0.1, tikhonov_reg = 0.05, seed = None),
        text_signature = "(variance_function, max_iters=100, bounds=None, learning_rate=0.1, finite_difference_step=0.1, tikhonov_reg=0.05, seed=None)"
    )]
    pub(crate) fn new(
        variance_function: Py<PyAny>,
        max_iters: UnsignedArg<u32>,
        #[pyo3(from_py_with = real_arg::bounds)] bounds: Option<(f64, f64)>,
        #[pyo3(from_py_with = real_arg::learning_rate)] learning_rate: f64,
        #[pyo3(from_py_with = real_arg::finite_difference_step)] finite_difference_step: f64,
        #[pyo3(from_py_with = real_arg::tikhonov_reg)] tikhonov_reg: f64,
        seed: Option<UnsignedArg<u64>>,
    ) -> PyResult<Self> {
        let max_iters = setting("max_iters", &max_iters, u32::MAX)?;
        let seed = optional_setting("seed", seed.as_ref(), u64::MAX)?;
        Ok(QNG {
            variance_function,
            max_iters,
            bounds,
            learning_rate,
            finite_difference_step,
            tikhonov_reg,
            seed,
        })
    }

    #[setter]
    fn set_max_iters(&mut self, max_iters: UnsignedArg<u32>) -> PyResult<()> {
        assign(&mut self.max_iters, "max_iters", &max_iters)
    }

    #[setter]
    fn set_seed(&mut self, seed: Option<UnsignedArg<u64>>) -> PyResult<()> {
        assign_optional(&mut self.seed, "seed", seed.as_ref())
    }

    #[setter]
    fn set_learning_rate(
        &mut self,
        #[pyo3(from_py_with = real_arg::learning_rate)] learning_rate: f64,
    ) {
        self.learning_rate = learning_rate;
    }

    #[setter]
    fn set_finite_difference_step(
        &mut self,
        #[pyo3(from_py_with = real_arg::finite_difference_step)] finite_difference_step: f64,
    ) {
        self.finite_difference_step = finite_difference_step;
    }

    #[setter]
    fn set_tikhonov_reg(
        &mut self,
        #[pyo3(from_py_with = real_arg::tikhonov_reg)] tikhonov_reg: f64,
    ) {
        self.tikhonov_reg = tikhonov_reg;
    }

    /// Range θ₀ is drawn from, `(lower, upper)` with `lower < upper`; θ is
    /// not confined to it. Reads `(-π, π)` when unset (the default). Setting
    /// it, or passing it, makes it explicit: `train(bounds=...)` and
    /// `qml.train(bounds=...)` then refuse it, since their per-parameter
    /// bounds replace it.
    #[getter]
    fn bounds(&self) -> (f64, f64) {
        self.bounds.unwrap_or(DEFAULT_SCALAR_BOUNDS)
    }

    #[setter]
    fn set_bounds(&mut self, #[pyo3(from_py_with = real_arg::bounds)] bounds: Option<(f64, f64)>) {
        self.bounds = bounds;
    }
}

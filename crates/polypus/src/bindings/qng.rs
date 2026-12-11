use pyo3::prelude::*;

use super::extract::{optional_setting, setting, UnsignedArg};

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
    /// Iterations to run.
    pub max_iters: u32,
    #[pyo3(get, set)]
    pub bounds: (f64, f64),
    #[pyo3(get, set)]
    pub learning_rate: f64,
    #[pyo3(get, set)]
    pub finite_difference_step: f64,
    #[pyo3(get, set)]
    pub tikhonov_reg: f64,
    #[pyo3(get, set)]
    pub variance_function: Py<PyAny>,
    /// Optional RNG seed pinned on the optimizer object. Consumed by
    /// `train`/`qml.train` per the precedence rule (contract C-7): the explicit
    /// `seed` kwarg passed to the call wins; this field is the fallback; a fresh
    /// OS-entropy value is used when neither is set. `None` by default.
    pub seed: Option<u64>,
}

#[pymethods]
impl QNG {
    #[new]
    #[pyo3(
        signature = (variance_function, max_iters = UnsignedArg::of(100), bounds = (-std::f64::consts::PI, std::f64::consts::PI), learning_rate = 0.1, finite_difference_step = 0.1, tikhonov_reg = 0.05, seed = None),
        text_signature = "(variance_function, max_iters=100, bounds=..., learning_rate=0.1, finite_difference_step=0.1, tikhonov_reg=0.05, seed=None)"
    )]
    pub(crate) fn new(
        variance_function: Py<PyAny>,
        max_iters: UnsignedArg<u32>,
        bounds: (f64, f64),
        learning_rate: f64,
        finite_difference_step: f64,
        tikhonov_reg: f64,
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

    /// Iterations to run, an integer up to 2³² − 1; at least 1, checked when
    /// `train` starts.
    #[getter]
    fn max_iters(&self) -> u32 {
        self.max_iters
    }

    #[setter]
    fn set_max_iters(&mut self, max_iters: UnsignedArg<u32>) -> PyResult<()> {
        self.max_iters = setting("max_iters", &max_iters, u32::MAX)?;
        Ok(())
    }

    /// Optional RNG seed pinned on the optimizer object, `None` or an integer
    /// from 0 to 2⁶⁴ − 1. Consumed by `train`/`qml.train` per the precedence
    /// rule (contract C-7): the explicit `seed` kwarg passed to the call wins;
    /// this field is the fallback; a fresh OS-entropy value is used when
    /// neither is set. `None` by default.
    #[getter]
    fn seed(&self) -> Option<u64> {
        self.seed
    }

    #[setter]
    fn set_seed(&mut self, seed: Option<UnsignedArg<u64>>) -> PyResult<()> {
        self.seed = optional_setting("seed", seed.as_ref(), u64::MAX)?;
        Ok(())
    }
}

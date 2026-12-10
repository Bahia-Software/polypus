use pyo3::prelude::*;

use super::extract::real_arg;

/// Quantum Natural Gradient optimizer configuration.
#[pyclass(module = "polypus")]
#[allow(clippy::upper_case_acronyms)]
pub struct QNG {
    #[pyo3(get, set)]
    pub max_iters: u32,
    #[pyo3(get)]
    pub bounds: (f64, f64),
    #[pyo3(get)]
    pub learning_rate: f64,
    #[pyo3(get)]
    pub finite_difference_step: f64,
    #[pyo3(get)]
    pub tikhonov_reg: f64,
    #[pyo3(get, set)]
    pub variance_function: Py<PyAny>,
    /// Optional RNG seed pinned on the optimizer object. Consumed by
    /// `train`/`qml.train` per the precedence rule (contract C-7): the explicit
    /// `seed` kwarg passed to the call wins; this field is the fallback; a fresh
    /// OS-entropy value is used when neither is set. `None` by default.
    #[pyo3(get, set)]
    pub seed: Option<u64>,
}

#[pymethods]
impl QNG {
    #[new]
    #[pyo3(signature = (variance_function, max_iters = 100, bounds = (-std::f64::consts::PI, std::f64::consts::PI), learning_rate = 0.1, finite_difference_step = 0.1, tikhonov_reg = 0.05, seed = None))]
    pub fn new(
        variance_function: Py<PyAny>,
        max_iters: u32,
        #[pyo3(from_py_with = real_arg::bounds)] bounds: (f64, f64),
        #[pyo3(from_py_with = real_arg::learning_rate)] learning_rate: f64,
        #[pyo3(from_py_with = real_arg::finite_difference_step)] finite_difference_step: f64,
        #[pyo3(from_py_with = real_arg::tikhonov_reg)] tikhonov_reg: f64,
        seed: Option<u64>,
    ) -> Self {
        QNG {
            variance_function,
            max_iters,
            bounds,
            learning_rate,
            finite_difference_step,
            tikhonov_reg,
            seed,
        }
    }

    #[setter]
    fn set_bounds(&mut self, #[pyo3(from_py_with = real_arg::bounds)] bounds: (f64, f64)) {
        self.bounds = bounds;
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
}

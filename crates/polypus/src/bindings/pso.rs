use pyo3::prelude::*;

use super::bounds::DEFAULT_SCALAR_BOUNDS;

/// Particle Swarm Optimization configuration.
#[pyclass(module = "polypus")]
#[allow(clippy::upper_case_acronyms)]
pub struct PSO {
    #[pyo3(get, set)]
    pub generations: u32,
    #[pyo3(get, set)]
    pub population_size: u32,
    /// The scalar bounds, `None` until set (see the `bounds` property).
    pub bounds: Option<(f64, f64)>,
    #[pyo3(get, set)]
    pub inertia_weight: f64,
    #[pyo3(get, set)]
    pub cognitive_weight: f64,
    #[pyo3(get, set)]
    pub social_weight: f64,
    #[pyo3(get, set)]
    pub tolerance: f64,
    /// Optional RNG seed pinned on the optimizer object. Consumed by
    /// `train`/`qml.train` per the precedence rule (contract C-7): the explicit
    /// `seed` kwarg passed to the call wins; this field is the fallback; a fresh
    /// OS-entropy value is used when neither is set. `None` by default.
    #[pyo3(get, set)]
    pub seed: Option<u64>,
}

#[pymethods]
impl PSO {
    #[new]
    #[pyo3(signature = (generations = 100, population_size = 50, bounds = None, inertia_weight = 0.5, cognitive_weight = 1.0, social_weight = 1.0, tolerance = 0.01, seed = None))]
    pub fn new(
        generations: u32,
        population_size: u32,
        bounds: Option<(f64, f64)>,
        inertia_weight: f64,
        cognitive_weight: f64,
        social_weight: f64,
        tolerance: f64,
        seed: Option<u64>,
    ) -> Self {
        PSO {
            generations,
            population_size,
            bounds,
            inertia_weight,
            cognitive_weight,
            social_weight,
            tolerance,
            seed,
        }
    }

    /// Range the initial positions are drawn from and every position is
    /// clamped to, `(lower, upper)` with `lower < upper`. Reads `(-π, π)`
    /// when unset (the default). Setting it, or passing it, makes it explicit:
    /// `train(bounds=...)` and `qml.train(bounds=...)` then refuse it, since
    /// their per-parameter bounds replace it.
    #[getter]
    fn bounds(&self) -> (f64, f64) {
        self.bounds.unwrap_or(DEFAULT_SCALAR_BOUNDS)
    }

    #[setter]
    fn set_bounds(&mut self, bounds: Option<(f64, f64)>) {
        self.bounds = bounds;
    }
}

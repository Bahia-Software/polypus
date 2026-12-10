use pyo3::prelude::*;

use super::extract::real_arg;

/// Particle Swarm Optimization configuration.
#[pyclass(module = "polypus")]
#[allow(clippy::upper_case_acronyms)]
pub struct PSO {
    #[pyo3(get, set)]
    pub generations: u32,
    #[pyo3(get, set)]
    pub population_size: u32,
    #[pyo3(get)]
    pub bounds: (f64, f64),
    #[pyo3(get)]
    pub inertia_weight: f64,
    #[pyo3(get)]
    pub cognitive_weight: f64,
    #[pyo3(get)]
    pub social_weight: f64,
    #[pyo3(get)]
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
    #[pyo3(signature = (generations = 100, population_size = 50, bounds = (-std::f64::consts::PI, std::f64::consts::PI), inertia_weight = 0.5, cognitive_weight = 1.0, social_weight = 1.0, tolerance = 0.01, seed = None))]
    pub fn new(
        generations: u32,
        population_size: u32,
        #[pyo3(from_py_with = real_arg::bounds)] bounds: (f64, f64),
        #[pyo3(from_py_with = real_arg::inertia_weight)] inertia_weight: f64,
        #[pyo3(from_py_with = real_arg::cognitive_weight)] cognitive_weight: f64,
        #[pyo3(from_py_with = real_arg::social_weight)] social_weight: f64,
        #[pyo3(from_py_with = real_arg::tolerance)] tolerance: f64,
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

    #[setter]
    fn set_bounds(&mut self, #[pyo3(from_py_with = real_arg::bounds)] bounds: (f64, f64)) {
        self.bounds = bounds;
    }

    #[setter]
    fn set_inertia_weight(
        &mut self,
        #[pyo3(from_py_with = real_arg::inertia_weight)] inertia_weight: f64,
    ) {
        self.inertia_weight = inertia_weight;
    }

    #[setter]
    fn set_cognitive_weight(
        &mut self,
        #[pyo3(from_py_with = real_arg::cognitive_weight)] cognitive_weight: f64,
    ) {
        self.cognitive_weight = cognitive_weight;
    }

    #[setter]
    fn set_social_weight(
        &mut self,
        #[pyo3(from_py_with = real_arg::social_weight)] social_weight: f64,
    ) {
        self.social_weight = social_weight;
    }

    #[setter]
    fn set_tolerance(&mut self, #[pyo3(from_py_with = real_arg::tolerance)] tolerance: f64) {
        self.tolerance = tolerance;
    }
}

use pyo3::prelude::*;

use super::bounds::DEFAULT_SCALAR_BOUNDS;
use super::extract::{assign, assign_optional, optional_setting, real_arg, setting, UnsignedArg};

/// Particle Swarm Optimization configuration.
///
/// Its integer settings are integers from 0 to their type's largest value
/// (2³² − 1, 2⁶⁴ − 1 for `seed`), checked whenever they are passed or set:
/// another one raises `polypus.ConfigurationError` (a `ValueError`) naming it,
/// and a value that is not an integer (a `bool`, NumPy's `bool_` or a `float`
/// too) `TypeError` (contract C-11, **Builder integers**). A setting's own
/// minimum, where it has one, is checked when `train` starts (contract C-5).
#[pyclass(module = "polypus")]
#[allow(clippy::upper_case_acronyms)]
pub struct PSO {
    /// Generations to run, an integer from 0 to 2³² − 1.
    #[pyo3(get)]
    pub generations: u32,
    /// Particles in the swarm, an integer up to 2³² − 1; at least 1, checked
    /// when `train` starts.
    #[pyo3(get)]
    pub population_size: u32,
    /// The scalar bounds, `None` until set (see the `bounds` property).
    pub bounds: Option<(f64, f64)>,
    #[pyo3(get)]
    pub inertia_weight: f64,
    #[pyo3(get)]
    pub cognitive_weight: f64,
    #[pyo3(get)]
    pub social_weight: f64,
    #[pyo3(get)]
    pub tolerance: f64,
    /// Optional RNG seed pinned on the optimizer object, `None` or an integer
    /// from 0 to 2⁶⁴ − 1. Consumed by `train`/`qml.train` per the precedence
    /// rule (contract C-7): the explicit `seed` kwarg passed to the call wins;
    /// this field is the fallback; a fresh OS-entropy value is used when
    /// neither is set. `None` by default.
    #[pyo3(get)]
    pub seed: Option<u64>,
}

#[pymethods]
impl PSO {
    #[new]
    #[pyo3(
        signature = (generations = UnsignedArg::of(100), population_size = UnsignedArg::of(50), bounds = None, inertia_weight = 0.5, cognitive_weight = 1.0, social_weight = 1.0, tolerance = 0.01, seed = None),
        text_signature = "(generations=100, population_size=50, bounds=None, inertia_weight=0.5, cognitive_weight=1.0, social_weight=1.0, tolerance=0.01, seed=None)"
    )]
    pub(crate) fn new(
        generations: UnsignedArg<u32>,
        population_size: UnsignedArg<u32>,
        #[pyo3(from_py_with = real_arg::bounds)] bounds: Option<(f64, f64)>,
        #[pyo3(from_py_with = real_arg::inertia_weight)] inertia_weight: f64,
        #[pyo3(from_py_with = real_arg::cognitive_weight)] cognitive_weight: f64,
        #[pyo3(from_py_with = real_arg::social_weight)] social_weight: f64,
        #[pyo3(from_py_with = real_arg::tolerance)] tolerance: f64,
        seed: Option<UnsignedArg<u64>>,
    ) -> PyResult<Self> {
        let generations = setting("generations", &generations, u32::MAX)?;
        let population_size = setting("population_size", &population_size, u32::MAX)?;
        let seed = optional_setting("seed", seed.as_ref(), u64::MAX)?;
        Ok(PSO {
            generations,
            population_size,
            bounds,
            inertia_weight,
            cognitive_weight,
            social_weight,
            tolerance,
            seed,
        })
    }

    #[setter]
    fn set_generations(&mut self, generations: UnsignedArg<u32>) -> PyResult<()> {
        assign(&mut self.generations, "generations", &generations)
    }

    #[setter]
    fn set_population_size(&mut self, population_size: UnsignedArg<u32>) -> PyResult<()> {
        assign(
            &mut self.population_size,
            "population_size",
            &population_size,
        )
    }

    #[setter]
    fn set_seed(&mut self, seed: Option<UnsignedArg<u64>>) -> PyResult<()> {
        assign_optional(&mut self.seed, "seed", seed.as_ref())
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
    fn set_bounds(&mut self, #[pyo3(from_py_with = real_arg::bounds)] bounds: Option<(f64, f64)>) {
        self.bounds = bounds;
    }
}

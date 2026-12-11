use pyo3::prelude::*;

use super::extract::{optional_setting, setting, UnsignedArg};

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
    /// Generations to run.
    pub generations: u32,
    /// Particles in the swarm.
    pub population_size: u32,
    #[pyo3(get, set)]
    pub bounds: (f64, f64),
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
    pub seed: Option<u64>,
}

#[pymethods]
impl PSO {
    #[new]
    #[pyo3(
        signature = (generations = UnsignedArg::of(100), population_size = UnsignedArg::of(50), bounds = (-std::f64::consts::PI, std::f64::consts::PI), inertia_weight = 0.5, cognitive_weight = 1.0, social_weight = 1.0, tolerance = 0.01, seed = None),
        text_signature = "(generations=100, population_size=50, bounds=..., inertia_weight=0.5, cognitive_weight=1.0, social_weight=1.0, tolerance=0.01, seed=None)"
    )]
    pub(crate) fn new(
        generations: UnsignedArg<u32>,
        population_size: UnsignedArg<u32>,
        bounds: (f64, f64),
        inertia_weight: f64,
        cognitive_weight: f64,
        social_weight: f64,
        tolerance: f64,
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

    /// Generations to run, an integer from 0 to 2³² − 1.
    #[getter]
    fn generations(&self) -> u32 {
        self.generations
    }

    #[setter]
    fn set_generations(&mut self, generations: UnsignedArg<u32>) -> PyResult<()> {
        self.generations = setting("generations", &generations, u32::MAX)?;
        Ok(())
    }

    /// Particles in the swarm, an integer up to 2³² − 1.
    #[getter]
    fn population_size(&self) -> u32 {
        self.population_size
    }

    #[setter]
    fn set_population_size(&mut self, population_size: UnsignedArg<u32>) -> PyResult<()> {
        self.population_size = setting("population_size", &population_size, u32::MAX)?;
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

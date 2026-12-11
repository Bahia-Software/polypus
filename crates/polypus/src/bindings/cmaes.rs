use pyo3::prelude::*;

use super::extract::{optional_setting, setting, UnsignedArg};

/// CMA-ES optimizer configuration: the covariance matrix adaptation evolution
/// strategy, with optional IPOP restarts that double the population.
///
/// The mean and the samples live unwrapped in ℝ^d and every candidate is
/// wrapped into `[0, 2π)` before it is evaluated, like DE's. The settings are
/// validated when `train`/`qml.train` starts, before any circuit runs: an
/// invalid one raises `ValueError` (contract C-5).
///
/// Its integer settings are integers from 0 to their type's largest value
/// (2³² − 1, 2⁶⁴ − 1 for `seed`), checked whenever they are passed or set:
/// another one raises `polypus.ConfigurationError` (a `ValueError`) naming it,
/// and a value that is not an integer (a `bool`, NumPy's `bool_` or a `float`
/// too) `TypeError` (contract C-11, **Builder integers**). A setting's own
/// minimum, where it has one, is checked when `train` starts (contract C-5).
#[pyclass(module = "polypus")]
#[allow(clippy::upper_case_acronyms)]
pub struct CMAES {
    /// Total generations over the first run and every restart; each is one
    /// batch of `population_size` circuits (doubled after each restart). At
    /// least 1.
    pub generations: u32,
    /// Population λ of the first run, at least 2; `None` (the default) is
    /// Hansen's `4 + ⌊3 ln d⌋` for `d = dimensions`. Each restart doubles it.
    pub population_size: Option<u32>,
    /// Initial step size σ₀ in radians, finite and in `(0, 2π]`; every restart
    /// starts from it again. Defaults to π/2. The spread of each angle stays
    /// within `max(σ₀, π/2)` during the run.
    #[pyo3(get, set)]
    pub sigma0: f64,
    /// Minimum improvement of a run's best fitness over its last `patience`
    /// generations below which the run ends (DE's rule, contract C-5).
    #[pyo3(get, set)]
    pub tolerance: f64,
    /// Generations over which a run's best-fitness improvement is measured.
    /// At least 1, checked when `train` starts. Defaults to 20.
    pub patience: u32,
    /// IPOP restarts allowed after the first run ends; each doubles the
    /// population and shares the `generations` budget. Defaults to 0.
    pub restarts: u32,
    /// Optional RNG seed pinned on the optimizer object. Consumed by
    /// `train`/`qml.train` per the precedence rule (contract C-7): the explicit
    /// `seed` kwarg passed to the call wins; this field is the fallback; a fresh
    /// OS-entropy value is used when neither is set. `None` by default.
    pub seed: Option<u64>,
}

#[pymethods]
impl CMAES {
    #[new]
    #[pyo3(
        signature = (generations = UnsignedArg::of(100), population_size = None, sigma0 = std::f64::consts::FRAC_PI_2, tolerance = 0.01, patience = UnsignedArg::of(20), restarts = UnsignedArg::of(0), seed = None),
        text_signature = "(generations=100, population_size=None, sigma0=..., tolerance=0.01, patience=20, restarts=0, seed=None)"
    )]
    pub(crate) fn new(
        generations: UnsignedArg<u32>,
        population_size: Option<UnsignedArg<u32>>,
        sigma0: f64,
        tolerance: f64,
        patience: UnsignedArg<u32>,
        restarts: UnsignedArg<u32>,
        seed: Option<UnsignedArg<u64>>,
    ) -> PyResult<Self> {
        let generations = setting("generations", &generations, u32::MAX)?;
        let population_size =
            optional_setting("population_size", population_size.as_ref(), u32::MAX)?;
        let patience = setting("patience", &patience, u32::MAX)?;
        let restarts = setting("restarts", &restarts, u32::MAX)?;
        let seed = optional_setting("seed", seed.as_ref(), u64::MAX)?;
        Ok(CMAES {
            generations,
            population_size,
            sigma0,
            tolerance,
            patience,
            restarts,
            seed,
        })
    }

    /// Total generations over the first run and every restart, an integer
    /// up to 2³² − 1; at least 1, checked when `train` starts.
    #[getter]
    fn generations(&self) -> u32 {
        self.generations
    }

    #[setter]
    fn set_generations(&mut self, generations: UnsignedArg<u32>) -> PyResult<()> {
        self.generations = setting("generations", &generations, u32::MAX)?;
        Ok(())
    }

    /// Population λ of the first run, `None` or an integer up to 2³² − 1; at
    /// least 2, checked when `train` starts. `None` (the default) is Hansen's
    /// `4 + ⌊3 ln d⌋` for `d = dimensions`. Each restart doubles it.
    #[getter]
    fn population_size(&self) -> Option<u32> {
        self.population_size
    }

    #[setter]
    fn set_population_size(&mut self, population_size: Option<UnsignedArg<u32>>) -> PyResult<()> {
        self.population_size =
            optional_setting("population_size", population_size.as_ref(), u32::MAX)?;
        Ok(())
    }

    /// Generations over which a run's best-fitness improvement is measured,
    /// an integer up to 2³² − 1; at least 1, checked when `train` starts.
    /// Defaults to 20.
    #[getter]
    fn patience(&self) -> u32 {
        self.patience
    }

    #[setter]
    fn set_patience(&mut self, patience: UnsignedArg<u32>) -> PyResult<()> {
        self.patience = setting("patience", &patience, u32::MAX)?;
        Ok(())
    }

    /// IPOP restarts allowed after the first run ends, an integer up to
    /// 2³² − 1; small enough that the largest population, `λ₀·2^restarts`,
    /// fits in a `u32`, checked when `train` starts. Each doubles the
    /// population and shares the `generations` budget. Defaults to 0.
    #[getter]
    fn restarts(&self) -> u32 {
        self.restarts
    }

    #[setter]
    fn set_restarts(&mut self, restarts: UnsignedArg<u32>) -> PyResult<()> {
        self.restarts = setting("restarts", &restarts, u32::MAX)?;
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

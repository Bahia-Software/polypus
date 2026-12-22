use pyo3::prelude::*;

use super::extract::{assign, assign_optional, optional_setting, real_arg, setting, UnsignedArg};

/// SPSA optimizer configuration: Spall's simultaneous perturbation stochastic
/// approximation, climbing the fitness along a gradient estimated from two
/// circuits per random perturbation, whatever the number of parameters.
///
/// The run starts with one calibration batch of 50 circuits around the
/// starting point that sets the gain so that, with `resamplings=1`, the first
/// step moves each parameter by about `target_step`; with more perturbations
/// the average of their estimates is smaller on average, so the first step is
/// usually shorter. Each iteration then sends one batch of `2·resamplings`
/// circuits, plus the current parameters on the first
/// iteration and every `eval_interval` iterations after it; after the last
/// step, one more circuit measures the parameters it reached.
/// `best_params` is the best of the parameters measured. The run always makes
/// `max_iters` iterations and reports `converged=False`. The settings are
/// validated when `train`/`qml.train` starts, before any circuit runs: an
/// invalid one raises `ValueError` (contract C-5).
///
/// Its integer settings are integers from 0 to their type's largest value
/// (2³² − 1, 2⁶⁴ − 1 for `seed`), checked whenever they are passed or set:
/// another one raises `polypus.ConfigurationError` (a `ValueError`) naming it,
/// and a value that is not an integer (a `bool`, NumPy's `bool_` or a `float`
/// too) `TypeError` (contract C-11, **Builder integers**). A setting's own
/// minimum, where it has one, is checked when `train` starts (contract C-5).
#[pyclass(module = "polypus", name = "SPSA")]
pub struct Spsa {
    /// Iterations after the calibration batch, an integer up to 2³² − 1; at
    /// least 1, checked when `train` starts.
    #[pyo3(get)]
    pub max_iters: u32,
    /// Random perturbations averaged per iteration, K: an integer up to
    /// 2³² − 1; at least 1, and small enough that a batch of
    /// `2·resamplings + 1` circuits fits, checked when `train` starts. `1` is
    /// Spall's SPSA.
    #[pyo3(get)]
    pub resamplings: u32,
    /// Perturbation size `c` in radians, finite and `> 0`: iteration k
    /// perturbs every parameter by `±c/k^gamma`. Defaults to `0.1`. Shot noise
    /// in the two fitness values is divided by the perturbation, so a small
    /// one ruins the estimate.
    #[pyo3(get)]
    pub perturbation: f64,
    /// Size in radians of the first step on each parameter with
    /// `resamplings=1`, finite and `> 0`, which the calibration batch turns
    /// into the gain `a`; with more perturbations the first step is shorter.
    /// Defaults to `0.63`. Later steps shrink as `1/(k + stability_constant)^alpha`.
    #[pyo3(get)]
    pub target_step: f64,
    /// Decay exponent of the step gain, in `(0.5, 1]`. Defaults to Spall's
    /// practical `0.602`.
    #[pyo3(get)]
    pub alpha: f64,
    /// Decay exponent of the perturbation, `> 0` with `alpha - gamma > 0.5`.
    /// Defaults to Spall's practical `0.101`.
    #[pyo3(get)]
    pub gamma: f64,
    /// Spall's stability constant `A`, finite and `>= 0`: iteration k's gain is
    /// `a/(k + A)^alpha`. The calibration keeps the first step at
    /// `target_step` whatever `A`, so a larger `A` makes the steps shrink more
    /// slowly at first. Defaults to `0`, `a/k^alpha`; Spall suggests about a
    /// tenth of `max_iters`, or less.
    #[pyo3(get)]
    pub stability_constant: f64,
    /// Iterations between measurements of the parameters themselves, an
    /// integer up to 2³² − 1; at least 1, checked when `train` starts.
    /// Defaults to 20.
    #[pyo3(get)]
    pub eval_interval: u32,
    /// Optional RNG seed pinned on the optimizer object, `None` or an integer
    /// from 0 to 2⁶⁴ − 1. Consumed by `train`/`qml.train` per the precedence
    /// rule (contract C-7): the explicit `seed` kwarg passed to the call wins;
    /// this field is the fallback; a fresh OS-entropy value is used when
    /// neither is set. `None` by default.
    #[pyo3(get)]
    pub seed: Option<u64>,
}

#[pymethods]
impl Spsa {
    #[new]
    // `stability_constant` comes last, after `seed`, so a positional `seed`
    // keeps its place.
    #[pyo3(
        signature = (max_iters = UnsignedArg::of(300), resamplings = UnsignedArg::of(1), perturbation = 0.1, target_step = 0.63, alpha = 0.602, gamma = 0.101, eval_interval = UnsignedArg::of(20), seed = None, stability_constant = 0.0),
        text_signature = "(max_iters=300, resamplings=1, perturbation=0.1, target_step=0.63, alpha=0.602, gamma=0.101, eval_interval=20, seed=None, stability_constant=0.0)"
    )]
    pub(crate) fn new(
        max_iters: UnsignedArg<u32>,
        resamplings: UnsignedArg<u32>,
        #[pyo3(from_py_with = real_arg::perturbation)] perturbation: f64,
        #[pyo3(from_py_with = real_arg::target_step)] target_step: f64,
        #[pyo3(from_py_with = real_arg::alpha)] alpha: f64,
        #[pyo3(from_py_with = real_arg::gamma)] gamma: f64,
        eval_interval: UnsignedArg<u32>,
        seed: Option<UnsignedArg<u64>>,
        #[pyo3(from_py_with = real_arg::stability_constant)] stability_constant: f64,
    ) -> PyResult<Self> {
        let max_iters = setting("max_iters", &max_iters, u32::MAX)?;
        let resamplings = setting("resamplings", &resamplings, u32::MAX)?;
        let eval_interval = setting("eval_interval", &eval_interval, u32::MAX)?;
        let seed = optional_setting("seed", seed.as_ref(), u64::MAX)?;
        Ok(Spsa {
            max_iters,
            resamplings,
            perturbation,
            target_step,
            alpha,
            gamma,
            stability_constant,
            eval_interval,
            seed,
        })
    }

    #[setter]
    fn set_max_iters(&mut self, max_iters: UnsignedArg<u32>) -> PyResult<()> {
        assign(&mut self.max_iters, "max_iters", &max_iters)
    }

    #[setter]
    fn set_resamplings(&mut self, resamplings: UnsignedArg<u32>) -> PyResult<()> {
        assign(&mut self.resamplings, "resamplings", &resamplings)
    }

    #[setter]
    fn set_eval_interval(&mut self, eval_interval: UnsignedArg<u32>) -> PyResult<()> {
        assign(&mut self.eval_interval, "eval_interval", &eval_interval)
    }

    #[setter]
    fn set_seed(&mut self, seed: Option<UnsignedArg<u64>>) -> PyResult<()> {
        assign_optional(&mut self.seed, "seed", seed.as_ref())
    }

    #[setter]
    fn set_perturbation(
        &mut self,
        #[pyo3(from_py_with = real_arg::perturbation)] perturbation: f64,
    ) {
        self.perturbation = perturbation;
    }

    #[setter]
    fn set_target_step(&mut self, #[pyo3(from_py_with = real_arg::target_step)] target_step: f64) {
        self.target_step = target_step;
    }

    #[setter]
    fn set_alpha(&mut self, #[pyo3(from_py_with = real_arg::alpha)] alpha: f64) {
        self.alpha = alpha;
    }

    #[setter]
    fn set_gamma(&mut self, #[pyo3(from_py_with = real_arg::gamma)] gamma: f64) {
        self.gamma = gamma;
    }

    #[setter]
    fn set_stability_constant(
        &mut self,
        #[pyo3(from_py_with = real_arg::stability_constant)] stability_constant: f64,
    ) {
        self.stability_constant = stability_constant;
    }
}

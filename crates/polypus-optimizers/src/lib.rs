//! # polypus-optimizers
//!
//! Pure-Rust variational optimizers for Polypus. No Python, no PyO3.
//!
//! This crate holds the parameter-optimization loops used to train variational
//! quantum circuits:
//!
//! - [`AlgorithmDifferentialEvolution`] — Differential Evolution (DE): the
//!   classic DE/rand/1/bin, or the adaptive SHADE and L-SHADE ([`DeStrategy`])
//! - [`AlgorithmPSO`] — Particle Swarm Optimization (PSO)
//! - [`AlgorithmQNG`] — Quantum Natural Gradient (QNG)
//! - [`AlgorithmCmaEs`] — Covariance Matrix Adaptation Evolution Strategy
//!   (CMA-ES), with optional IPOP restarts
//! - [`AlgorithmAdam`] — Adam (adaptive moment estimation), or Polyak's
//!   heavy-ball momentum ([`AdamRule`]), gradient ascent driven by a
//!   [`GradientOracle`]
//! - [`AlgorithmSPSA`] — Simultaneous Perturbation Stochastic Approximation
//!   (SPSA): gradient ascent along an estimate from two evaluations per random
//!   perturbation, whatever the number of parameters
//! - [`AlgorithmRotosolve`] — Rotosolve: one parameter at a time, the closed-form
//!   maximum of the sinusoid each single-Pauli rotation angle traces, with
//!   Nakanishi, Fujii and Todo's reuse of the predicted value (two evaluations
//!   per step)
//! - [`AlgorithmExternal`] — a bridge to an optimizer that lives outside this
//!   crate and speaks ask/tell ([`AskTell`]): each batch it asks for is scored
//!   in one oracle call and its values are told back (the Python bindings run
//!   Optuna, Nevergrad, pycma or the user's own optimizer through it)
//!
//! The optimizers are completely decoupled from circuits, backends, and the
//! Python interpreter. They only depend on these input contracts:
//!
//! - [`EvaluationOracle`] maps a batch of parameter vectors to fitness values
//!   (higher is better — the optimizers *maximise*). This is the single seam
//!   between an optimizer and *how* a candidate is scored (statevector sim,
//!   QPU, analytic function, …).
//! - [`VarianceOracle`] (QNG only) returns the diagonal elements of the
//!   Fubini–Study metric (QFIM). It abstracts the one algorithm-specific
//!   callback QNG needs, so no runtime detail leaks into this crate.
//! - [`GradientOracle`] (Adam only) returns the fitness gradient. A caller with
//!   an exact gradient (a parameter shift) implements it; any other caller
//!   wraps its [`EvaluationOracle`] in a [`FiniteDifferenceGradient`].
//! - [`AskTell`] ([`AlgorithmExternal`] only) is the optimizer itself, driven
//!   from outside: it proposes batches and is told their fitness.
//!
//! A caller that wants to watch a run, or stop it on a criterion of its own,
//! passes an [`IterationObserver`] to [`Optimizer::optimize_observed`]: it sees
//! an [`IterationReport`] at the end of every iteration and can stop the run
//! there, which then returns what it has reached.
//!
//! Because the crate is Python-free, it can be reused by any Rust project
//! (a future `polypus-vqe`, `polypus-qml`, …) without pulling in PyO3.
//!
//! ## Determinism
//!
//! Every optimizer accepts an optional `seed`. With `None` (the default used
//! by the Polypus Python bindings) it draws from [`rand::rng`], exactly
//! as before. With `Some(seed)` the run is fully reproducible, which is what
//! the unit tests rely on. [`AlgorithmExternal`] is the exception: the
//! external optimizer owns its randomness.
//!
//! ## Example — optimize a trivial analytic function without Python
//!
//! ```
//! use polypus_optimizers::{
//!     AlgorithmDifferentialEvolution, AlgorithmDifferentialEvolutionArgs,
//!     EvaluationOracle, Optimizer,
//! };
//!
//! // Fitness = -Σ(xᵢ - 1)² is maximised (value 0) at xᵢ = 1.
//! struct Sphere;
//! impl EvaluationOracle for Sphere {
//!     fn evaluate_batch(&self, candidates: &[Vec<f64>]) -> Vec<f64> {
//!         candidates
//!             .iter()
//!             .map(|c| -c.iter().map(|x| (x - 1.0).powi(2)).sum::<f64>())
//!             .collect()
//!     }
//! }
//!
//! let outcome = AlgorithmDifferentialEvolution
//!     .optimize(AlgorithmDifferentialEvolutionArgs {
//!         oracle: Box::new(Sphere),
//!         population_size: 40,
//!         generations: 200,
//!         dimensions: 2,
//!         tolerance: 1e-6,
//!         patience: 20,
//!         seed: Some(7),
//!         initial_point: None,
//!         mutation_factor: None,
//!         crossover_rate: None,
//!         parameter_bounds: None,
//!     })
//!     .expect("valid arguments optimize successfully");
//!
//! // Converges close to the optimum (fitness 0).
//! assert!(outcome.best_fitness > -1e-2, "fitness = {}", outcome.best_fitness);
//! for x in &outcome.best_params {
//!     assert!((x - 1.0).abs() < 0.1);
//! }
//! ```

pub mod adam;
pub mod bounds;
pub mod cmaes;
pub mod differential_evolution;
pub mod error;
pub mod external;
pub mod finite_difference;
pub mod objective;
pub mod observer;
pub mod outcome;
pub mod pso;
pub mod quantum_natural_gradient;
pub mod rotosolve;
pub mod spsa;

mod linalg;
mod rng;
mod shade;
mod util;

pub use adam::{AdamRule, AlgorithmAdam, AlgorithmAdamArgs};
pub use bounds::{Bounds, BoundsMode};
pub use cmaes::{AlgorithmCmaEs, AlgorithmCmaEsArgs, CmaEsBatchSchedule};
pub use differential_evolution::{
    AlgorithmDifferentialEvolution, AlgorithmDifferentialEvolutionArgs, DeStrategy,
};
pub use error::OptimizerError;
pub use external::{AlgorithmExternal, AlgorithmExternalArgs, AskTell, AskTellError};
pub use finite_difference::FiniteDifferenceGradient;
pub use objective::{EvaluationOracle, GradientOracle, VarianceOracle};
pub use observer::{IterationObserver, IterationReport, Unobserved};
pub use outcome::{OptimizationOutcome, Optimizer, StopReason};
pub use pso::{AlgorithmPSO, AlgorithmPSOArgs};
pub use quantum_natural_gradient::{AlgorithmQNG, AlgorithmQNGArgs};
pub use rotosolve::{AlgorithmRotosolve, AlgorithmRotosolveArgs};
pub use spsa::{AlgorithmSPSA, AlgorithmSPSAArgs};

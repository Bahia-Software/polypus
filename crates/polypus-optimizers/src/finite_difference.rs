//! [`FiniteDifferenceGradient`]: a [`GradientOracle`] for any [`EvaluationOracle`].

use crate::bounds::{slope, Bounds};
use crate::error::OptimizerError;
use crate::objective::{EvaluationOracle, GradientOracle};
use std::ops::Range;

/// Check a finite-difference step as [`FiniteDifferenceGradient::new`] does,
/// without an oracle: finite and `> 0` ([`OptimizerError::InvalidConfig`] for
/// `finite_difference_step` otherwise).
pub fn check_step(step: f64) -> Result<(), OptimizerError> {
    if !step.is_finite() || step <= 0.0 {
        return Err(OptimizerError::InvalidConfig {
            parameter: "finite_difference_step",
            reason: format!("must be finite and > 0, got {step}"),
        });
    }
    Ok(())
}

/// Central finite-difference gradient of an [`EvaluationOracle`]'s fitness.
///
/// For callers that can only score candidates, such as a circuit the library
/// cannot look inside: `∂f/∂θᵢ ≈ (f(θ + h·eᵢ) − f(θ − h·eᵢ)) / (2h)`, with the
/// step `h` given at construction. It is an *approximation* (truncation error
/// `O(h²)`, and shot noise in `f` is amplified by `1/h`); an exact gradient,
/// when the caller has one, is a [`GradientOracle`] of its own.
///
/// [`gradient_batch`](GradientOracle::gradient_batch) scores every shifted
/// candidate in **one** [`evaluate_batch`](EvaluationOracle::evaluate_batch)
/// call of `2·dims` candidates, laid out `[θ+h·e₀, θ−h·e₀, θ+h·e₁, θ−h·e₁, …]`,
/// so a backend sees a single batch per gradient.
/// [`value_and_gradient`](GradientOracle::value_and_gradient), which
/// [`AlgorithmAdam`](crate::AlgorithmAdam) calls, puts `θ` in front of the same
/// stencil, `[θ, θ+h·e₀, θ−h·e₀, …]`, one call of `2·dims + 1` candidates, and
/// returns `θ`'s value with the gradient: one batch per Adam iteration. If the
/// wrapped oracle breaks its length contract, or a parameter index is out of
/// range for `θ` (`dims` greater than its length), the gradient is an empty
/// vector (and `θ`'s value `NaN`), which the optimizer reports as
/// [`OptimizerError::OracleLengthMismatch`], and
/// [`gradient`](GradientOracle::gradient) returns `NaN`, without a panic; it is
/// logged at `error` level either way, and an index out of range calls no
/// oracle.
///
/// Wrap the oracle that feeds the optimizer, shared through an
/// [`Arc`](std::sync::Arc) (an [`EvaluationOracle`] too): Adam reports the
/// value `value_and_gradient` returns for `θ` as a fitness it measured
/// (contract C-5), so it must be that oracle's.
///
/// [`with_bounds`](Self::with_bounds) keeps every candidate in a box: give it
/// the optimizer's own `parameter_bounds`.
#[derive(Debug, Clone)]
pub struct FiniteDifferenceGradient<O> {
    oracle: O,
    step: f64,
    bounds: Option<Bounds>,
}

impl<O: EvaluationOracle> FiniteDifferenceGradient<O> {
    /// Wrap `oracle` with the finite-difference step `step`, which must be
    /// finite and `> 0` ([`OptimizerError::InvalidConfig`] otherwise).
    pub fn new(oracle: O, step: f64) -> Result<Self, OptimizerError> {
        check_step(step)?;
        Ok(FiniteDifferenceGradient {
            oracle,
            step,
            bounds: None,
        })
    }

    /// The same gradient with every candidate brought into `bounds` (see
    /// [`Bounds`]): `θ`, and each probe `θ ± h·eᵢ`, wrapped or clamped. Under
    /// [`Clip`](crate::BoundsMode::Clip) a component divides by its clamped
    /// probes' own spacing, so it is one-sided at a bound (`0` if neither
    /// probe can move); under [`Wrap`](crate::BoundsMode::Wrap) by `2h`, as
    /// without bounds. Give it the box of the optimizer it feeds, whose `θ`
    /// then never needs moving. A wrapped interval at most `2h` wide, where
    /// the component is zero or can point the wrong way, is logged as a
    /// warning.
    pub fn with_bounds(self, bounds: Bounds) -> Self {
        bounds.warn_if_too_narrow_for_step(self.step);
        FiniteDifferenceGradient {
            bounds: Some(bounds),
            ..self
        }
    }

    /// The finite-difference step `h`.
    pub fn step(&self) -> f64 {
        self.step
    }

    /// Score the stencil around `theta` for `indices` in one batch, after
    /// `theta` itself when `with_theta`, and return `theta`'s value (`NaN` when
    /// it is not scored) and one component per index. If an index is out of
    /// range for `theta` or the oracle broke its length contract, the value is
    /// `NaN` and the components are empty.
    fn stencil(&self, theta: &[f64], with_theta: bool, indices: Range<usize>) -> (f64, Vec<f64>) {
        if indices.end > theta.len() {
            log::error!(
                "finite-difference gradient: parameter {} is out of range for a point of {} \
                 value(s)",
                indices.start.max(theta.len()),
                theta.len()
            );
            return (f64::NAN, Vec::new());
        }
        let h = self.step;
        // The candidates, and with a box the spacing of each probe pair.
        let (candidates, spacing): (Vec<Vec<f64>>, Option<Vec<f64>>) = match &self.bounds {
            Some(bounds) => {
                let mut centre = theta.to_vec();
                bounds.apply(&mut centre);
                let (probes, spacing) = bounds.stencil(theta, indices, h);
                let candidates = with_theta
                    .then_some(centre)
                    .into_iter()
                    .chain(probes)
                    .collect();
                (candidates, Some(spacing))
            }
            None => {
                let candidates = with_theta
                    .then(|| theta.to_vec())
                    .into_iter()
                    .chain(indices.flat_map(|i| {
                        let mut plus = theta.to_vec();
                        let mut minus = theta.to_vec();
                        plus[i] += h;
                        minus[i] -= h;
                        [plus, minus]
                    }))
                    .collect();
                (candidates, None)
            }
        };
        let values = self.oracle.evaluate_batch(&candidates);
        if values.len() != candidates.len() {
            log::error!(
                "finite-difference gradient: the oracle returned {} value(s) for {} candidate(s)",
                values.len(),
                candidates.len()
            );
            return (f64::NAN, Vec::new());
        }
        let (centre, shifted) = values.split_at(usize::from(with_theta));
        let pairs = shifted.chunks_exact(2);
        let gradient = match spacing {
            Some(spacing) => pairs
                .zip(spacing)
                .map(|(pair, spacing)| slope(pair[0], pair[1], spacing))
                .collect(),
            None => pairs.map(|pair| (pair[0] - pair[1]) / (2.0 * h)).collect(),
        };
        (centre.first().copied().unwrap_or(f64::NAN), gradient)
    }
}

impl<O: EvaluationOracle> GradientOracle for FiniteDifferenceGradient<O> {
    fn gradient(&self, theta: &[f64], param_index: usize) -> f64 {
        self.stencil(theta, false, param_index..param_index.saturating_add(1))
            .1
            .first()
            .copied()
            .unwrap_or(f64::NAN)
    }

    fn gradient_batch(&self, theta: &[f64], dims: usize) -> Vec<f64> {
        self.stencil(theta, false, 0..dims).1
    }

    /// `θ`'s value and the gradient from one batch, `[θ, θ+h·e₀, θ−h·e₀, …]`.
    fn value_and_gradient(&self, theta: &[f64], dims: usize) -> Option<(f64, Vec<f64>)> {
        Some(self.stencil(theta, true, 0..dims))
    }

    /// `true`: [`value_and_gradient`](GradientOracle::value_and_gradient)
    /// always scores `θ` with its stencil.
    fn scores_theta(&self) -> bool {
        true
    }
}

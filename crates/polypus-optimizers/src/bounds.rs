//! Per-parameter bounds: the box an optimizer searches, and what happens at
//! its edges.
//!
//! Every optimizer takes an optional [`Bounds`] (the `parameter_bounds` field
//! of its `Args`). `None` keeps the optimizer's own domain, bit for bit: DE,
//! SHADE, CMA-ES, SPSA and Rotosolve draw angles in `[0, 2π)`, PSO, QNG and
//! Adam from their scalar `bounds`. With a box, every optimizer draws its
//! starting points uniformly from it, and every candidate it hands its
//! [`EvaluationOracle`](crate::EvaluationOracle) lies inside it, the probes of
//! a finite difference, of SPSA and of Rotosolve included. How a point that
//! leaves the box comes back is the [`BoundsMode`].

use std::fmt;
use std::ops::Range;
use std::str::FromStr;

use rand::{Rng, RngExt};

use crate::error::OptimizerError;

/// What a coordinate that leaves its interval `[lower, upper]` becomes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum BoundsMode {
    /// The parameter is periodic with period `upper − lower` (an angle):
    /// a coordinate is mapped into `[lower, upper)` modulo the width, and a
    /// difference between two coordinates is the shortest signed arc. The
    /// default.
    #[default]
    Wrap,
    /// A coordinate outside the interval is clamped to the nearer end, so
    /// points stay in the closed `[lower, upper]`.
    Clip,
}

impl BoundsMode {
    /// The mode's name, as `train(bounds_mode=...)` takes it: `"wrap"` or
    /// `"clip"`.
    pub fn as_str(self) -> &'static str {
        match self {
            BoundsMode::Wrap => "wrap",
            BoundsMode::Clip => "clip",
        }
    }
}

impl fmt::Display for BoundsMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for BoundsMode {
    type Err = OptimizerError;

    /// Parse one of the names [`as_str`](Self::as_str) returns, exactly; any
    /// other string is [`OptimizerError::InvalidConfig`] for `bounds_mode`.
    fn from_str(name: &str) -> Result<Self, Self::Err> {
        match name {
            "wrap" => Ok(BoundsMode::Wrap),
            "clip" => Ok(BoundsMode::Clip),
            other => Err(OptimizerError::InvalidConfig {
                parameter: "bounds_mode",
                reason: format!("must be \"wrap\" or \"clip\", got {other:?}"),
            }),
        }
    }
}

/// A box of one interval `[lower[i], upper[i]]` per parameter, and its
/// [`BoundsMode`].
///
/// Built with [`Bounds::new`], which checks it, so every `Bounds` has as many
/// lower as upper values, all finite, with `lower[i] < upper[i]`. Whether it
/// has one interval per parameter of a run is checked by the optimizer, before
/// any RNG draw or oracle call.
///
/// ```
/// use polypus_optimizers::{Bounds, BoundsMode};
///
/// let b = Bounds::new(vec![0.0, -1.0], vec![1.0, 1.0], BoundsMode::Wrap)?;
/// let mut x = [1.25, 0.5];
/// b.apply(&mut x);
/// assert_eq!(x, [0.25, 0.5]);
/// # Ok::<(), polypus_optimizers::OptimizerError>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct Bounds {
    lower: Vec<f64>,
    upper: Vec<f64>,
    mode: BoundsMode,
}

impl Bounds {
    /// The box `[lower[i], upper[i]]`, or [`OptimizerError::InvalidConfig`]
    /// for `bounds` when the two have different lengths, a value is not
    /// finite, `lower[i] >= upper[i]`, or a width `upper[i] − lower[i]`
    /// overflows (the first such index is named).
    pub fn new(lower: Vec<f64>, upper: Vec<f64>, mode: BoundsMode) -> Result<Self, OptimizerError> {
        let invalid = |reason: String| OptimizerError::InvalidConfig {
            parameter: "bounds",
            reason,
        };
        if lower.len() != upper.len() {
            return Err(invalid(format!(
                "lower and upper must have the same length, got {} and {}",
                lower.len(),
                upper.len()
            )));
        }
        for (index, (&lo, &hi)) in lower.iter().zip(&upper).enumerate() {
            if let Some(value) = [lo, hi].into_iter().find(|v| !v.is_finite()) {
                return Err(invalid(format!(
                    "every value must be finite, got {value} at index {index}"
                )));
            }
            if lo >= hi {
                return Err(invalid(format!(
                    "lower must be below upper, got [{lo}, {hi}] at index {index}"
                )));
            }
            if !(hi - lo).is_finite() {
                return Err(invalid(format!(
                    "upper - lower must be finite, got [{lo}, {hi}] at index {index}"
                )));
            }
        }
        Ok(Bounds { lower, upper, mode })
    }

    /// The lower end of every interval.
    pub fn lower(&self) -> &[f64] {
        &self.lower
    }

    /// The upper end of every interval.
    pub fn upper(&self) -> &[f64] {
        &self.upper
    }

    /// What a coordinate that leaves its interval becomes.
    pub fn mode(&self) -> BoundsMode {
        self.mode
    }

    /// The number of intervals.
    pub fn len(&self) -> usize {
        self.lower.len()
    }

    /// Whether the box has no interval at all.
    pub fn is_empty(&self) -> bool {
        self.lower.is_empty()
    }

    /// Whether `x` has one value per interval, each in its closed interval.
    pub fn contains(&self, x: &[f64]) -> bool {
        x.len() == self.len()
            && x.iter()
                .zip(self.lower.iter().zip(&self.upper))
                .all(|(v, (lo, hi))| (*lo..=*hi).contains(v))
    }

    /// Bring every coordinate of `x` into its interval, by the box's
    /// [`mode`](Self::mode): wrapped into `[lower, upper)`, or clamped into
    /// `[lower, upper]`. A coordinate already inside is left exactly as it
    /// is, and a `NaN` stays `NaN`. Coordinates past [`len`](Self::len) are
    /// left as they are.
    pub fn apply(&self, x: &mut [f64]) {
        for (i, v) in x.iter_mut().enumerate().take(self.len()) {
            *v = self.apply_coordinate(i, *v);
        }
    }

    /// Coordinate `i` of [`apply`](Self::apply).
    pub(crate) fn apply_coordinate(&self, i: usize, x: f64) -> f64 {
        let (lo, hi) = (self.lower[i], self.upper[i]);
        match self.mode {
            BoundsMode::Wrap => {
                // `rem_euclid` would round a coordinate already inside.
                if lo <= x && x < hi {
                    return x;
                }
                let width = hi - lo;
                let mut offset = x - lo;
                if !offset.is_finite() {
                    // Too far apart to subtract. Each is reduced first, which
                    // is exact up to one rounding and leaves their difference
                    // within one width.
                    offset = x.rem_euclid(width) - lo.rem_euclid(width);
                }
                let wrapped = lo + offset.rem_euclid(width);
                // The sum can round up to `upper`, the same point as `lower`.
                if wrapped >= hi {
                    lo
                } else {
                    wrapped
                }
            }
            BoundsMode::Clip => x.clamp(lo, hi),
        }
    }

    /// The difference `d` of two values of coordinate `i`, as the search
    /// should take it: under [`Wrap`](BoundsMode::Wrap) the shortest signed
    /// arc, in `(−w/2, w/2]` for the width `w`; under
    /// [`Clip`](BoundsMode::Clip) `d` itself.
    pub(crate) fn difference(&self, i: usize, d: f64) -> f64 {
        match self.mode {
            BoundsMode::Wrap => {
                let width = self.upper[i] - self.lower[i];
                let mut arc = d.rem_euclid(width);
                if arc >= width {
                    arc = 0.0;
                }
                if arc > width / 2.0 {
                    arc - width
                } else {
                    arc
                }
            }
            BoundsMode::Clip => d,
        }
    }

    /// One point drawn uniformly from the box, coordinate by coordinate in
    /// order: one draw per coordinate, as the optimizers draw from their own
    /// domains. A draw can round up to `upper`; it is then brought into the
    /// box like any other point, so it wraps to `lower` under
    /// [`Wrap`](BoundsMode::Wrap).
    pub(crate) fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> Vec<f64> {
        self.lower
            .iter()
            .zip(&self.upper)
            .enumerate()
            .map(|(i, (&lo, &hi))| self.apply_coordinate(i, rng.random_range(lo..hi)))
            .collect()
    }

    /// `Ok` when the box has one interval per parameter of a run of
    /// `dimensions`; otherwise [`OptimizerError::InvalidConfig`] for
    /// `bounds`.
    pub(crate) fn check_dimensions(&self, dimensions: usize) -> Result<(), OptimizerError> {
        if self.len() == dimensions {
            return Ok(());
        }
        Err(OptimizerError::InvalidConfig {
            parameter: "bounds",
            reason: format!(
                "must have one interval per dimension ({dimensions}), got {}",
                self.len()
            ),
        })
    }

    /// Check a starting point already checked for its length and
    /// finiteness: under [`Clip`](BoundsMode::Clip) every value must lie in
    /// its interval, since the search would otherwise move it, and it is
    /// [`OptimizerError::InvalidConfig`] for `initial_point`; under
    /// [`Wrap`](BoundsMode::Wrap) any point is wrapped.
    pub(crate) fn check_point(&self, point: Option<&[f64]>) -> Result<(), OptimizerError> {
        let Some(point) = point else {
            return Ok(());
        };
        if self.mode == BoundsMode::Wrap {
            return Ok(());
        }
        let outside = point
            .iter()
            .zip(self.lower.iter().zip(&self.upper))
            .enumerate()
            .find(|(_, (v, (lo, hi)))| !(**lo..=**hi).contains(*v));
        match outside {
            None => Ok(()),
            Some((index, (value, (lo, hi)))) => Err(OptimizerError::InvalidConfig {
                parameter: "initial_point",
                reason: format!(
                    "every value must lie within bounds [{lo}, {hi}], got {value} at index {index}"
                ),
            }),
        }
    }

    /// Log a warning when a central finite difference of step `h`
    /// (`finite_difference_step`) gives no usable slope in this box: under
    /// [`Wrap`](BoundsMode::Wrap), the probes of an interval at most `2h`
    /// wide (up to a relative 1e-9) meet or pass each other. Names the first
    /// such interval. Called once per run, not once per gradient.
    pub(crate) fn warn_if_too_narrow_for_step(&self, h: f64) {
        if self.mode != BoundsMode::Wrap {
            return;
        }
        let limit = 2.0 * h * (1.0 + 1e-9);
        let narrow = self
            .lower
            .iter()
            .zip(&self.upper)
            .enumerate()
            .find(|(_, (lo, hi))| *hi - *lo <= limit);
        if let Some((index, (lo, hi))) = narrow {
            log::warn!(
                "finite_difference_step {h} is at least half the width of the bounds interval \
                 [{lo}, {hi}] at index {index}: under wrap the two probes of a finite difference \
                 meet or pass each other there, so that gradient is zero or can point the wrong \
                 way; use a smaller step, or clip if the parameter is not periodic"
            );
        }
    }

    /// The probes `x + t·direction` and `x − t·direction`, each brought into
    /// the box, and per coordinate the spacing a difference quotient divides
    /// `f(plus) − f(minus)` by: under [`Wrap`](BoundsMode::Wrap) the nominal
    /// `2·t·direction[i]` (the parameter is periodic, so a wrapped probe is
    /// the same point); under [`Clip`](BoundsMode::Clip) the clamped probes'
    /// own difference, so the quotient is one-sided at a bound.
    pub(crate) fn probe_pair(
        &self,
        x: &[f64],
        direction: &[f64],
        t: f64,
    ) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let mut plus: Vec<f64> = x.iter().zip(direction).map(|(v, d)| v + t * d).collect();
        let mut minus: Vec<f64> = x.iter().zip(direction).map(|(v, d)| v - t * d).collect();
        self.apply(&mut plus);
        self.apply(&mut minus);
        let spacing = match self.mode {
            BoundsMode::Wrap => direction.iter().map(|d| 2.0 * t * d).collect(),
            BoundsMode::Clip => plus.iter().zip(&minus).map(|(p, m)| p - m).collect(),
        };
        (plus, minus, spacing)
    }

    /// The central finite-difference stencil `[θ + h·e_i, θ − h·e_i]` for
    /// every `i` in `indices`, in that order, each probe brought into the box
    /// by [`probe_pair`](Self::probe_pair), and for each `i` the spacing its
    /// difference quotient divides by.
    pub(crate) fn stencil(
        &self,
        theta: &[f64],
        indices: Range<usize>,
        h: f64,
    ) -> (Vec<Vec<f64>>, Vec<f64>) {
        let mut probes = Vec::with_capacity(2 * indices.len());
        let mut spacings = Vec::with_capacity(indices.len());
        for i in indices {
            let mut direction = vec![0.0; theta.len()];
            direction[i] = 1.0;
            let (plus, minus, spacing) = self.probe_pair(theta, &direction, h);
            probes.push(plus);
            probes.push(minus);
            spacings.push(spacing[i]);
        }
        (probes, spacings)
    }
}

/// The difference quotient `(plus − minus) / spacing` of a probe pair, or `0`
/// when the probes could not move apart (`spacing == 0`), so a probe stuck
/// on a bound gives no slope rather than a `NaN`.
pub(crate) fn slope(plus: f64, minus: f64, spacing: f64) -> f64 {
    if spacing == 0.0 {
        0.0
    } else {
        (plus - minus) / spacing
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::SeedableRng;

    fn invalid(reason: &str) -> OptimizerError {
        OptimizerError::InvalidConfig {
            parameter: "bounds",
            reason: reason.to_string(),
        }
    }

    fn box2(mode: BoundsMode) -> Bounds {
        Bounds::new(vec![-1.0, 2.0], vec![1.0, 6.0], mode).expect("a valid box")
    }

    #[test]
    fn new_rejects_lengths_that_differ() {
        assert_eq!(
            Bounds::new(vec![0.0, 0.0], vec![1.0], BoundsMode::Wrap),
            Err(invalid(
                "lower and upper must have the same length, got 2 and 1"
            ))
        );
    }

    #[test]
    fn new_rejects_an_empty_or_reversed_interval_naming_its_index() {
        for (lo, hi) in [(1.0, 1.0), (2.0, 1.0)] {
            assert_eq!(
                Bounds::new(vec![0.0, lo], vec![1.0, hi], BoundsMode::Clip),
                Err(invalid(&format!(
                    "lower must be below upper, got [{lo}, {hi}] at index 1"
                )))
            );
        }
    }

    #[test]
    fn new_rejects_a_non_finite_value_naming_its_index() {
        for (lo, hi, shown) in [
            (f64::NAN, 1.0, "NaN"),
            (0.0, f64::INFINITY, "inf"),
            (f64::NEG_INFINITY, 1.0, "-inf"),
        ] {
            let err = Bounds::new(vec![0.0, lo], vec![1.0, hi], BoundsMode::Wrap)
                .expect_err("a non-finite bound is rejected");
            assert_eq!(
                err.to_string(),
                format!("invalid bounds: every value must be finite, got {shown} at index 1")
            );
        }
    }

    #[test]
    fn new_rejects_a_width_that_overflows_naming_its_index() {
        let (lo, hi) = (-1e308, 1e308);
        assert_eq!(
            Bounds::new(vec![0.0, lo], vec![1.0, hi], BoundsMode::Wrap),
            Err(invalid(&format!(
                "upper - lower must be finite, got [{lo}, {hi}] at index 1"
            )))
        );
    }

    #[test]
    fn wrap_leaves_a_value_inside_the_box_exactly_as_it_is() {
        let b = Bounds::new(
            vec![-std::f64::consts::PI],
            vec![std::f64::consts::PI],
            BoundsMode::Wrap,
        )
        .unwrap();
        for v in [6.134189761958937e-4, 0.1, -3.0, 1e-300, 2.5] {
            assert_eq!(b.apply_coordinate(0, v).to_bits(), v.to_bits(), "{v}");
        }
    }

    /// `x − lower` overflows for a point this far from the box, although both
    /// ends, the width and the point are finite.
    #[test]
    fn wrap_brings_in_a_point_whose_offset_from_lower_overflows() {
        for (lo, hi, x, wrapped) in [
            // A whole number of widths away: the lower end itself.
            (-1e308, 0.0, 1e308, -1e308),
            (0.0, 1e308, -1.5e308, 0.5e308),
            (-1.5e308, -0.5e308, 1e308, -1e308),
            (0.5e308, 1.5e308, -1.5e308, 0.5e308),
        ] {
            let b = Bounds::new(vec![lo], vec![hi], BoundsMode::Wrap).unwrap();
            let got = b.apply_coordinate(0, x);
            assert!(lo <= got && got < hi, "[{lo:e}, {hi:e}]: {x:e} -> {got:e}");
            assert!(
                (got - wrapped).abs() <= 1e-15 * (hi - lo),
                "[{lo:e}, {hi:e}]: {x:e} -> {got:e}, not {wrapped:e}"
            );
        }
    }

    #[test]
    fn a_wrap_sample_never_lands_on_upper() {
        // One float wide: a draw rounds up to `upper` about half the time.
        let b = Bounds::new(vec![1.0], vec![1.0 + f64::EPSILON], BoundsMode::Wrap).unwrap();
        let mut rng = StdRng::seed_from_u64(3);
        for _ in 0..200 {
            let x = b.sample(&mut rng);
            assert!(x[0] < b.upper()[0], "{x:?}");
        }
    }

    #[test]
    fn new_accepts_zero_dimensions() {
        let b = Bounds::new(vec![], vec![], BoundsMode::Clip).expect("empty box");
        assert!(b.is_empty());
        assert_eq!(b.len(), 0);
    }

    #[test]
    fn accessors_return_what_was_given() {
        let b = box2(BoundsMode::Clip);
        assert_eq!(b.lower(), &[-1.0, 2.0]);
        assert_eq!(b.upper(), &[1.0, 6.0]);
        assert_eq!(b.mode(), BoundsMode::Clip);
        assert_eq!(b.len(), 2);
    }

    #[test]
    fn mode_names_parse_back() {
        for mode in [BoundsMode::Wrap, BoundsMode::Clip] {
            assert_eq!(mode.as_str().parse::<BoundsMode>(), Ok(mode));
        }
        assert_eq!(BoundsMode::default(), BoundsMode::Wrap);
        let err = "Clip".parse::<BoundsMode>().expect_err("names are exact");
        assert_eq!(
            err.to_string(),
            "invalid bounds_mode: must be \"wrap\" or \"clip\", got \"Clip\""
        );
    }

    #[test]
    fn wrap_maps_into_the_half_open_box_modulo_its_width() {
        let b = box2(BoundsMode::Wrap);
        let mut x = [1.5, -0.5];
        b.apply(&mut x);
        // 1.5 is half a unit past 1 in a box of width 2; -0.5 is 2.5 below
        // 2 in a box of width 4.
        assert_eq!(x, [-0.5, 3.5]);
        let mut x = [1.0, 6.0];
        b.apply(&mut x);
        assert_eq!(x, [-1.0, 2.0]);
        // A tiny step below the lower bound rounds up to the upper bound,
        // which folds back onto the lower one.
        let mut x = [-1.0 - 1e-17, 2.0 - 1e-16];
        b.apply(&mut x);
        assert!(b.contains(&x), "{x:?}");
        for v in [-1e9, -7.5, -1.0, 0.0, 0.999, 1.0, 3.0, 1e12] {
            let mut x = [v, v];
            b.apply(&mut x);
            assert!(b.contains(&x) && x[0] < 1.0 && x[1] < 6.0, "{v} -> {x:?}");
        }
        let mut x = [f64::NAN, 3.0];
        b.apply(&mut x);
        assert!(x[0].is_nan());
        assert_eq!(x[1], 3.0);
    }

    #[test]
    fn clip_clamps_into_the_closed_box() {
        let b = box2(BoundsMode::Clip);
        let mut x = [1.5, -0.5];
        b.apply(&mut x);
        assert_eq!(x, [1.0, 2.0]);
        let mut x = [-3.0, 4.0];
        b.apply(&mut x);
        assert_eq!(x, [-1.0, 4.0]);
        let mut x = [f64::NAN, 9.0];
        b.apply(&mut x);
        assert!(x[0].is_nan());
        assert_eq!(x[1], 6.0);
    }

    #[test]
    fn contains_is_the_closed_box() {
        let b = box2(BoundsMode::Clip);
        assert!(b.contains(&[-1.0, 6.0]));
        assert!(b.contains(&[0.0, 3.0]));
        assert!(!b.contains(&[1.0 + 1e-12, 3.0]));
        assert!(!b.contains(&[0.0, f64::NAN]));
        assert!(!b.contains(&[0.0]));
    }

    #[test]
    fn difference_is_the_shortest_arc_under_wrap_and_plain_under_clip() {
        let wrap = box2(BoundsMode::Wrap);
        // Width 2: 1.5 is the same as -0.5.
        assert_eq!(wrap.difference(0, 1.5), -0.5);
        assert_eq!(wrap.difference(0, -1.5), 0.5);
        assert_eq!(wrap.difference(0, 1.0), 1.0);
        assert_eq!(wrap.difference(0, -1.0), 1.0);
        for d in [-10.0, -3.9, -2.0, 0.0, 2.0, 3.9, 10.0] {
            let arc = wrap.difference(1, d);
            assert!(arc > -2.0 && arc <= 2.0, "{d} -> {arc}");
        }
        let clip = box2(BoundsMode::Clip);
        assert_eq!(clip.difference(0, 1.5), 1.5);
        assert_eq!(clip.difference(1, -10.0), -10.0);
    }

    #[test]
    fn sample_draws_every_coordinate_inside_the_half_open_box() {
        let b = box2(BoundsMode::Clip);
        let mut rng = StdRng::seed_from_u64(3);
        for _ in 0..1000 {
            let x = b.sample(&mut rng);
            assert_eq!(x.len(), 2);
            assert!(
                (-1.0..1.0).contains(&x[0]) && (2.0..6.0).contains(&x[1]),
                "{x:?}"
            );
        }
    }

    #[test]
    fn check_dimensions_needs_one_interval_per_parameter() {
        let b = box2(BoundsMode::Wrap);
        assert_eq!(b.check_dimensions(2), Ok(()));
        assert_eq!(
            b.check_dimensions(3),
            Err(invalid("must have one interval per dimension (3), got 2"))
        );
    }

    #[test]
    fn check_point_rejects_a_point_outside_a_clip_box_only() {
        let clip = box2(BoundsMode::Clip);
        assert_eq!(clip.check_point(None), Ok(()));
        assert_eq!(clip.check_point(Some(&[1.0, 2.0])), Ok(()));
        assert_eq!(
            clip.check_point(Some(&[0.0, 6.5])),
            Err(OptimizerError::InvalidConfig {
                parameter: "initial_point",
                reason: "every value must lie within bounds [2, 6], got 6.5 at index 1".to_string(),
            })
        );
        // Under wrap a point outside is wrapped, not refused.
        assert_eq!(
            box2(BoundsMode::Wrap).check_point(Some(&[9.0, -9.0])),
            Ok(())
        );
    }

    #[test]
    fn probe_pair_keeps_its_nominal_spacing_under_wrap() {
        let b = box2(BoundsMode::Wrap);
        let (plus, minus, spacing) = b.probe_pair(&[0.9, 2.0], &[1.0, -1.0], 0.25);
        let close = |a: &[f64], b: &[f64]| a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-12);
        // The second coordinate moves down from its lower bound and wraps.
        assert!(close(&plus, &[-0.85, 5.75]), "{plus:?}");
        assert!(close(&minus, &[0.65, 2.25]), "{minus:?}");
        assert_eq!(spacing, vec![0.5, -0.5]);
        assert!(b.contains(&plus) && b.contains(&minus));
    }

    #[test]
    fn stencil_probes_one_coordinate_at_a_time_and_slope_divides_by_its_spacing() {
        let b = box2(BoundsMode::Clip);
        let (probes, spacing) = b.stencil(&[1.0, 3.0], 0..2, 0.5);
        assert_eq!(
            probes,
            vec![
                vec![1.0, 3.0],
                vec![0.5, 3.0],
                vec![1.0, 3.5],
                vec![1.0, 2.5]
            ]
        );
        assert_eq!(spacing, vec![0.5, 1.0]);
        let (probes, spacing) = b.stencil(&[0.0, 3.0], 1..2, 0.5);
        assert_eq!(probes, vec![vec![0.0, 3.5], vec![0.0, 2.5]]);
        assert_eq!(spacing, vec![1.0]);
        assert_eq!(slope(3.0, 1.0, 0.5), 4.0);
        // A probe that could not move gives no slope rather than a NaN.
        assert_eq!(slope(3.0, 1.0, 0.0), 0.0);
    }

    #[test]
    fn probe_pair_is_one_sided_at_a_clip_bound() {
        let b = box2(BoundsMode::Clip);
        // On the upper bound of the first coordinate, the plus probe cannot
        // move; the second coordinate is not probed at all.
        let (plus, minus, spacing) = b.probe_pair(&[1.0, 3.0], &[1.0, 0.0], 0.25);
        assert_eq!(plus, vec![1.0, 3.0]);
        assert_eq!(minus, vec![0.75, 3.0]);
        assert_eq!(spacing, vec![0.25, 0.0]);
        // Inside, it is the plain central pair.
        let (plus, minus, spacing) = b.probe_pair(&[0.0, 3.0], &[-1.0, 1.0], 0.5);
        assert_eq!(plus, vec![-0.5, 3.5]);
        assert_eq!(minus, vec![0.5, 2.5]);
        assert_eq!(spacing, vec![-1.0, 1.0]);
    }
}

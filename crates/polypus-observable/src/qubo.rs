//! QUBO cost observable: a quadratic pseudo-Boolean function evaluated over
//! measurement bitstrings, diagonal in the computational basis.

use std::collections::HashMap;

use rayon::prelude::*;

use crate::bound::check_weight_bound;
use crate::{CostObservable, ObservableError, PackedCounts};

/// A QUBO cost `f(x) = Σ_i linear[i]·x_i + Σ_(i,j) w·x_i·x_j + constant`,
/// multiplied by `scale`, with `x_i ∈ {0, 1}`.
///
/// The observable is diagonal: every basis state (bitstring) has a definite
/// value, so the expectation over measurement counts is the count-weighted mean
/// `Σ_s counts[s]·f(s) / Σ_s counts[s]`.
///
/// # Sign convention
///
/// Optimizers **maximise** the returned fitness. A minimisation QUBO (find the
/// lowest-cost bitstring) should be built with `scale = -1.0` so its optimum
/// becomes the maximum of the fitness.
///
/// # Bit ordering
///
/// A counts key of width `w` has the most-significant bit on the **left**, so
/// variable `i` is the character at byte position `w - 1 - i` (equivalently
/// `x_i = (state >> i) & 1`). This matches the native simulator's read-out and
/// Qiskit. Keys longer than `num_vars` are accepted; the extra high-order (left)
/// bits are simply not referenced. A key shorter than `num_vars` is a
/// [`ObservableError::BitWidthMismatch`].
#[derive(Debug, Clone)]
pub struct QuboObservable {
    num_vars: usize,
    /// Dense linear coefficients, `linear[i]` for variable `i`.
    linear: Vec<f64>,
    /// Sparse quadratic terms `(i, j, weight)` with `i < j`.
    quadratic: Vec<(u32, u32, f64)>,
    constant: f64,
    scale: f64,
}

impl QuboObservable {
    /// Build a QUBO from sparse coefficients.
    ///
    /// `linear` is a list of `(index, coefficient)`; `quadratic` a list of
    /// `(i, j, weight)`. Repeated entries accumulate. Validation (returned as
    /// [`ObservableError::Invalid`]) rejects: `num_vars == 0`, any index
    /// `>= num_vars`, a quadratic term with `i == j`, any non-finite
    /// coefficient / `constant` / `scale`, or a
    /// `(|constant| + Σ|linear| + Σ|quadratic|)·|scale|` above
    /// [`MAX_WEIGHT_BOUND`](crate::MAX_WEIGHT_BOUND).
    ///
    /// That sum bounds `|scale·f(x)|` for every `x ∈ {0, 1}ⁿ`, so no value
    /// or count-weighted mean can overflow (the argument is in the constant's
    /// docs).
    pub fn new(
        num_vars: usize,
        linear: Vec<(usize, f64)>,
        quadratic: Vec<(usize, usize, f64)>,
        constant: f64,
        scale: f64,
    ) -> Result<Self, ObservableError> {
        if num_vars == 0 {
            return Err(ObservableError::Invalid(
                "num_vars must be >= 1".to_string(),
            ));
        }
        if !constant.is_finite() {
            return Err(ObservableError::Invalid(
                "constant must be finite".to_string(),
            ));
        }
        if !scale.is_finite() {
            return Err(ObservableError::Invalid("scale must be finite".to_string()));
        }

        let mut linear_dense = vec![0.0f64; num_vars];
        for &(i, c) in &linear {
            if i >= num_vars {
                return Err(ObservableError::Invalid(format!(
                    "linear index {i} out of range for {num_vars} variables"
                )));
            }
            if !c.is_finite() {
                return Err(ObservableError::Invalid(format!(
                    "linear coefficient for index {i} is not finite"
                )));
            }
            linear_dense[i] += c;
        }

        let mut quad = Vec::with_capacity(quadratic.len());
        for &(i, j, w) in &quadratic {
            if i >= num_vars || j >= num_vars {
                return Err(ObservableError::Invalid(format!(
                    "quadratic index ({i},{j}) out of range for {num_vars} variables"
                )));
            }
            if i == j {
                return Err(ObservableError::Invalid(format!(
                    "quadratic term on a single variable ({i},{j}) is not allowed; \
                     fold it into the linear part (x_i^2 = x_i)"
                )));
            }
            if !w.is_finite() {
                return Err(ObservableError::Invalid(format!(
                    "quadratic coefficient for ({i},{j}) is not finite"
                )));
            }
            let (lo, hi) = if i < j { (i, j) } else { (j, i) };
            quad.push((lo as u32, hi as u32, w));
        }
        // After the per-coefficient checks, so a NaN keeps its own message.
        check_weight_bound(
            std::iter::once(constant)
                .chain(linear.iter().map(|&(_, c)| c))
                .chain(quadratic.iter().map(|&(_, _, w)| w)),
            scale,
        )?;

        Ok(Self {
            num_vars,
            linear: linear_dense,
            quadratic: quad,
            constant,
            scale,
        })
    }

    /// Build a QUBO from a dense square matrix `Q`, evaluating `f(x) = xᵀ·Q·x`.
    ///
    /// The diagonal `Q_ii` folds into the linear part (`x_i² = x_i`); the
    /// off-diagonal pair `Q_ij + Q_ji` becomes the quadratic weight of `(i, j)`.
    /// `matrix` must be square and non-empty.
    pub fn from_matrix(matrix: &[Vec<f64>], scale: f64) -> Result<Self, ObservableError> {
        let n = matrix.len();
        if n == 0 {
            return Err(ObservableError::Invalid(
                "matrix must be non-empty".to_string(),
            ));
        }
        for (r, row) in matrix.iter().enumerate() {
            if row.len() != n {
                return Err(ObservableError::Invalid(format!(
                    "matrix must be square; row {r} has length {} (expected {n})",
                    row.len()
                )));
            }
        }
        let mut linear = Vec::new();
        let mut quadratic = Vec::new();
        for (i, row_i) in matrix.iter().enumerate() {
            if row_i[i] != 0.0 {
                linear.push((i, row_i[i]));
            }
            for (j, row_j) in matrix.iter().enumerate().skip(i + 1) {
                let w = row_i[j] + row_j[i];
                if w != 0.0 {
                    quadratic.push((i, j, w));
                }
            }
        }
        // `new` performs finiteness validation (a NaN entry survives the `!= 0.0`
        // filter and is rejected there).
        Self::new(n, linear, quadratic, 0.0, scale)
    }

    /// Number of variables the observable is defined over.
    pub fn num_vars(&self) -> usize {
        self.num_vars
    }

    /// Evaluate `scale·f(x)` for one bitstring key.
    #[inline]
    fn eval_bits(&self, key: &str) -> Result<f64, ObservableError> {
        let bytes = key.as_bytes();
        let w = bytes.len();
        if w < self.num_vars {
            return Err(ObservableError::BitWidthMismatch {
                num_vars: self.num_vars,
                key_len: w,
            });
        }

        let mut acc = self.constant;
        // Linear part: reads and validates every referenced bit (positions
        // `0..num_vars`). Quadratic indices are all `< num_vars`, so their bytes
        // are validated here too.
        for i in 0..self.num_vars {
            let xi = match bytes[w - 1 - i] {
                b'0' => 0.0,
                b'1' => 1.0,
                _ => return Err(ObservableError::InvalidBitstring(key.to_string())),
            };
            acc += self.linear[i] * xi;
        }
        // Quadratic part: bytes already validated above, so a plain `== b'1'`
        // read avoids allocating a decoded-bit buffer per key.
        for &(i, j, wq) in &self.quadratic {
            let xi = (bytes[w - 1 - i as usize] == b'1') as u32 as f64;
            let xj = (bytes[w - 1 - j as usize] == b'1') as u32 as f64;
            acc += wq * xi * xj;
        }
        Ok(acc * self.scale)
    }

    /// [`eval_bits`](Self::eval_bits) for a packed key: the same operations in
    /// the same order, a bit test standing for the read of a character, so the
    /// same `f64`. `bits` must come from a key at least `num_vars` wide, which
    /// also keeps every shift below 64.
    #[inline]
    fn eval_packed(&self, bits: u64) -> f64 {
        let bit = |i: usize| ((bits >> i) & 1) as f64;
        let mut acc = self.constant;
        for (i, &coefficient) in self.linear.iter().enumerate() {
            acc += coefficient * bit(i);
        }
        for &(i, j, wq) in &self.quadratic {
            acc += wq * bit(i as usize) * bit(j as usize);
        }
        acc * self.scale
    }

    /// Count-weighted mean of `f` over one candidate's packed counts.
    fn expectation_one_packed(&self, counts: &PackedCounts) -> Result<f64, ObservableError> {
        counts.weighted_mean(self.num_vars, |bits| self.eval_packed(bits))
    }

    /// Count-weighted mean of `f` over one candidate's counts, for counts
    /// [`PackedCounts`] cannot hold. Empty counts (or counts summing to zero)
    /// yield `0.0`, and counts whose total exceeds `u64::MAX` are an
    /// [`ObservableError::Invalid`].
    ///
    /// Summed in ascending bitstring order so the result does not depend on
    /// `HashMap` iteration order.
    fn expectation_one(&self, counts: &HashMap<String, u64>) -> Result<f64, ObservableError> {
        let mut outcomes: Vec<(&str, u64)> =
            counts.iter().map(|(key, &n)| (key.as_str(), n)).collect();
        outcomes.sort_unstable_by(|a, b| a.0.cmp(b.0));
        let mut num = 0.0f64;
        let mut den = 0u64;
        for (key, n) in outcomes {
            num += self.eval_bits(key)? * n as f64;
            // A total above u64::MAX would trap (overflow checks are on in
            // release too) inside a rayon worker instead of returning an
            // error, and would break the bound of `MAX_WEIGHT_BOUND`.
            den = den.checked_add(n).ok_or_else(|| {
                ObservableError::Invalid("the total of the counts overflows u64".to_string())
            })?;
        }
        Ok(if den == 0 { 0.0 } else { num / den as f64 })
    }
}

impl CostObservable for QuboObservable {
    fn expectation_batch(
        &self,
        counts: &[HashMap<String, u64>],
    ) -> Result<Vec<f64>, ObservableError> {
        // Embarrassingly parallel over candidates; `collect` short-circuits on
        // the first error. The optimizer already runs under `detach`, so
        // this whole path holds no GIL.
        counts
            .par_iter()
            .map(|c| match PackedCounts::from_bitstrings(c) {
                Some(packed) => self.expectation_one_packed(&packed),
                None => self.expectation_one(c),
            })
            .collect()
    }

    fn expectation_packed(&self, counts: &[PackedCounts]) -> Result<Vec<f64>, ObservableError> {
        counts
            .par_iter()
            .map(|c| self.expectation_one_packed(c))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::packed::test_support::assert_every_form_agrees;
    use crate::MAX_WEIGHT_BOUND;

    fn counts(pairs: &[(&str, u64)]) -> HashMap<String, u64> {
        pairs.iter().map(|(k, n)| (k.to_string(), *n)).collect()
    }

    #[test]
    fn native_reducer_defaults_to_portable() {
        // The native QUBO evaluator is pure Rust with no host-process dependency, so
        // it keeps the trait default `Portable` — the other half of the locality
        // contract pinned by the callback observable's `Local` test.
        let obs = QuboObservable::new(1, vec![(0, 1.0)], vec![], 0.0, 1.0).unwrap();
        assert_eq!(obs.locality(), crate::ReducerLocality::Portable);
    }

    #[test]
    fn rejects_bad_construction() {
        assert!(QuboObservable::new(0, vec![], vec![], 0.0, 1.0).is_err());
        assert!(QuboObservable::new(2, vec![(2, 1.0)], vec![], 0.0, 1.0).is_err()); // index oob
        assert!(QuboObservable::new(2, vec![], vec![(0, 0, 1.0)], 0.0, 1.0).is_err()); // i==j
        assert!(QuboObservable::new(2, vec![], vec![(0, 2, 1.0)], 0.0, 1.0).is_err()); // index oob
        assert!(QuboObservable::new(2, vec![(0, f64::NAN)], vec![], 0.0, 1.0).is_err());
        assert!(QuboObservable::new(2, vec![], vec![], f64::INFINITY, 1.0).is_err());
        assert!(QuboObservable::new(2, vec![], vec![], 0.0, f64::NAN).is_err());
    }

    #[test]
    fn coefficient_sums_that_could_overflow_are_rejected() {
        let exceeds = |r: Result<QuboObservable, ObservableError>| matches!(&r, Err(ObservableError::Invalid(m)) if m.contains("exceeds"));
        // The example of #625, which used to evaluate to Ok(inf) on "11"
        // (here each coefficient is above the bound on its own, too). Its
        // Σ|c| overflows f64, which is reported before the scale multiplies
        // it (#650): with scale 0 the product would be NaN. Repeated entries
        // of one variable add up as given, the same way.
        for linear in [vec![(0, 1e308), (1, 1e308)], vec![(0, 1e308), (0, 1e308)]] {
            for scale in [1.0, 1e-300, 0.0] {
                let result = QuboObservable::new(2, linear.clone(), vec![], 0.0, scale);
                assert!(
                    matches!(&result, Err(ObservableError::Invalid(m))
                        if m == "Σ|c| overflows f64: a value or a weighted mean of \
                                 counts could overflow"),
                    "{result:?}"
                );
            }
        }
        // A QUBO's message names its own sum: only the Ising one speaks of an
        // expanded QUBO (#650).
        let own = QuboObservable::new(1, vec![(0, 1e300)], vec![], 0.0, 1.0);
        assert!(
            matches!(&own, Err(ObservableError::Invalid(m))
                if m.starts_with("Σ|c|·|scale| = 1e300 exceeds") && !m.contains("expanded")),
            "{own:?}"
        );
        // Below: every coefficient is within the bound (about 4.9e288) on its
        // own, and only the sum exceeds it, so each case fails if its part is
        // left out of the check.
        // Two linear terms, and repeated entries of one variable.
        assert!(exceeds(QuboObservable::new(
            2,
            vec![(0, 3e288), (1, 3e288)],
            vec![],
            0.0,
            1.0
        )));
        assert!(exceeds(QuboObservable::new(
            1,
            vec![(0, 3e288), (0, 3e288)],
            vec![],
            0.0,
            1.0
        )));
        // The constant, and the quadratic part.
        assert!(exceeds(QuboObservable::new(
            1,
            vec![(0, 4e288)],
            vec![],
            1e288,
            1.0
        )));
        assert!(exceeds(QuboObservable::new(
            2,
            vec![(0, 4e288)],
            vec![(0, 1, 1e288)],
            0.0,
            1.0
        )));
        // The scale.
        assert!(exceeds(QuboObservable::new(
            1,
            vec![(0, 1e200)],
            vec![],
            0.0,
            1e100
        )));
        assert!(QuboObservable::new(1, vec![(0, 1e200)], vec![], 0.0, 1.0).is_ok());
        // A matrix whose diagonal entries add up past the bound.
        assert!(exceeds(QuboObservable::from_matrix(
            &[vec![3e288, 0.0], vec![0.0, 3e288]],
            1.0
        )));
        // A NaN keeps its own message.
        let nan = QuboObservable::new(1, vec![(0, f64::NAN)], vec![], 0.0, 1.0);
        assert!(
            matches!(&nan, Err(ObservableError::Invalid(m)) if m.contains("not finite")),
            "{nan:?}"
        );
    }

    #[test]
    fn the_weight_bound_is_inclusive_and_split_across_every_part() {
        let b = MAX_WEIGHT_BOUND;
        let above = f64::from_bits(b.to_bits() + 1);
        // Exactly at the bound is accepted, the next float above it is not.
        assert!(QuboObservable::new(1, vec![(0, b)], vec![], 0.0, 1.0).is_ok());
        assert!(QuboObservable::new(1, vec![(0, above)], vec![], 0.0, 1.0).is_err());
        assert!(QuboObservable::new(1, vec![], vec![], -b, 1.0).is_ok());
        assert!(QuboObservable::new(1, vec![], vec![], -above, 1.0).is_err());
        // Split across the constant, the linear and the quadratic part, with
        // the sign of the scale not mattering. Exact: b/4 + b/4 = b/2 and
        // b/2 + b/2 = b, in the order the check adds them.
        let parts = |scale| {
            QuboObservable::new(
                2,
                vec![(0, -b / 4.0)],
                vec![(0, 1, b / 2.0)],
                b / 4.0,
                scale,
            )
        };
        assert!(parts(1.0).is_ok());
        assert!(parts(-1.0).is_ok());
        assert!(parts(2.0).is_err());
    }

    #[test]
    fn the_weight_bound_keeps_every_result_finite() {
        let b = MAX_WEIGHT_BOUND;
        // f = b/2 + (b/2)·x0, so "01" and "11" both evaluate to b. Exact:
        // b/2 + b/2.
        let obs = QuboObservable::new(2, vec![(0, b / 2.0)], vec![], b / 2.0, 1.0).unwrap();
        // Exact: one value times a count, divided by the same count (both
        // round to 2⁶⁴, a power of two).
        let ev = obs
            .expectation_batch(&[counts(&[("01", u64::MAX)])])
            .unwrap();
        assert_eq!(ev, vec![b]);
        // The worst case for the sum, as in the parity reducer's test: two
        // keys of the same value whose counts total exactly u64::MAX and both
        // round up when converted to f64, so the rounded counts add up to more
        // than 2⁶⁴: the case the factor 2 of the bound is for.
        let x: u64 = (1 << 63) + 1025;
        let y: u64 = u64::MAX - x;
        assert!((x as f64) as u128 > x as u128 && (y as f64) as u128 > y as u128);
        // Exactly (in u128, as f64 addition would round it back): 2⁶⁴ + 1024.
        assert_eq!(
            (x as f64) as u128 + (y as f64) as u128,
            (1u128 << 64) + 1024
        );
        let mean = obs
            .expectation_batch(&[counts(&[("01", x), ("11", y)])])
            .unwrap()[0];
        // Exact: here b times each rounded count rounds down, and their sum
        // rounds back to b · 2⁶⁴, which the total (2⁶⁴ as f64) divides.
        assert_eq!(mean, b);
    }

    #[test]
    fn bit_order_matches_convention() {
        // Linear on variable 0 only: it must read the RIGHT-most character.
        let obs = QuboObservable::new(2, vec![(0, 1.0)], vec![], 0.0, 1.0).unwrap();
        let ev = obs.expectation_batch(&[counts(&[("01", 10)])]).unwrap();
        assert_eq!(ev[0], 1.0); // "01" -> x_0 = 1
        let ev = obs.expectation_batch(&[counts(&[("10", 10)])]).unwrap();
        assert_eq!(ev[0], 0.0); // "10" -> x_0 = 0
    }

    #[test]
    fn maxcut_two_nodes() {
        // Cut value of edge (0,1): x0 + x1 - 2 x0 x1  (=1 iff the bits differ).
        let obs =
            QuboObservable::new(2, vec![(0, 1.0), (1, 1.0)], vec![(0, 1, -2.0)], 0.0, 1.0).unwrap();
        let ev = obs
            .expectation_batch(&[
                counts(&[("01", 1)]),
                counts(&[("10", 1)]),
                counts(&[("11", 1)]),
                counts(&[("00", 1)]),
            ])
            .unwrap();
        assert_eq!(ev, vec![1.0, 1.0, 0.0, 0.0]);
    }

    #[test]
    fn weighted_mean_and_scale() {
        // f = x0 (linear), scale = -1 -> fitness = -E[x0].
        let obs = QuboObservable::new(1, vec![(0, 1.0)], vec![], 0.0, -1.0).unwrap();
        // 3 shots read "1", 1 shot reads "0" -> E[x0] = 3/4 -> fitness = -0.75.
        let ev = obs
            .expectation_batch(&[counts(&[("1", 3), ("0", 1)])])
            .unwrap();
        assert!((ev[0] - (-0.75)).abs() < 1e-12);
    }

    #[test]
    fn mean_does_not_depend_on_hashmap_iteration_order() {
        // "001" -> 0.1, "010" -> 0.2, "100" -> 0.7: not dyadic, so the sum depends
        // on the order its terms are added in. Four shots make the division by the
        // shot count exact, so that difference reaches the mean.
        let obs =
            QuboObservable::new(3, vec![(0, 0.1), (1, 0.2), (2, 0.7)], vec![], 0.0, 1.0).unwrap();
        let ascending = ((0.1 * 2.0 + 0.2) + 0.7) / 4.0;
        assert_ne!(ascending, ((0.2 + 0.7) + 0.1 * 2.0) / 4.0);
        // Each map gets its own `RandomState`, hence its own iteration order.
        let batch: Vec<_> = (0..128)
            .map(|_| counts(&[("001", 2), ("010", 1), ("100", 1)]))
            .collect();
        for ev in obs.expectation_batch(&batch).unwrap() {
            assert_eq!(ev, ascending, "summed in ascending bitstring order");
        }
    }

    #[test]
    fn empty_and_zero_counts_are_zero() {
        let obs = QuboObservable::new(2, vec![(0, 5.0)], vec![], 1.0, 1.0).unwrap();
        assert_eq!(obs.expectation_batch(&[HashMap::new()]).unwrap(), vec![0.0]);
        assert_eq!(
            obs.expectation_batch(&[counts(&[("11", 0)])]).unwrap(),
            vec![0.0]
        );
        assert_eq!(obs.expectation_batch(&[]).unwrap(), Vec::<f64>::new());
    }

    #[test]
    fn a_count_total_above_u64_is_an_error_not_a_panic() {
        // f = x0. Each count fits in a u64, but the total does not.
        let obs = QuboObservable::new(2, vec![(0, 1.0)], vec![], 0.0, 1.0).unwrap();
        let result = obs.expectation_batch(&[counts(&[("00", u64::MAX), ("01", 1)])]);
        assert!(
            matches!(&result, Err(ObservableError::Invalid(m)) if m.contains("overflows u64")),
            "{result:?}"
        );
        // Exactly u64::MAX in total is still evaluated. Exact: the numerator is
        // 1 (one shot of value 1) and u64::MAX converts to 2⁶⁴, so the mean is
        // 2⁻⁶⁴.
        let ev = obs
            .expectation_batch(&[counts(&[("00", u64::MAX - 1), ("01", 1)])])
            .unwrap();
        assert_eq!(ev, vec![2f64.powi(-64)]);
    }

    #[test]
    fn short_and_invalid_keys_error() {
        let obs = QuboObservable::new(3, vec![(2, 1.0)], vec![], 0.0, 1.0).unwrap();
        assert!(matches!(
            obs.expectation_batch(&[counts(&[("01", 1)])]),
            Err(ObservableError::BitWidthMismatch {
                num_vars: 3,
                key_len: 2
            })
        ));
        assert!(matches!(
            obs.expectation_batch(&[counts(&[("0x1", 1)])]),
            Err(ObservableError::InvalidBitstring(_))
        ));
    }

    #[test]
    fn wide_keys_ignore_unreferenced_high_bits() {
        // num_vars = 2 but keys are 5 wide: the 3 left bits are ignored.
        let obs = QuboObservable::new(2, vec![(0, 1.0), (1, 1.0)], vec![], 0.0, 1.0).unwrap();
        let ev = obs.expectation_batch(&[counts(&[("11101", 1)])]).unwrap();
        assert_eq!(ev[0], 1.0); // x0 = 1 (rightmost), x1 = 0 -> 1
    }

    #[test]
    fn from_matrix_matches_sparse() {
        // Q = [[1, 2], [0, 3]] -> f = 1·x0 + 3·x1 + 2·x0·x1.
        let m = QuboObservable::from_matrix(&[vec![1.0, 2.0], vec![0.0, 3.0]], 1.0).unwrap();
        let s =
            QuboObservable::new(2, vec![(0, 1.0), (1, 3.0)], vec![(0, 1, 2.0)], 0.0, 1.0).unwrap();
        let batch = [
            counts(&[("11", 1)]),
            counts(&[("01", 1)]),
            counts(&[("10", 1)]),
        ];
        assert_eq!(
            m.expectation_batch(&batch).unwrap(),
            s.expectation_batch(&batch).unwrap()
        );
    }

    #[test]
    fn from_matrix_adds_both_triangles_of_an_off_diagonal_pair() {
        // Q = [[0, 1], [2, 0]]: x0·x1 appears as Q_01 and as Q_10, so its weight
        // is 1 + 2 = 3, and only the lower entry tells a sum from a difference.
        let m = QuboObservable::from_matrix(&[vec![0.0, 1.0], vec![2.0, 0.0]], 1.0).unwrap();
        let ev = m
            .expectation_batch(&[
                counts(&[("11", 1)]),
                counts(&[("01", 1)]),
                counts(&[("10", 1)]),
            ])
            .unwrap();
        assert_eq!(ev, vec![3.0, 0.0, 0.0]);
        // A lower triangle alone is a quadratic term too.
        let lower = QuboObservable::from_matrix(&[vec![0.0, 0.0], vec![2.5, 0.0]], 1.0).unwrap();
        assert_eq!(
            lower.expectation_batch(&[counts(&[("11", 1)])]).unwrap(),
            vec![2.5]
        );
    }

    #[test]
    fn scale_multiplies_every_value() {
        // f = 1 + 2·x0 + 4·x0·x1, scale = 2 (not ±1, where multiplying and
        // dividing by the scale agree).
        let obs = QuboObservable::new(2, vec![(0, 2.0)], vec![(0, 1, 4.0)], 1.0, 2.0).unwrap();
        let ev = obs
            .expectation_batch(&[
                counts(&[("00", 1)]),
                counts(&[("01", 1)]),
                counts(&[("11", 1)]),
            ])
            .unwrap();
        assert_eq!(ev, vec![2.0, 6.0, 14.0]);
        // The matrix form takes the same scale.
        let m = QuboObservable::from_matrix(&[vec![3.0]], 0.5).unwrap();
        assert_eq!(
            m.expectation_batch(&[counts(&[("1", 1)])]).unwrap(),
            vec![1.5]
        );
    }

    #[test]
    fn num_vars_is_the_declared_width() {
        for n in [2, 3, 70] {
            let obs = QuboObservable::new(n, vec![], vec![], 0.0, 1.0).unwrap();
            assert_eq!(obs.num_vars(), n);
        }
        let m = QuboObservable::from_matrix(&vec![vec![0.0; 4]; 4], 1.0).unwrap();
        assert_eq!(m.num_vars(), 4);
    }

    #[test]
    fn handles_more_than_64_variables() {
        // A 70-bit key with a linear term on the highest index exercises the
        // byte-indexed path (a u64 parse would overflow).
        let obs = QuboObservable::new(70, vec![(69, 1.0)], vec![], 0.0, 1.0).unwrap();
        let mut key = String::from("1");
        key.push_str(&"0".repeat(69)); // bit 69 set, rest clear
        let ev = obs
            .expectation_batch(&[counts(&[(key.as_str(), 1)])])
            .unwrap();
        assert_eq!(ev[0], 1.0);
    }

    #[test]
    fn packed_converted_and_text_counts_give_the_same_bits() {
        // Coefficients that are not dyadic: the sum depends on its order.
        let obs = QuboObservable::new(
            5,
            (0..5).map(|i| (i, 0.1 + 0.37 * i as f64)).collect(),
            vec![(0, 1, -0.7), (3, 1, 1.3), (2, 4, 0.9), (0, 4, -0.21)],
            0.3,
            -1.1,
        )
        .unwrap();
        // As wide as the problem, wider, and as wide as a key can be.
        for width in [5, 9, 64] {
            assert_every_form_agrees(&obs, width, |c| obs.expectation_one(c));
        }
    }

    #[test]
    fn the_text_path_still_reads_counts_that_do_not_pack() {
        // f = 0.1·x0 + 0.2·x1.
        let obs = QuboObservable::new(2, vec![(0, 0.1), (1, 0.2)], vec![], 0.0, 1.0).unwrap();
        let one = |pairs: &[(&str, u64)]| obs.expectation_batch(&[counts(pairs)]);
        // Only the bits the observable reads are validated.
        assert_eq!(one(&[("x101", 3)]).unwrap(), [0.1 * 3.0 / 3.0]);
        // Mixed widths: "001" < "10", so 0.1 is added before 0.2.
        assert_eq!(
            one(&[("10", 1), ("001", 2)]).unwrap(),
            [(0.1 * 2.0 + 0.2 * 1.0) / 3.0]
        );
        // More than 64 characters.
        let wide = format!("{}10", "1".repeat(63));
        assert_eq!(one(&[(&wide, 5)]).unwrap(), [0.2 * 5.0 / 5.0]);
        // A key too narrow among others wide enough.
        let mixed = one(&[("01", 1), ("1", 1)]);
        assert!(
            matches!(
                mixed,
                Err(ObservableError::BitWidthMismatch {
                    num_vars: 2,
                    key_len: 1
                })
            ),
            "{mixed:?}"
        );
        let invalid = one(&[("0x", 1), ("00", 1)]);
        assert!(
            matches!(&invalid, Err(ObservableError::InvalidBitstring(key)) if key == "0x"),
            "{invalid:?}"
        );
    }

    #[test]
    fn packed_counts_narrower_than_the_problem_are_a_width_mismatch() {
        let obs = QuboObservable::new(70, vec![(69, 1.0)], vec![], 0.0, 1.0).unwrap();
        let narrow = PackedCounts::new(64, vec![(1, 0)]).unwrap();
        let result = obs.expectation_packed(&[narrow]);
        assert!(
            matches!(
                result,
                Err(ObservableError::BitWidthMismatch {
                    num_vars: 70,
                    key_len: 64
                })
            ),
            "{result:?}"
        );
        // Without outcomes there is nothing too narrow, as with an empty map.
        let empty = PackedCounts::new(1, vec![]).unwrap();
        assert_eq!(obs.expectation_packed(&[empty]).unwrap(), [0.0]);
    }
}

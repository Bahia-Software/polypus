//! Measurement read-outs: probabilities, Pauli-Z expectation values, and
//! shot sampling. These live in a separate `impl` block to keep
//! [`statevector`](crate::statevector) focused on evolution.

use crate::statevector::Statevector;
use crate::SimError;
use crate::C64;
use polypus_circuit::rng::SplitMix64;
use std::collections::HashMap;

/// The factor [`Statevector::collapse`] scales the kept amplitudes by, for an
/// outcome of probability `p`. Shared with the compact pending storage of the
/// dynamic engine, so both give the same `f64`s.
#[inline]
pub(crate) fn collapse_scale(p: f64) -> f64 {
    1.0 / p.sqrt()
}

impl Statevector {
    /// Probability of every computational basis state, `|amplitude|²`, indexed
    /// like [`amplitudes`](Self::amplitudes). Sums to 1 up to rounding.
    pub fn probabilities(&self) -> Vec<f64> {
        self.data.iter().map(|a| a.norm_sqr()).collect()
    }

    /// Probability of a single basis state, or `0.0` if the index is out of
    /// range.
    pub fn probability(&self, basis_state: usize) -> f64 {
        self.data.get(basis_state).map_or(0.0, |a| a.norm_sqr())
    }

    /// Expectation value `⟨Z_{q0} Z_{q1} … ⟩` of a Pauli-Z string on the given
    /// qubits. Each basis state contributes `±|amp|²` with the sign set by the
    /// parity of the selected bits. An empty list returns the total
    /// probability (`1` for a normalized state). A qubit listed twice cancels
    /// (`Z·Z = I`).
    ///
    /// # Errors
    ///
    /// [`SimError::QubitIndexOutOfRange`] if a qubit is `>= num_qubits()`.
    pub fn expectation_z(&self, qubits: &[usize]) -> Result<f64, SimError> {
        let mut mask = 0usize;
        for &q in qubits {
            if q >= self.n {
                return Err(SimError::QubitIndexOutOfRange {
                    qubit: q,
                    num_qubits: self.n,
                });
            }
            mask ^= 1usize << q;
        }
        let mut acc = 0.0;
        for (i, amp) in self.data.iter().enumerate() {
            let parity = (i & mask).count_ones() & 1;
            let sign = if parity == 0 { 1.0 } else { -1.0 };
            acc += sign * amp.norm_sqr();
        }
        Ok(acc)
    }

    /// Probability that measuring `qubit` gives 1: `Σ |amp|²` over the basis
    /// states with that bit set.
    ///
    /// The sum runs over fixed blocks of
    /// [`REDUCTION_BLOCK`](crate::kernels::REDUCTION_BLOCK) amplitudes, each
    /// summed in index order, and the block sums are added in index order. The
    /// parallel kernels only change who computes a block, so the result is the
    /// same `f64` at any thread count and on either kernel path. `qubit` must be
    /// in range.
    pub(crate) fn probability_one(&self, qubit: usize) -> f64 {
        use crate::kernels::REDUCTION_BLOCK;
        let mask = 1usize << qubit;
        let block = |(k, chunk): (usize, &[C64])| -> f64 {
            let start = k * REDUCTION_BLOCK;
            let mut acc = 0.0;
            for (local, amp) in chunk.iter().enumerate() {
                if (start + local) & mask != 0 {
                    acc += amp.norm_sqr();
                }
            }
            acc
        };
        #[cfg(feature = "parallel")]
        if self.use_parallel() {
            use rayon::prelude::*;
            let partials: Vec<f64> = self
                .data
                .par_chunks(REDUCTION_BLOCK)
                .enumerate()
                .map(block)
                .collect();
            return partials.into_iter().fold(0.0, |sum, p| sum + p);
        }
        self.data
            .chunks(REDUCTION_BLOCK)
            .enumerate()
            .map(block)
            .fold(0.0, |sum, p| sum + p)
    }

    /// Project `qubit` onto `outcome` and renormalise: the amplitudes of the
    /// other outcome become 0 and the kept ones are scaled by `1 / sqrt(p)`,
    /// with `p` the probability of `outcome`. Elementwise, so the result does
    /// not depend on the kernel path.
    pub(crate) fn collapse(&mut self, qubit: usize, outcome: bool, p: f64) {
        let mask = 1usize << qubit;
        let scale = collapse_scale(p);
        let kernel = |(i, amp): (usize, &mut C64)| {
            if ((i & mask) != 0) == outcome {
                *amp = amp.scale(scale);
            } else {
                *amp = C64::new(0.0, 0.0);
            }
        };
        #[cfg(feature = "parallel")]
        if self.use_parallel() {
            use rayon::prelude::*;
            self.data.par_iter_mut().enumerate().for_each(kernel);
            return;
        }
        self.data.iter_mut().enumerate().for_each(kernel);
    }

    /// Draw `shots` measurements of all qubits, returning a map from basis
    /// state to how many times it was observed. Deterministic for a given
    /// `rng` seed.
    ///
    /// [`sample_runs`](Self::sample_runs) collected into a map: the same draws
    /// and the same counts.
    pub fn sample(&self, shots: usize, rng: &mut SplitMix64) -> HashMap<usize, u64> {
        self.sample_runs(shots, rng).into_iter().collect()
    }

    /// Draw `shots` measurements of all qubits, returning each observed basis
    /// state once with how many times it was observed, in ascending order of
    /// basis state. Deterministic for a given `rng` seed.
    ///
    /// Sampling is inverse-CDF: shot `k` draws `r_k = rng.next_f64() · total`
    /// (with `total` the summed probability, absorbing normalization drift) and
    /// lands on the first basis state whose cumulative probability is `≥ r_k`.
    /// Two equivalent strategies implement it, and the one with the **smaller
    /// extra memory** is chosen (issue #215):
    ///
    /// - `shots < 2^n` (the usual case at high `n`): the `r_k` are drawn, sorted,
    ///   and matched against the cumulative sum in a second sequential sweep of
    ///   the amplitudes — `O(shots)` extra memory, instead of a `2^n`-element CDF
    ///   that, at 30 qubits, was 8 GiB next to the 16 GiB statevector.
    /// - `shots ≥ 2^n`: the classical prefix-sum CDF plus a binary search per shot
    ///   and one counter per basis state, two `2^n`-element buffers that the
    ///   shots bound.
    ///
    /// Neither strategy updates a map per shot: the first counts the runs of
    /// equal indices the sorted draws make, the second adds to the state's
    /// counter (issue #429).
    ///
    /// Both yield **identical counts** for the same `rng` state: the cumulative
    /// sums are accumulated in the same sequential order (so they are the same
    /// `f64`s), the `r_k` are drawn in the same order (the RNG stream is unchanged,
    /// contract C-7), and each `r_k` gets the same index. `rng` is advanced by
    /// exactly `shots` draws either way.
    pub fn sample_runs(&self, shots: usize, rng: &mut SplitMix64) -> Vec<(usize, u64)> {
        if shots == 0 || self.data.is_empty() {
            return Vec::new();
        }
        if shots >= self.data.len() {
            self.runs_with_cdf(shots, rng)
        } else {
            self.runs_sorted(shots, rng)
        }
    }

    /// `total` = the summed probability, accumulated in index order — the same
    /// order (and hence the same rounding) as every cumulative sum below.
    fn total_probability(&self) -> f64 {
        let mut acc = 0.0;
        for amp in &self.data {
            acc += amp.norm_sqr();
        }
        acc
    }

    /// [`sample_runs`](Self::sample_runs)' `shots ≥ 2^n` strategy: materialise
    /// the CDF, binary-search it once per shot and count in one slot per basis
    /// state. Extra memory: `16 · 2^n` bytes, at most `16 · shots`.
    fn runs_with_cdf(&self, shots: usize, rng: &mut SplitMix64) -> Vec<(usize, u64)> {
        let mut cdf = Vec::with_capacity(self.data.len());
        let mut acc = 0.0;
        for amp in &self.data {
            acc += amp.norm_sqr();
            cdf.push(acc);
        }
        let total = acc;
        let last = self.data.len() - 1;

        let mut tally = vec![0u64; self.data.len()];
        for _ in 0..shots {
            let r = rng.next_f64() * total;
            // First index whose cumulative probability is ≥ r.
            tally[cdf.partition_point(|&c| c < r).min(last)] += 1;
        }
        tally
            .into_iter()
            .enumerate()
            .filter(|&(_, count)| count != 0)
            .collect()
    }

    /// [`sample_runs`](Self::sample_runs)' `shots < 2^n` strategy: draw every `r`
    /// first, in shot order, sort them, and assign them in one forward sweep that
    /// rebuilds each cumulative sum on the fly. Extra memory: `8 · shots` bytes
    /// for the draws, besides the result.
    ///
    /// Equivalent to [`runs_with_cdf`](Self::runs_with_cdf) because the
    /// cumulative sums `c_0 ≤ c_1 ≤ …` are the very same `f64`s (same sequential
    /// accumulation), and `partition_point(|c| c < r)` on that monotone sequence is
    /// the number of leading `c_i < r` — a count that only grows with `r`. So one
    /// cursor walking the sums while `c_i < r`, over the `r` in ascending order,
    /// lands every `r` on the index the binary search would; an `r` past the end
    /// (rounding drift) is clamped to the last index, as there. The cursor never
    /// goes back, so equal indices are consecutive and each makes one run.
    fn runs_sorted(&self, shots: usize, rng: &mut SplitMix64) -> Vec<(usize, u64)> {
        let total = self.total_probability();
        let last = self.data.len() - 1;

        let mut draws: Vec<f64> = (0..shots).map(|_| rng.next_f64() * total).collect();
        draws.sort_unstable_by(f64::total_cmp);

        let mut runs: Vec<(usize, u64)> = Vec::new();
        // A NaN draw (a NaN or infinite `total`) fails `c < r` for every `c`, so
        // the binary search puts it at index 0. `total_cmp` sorts a NaN to an
        // end, so they are counted first, as the run that opens the result.
        let nan = draws.iter().filter(|r| r.is_nan()).count() as u64;
        if nan > 0 {
            runs.push((0, nan));
        }

        let mut amps = self.data.iter();
        let mut idx = 0usize;
        // Cumulative probability through index `idx`, once `idx` has been reached.
        let mut acc = match amps.next() {
            Some(first) => 0.0 + first.norm_sqr(),
            None => return runs,
        };
        for r in draws {
            if r.is_nan() {
                continue;
            }
            while acc < r && idx < last {
                match amps.next() {
                    Some(amp) => {
                        acc += amp.norm_sqr();
                        idx += 1;
                    }
                    None => break,
                }
            }
            // `acc ≥ r`, or `idx == last` (every sum < r: clamped as in the CDF path).
            match runs.last_mut() {
                Some((state, count)) if *state == idx => *count += 1,
                _ => runs.push((idx, 1)),
            }
        }
        runs
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::C64;

    /// Each strategy of `sample_runs`, forced and collected as `sample` collects
    /// the one it picks.
    impl Statevector {
        fn sample_with_cdf(&self, shots: usize, rng: &mut SplitMix64) -> HashMap<usize, u64> {
            self.runs_with_cdf(shots, rng).into_iter().collect()
        }

        fn sample_sorted(&self, shots: usize, rng: &mut SplitMix64) -> HashMap<usize, u64> {
            self.runs_sorted(shots, rng).into_iter().collect()
        }
    }

    /// `p1` is summed in fixed 4096-amplitude blocks in index order, never a
    /// rayon reduction: the same `f64` on every pool size.
    #[cfg(feature = "parallel")]
    #[test]
    fn probability_one_is_bit_identical_across_pool_sizes() {
        let n = 16; // 16 blocks of 4096 amplitudes
        let mut sv = Statevector::new(n).unwrap();
        for (i, amp) in sv.data.iter_mut().enumerate() {
            let x = i as f64;
            *amp = C64::new((0.37 * x).sin() / 181.0, (0.11 * x + 0.5).cos() / 181.0);
        }
        sv.set_parallel_threshold(usize::MAX);
        let sequential: Vec<u64> = (0..n).map(|q| sv.probability_one(q).to_bits()).collect();
        sv.set_parallel_threshold(0);
        assert!(sv.use_parallel());
        for threads in [1, 2, 8] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("a small thread pool");
            let parallel: Vec<u64> =
                pool.install(|| (0..n).map(|q| sv.probability_one(q).to_bits()).collect());
            assert_eq!(parallel, sequential, "{threads} threads");
        }
    }

    /// The pre-#215 implementation, kept verbatim as the oracle: a `2^n`-element
    /// CDF and a binary search per shot.
    fn reference_sample(
        sv: &Statevector,
        shots: usize,
        rng: &mut SplitMix64,
    ) -> HashMap<usize, u64> {
        let mut counts = HashMap::new();
        if shots == 0 || sv.data.is_empty() {
            return counts;
        }
        let mut cdf = Vec::with_capacity(sv.data.len());
        let mut acc = 0.0;
        for amp in &sv.data {
            acc += amp.norm_sqr();
            cdf.push(acc);
        }
        let total = acc;
        let last = sv.data.len() - 1;
        for _ in 0..shots {
            let r = rng.next_f64() * total;
            let idx = cdf.partition_point(|&c| c < r).min(last);
            *counts.entry(idx).or_insert(0) += 1;
        }
        counts
    }

    /// A statevector with exactly these amplitudes (normalized or not).
    fn state(amplitudes: Vec<C64>) -> Statevector {
        let n = amplitudes.len().trailing_zeros() as usize;
        assert_eq!(
            1usize << n,
            amplitudes.len(),
            "dimension must be a power of two"
        );
        let mut sv = Statevector::new(n).expect("small test state");
        sv.data = amplitudes;
        sv
    }

    fn real(values: &[f64]) -> Vec<C64> {
        values.iter().map(|&v| C64::new(v, 0.0)).collect()
    }

    /// Every strategy — the dispatching `sample`, and each path forced — agrees
    /// with the oracle for `shots` draws from `seed`, and leaves the RNG in the
    /// same state.
    fn assert_equivalent(sv: &Statevector, shots: usize, seed: u64, label: &str) {
        let mut oracle_rng = SplitMix64::new(seed);
        let expected = reference_sample(sv, shots, &mut oracle_rng);
        let next_after = oracle_rng.next_u64();

        type Strategy = fn(&Statevector, usize, &mut SplitMix64) -> HashMap<usize, u64>;
        let strategies: [(&str, Strategy); 3] = [
            ("sample", |sv, s, r| sv.sample(s, r)),
            ("cdf", |sv, s, r| {
                if s == 0 {
                    HashMap::new()
                } else {
                    sv.sample_with_cdf(s, r)
                }
            }),
            ("sorted", |sv, s, r| {
                if s == 0 {
                    HashMap::new()
                } else {
                    sv.sample_sorted(s, r)
                }
            }),
        ];
        for (name, strategy) in strategies {
            let mut rng = SplitMix64::new(seed);
            let got = strategy(sv, shots, &mut rng);
            assert_eq!(
                got, expected,
                "{label}: {name} differs (shots={shots}, seed={seed})"
            );
            assert_eq!(
                rng.next_u64(),
                next_after,
                "{label}: {name} consumed a different number of draws"
            );
        }
        assert_eq!(
            expected.values().sum::<u64>(),
            shots as u64,
            "{label}: shots lost"
        );
    }

    fn shot_sweep(dim: usize) -> Vec<usize> {
        let mut shots = vec![
            0,
            1,
            2,
            3,
            dim.saturating_sub(1),
            dim,
            dim + 1,
            4 * dim + 3,
            1000,
        ];
        shots.retain(|&s| s != usize::MAX);
        shots
    }

    const SEEDS: [u64; 5] = [0, 1, 7, 12345, u64::MAX];

    fn sweep(sv: &Statevector, label: &str) {
        for shots in shot_sweep(sv.dim()) {
            for seed in SEEDS {
                assert_equivalent(sv, shots, seed, label);
            }
        }
    }

    #[test]
    fn bell_state_matches_the_oracle() {
        let h = std::f64::consts::FRAC_1_SQRT_2;
        sweep(&state(real(&[h, 0.0, 0.0, h])), "bell");
    }

    #[test]
    fn uniform_superposition_matches_the_oracle() {
        for n in [1usize, 3, 6, 10] {
            let dim = 1usize << n;
            let a = 1.0 / (dim as f64).sqrt();
            sweep(
                &state(vec![C64::new(a, 0.0); dim]),
                &format!("uniform n={n}"),
            );
        }
    }

    #[test]
    fn mass_on_the_last_index_matches_the_oracle() {
        let mut amps = vec![C64::new(0.0, 0.0); 16];
        amps[15] = C64::new(0.0, 1.0);
        sweep(&state(amps), "last-index");
    }

    #[test]
    fn trailing_zero_amplitudes_match_the_oracle() {
        // The CDF plateaus at `total` before the end: no shot may land on the
        // zero-probability tail, even when `r` rounds up to `total`.
        sweep(
            &state(real(&[0.6, 0.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])),
            "trailing zeros",
        );
        sweep(
            &state(real(&[0.0, 1.0, 0.0, 0.0])),
            "single interior basis state",
        );
    }

    #[test]
    fn unnormalized_drift_matches_the_oracle() {
        // Norm slightly above and below 1, as long gate sequences leave it.
        let above: Vec<f64> = [0.5, 0.5, 0.5, 0.5]
            .iter()
            .map(|v| v * (1.0 + 3e-12))
            .collect();
        let below: Vec<f64> = [0.5, 0.5, 0.5, 0.5]
            .iter()
            .map(|v| v * (1.0 - 3e-12))
            .collect();
        sweep(&state(real(&above)), "drift above");
        sweep(&state(real(&below)), "drift below");
        // Grossly unnormalized: sampling is relative to `total`.
        sweep(
            &state(real(&[3.0, 1.0, 2.0, 0.5, 0.0, 7.0, 0.0, 0.1])),
            "unnormalized",
        );
    }

    #[test]
    fn ties_between_draws_and_cumulative_sums_match_the_oracle() {
        // Dyadic probabilities make many cumulative sums exactly representable, so
        // `r == acc` ties happen; with duplicated amplitudes they also share
        // values. Probabilities 1/4, 1/4, 0, 1/2 and friends.
        sweep(
            &state(real(&[0.5, 0.5, 0.0, std::f64::consts::FRAC_1_SQRT_2])),
            "dyadic",
        );
        let mut amps = vec![C64::new(0.0, 0.0); 64];
        for (i, a) in amps.iter_mut().enumerate().step_by(3) {
            *a = C64::new(if i % 2 == 0 { 0.25 } else { 0.125 }, 0.0);
        }
        sweep(&state(amps), "dyadic sparse");
    }

    #[test]
    fn an_exact_tie_lands_on_the_first_index_reaching_it() {
        // Force r == acc: with total = 1 and a draw of exactly 0.5, both paths must
        // pick index 0 (acc_0 = 0.5 >= 0.5), never index 1.
        let sv = state(real(&[
            std::f64::consts::FRAC_1_SQRT_2,
            std::f64::consts::FRAC_1_SQRT_2,
        ]));
        let cdf = [
            sv.data[0].norm_sqr(),
            sv.data[0].norm_sqr() + sv.data[1].norm_sqr(),
        ];
        let r = cdf[0];
        assert_eq!(cdf.partition_point(|&c| c < r), 0);
        // And the random sweep over many seeds exercises the same comparison.
        sweep(&sv, "half-half");
    }

    #[test]
    fn a_zero_state_sends_every_shot_to_index_zero() {
        // total == 0, so every r == 0 and the first cumulative sum (0) is >= r.
        sweep(&state(vec![C64::new(0.0, 0.0); 8]), "zero state");
    }

    #[test]
    fn non_finite_states_match_the_oracle() {
        // Not reachable from a unitary evolution, but the two paths must still
        // agree rather than diverge silently: NaN and infinite amplitudes.
        let nan = state(real(&[0.5, f64::NAN, 0.5, 0.5]));
        let inf = state(real(&[0.5, f64::INFINITY, 0.5, 0.5]));
        for shots in [1, 3, 4, 9] {
            for seed in SEEDS {
                assert_equivalent(&nan, shots, seed, "nan");
                assert_equivalent(&inf, shots, seed, "inf");
            }
        }
    }

    #[test]
    fn a_large_state_with_few_shots_matches_the_oracle() {
        // The regime the sorted path exists for: shots << 2^n.
        let dim = 1usize << 14;
        let amps: Vec<C64> = (0..dim)
            .map(|i| C64::new(((i * 7919) % 101) as f64, ((i * 104729) % 37) as f64 - 18.0))
            .collect();
        let sv = state(amps);
        for shots in [1, 10, 1000, dim - 1] {
            for seed in SEEDS {
                assert_equivalent(&sv, shots, seed, "large random");
            }
        }
    }

    /// Every strategy's runs: the oracle's counts, each state once, in strictly
    /// ascending order and with no zero count, and the RNG where the oracle
    /// leaves it.
    fn assert_runs_match(sv: &Statevector, shots: usize, seed: u64, label: &str) {
        let mut oracle_rng = SplitMix64::new(seed);
        let mut expected: Vec<(usize, u64)> = reference_sample(sv, shots, &mut oracle_rng)
            .into_iter()
            .collect();
        expected.sort_unstable();
        let next_after = oracle_rng.next_u64();

        type Strategy = fn(&Statevector, usize, &mut SplitMix64) -> Vec<(usize, u64)>;
        let mut strategies: Vec<(&str, Strategy)> =
            vec![("sample_runs", |sv, s, r| sv.sample_runs(s, r))];
        if shots > 0 {
            strategies.push(("cdf", |sv, s, r| sv.runs_with_cdf(s, r)));
            strategies.push(("sorted", |sv, s, r| sv.runs_sorted(s, r)));
        }
        for (name, strategy) in strategies {
            let mut rng = SplitMix64::new(seed);
            // Equal to a sorted list of distinct keys: the order is checked too.
            assert_eq!(
                strategy(sv, shots, &mut rng),
                expected,
                "{label}: {name} differs (shots={shots}, seed={seed})"
            );
            assert_eq!(
                rng.next_u64(),
                next_after,
                "{label}: {name} consumed a different number of draws"
            );
        }
    }

    #[test]
    fn runs_match_the_oracle_below_at_and_above_the_dimension() {
        let drifting: Vec<f64> = (0..32).map(|i| ((i * 37) % 11) as f64 * 0.1).collect();
        let states = [
            ("drifting", state(real(&drifting))),
            (
                "trailing zeros",
                state(real(&[0.6, 0.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])),
            ),
            ("zero state", state(vec![C64::new(0.0, 0.0); 8])),
            ("no qubits", state(real(&[1.0]))),
        ];
        for (label, sv) in &states {
            for shots in shot_sweep(sv.dim()) {
                for seed in SEEDS {
                    assert_runs_match(sv, shots, seed, label);
                }
            }
        }
    }

    #[test]
    fn runs_of_non_finite_states_match_the_oracle() {
        // A NaN draw belongs to state 0, which must stay one run and the first.
        let nan = state(real(&[0.5, f64::NAN, 0.5, 0.5]));
        let inf = state(real(&[0.5, f64::INFINITY, 0.5, 0.5]));
        for shots in [0, 1, 3, 4, 9] {
            for seed in SEEDS {
                assert_runs_match(&nan, shots, seed, "nan");
                assert_runs_match(&inf, shots, seed, "inf");
            }
        }
    }

    #[test]
    fn a_hand_checked_draw_gives_these_runs() {
        // |1⟩ and |3⟩ only: whatever the draws, states 0 and 2 have no run.
        let sv = state(real(&[0.0, 1.0, 0.0, 0.0]));
        for shots in [1, 3, 4, 50] {
            let runs = sv.sample_runs(shots, &mut SplitMix64::new(3));
            assert_eq!(runs, [(1, shots as u64)]);
        }
    }
}

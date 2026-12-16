//! Fallback [`CostObservable`] wrapping an arbitrary user Python cost function.
//!
//! This preserves the historical `expectation_function=<callable>` API for
//! costs that the declarative [`QuboObservable`](polypus_observable::QuboObservable)
//! / [`IsingObservable`](polypus_observable::IsingObservable) cannot express, but
//! it removes the old bottleneck: instead of calling Python once per bitstring
//! per candidate inside a Python aggregation loop, it
//!
//! 1. deduplicates the union of unique bitstrings across the **whole batch**,
//! 2. calls the cost function once per unique bitstring in a **single GIL
//!    section** (never from a rayon worker — that would only re-serialise on the
//!    GIL), then
//! 3. performs the count-weighted aggregation in Rust, in parallel over
//!    candidates with the GIL released.
//!
//! Both the calls and each candidate's sum go in ascending bitstring order, never
//! `HashMap` iteration order, which differs between maps and between processes
//! and would move the last bit of a sum. Counts with integer keys (issue #429)
//! go through the same three steps with the same calls in the same order: an
//! outcome becomes a bitstring only to be handed to Python.
//!
//! An optional cross-generation memo (opt-in) skips re-evaluating bitstrings
//! seen in earlier generations; it assumes the cost function is **pure** and
//! holds at most `MEMO_CAPACITY` values.

use std::collections::{HashMap, HashSet};
use std::hash::Hash;
use std::sync::RwLock;

use polypus_infrastructure::{attach_or, DisplaySafePyErr, InterpreterUnavailable};
use polypus_observable::{CostObservable, ObservableError, PackedCounts, PackedKey};
use pyo3::prelude::*;
use rayon::prelude::*;

/// The most values a [`Memo`] holds, so that the memory of a run whose batches
/// keep bringing new bitstrings stops growing. Large enough for every outcome
/// of a 20-qubit register.
pub(crate) const MEMO_CAPACITY: usize = 1 << 20;

/// A measurement outcome as a [`Memo`] keys it. An outcome has one key whether
/// its counts came with integer or with bitstring keys.
#[derive(Debug, PartialEq, Eq, Hash)]
pub(crate) enum MemoKey {
    Packed(PackedKey),
    /// A bitstring [`PackedKey`] cannot hold, such as one above 64 characters.
    Text(String),
}

impl From<PackedKey> for MemoKey {
    fn from(key: PackedKey) -> Self {
        MemoKey::Packed(key)
    }
}

impl From<&str> for MemoKey {
    fn from(bitstring: &str) -> Self {
        match PackedKey::parse(bitstring) {
            Some(key) => MemoKey::Packed(key),
            None => MemoKey::Text(bitstring.to_string()),
        }
    }
}

/// The values a pure cost function has returned, kept across batches. Full, it
/// is emptied and filled again: the values dropped are computed anew if they
/// come back, which a pure function makes invisible but for the time.
pub(crate) struct Memo<K> {
    /// `RwLock` (not a bare map) because the objectives that hold a memo are
    /// `Sync`: an oracle shared across threads can evaluate concurrently.
    values: RwLock<HashMap<K, f64>>,
    capacity: usize,
}

impl<K: Eq + Hash> Memo<K> {
    /// An empty memo of at most [`MEMO_CAPACITY`] values.
    pub(crate) fn new() -> Self {
        Self::with_capacity(MEMO_CAPACITY)
    }

    /// An empty memo of at most `capacity` values, at least 1.
    pub(crate) fn with_capacity(capacity: usize) -> Self {
        Self {
            values: RwLock::new(HashMap::new()),
            capacity,
        }
    }

    /// Keep `entries`, emptying the memo each time a new one finds it full, so a
    /// batch larger than the memo does not outgrow it either.
    fn extend(&self, entries: impl Iterator<Item = (K, f64)>) {
        let mut values = self.values.write().unwrap_or_else(|p| p.into_inner());
        for (key, value) in entries {
            if values.len() >= self.capacity && !values.contains_key(&key) {
                values.clear();
            }
            values.insert(key, value);
        }
    }

    /// How many values it holds.
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.values.read().unwrap_or_else(|p| p.into_inner()).len()
    }
}

/// The value of each key of `unique`, a batch's distinct outcomes: from `memo`
/// when it has them, and from one `call` with all the others in ascending
/// order, which must return one value each.
///
/// The order of `K` is the order of the calls to Python, so it must be that of
/// the bitstrings. It is fixed so that a callback with side effects (logging, a
/// seeded noise model) sees the same sequence on every run.
pub(crate) fn values_of<K, M, E>(
    unique: HashSet<K>,
    memo: Option<&Memo<M>>,
    memo_key: impl Fn(K) -> M,
    call: impl FnOnce(&[K]) -> Result<Vec<f64>, E>,
) -> Result<HashMap<K, f64>, E>
where
    K: Copy + Ord + Hash,
    M: Eq + Hash,
{
    let mut lookup: HashMap<K, f64> = HashMap::with_capacity(unique.len());
    let mut missing: Vec<K> = Vec::new();
    match memo {
        Some(memo) => {
            let values = memo.values.read().unwrap_or_else(|p| p.into_inner());
            for key in unique {
                match values.get(&memo_key(key)) {
                    Some(&value) => {
                        lookup.insert(key, value);
                    }
                    None => missing.push(key),
                }
            }
        }
        None => missing.extend(unique),
    }
    if missing.is_empty() {
        return Ok(lookup);
    }
    missing.sort_unstable();
    let computed = call(&missing)?;
    if let Some(memo) = memo {
        memo.extend(
            missing
                .iter()
                .map(|&key| memo_key(key))
                .zip(computed.iter().copied()),
        );
    }
    lookup.extend(missing.into_iter().zip(computed));
    Ok(lookup)
}

/// The count-weighted mean of the outcomes' values, summed in the order given,
/// which must be ascending bitstring order for the result not to depend on
/// `HashMap` iteration order. Without shots it is `0.0`.
pub(crate) fn weighted_mean(outcomes: impl IntoIterator<Item = (f64, u64)>) -> f64 {
    let mut num = 0.0f64;
    let mut den = 0u64;
    for (value, n) in outcomes {
        num += value * n as f64;
        den += n;
    }
    if den == 0 {
        0.0
    } else {
        num / den as f64
    }
}

/// A counts map's outcomes in ascending bitstring order.
pub(crate) fn sorted_outcomes(counts: &HashMap<String, u64>) -> Vec<(&str, u64)> {
    let mut outcomes: Vec<(&str, u64)> = counts.iter().map(|(k, &n)| (k.as_str(), n)).collect();
    outcomes.sort_unstable_by(|a, b| a.0.cmp(b.0));
    outcomes
}

/// A batch of counts maps with integer keys, or `None` if any of them does not
/// pack ([`PackedCounts::from_bitstrings`]).
pub(crate) fn pack(counts: &[HashMap<String, u64>]) -> Option<Vec<PackedCounts>> {
    counts
        .par_iter()
        .map(PackedCounts::from_bitstrings)
        .collect()
}

/// A cost observable backed by a Python callable `bitstring -> float`.
pub struct PyCallbackObservable {
    /// The user cost function; `Send + Sync` so it can be shared across oracle
    /// worker threads.
    cost_fn: Py<PyAny>,
    /// Optional cross-generation memo `bitstring -> value`. Present only when
    /// caching is enabled; the cost function must be pure for it to be sound.
    cache: Option<Memo<MemoKey>>,
}

impl PyCallbackObservable {
    /// Wrap `cost_fn`. With `cache = true`, values are memoised across
    /// generations (valid only if `cost_fn` is pure), at most 2^20 of them: a
    /// full memo is emptied and filled again. With `cache = false`, only
    /// per-batch deduplication is applied.
    pub fn new(cost_fn: Py<PyAny>, cache: bool) -> Self {
        Self {
            cost_fn,
            cache: cache.then(Memo::new),
        }
    }

    /// The cost function's value for each of `bitstrings`, called in order in
    /// one GIL section. A Python exception is boxed verbatim so the entry point
    /// re-raises its original type across the FFI, as a `DisplaySafePyErr` so
    /// that formatting the error while detached cannot panic. This runs while
    /// the run is detached, so the attach is fallible: an unreachable
    /// interpreter is `InterpreterUnavailable` (docs/ENGINEERING.md §9).
    fn call<S: AsRef<str>>(&self, bitstrings: &[S]) -> Result<Vec<f64>, ObservableError> {
        attach_or(
            || Err(ObservableError::External(Box::new(InterpreterUnavailable))),
            |py| {
                let f = self.cost_fn.bind(py);
                bitstrings
                    .iter()
                    .map(|bitstring| f.call1((bitstring.as_ref(),))?.extract::<f64>())
                    .collect::<PyResult<Vec<f64>>>()
                    .map_err(|e| ObservableError::External(Box::new(DisplaySafePyErr::from(e))))
            },
        )
    }
}

impl CostObservable for PyCallbackObservable {
    fn locality(&self) -> polypus_observable::ReducerLocality {
        // Holds a Python callback and must run in this process under the GIL, so it
        // can never be pushed to a remote reduce-at-source worker.
        polypus_observable::ReducerLocality::Local
    }

    fn expectation_batch(
        &self,
        counts: &[HashMap<String, u64>],
    ) -> Result<Vec<f64>, ObservableError> {
        if let Some(packed) = pack(counts) {
            return self.expectation_packed(&packed);
        }
        let unique: HashSet<&str> = counts
            .iter()
            .flat_map(|c| c.keys().map(String::as_str))
            .collect();
        let lookup = values_of(unique, self.cache.as_ref(), MemoKey::from, |missing| {
            self.call(missing)
        })?;
        // Parallel over candidates, GIL released. Every key is in `lookup` by
        // construction.
        Ok(counts
            .par_iter()
            .map(|c| {
                weighted_mean(
                    sorted_outcomes(c)
                        .into_iter()
                        .map(|(bitstring, n)| (lookup[bitstring], n)),
                )
            })
            .collect())
    }

    fn expectation_packed(&self, counts: &[PackedCounts]) -> Result<Vec<f64>, ObservableError> {
        let unique: HashSet<PackedKey> = counts
            .iter()
            .flat_map(|c| c.outcomes().map(|(key, _)| key))
            .collect();
        let lookup = values_of(unique, self.cache.as_ref(), MemoKey::from, |missing| {
            // Written out before attaching, so the GIL is held for the calls only.
            let bitstrings: Vec<String> = missing.iter().map(PackedKey::to_string).collect();
            self.call(&bitstrings)
        })?;
        Ok(counts
            .par_iter()
            .map(|c| weighted_mean(c.outcomes().map(|(key, n)| (lookup[&key], n))))
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use polypus_observable::ReducerLocality;
    use pyo3::types::{IntoPyDict, PyDict};

    fn counts(pairs: &[(&str, u64)]) -> HashMap<String, u64> {
        pairs.iter().map(|&(k, n)| (k.to_string(), n)).collect()
    }

    #[test]
    fn reducer_is_local_because_it_holds_a_gil_bound_callback() {
        // A Python-callback reducer can never be pushed to a remote reduce-at-source
        // worker (plan §7.1): it must run in this process under the GIL. Pin that
        // classification so a future Planner never treats it as `Portable`.
        pyo3::Python::initialize();
        let obs = Python::attach(|py| PyCallbackObservable::new(py.None(), false));
        assert_eq!(obs.locality(), ReducerLocality::Local);
    }

    #[test]
    fn a_raising_callback_is_boxed_as_a_display_safe_py_err() {
        // The FFI edge re-raises only a boxed `DisplaySafePyErr` verbatim (contract
        // C-1), and only that carrier is safe to format while detached, so the
        // callback's exception must be boxed as one, its class kept.
        pyo3::Python::initialize();
        let obs = Python::attach(|py| {
            let cost_fn = PyModule::from_code(
                py,
                c"def cost(bitstring):\n    raise ZeroDivisionError('cost divided by zero')\n",
                c"stand_in.py",
                c"stand_in",
            )
            .and_then(|module| module.getattr("cost"))
            .expect("the stand-in callback compiles")
            .unbind();
            PyCallbackObservable::new(cost_fn, false)
        });
        let counts = [HashMap::from([("01".to_string(), 3)])];
        match obs.expectation_batch(&counts) {
            Err(ObservableError::External(boxed)) => {
                let err = boxed
                    .downcast_ref::<DisplaySafePyErr>()
                    .expect("the callback's exception is boxed as a DisplaySafePyErr");
                Python::attach(|py| {
                    assert!(err
                        .as_py_err()
                        .is_instance_of::<pyo3::exceptions::PyZeroDivisionError>(py));
                });
                assert_eq!(err.to_string(), "ZeroDivisionError: cost divided by zero");
            }
            other => panic!("expected ObservableError::External, got {other:?}"),
        }
    }

    /// The observable is evaluated while the run is detached. When the
    /// interpreter cannot be attached to, it fails with `InterpreterUnavailable`
    /// boxed in `ObservableError::External` and never calls the cost function,
    /// which records every call.
    #[test]
    fn fails_typed_without_calling_python_when_attaching_is_forbidden() {
        use polypus_infrastructure::InterpreterUnavailable;
        pyo3::Python::initialize();
        let (module, observables) = Python::attach(|py| {
            let module = PyModule::from_code(
                py,
                c"calls = []\ndef cost(bitstring):\n    calls.append(bitstring)\n    return 1.0\n",
                c"observable_recorder.py",
                c"observable_recorder",
            )
            .expect("the recorder compiles");
            let cost = module
                .getattr("cost")
                .expect("the callback exists")
                .unbind();
            let observables = [
                PyCallbackObservable::new(cost.clone_ref(py), false),
                PyCallbackObservable::new(cost, true),
            ];
            (module.unbind(), observables)
        });
        for observable in observables {
            let result = crate::test_support::run_while_attaching_is_forbidden(move || {
                observable.expectation_batch(&[HashMap::from([("01".to_string(), 3)])])
            });
            match result {
                Err(ObservableError::External(boxed)) => {
                    assert!(boxed.is::<InterpreterUnavailable>(), "{boxed}")
                }
                other => panic!("expected External(InterpreterUnavailable), got {other:?}"),
            }
        }
        Python::attach(|py| {
            let calls = module.bind(py).getattr("calls").unwrap();
            assert_eq!(
                calls.len().unwrap(),
                0,
                "the cost function must not be called"
            );
        });
    }

    #[test]
    fn mean_does_not_depend_on_hashmap_iteration_order() {
        // Not dyadic, so the sum depends on the order its terms are added in. Four
        // shots make the division by the shot count exact, so that difference
        // reaches the mean.
        let ascending = ((0.1 * 2.0 + 0.2) + 0.7) / 4.0;
        assert_ne!(ascending, ((0.2 + 0.7) + 0.1 * 2.0) / 4.0);
        pyo3::Python::initialize();
        let obs = Python::attach(|py| {
            let values = [("001", 0.1), ("010", 0.2), ("100", 0.7)]
                .into_py_dict(py)
                .expect("a str -> float dict");
            let cost_fn = values.getattr("__getitem__").expect("a dict lookup");
            PyCallbackObservable::new(cost_fn.unbind(), false)
        });
        // Each map gets its own `RandomState`, hence its own iteration order.
        let batch: Vec<_> = (0..128)
            .map(|_| counts(&[("001", 2), ("010", 1), ("100", 1)]))
            .collect();
        for ev in obs.expectation_batch(&batch).expect("all keys valued") {
            assert_eq!(ev, ascending, "summed in ascending bitstring order");
        }
    }

    #[test]
    fn cost_function_is_called_once_per_bitstring_in_ascending_order() {
        pyo3::Python::initialize();
        Python::attach(|py| {
            let namespace = PyDict::new(py);
            py.run(
                c"calls = []\ndef cost(bitstring):\n    calls.append(bitstring)\n    return 0.5\n",
                Some(&namespace),
                None,
            )
            .expect("the recorder compiles");
            let item = |name: &str| {
                namespace
                    .get_item(name)
                    .expect("a str key")
                    .expect("defined by the recorder")
            };
            let obs = PyCallbackObservable::new(item("cost").unbind(), false);
            // Eight keys, so `HashSet` order is ascending by chance only once in
            // 8! = 40320 runs.
            let batch = [
                counts(&[("110", 1), ("011", 2), ("101", 1), ("000", 1)]),
                counts(&[("100", 3), ("011", 4), ("001", 5), ("111", 1), ("010", 2)]),
            ];
            obs.expectation_batch(&batch).expect("a healthy batch");
            let calls: Vec<String> = item("calls").extract().expect("a list of str");
            assert_eq!(
                calls,
                ["000", "001", "010", "011", "100", "101", "110", "111"]
            );
        });
    }

    /// A recorder of every call to a cost whose value is distinct per bitstring
    /// and not dyadic, under its own module name.
    fn recorder(py: Python<'_>) -> Bound<'_, PyModule> {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static SEQ: AtomicUsize = AtomicUsize::new(0);
        let name = format!("callback_recorder_{}", SEQ.fetch_add(1, Ordering::Relaxed));
        let name = std::ffi::CString::new(name).expect("no interior NUL");
        PyModule::from_code(
            py,
            c"calls = []\ndef cost(b):\n    calls.append(b)\n    return int(b, 2) * 0.1 + len(b)\n",
            name.as_c_str(),
            name.as_c_str(),
        )
        .expect("the recorder compiles")
    }

    fn observable(module: &Bound<'_, PyModule>, cache: Option<usize>) -> PyCallbackObservable {
        PyCallbackObservable {
            cost_fn: module.getattr("cost").expect("the callback").unbind(),
            cache: cache.map(Memo::with_capacity),
        }
    }

    /// The bitstrings the cost was called with since the last time it was asked.
    fn take_calls(module: &Bound<'_, PyModule>) -> Vec<String> {
        let calls = module.getattr("calls").expect("the list");
        let texts = calls.extract().expect("a list of str");
        calls.call_method0("clear").expect("a list");
        texts
    }

    fn packed(width: usize, entries: &[(u64, u64)]) -> PackedCounts {
        PackedCounts::new(width, entries.to_vec()).expect("valid counts")
    }

    /// The cost sees the same bitstrings, in the same order and as many times,
    /// whether the counts come with integer or bitstring keys, and so does each
    /// sum: registers of different widths in one batch, an outcome with no shots
    /// and an outcome in several candidates.
    #[test]
    fn both_forms_of_counts_make_the_same_calls_and_the_same_means() {
        pyo3::Python::initialize();
        Python::attach(|py| {
            let module = recorder(py);
            let batch = [
                packed(3, &[(0b001, 2), (0b110, 1), (0b111, 0)]),
                packed(1, &[(1, 5)]),
                packed(2, &[(0b00, 1), (0b11, 3)]),
                packed(3, &[(0b000, 4), (0b110, 7)]),
            ];
            let text: Vec<_> = batch.iter().map(PackedCounts::to_bitstrings).collect();
            for cache in [None, Some(MEMO_CAPACITY)] {
                let from_packed = observable(&module, cache)
                    .expectation_packed(&batch)
                    .unwrap();
                // Ascending as text, where "00" comes before "000" and "1" before
                // "11", not by width and then by integer.
                let calls = take_calls(&module);
                assert_eq!(calls, ["00", "000", "001", "1", "11", "110", "111"]);
                let from_text = observable(&module, cache).expectation_batch(&text).unwrap();
                assert_eq!(take_calls(&module), calls);
                let expected = [
                    (3.1 * 2.0 + (6.0 * 0.1 + 3.0)) / 3.0,
                    1.1,
                    (2.0 + (3.0 * 0.1 + 2.0) * 3.0) / 4.0,
                    (3.0 * 4.0 + (6.0 * 0.1 + 3.0) * 7.0) / 11.0,
                ];
                assert_eq!(from_packed, expected);
                assert_eq!(from_text, expected);
            }
        });
    }

    /// Counts no integer key holds (a key above 64 characters, or two widths in
    /// one map) keep the batch on its bitstrings, with the calls it always made.
    #[test]
    fn a_batch_that_does_not_pack_is_reduced_from_its_bitstrings() {
        pyo3::Python::initialize();
        Python::attach(|py| {
            let module = recorder(py);
            let wide = "1".repeat(65);
            let batch = [
                counts(&[("10", 1), ("1", 1)]),
                counts(&[(&wide, 2), (&"0".repeat(65), 2)]),
                counts(&[("10", 3)]),
            ];
            assert!(pack(&batch).is_none());
            let obs = observable(&module, Some(MEMO_CAPACITY));
            let means = obs.expectation_batch(&batch).unwrap();
            assert_eq!(take_calls(&module), [&"0".repeat(65), "1", "10", &wide]);
            assert_eq!(means[0], (1.1 + (2.0 * 0.1 + 2.0)) / 2.0);
            assert_eq!(means[2], (2.0 * 0.1 + 2.0) * 3.0 / 3.0);
            // Every value of the batch is kept, the wide keys' too.
            obs.expectation_batch(&batch).unwrap();
            assert!(take_calls(&module).is_empty());
        });
    }

    /// An outcome has one entry in the memo whichever form brought it.
    #[test]
    fn the_memo_shares_an_outcome_between_both_forms() {
        pyo3::Python::initialize();
        Python::attach(|py| {
            let module = recorder(py);
            let obs = observable(&module, Some(MEMO_CAPACITY));
            obs.expectation_packed(&[packed(2, &[(0b01, 1), (0b10, 1)])])
                .unwrap();
            assert_eq!(take_calls(&module), ["01", "10"]);
            // The second map keeps the batch on its bitstrings.
            let mixed = [
                counts(&[("01", 1), ("11", 2)]),
                counts(&[("10", 1), ("1", 1)]),
            ];
            obs.expectation_batch(&mixed).unwrap();
            assert_eq!(take_calls(&module), ["1", "11"]);
            obs.expectation_packed(&[packed(2, &[(0b11, 1)]), packed(1, &[(1, 1)])])
                .unwrap();
            assert!(take_calls(&module).is_empty());
        });
    }

    /// The memo never holds more than its capacity, not even in a batch larger
    /// than it: full, it is emptied, and the values it dropped are asked for
    /// again when they come back. The means do not notice.
    #[test]
    fn a_full_memo_is_emptied_and_the_means_stay_the_same() {
        pyo3::Python::initialize();
        Python::attach(|py| {
            let module = recorder(py);
            let (bounded, unbounded) = (observable(&module, Some(3)), observable(&module, None));
            let held = || bounded.cache.as_ref().expect("a memo").len();
            let score = |entries: &[(u64, u64)]| {
                let batch = [packed(3, entries)];
                let mean = bounded.expectation_packed(&batch).unwrap();
                let calls = take_calls(&module);
                assert_eq!(mean, unbounded.expectation_packed(&batch).unwrap());
                take_calls(&module);
                calls
            };
            assert_eq!(score(&[(0, 1), (1, 1)]), ["000", "001"]);
            assert_eq!(held(), 2);
            // Filled exactly: nothing is dropped.
            assert_eq!(score(&[(1, 1), (2, 3)]), ["010"]);
            assert_eq!(held(), 3);
            assert!(score(&[(0, 1), (1, 1), (2, 1)]).is_empty());
            // One more empties it.
            assert_eq!(score(&[(2, 1), (3, 1)]), ["011"]);
            assert_eq!(held(), 1);
            assert_eq!(score(&[(2, 1), (3, 1)]), ["010"]);
            // Six new values in one batch, twice what it holds.
            let all: Vec<(u64, u64)> = (0..8).map(|key| (key, key + 1)).collect();
            assert_eq!(
                score(&all),
                ["000", "001", "100", "101", "110", "111"],
                "010 and 011 were kept"
            );
            assert!(held() <= 3, "{}", held());
        });
    }

    /// The limit the documentation states, and the one `CachedCost` runs with.
    #[test]
    fn a_memo_holds_two_to_the_twenty_values() {
        pyo3::Python::initialize();
        let obs = Python::attach(|py| PyCallbackObservable::new(py.None(), true));
        assert_eq!(obs.cache.expect("a memo").capacity, 1_048_576);
    }
}

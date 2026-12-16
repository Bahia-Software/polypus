//! Supervised objectives for `qml.train` with `y_train`: each training sample's
//! counts are scored against that sample's label.
//!
//! [`QmlOracle`](crate::QmlOracle) pairs the counts with the labels and hands both
//! to a [`SupervisedObjective`]. Two Python-backed objectives exist:
//!
//! - [`PyLabelledCost`]: a per-shot `f(bitstring, label)`, called once per unique
//!   `(label, bitstring)` pair of a batch in one GIL section, like
//!   [`PyCallbackObservable`](crate::PyCallbackObservable).
//! - [`PySampleCost`]: a per-sample `g(counts, label)` over the whole distribution,
//!   so losses that are not linear in the outcome probabilities (a log-likelihood)
//!   can be expressed.
//!
//! Both sum, and build the dicts they pass to Python, in sorted-bitstring order, so
//! results do not depend on `HashMap` iteration order, and neither they nor the
//! calls depend on whether the counts came with integer or bitstring keys.

use std::collections::HashSet;

use polypus_infrastructure::{attach_or, Counts, InterpreterUnavailable};
use polypus_observable::{PackedCounts, PackedKey};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use pyo3::IntoPyObjectExt;
use rayon::prelude::*;

use crate::py_callback_observable::{
    pack, sorted_outcomes, values_of, weighted_mean, Memo, MemoKey,
};
use crate::EvaluationError;

/// A training sample's label. The edge gives every label of a run the same kind:
/// `Class` (passed to Python as `int`) when all labels are integers, `Real`
/// (passed as `float`) otherwise.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Label {
    /// An integer label, such as a class index.
    Class(i64),
    /// A real-valued target.
    Real(f64),
}

impl Label {
    /// Deduplication key. `Real` compares by bit pattern, so `0.0` and `-0.0`
    /// stay distinct.
    fn key(self) -> LabelKey {
        match self {
            Label::Class(value) => LabelKey::Class(value),
            Label::Real(value) => LabelKey::Real(value.to_bits()),
        }
    }

    /// The value passed to Python: an `int` or a `float`.
    fn to_object<'py>(self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        match self {
            Label::Class(value) => value.into_bound_py_any(py),
            Label::Real(value) => value.into_bound_py_any(py),
        }
    }
}

/// Hashable, ordered form of a [`Label`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum LabelKey {
    Class(i64),
    Real(u64),
}

impl LabelKey {
    /// The label this key was made from.
    fn label(self) -> Label {
        match self {
            LabelKey::Class(value) => Label::Class(value),
            LabelKey::Real(bits) => Label::Real(f64::from_bits(bits)),
        }
    }
}

/// Scores counts against labels: `counts[i]` came from a sample labelled
/// `labels[i]`, and the result holds one score per pair, in order. Scores are
/// maximised; the caller checks their count and that they are finite.
pub trait SupervisedObjective: Send + Sync {
    /// Score every `(counts[i], labels[i])` pair.
    fn score_batch(&self, counts: &[Counts], labels: &[Label])
        -> Result<Vec<f64>, EvaluationError>;

    /// [`score_batch`](Self::score_batch) for the same counts with integer keys:
    /// the same scores, bit for bit. The default converts them to bitstrings and
    /// calls it.
    fn score_packed(
        &self,
        counts: &[PackedCounts],
        labels: &[Label],
    ) -> Result<Vec<f64>, EvaluationError> {
        let text: Vec<Counts> = counts.par_iter().map(PackedCounts::to_bitstrings).collect();
        self.score_batch(&text, labels)
    }
}

/// Per-shot score `f(bitstring, label) -> float`: a sample scores the
/// count-weighted mean of `f` over its bitstrings.
pub struct PyLabelledCost {
    cost_fn: Py<PyAny>,
    /// Cross-generation memo keyed by `(label, bitstring)`, for
    /// `polypus.CachedCost`. Sound only for a pure `f`.
    cache: Option<Memo<(LabelKey, MemoKey)>>,
}

impl PyLabelledCost {
    /// Wrap `cost_fn`; `cache` enables the cross-generation memo, which holds at
    /// most 2^20 values: full, it is emptied and filled again.
    pub fn new(cost_fn: Py<PyAny>, cache: bool) -> Self {
        Self {
            cost_fn,
            cache: cache.then(Memo::new),
        }
    }

    /// `f`'s value for each `(bitstring, label)` pair, called in order in one
    /// GIL section. A Python exception is kept as is, so the entry point
    /// re-raises its original type. This runs while the run is detached, so the
    /// attach is fallible (docs/ENGINEERING.md §9).
    fn call<S: AsRef<str>>(&self, pairs: &[(LabelKey, S)]) -> Result<Vec<f64>, EvaluationError> {
        attach_or(
            || Err(InterpreterUnavailable.into()),
            |py| {
                let f = self.cost_fn.bind(py);
                pairs
                    .iter()
                    .map(|(key, bitstring)| {
                        f.call1((bitstring.as_ref(), key.label().to_object(py)?))?
                            .extract::<f64>()
                    })
                    .collect::<PyResult<Vec<f64>>>()
                    .map_err(|e| EvaluationError::Python(e.into()))
            },
        )
    }
}

impl SupervisedObjective for PyLabelledCost {
    fn score_batch(
        &self,
        counts: &[Counts],
        labels: &[Label],
    ) -> Result<Vec<f64>, EvaluationError> {
        if let Some(packed) = pack(counts) {
            return self.score_packed(&packed, labels);
        }
        // Unique (label, bitstring) pairs of the whole batch.
        let unique: HashSet<(LabelKey, &str)> = counts
            .iter()
            .zip(labels)
            .flat_map(|(sample, label)| {
                let key = label.key();
                sample
                    .keys()
                    .map(move |bitstring| (key, bitstring.as_str()))
            })
            .collect();
        let memo_key = |(key, bitstring): (LabelKey, &str)| (key, MemoKey::from(bitstring));
        let lookup = values_of(unique, self.cache.as_ref(), memo_key, |missing| {
            self.call(missing)
        })?;
        // Count-weighted mean per sample, GIL released.
        Ok(counts
            .par_iter()
            .zip(labels)
            .map(|(sample, &label)| {
                let key = label.key();
                weighted_mean(
                    sorted_outcomes(sample)
                        .into_iter()
                        .map(|(bitstring, n)| (lookup[&(key, bitstring)], n)),
                )
            })
            .collect())
    }

    fn score_packed(
        &self,
        counts: &[PackedCounts],
        labels: &[Label],
    ) -> Result<Vec<f64>, EvaluationError> {
        let unique: HashSet<(LabelKey, PackedKey)> = counts
            .iter()
            .zip(labels)
            .flat_map(|(sample, label)| {
                let key = label.key();
                sample.outcomes().map(move |(outcome, _)| (key, outcome))
            })
            .collect();
        let memo_key = |(key, outcome): (LabelKey, PackedKey)| (key, MemoKey::from(outcome));
        let lookup = values_of(unique, self.cache.as_ref(), memo_key, |missing| {
            // Written out before attaching, so the GIL is held for the calls only.
            let pairs: Vec<(LabelKey, String)> = missing
                .iter()
                .map(|&(key, outcome)| (key, outcome.to_string()))
                .collect();
            self.call(&pairs)
        })?;
        Ok(counts
            .par_iter()
            .zip(labels)
            .map(|(sample, &label)| {
                let key = label.key();
                weighted_mean(
                    sample
                        .outcomes()
                        .map(|(outcome, n)| (lookup[&(key, outcome)], n)),
                )
            })
            .collect())
    }
}

/// Per-sample score `g(counts, label) -> float` (`polypus.SampleCost`), where
/// `counts` is the sample's whole distribution as a `dict` with sorted keys. One
/// call per `(candidate, sample)`, one GIL section per batch. It needs the whole
/// distribution as bitstrings, so integer keys are converted.
pub struct PySampleCost {
    cost_fn: Py<PyAny>,
}

impl PySampleCost {
    /// Wrap `cost_fn`, called as `cost_fn(counts, label) -> float`.
    pub fn new(cost_fn: Py<PyAny>) -> Self {
        Self { cost_fn }
    }
}

impl SupervisedObjective for PySampleCost {
    fn score_batch(
        &self,
        counts: &[Counts],
        labels: &[Label],
    ) -> Result<Vec<f64>, EvaluationError> {
        // Runs while the run is detached: attach fallibly (docs/ENGINEERING.md §9).
        attach_or(
            || Err(InterpreterUnavailable.into()),
            |py| {
                let g = self.cost_fn.bind(py);
                counts
                    .iter()
                    .zip(labels)
                    .map(|(sample_counts, &label)| {
                        let dict = PyDict::new(py);
                        for (bitstring, n) in sorted_outcomes(sample_counts) {
                            dict.set_item(bitstring, n)?;
                        }
                        g.call1((dict, label.to_object(py)?))?.extract::<f64>()
                    })
                    .collect::<PyResult<Vec<f64>>>()
                    .map_err(|e| EvaluationError::Python(e.into()))
            },
        )
    }
}

/// These need an interpreter but no Qiskit: the callbacks are small Python
/// functions that record how they were called.
#[cfg(test)]
mod tests {
    use super::*;
    use pyo3::types::PyModule;
    use std::ffi::CString;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Compiled once per test under a unique module name: `from_code` registers it
    /// in `sys.modules`, and parallel tests must not share one `calls` list.
    const RECORDERS: &std::ffi::CStr = cr#"
calls = []


def per_shot(bitstring, label):
    calls.append((bitstring, label, type(label).__name__))
    # Distinct per (label, bitstring) and not dyadic, so a wrong pairing shows.
    return int(bitstring, 2) + 10 * label + 0.1


def correct(bitstring, label):
    calls.append((bitstring, label, type(label).__name__))
    return 1.0 if int(bitstring, 2) == label else 0.0


def whole_sample(counts, label):
    calls.append((list(counts.items()), label, type(label).__name__))
    return sum(n for b, n in counts.items() if int(b, 2) == label) / sum(counts.values())


def raises(*_args):
    raise ValueError("user objective blew up")
"#;

    fn recorders(py: Python<'_>) -> Bound<'_, PyModule> {
        static SEQ: AtomicUsize = AtomicUsize::new(0);
        let name = format!(
            "supervised_recorders_{}",
            SEQ.fetch_add(1, Ordering::Relaxed)
        );
        let file = CString::new(format!("{name}.py")).expect("no interior NUL");
        let module = CString::new(name).expect("no interior NUL");
        PyModule::from_code(py, RECORDERS, file.as_c_str(), module.as_c_str())
            .expect("the recorder module compiles")
    }

    fn callback(module: &Bound<'_, PyModule>, name: &str) -> Py<PyAny> {
        module.getattr(name).expect("the recorder exists").unbind()
    }

    /// One recorded call: `(bitstring or sorted counts items, label, label type name)`.
    type Call<T> = (T, f64, String);

    /// Every recorded call, in order.
    fn calls<'py, T: FromPyObjectOwned<'py>>(module: &Bound<'py, PyModule>) -> Vec<Call<T>> {
        module
            .getattr("calls")
            .expect("the recorder list exists")
            .extract()
            .expect("the calls are (arg, label, type) tuples")
    }

    fn counts(entries: &[(&str, u64)]) -> Counts {
        entries.iter().map(|&(b, n)| (b.to_string(), n)).collect()
    }

    /// Count-weighted mean summed in sorted-bitstring order, as `PyLabelledCost`
    /// computes it.
    fn sorted_weighted_mean(entries: &[(&str, u64)], f: impl Fn(&str) -> f64) -> f64 {
        let mut sorted = entries.to_vec();
        sorted.sort_unstable_by(|a, b| a.0.cmp(b.0));
        let shots: u64 = sorted.iter().map(|&(_, n)| n).sum();
        sorted.iter().map(|&(b, n)| f(b) * n as f64).sum::<f64>() / shots as f64
    }

    #[test]
    fn labelled_cost_calls_python_once_per_unique_label_and_bitstring() {
        pyo3::Python::initialize();
        Python::attach(|py| {
            let module = recorders(py);
            let cost = PyLabelledCost::new(callback(&module, "per_shot"), false);
            let batch = [
                counts(&[("00", 3), ("01", 5)]),
                counts(&[("01", 2), ("11", 7)]),
                counts(&[("00", 1), ("11", 4)]),
                counts(&[("00", 6), ("01", 6)]),
            ];
            let labels = [
                Label::Class(0),
                Label::Class(1),
                Label::Class(0),
                Label::Class(1),
            ];

            let scores = py
                .detach(|| cost.score_batch(&batch, &labels))
                .expect("a healthy batch scores");

            // Two labels times three bitstrings: six calls, not one per occurrence.
            let recorded: Vec<Call<String>> = calls(&module);
            assert_eq!(
                recorded.len(),
                6,
                "one call per unique (label, bitstring): {recorded:?}"
            );
            // Ordered by label, then bitstring.
            let order: Vec<(String, f64)> =
                recorded.iter().map(|(b, l, _)| (b.clone(), *l)).collect();
            assert_eq!(
                order,
                [
                    ("00", 0.0),
                    ("01", 0.0),
                    ("11", 0.0),
                    ("00", 1.0),
                    ("01", 1.0),
                    ("11", 1.0)
                ]
                .map(|(b, l)| (b.to_string(), l))
            );

            let per_shot = |label: i64| {
                move |b: &str| i64::from_str_radix(b, 2).unwrap() as f64 + 10.0 * label as f64 + 0.1
            };
            let expected = [
                sorted_weighted_mean(&[("00", 3), ("01", 5)], per_shot(0)),
                sorted_weighted_mean(&[("01", 2), ("11", 7)], per_shot(1)),
                sorted_weighted_mean(&[("00", 1), ("11", 4)], per_shot(0)),
                sorted_weighted_mean(&[("00", 6), ("01", 6)], per_shot(1)),
            ];
            assert_eq!(
                scores, expected,
                "each sample is averaged against its own label"
            );
        });
    }

    #[test]
    fn labelled_cost_hands_python_int_classes_and_float_targets() {
        pyo3::Python::initialize();
        Python::attach(|py| {
            let module = recorders(py);
            let cost = PyLabelledCost::new(callback(&module, "per_shot"), false);
            let batch = [counts(&[("1", 4)]), counts(&[("1", 4)])];

            cost.score_batch(&batch, &[Label::Class(-1), Label::Real(2.5)])
                .expect("both label kinds score");

            let mut types: Vec<(f64, String)> = calls::<String>(&module)
                .into_iter()
                .map(|(_, label, ty)| (label, ty))
                .collect();
            types.sort_by(|a, b| a.0.total_cmp(&b.0));
            assert_eq!(
                types,
                [(-1.0, "int".to_string()), (2.5, "float".to_string())],
                "a Class label is a Python int and a Real label a Python float"
            );
        });
    }

    #[test]
    fn cached_labelled_cost_reuses_pairs_seen_in_earlier_batches() {
        pyo3::Python::initialize();
        Python::attach(|py| {
            let module = recorders(py);
            let cost = PyLabelledCost::new(callback(&module, "correct"), true);
            let labels = [Label::Class(0), Label::Class(1)];
            let first = [counts(&[("0", 5), ("1", 3)]), counts(&[("0", 2), ("1", 6)])];

            let a = cost
                .score_batch(&first, &labels)
                .expect("first batch scores");
            assert_eq!(
                calls::<String>(&module).len(),
                4,
                "(0|1) x (0|1): four new pairs"
            );

            // A later generation over the same pairs makes no call…
            let b = cost
                .score_batch(&first, &labels)
                .expect("second batch scores");
            assert_eq!(
                calls::<String>(&module).len(),
                4,
                "every pair came from the memo"
            );
            assert_eq!(a, b, "a memoised value is the value first computed");
            assert_eq!(a, vec![5.0 / 8.0, 6.0 / 8.0]);

            // …and only a new pair reaches Python.
            cost.score_batch(&[counts(&[("0", 1)])], &[Label::Class(7)])
                .expect("a new label scores");
            assert_eq!(calls::<String>(&module).len(), 5, "only (7, '0') is new");
        });
    }

    #[test]
    fn labelled_cost_scores_an_empty_sample_as_zero() {
        pyo3::Python::initialize();
        Python::attach(|py| {
            let module = recorders(py);
            let cost = PyLabelledCost::new(callback(&module, "per_shot"), false);
            let scores = cost
                .score_batch(&[Counts::new()], &[Label::Class(1)])
                .expect("an empty map is not an error");
            assert_eq!(scores, vec![0.0], "same contract as CostObservable");
            assert!(calls::<String>(&module).is_empty(), "nothing to evaluate");
        });
    }

    #[test]
    fn sample_cost_sees_its_whole_distribution_sorted_and_its_label() {
        pyo3::Python::initialize();
        Python::attach(|py| {
            let module = recorders(py);
            let cost = PySampleCost::new(callback(&module, "whole_sample"));
            // Inserted out of order; the dict passed to Python is still sorted.
            let batch = [
                counts(&[("11", 1), ("00", 2), ("10", 5)]),
                counts(&[("10", 3), ("01", 1)]),
            ];
            let labels = [Label::Class(2), Label::Class(1)];

            let scores = py
                .detach(|| cost.score_batch(&batch, &labels))
                .expect("a healthy batch scores");

            let recorded: Vec<Call<Vec<(String, u64)>>> = calls(&module);
            let expected_calls = vec![
                (
                    vec![
                        ("00".to_string(), 2),
                        ("10".to_string(), 5),
                        ("11".to_string(), 1),
                    ],
                    2.0,
                    "int".to_string(),
                ),
                (
                    vec![("01".to_string(), 1), ("10".to_string(), 3)],
                    1.0,
                    "int".to_string(),
                ),
            ];
            assert_eq!(
                recorded, expected_calls,
                "one call per sample, sorted counts, own label"
            );
            assert_eq!(scores, vec![5.0 / 8.0, 1.0 / 4.0]);
        });
    }

    #[test]
    fn a_raising_objective_is_carried_as_the_original_python_exception() {
        pyo3::Python::initialize();
        Python::attach(|py| {
            let module = recorders(py);
            let batch = [counts(&[("0", 1)])];
            let labels = [Label::Class(0)];
            let objectives: [Box<dyn SupervisedObjective>; 2] = [
                Box::new(PyLabelledCost::new(callback(&module, "raises"), false)),
                Box::new(PySampleCost::new(callback(&module, "raises"))),
            ];
            for objective in objectives {
                match objective.score_batch(&batch, &labels) {
                    Err(EvaluationError::Python(err)) => {
                        assert!(err
                            .as_py_err()
                            .is_instance_of::<pyo3::exceptions::PyValueError>(py));
                        assert!(err.to_string().contains("user objective blew up"));
                    }
                    other => panic!("expected the verbatim ValueError, got {other:?}"),
                }
            }
        });
    }

    /// Both objectives are called while the run is detached. When the
    /// interpreter cannot be attached to, they fail with `InterpreterUnavailable`
    /// boxed in `BackendError::External` and never call the user's function.
    #[test]
    fn objectives_fail_typed_without_calling_python_when_attaching_is_forbidden() {
        use polypus_infrastructure::{BackendError, InterpreterUnavailable};
        use std::sync::Arc;
        pyo3::Python::initialize();
        let (module, objectives) = Python::attach(|py| {
            let module = recorders(py);
            let objectives: [Arc<dyn SupervisedObjective>; 3] = [
                Arc::new(PyLabelledCost::new(callback(&module, "per_shot"), false)),
                Arc::new(PyLabelledCost::new(callback(&module, "per_shot"), true)),
                Arc::new(PySampleCost::new(callback(&module, "whole_sample"))),
            ];
            (module.unbind(), objectives)
        });
        for objective in objectives {
            let result = crate::test_support::run_while_attaching_is_forbidden(move || {
                objective.score_batch(&[counts(&[("01", 3), ("10", 1)])], &[Label::Class(1)])
            });
            match result {
                Err(EvaluationError::Backend(BackendError::External(boxed))) => {
                    assert!(boxed.is::<InterpreterUnavailable>(), "{boxed}")
                }
                other => {
                    panic!("expected Backend(External(InterpreterUnavailable)), got {other:?}")
                }
            }
        }
        Python::attach(|py| {
            let recorded: Vec<Call<String>> = calls(module.bind(py));
            assert!(recorded.is_empty(), "no callback may run: {recorded:?}");
        });
    }

    /// Both objectives call the user's function with the same arguments, in the
    /// same order, and give the same scores whichever form the counts have:
    /// registers of two widths, class and real labels, and a pair shared by two
    /// samples.
    #[test]
    fn both_forms_of_counts_make_the_same_calls_and_the_same_scores() {
        pyo3::Python::initialize();
        Python::attach(|py| {
            let batch = [
                counts(&[("110", 1), ("001", 2)]),
                counts(&[("1", 4), ("0", 3)]),
                counts(&[("001", 5), ("111", 1)]),
                counts(&[("01", 2), ("10", 6)]),
            ];
            let labels = [
                Label::Class(2),
                Label::Class(1),
                Label::Class(2),
                Label::Real(0.5),
            ];
            let packed: Vec<PackedCounts> = batch
                .iter()
                .map(|c| PackedCounts::from_bitstrings(c).expect("they pack"))
                .collect();

            let module = recorders(py);
            let expected = [
                sorted_weighted_mean(&[("001", 2), ("110", 1)], |b| per_shot(b, 2.0)),
                sorted_weighted_mean(&[("0", 3), ("1", 4)], |b| per_shot(b, 1.0)),
                sorted_weighted_mean(&[("001", 5), ("111", 1)], |b| per_shot(b, 2.0)),
                sorted_weighted_mean(&[("01", 2), ("10", 6)], |b| per_shot(b, 0.5)),
            ];
            for cache in [false, true] {
                let mut recorded = Vec::new();
                for packed_form in [false, true] {
                    let cost = PyLabelledCost::new(callback(&module, "per_shot"), cache);
                    let scores = if packed_form {
                        cost.score_packed(&packed, &labels)
                    } else {
                        cost.score_batch(&batch, &labels)
                    };
                    assert_eq!(scores.expect("a healthy batch"), expected);
                    let seen: Vec<Call<String>> = calls(&module);
                    module
                        .getattr("calls")
                        .and_then(|calls| calls.call_method0("clear"))
                        .expect("the list clears");
                    recorded.push(seen);
                }
                assert_eq!(recorded[0].len(), 7, "{:?}", recorded[0]);
                assert_eq!(recorded[0], recorded[1]);
                // By label, then bitstring.
                let of_class_two: Vec<&str> = recorded[1]
                    .iter()
                    .filter(|call| call.1 == 2.0)
                    .map(|call| call.0.as_str())
                    .collect();
                assert_eq!(of_class_two, ["001", "110", "111"]);
            }

            let module = recorders(py);
            let cost = PySampleCost::new(callback(&module, "whole_sample"));
            let from_text = cost.score_batch(&batch[..3], &labels[..3]).unwrap();
            let from_packed = cost.score_packed(&packed[..3], &labels[..3]).unwrap();
            assert_eq!(from_text, from_packed);
            let seen: Vec<Call<Vec<(String, u64)>>> = calls(&module);
            assert_eq!(seen.len(), 6);
            assert_eq!(seen[..3], seen[3..]);
            assert_eq!(seen[3].0, [("001".to_string(), 2), ("110".to_string(), 1)]);
        });
    }

    /// The value of the recorder's `per_shot`.
    fn per_shot(bitstring: &str, label: f64) -> f64 {
        i64::from_str_radix(bitstring, 2).unwrap() as f64 + 10.0 * label + 0.1
    }

    /// The memo is one for both forms, keeps a pair per label, and is emptied
    /// when it is full.
    #[test]
    fn the_labelled_memo_is_shared_by_both_forms_and_bounded() {
        pyo3::Python::initialize();
        Python::attach(|py| {
            let module = recorders(py);
            let cost = PyLabelledCost {
                cost_fn: callback(&module, "per_shot"),
                cache: Some(Memo::with_capacity(3)),
            };
            let made = || calls::<String>(&module).len();
            let text = [counts(&[("0", 1), ("1", 2)])];
            let packed = [PackedCounts::from_bitstrings(&text[0]).unwrap()];
            let first = cost.score_packed(&packed, &[Label::Class(0)]).unwrap();
            assert_eq!(made(), 2);
            assert_eq!(cost.score_batch(&text, &[Label::Class(0)]).unwrap(), first);
            assert_eq!(made(), 2, "the bitstrings were known as integers");
            // Another label is another pair: the second of its two finds the memo
            // full and empties it.
            cost.score_packed(&packed, &[Label::Class(1)]).unwrap();
            assert_eq!(made(), 4);
            assert_eq!(cost.cache.as_ref().unwrap().len(), 1);
            assert_eq!(
                cost.score_packed(&packed, &[Label::Class(0)]).unwrap(),
                first
            );
            assert_eq!(made(), 6, "dropped, so asked for again");
        });
    }
}

//! Python bindings for the declarative cost observables.
//!
//! [`Qubo`] and [`Ising`] wrap the pure-Rust
//! [`QuboObservable`](polypus_observable::QuboObservable) /
//! [`IsingObservable`](polypus_observable::IsingObservable). The user builds one
//! of these as *data* and passes it as `expectation_function=` to
//! [`train`](crate::bindings::train); evaluation then runs natively (rayon, no
//! GIL) instead of through a per-bitstring Python callback.
//!
//! Both hold an `Arc<...>` so the entry point can hand a cheap, GIL-free clone to
//! the oracle. Construction validation surfaces as `ValueError` before any
//! optimizer or QPU work starts.

use std::sync::Arc;

use polypus_observable::{IsingObservable, QuboObservable};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use super::extract::{builder_integer, real_arg, UnsignedArg};

/// `num_vars` or an index as Python passes it: read the way the binding reads
/// every integer (contract C-11, **Builder integers**), a `bool` or another
/// type being a `TypeError` as the arguments are read.
type Index = UnsignedArg<usize>;

/// `num_vars` within a `usize`, or a plain `ValueError` naming it and the
/// value, as the observables' other checks raise.
fn num_vars(value: &Index) -> PyResult<usize> {
    builder_integer("num_vars", value, usize::MAX)
}

/// The `(index, coefficient)` entries of `name` (`linear`, `fields`), each
/// index within a `usize` or a plain `ValueError` naming it by its position
/// (`linear[0][0]`).
fn single_terms(name: &str, terms: Option<Vec<(Index, f64)>>) -> PyResult<Vec<(usize, f64)>> {
    terms
        .unwrap_or_default()
        .iter()
        .enumerate()
        .map(|(position, (i, coefficient))| {
            let i = builder_integer(&format!("{name}[{position}][0]"), i, usize::MAX)?;
            Ok((i, *coefficient))
        })
        .collect()
}

/// The `(i, j, weight)` entries of `name` (`quadratic`, `couplings`), each
/// index within a `usize` or a plain `ValueError` naming it by its position
/// (`quadratic[2][1]`).
fn pair_terms(
    name: &str,
    terms: Option<Vec<(Index, Index, f64)>>,
) -> PyResult<Vec<(usize, usize, f64)>> {
    terms
        .unwrap_or_default()
        .iter()
        .enumerate()
        .map(|(position, (i, j, weight))| {
            let i = builder_integer(&format!("{name}[{position}][0]"), i, usize::MAX)?;
            let j = builder_integer(&format!("{name}[{position}][1]"), j, usize::MAX)?;
            Ok((i, j, *weight))
        })
        .collect()
}

/// A QUBO cost `f(x) = Σ_i linear[i]·x_i + Σ_(i,j) w·x_i·x_j + constant`, times
/// `scale`, over bits `x_i ∈ {0, 1}`.
///
/// Optimizers **maximise** fitness — pass `scale=-1.0` for a minimisation
/// problem. Bit ordering matches the simulator/Qiskit read-out (MSB left; the
/// right-most bit is variable 0).
///
/// Raises `ValueError` at construction when `num_vars` is not between 1 and
/// the largest `usize`, an index is out of range (a negative one, or one
/// larger than a `usize` holds, is named by its position, `linear[0][0]`), a
/// quadratic term names one variable twice (fold `(i, i)` into `linear`, since
/// `x_i² = x_i`), a coefficient, `constant` or `scale` is not
/// finite, or `(|constant| + Σ|linear| + Σ|quadratic|)·|scale|` exceeds
/// `sys.float_info.max / 2**65` (about 4.9e288). That bound keeps every value
/// and every count-weighted mean finite. The sums run over the entries as
/// given, before repeated ones accumulate. A complex coefficient, `constant`
/// or `scale`, Python's or NumPy's, whatever its imaginary part, raises
/// `TypeError` naming its position (`linear[i][1]`, `quadratic[i][2]`,
/// `matrix[r][c]`). During `train`, counts of one candidate that add up to
/// more than `2**64 - 1` raise `polypus.EvaluationError`. A `bool` as
/// `num_vars` or an index raises `TypeError` (contract C-11, **Builder
/// integers**).
#[pyclass(module = "polypus", name = "Qubo", frozen)]
pub struct Qubo {
    pub(crate) inner: Arc<QuboObservable>,
}

#[pymethods]
impl Qubo {
    /// Build from sparse coefficients.
    ///
    /// `linear`: list of `(index, coefficient)`. `quadratic`: list of
    /// `(i, j, weight)` with `i != j`; repeated entries accumulate. The errors
    /// are in the class docstring, which Python shows (PyO3 does not expose
    /// this one, issue #641).
    #[new]
    #[pyo3(signature = (num_vars, linear=None, quadratic=None, constant=0.0, scale=1.0))]
    fn new(
        num_vars: Index,
        #[pyo3(from_py_with = real_arg::linear)] linear: Option<Vec<(Index, f64)>>,
        #[pyo3(from_py_with = real_arg::quadratic)] quadratic: Option<Vec<(Index, Index, f64)>>,
        #[pyo3(from_py_with = real_arg::constant)] constant: f64,
        #[pyo3(from_py_with = real_arg::scale)] scale: f64,
    ) -> PyResult<Self> {
        let num_vars = self::num_vars(&num_vars)?;
        let linear = single_terms("linear", linear)?;
        let quadratic = pair_terms("quadratic", quadratic)?;
        let inner = QuboObservable::new(num_vars, linear, quadratic, constant, scale)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    /// Build from a dense square matrix `Q`, evaluating `f(x) = xᵀ·Q·x`.
    ///
    /// Raises `ValueError` when `matrix` is empty or not square, an entry or
    /// `scale` is not finite, or the coefficients it folds into (`Q_ii`
    /// linear, `Q_ij + Q_ji` quadratic) exceed the bound of the constructor.
    #[staticmethod]
    #[pyo3(signature = (matrix, scale=1.0))]
    fn from_matrix(
        #[pyo3(from_py_with = real_arg::matrix)] matrix: Vec<Vec<f64>>,
        #[pyo3(from_py_with = real_arg::scale)] scale: f64,
    ) -> PyResult<Self> {
        let inner = QuboObservable::from_matrix(&matrix, scale)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    /// Number of variables the observable is defined over.
    #[getter]
    fn num_vars(&self) -> usize {
        self.inner.num_vars()
    }

    fn __repr__(&self) -> String {
        format!("Qubo(num_vars={})", self.inner.num_vars())
    }
}

/// An Ising cost `f(s) = Σ_i fields[i]·z_i + Σ_(i,j) J·z_i·z_j + constant`, times
/// `scale`, over spins `z_i = 1 - 2·x_i ∈ {+1, -1}` (bit `0 → +1`, `1 → -1`).
///
/// Same sign convention and bit ordering as `Qubo`. A coupling `(i, i)` is
/// allowed and adds `J` to the constant, since `z_i² = 1`.
///
/// The cost is expanded into a QUBO at construction (`h·z_i = h - 2h·x_i`,
/// `J·z_i·z_j = J - 2J·x_i - 2J·x_j + 4J·x_i·x_j`), and the bound of `Qubo`
/// applies to that QUBO: each field `h` adds up to `3·|h|` to its
/// `Σ|c|·|scale|`, and each coupling `J` up to `9·|J|`. Raises `ValueError`
/// at construction when `num_vars` is not between 1 and the largest `usize`, an
/// index is out of range (a negative one, or one larger than a `usize` holds,
/// is named by its position, `fields[0][0]`), a field, coupling, `constant`
/// or `scale` is not finite, an expanded coefficient overflows (`-2h`, `-2J`,
/// `4J`, or the constant once the fields and couplings are folded into it),
/// or the expanded QUBO's `Σ|c|·|scale|` exceeds `sys.float_info.max / 2**65`
/// (about 4.9e288). A complex field, coupling, `constant` or `scale`,
/// Python's or NumPy's, whatever its imaginary part, raises `TypeError`
/// naming its position (`fields[i][1]`, `couplings[i][2]`). During `train`,
/// counts of one candidate that add up to more than `2**64 - 1` raise
/// `polypus.EvaluationError`. A `bool` as `num_vars` or an index raises
/// `TypeError` (contract C-11, **Builder integers**).
#[pyclass(module = "polypus", name = "Ising", frozen)]
pub struct Ising {
    pub(crate) inner: Arc<IsingObservable>,
}

#[pymethods]
impl Ising {
    /// Build from sparse fields and couplings.
    ///
    /// `fields`: list of `(index, h)`. `couplings`: list of `(i, j, J)`. The
    /// errors are in the class docstring, which Python shows (PyO3 does not
    /// expose this one, issue #641).
    #[new]
    #[pyo3(signature = (num_vars, fields=None, couplings=None, constant=0.0, scale=1.0))]
    fn new(
        num_vars: Index,
        #[pyo3(from_py_with = real_arg::fields)] fields: Option<Vec<(Index, f64)>>,
        #[pyo3(from_py_with = real_arg::couplings)] couplings: Option<Vec<(Index, Index, f64)>>,
        #[pyo3(from_py_with = real_arg::constant)] constant: f64,
        #[pyo3(from_py_with = real_arg::scale)] scale: f64,
    ) -> PyResult<Self> {
        let num_vars = self::num_vars(&num_vars)?;
        let fields = single_terms("fields", fields)?;
        let couplings = pair_terms("couplings", couplings)?;
        let inner = IsingObservable::new(num_vars, fields, couplings, constant, scale)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    /// Number of variables the observable is defined over.
    #[getter]
    fn num_vars(&self) -> usize {
        self.inner.num_vars()
    }

    fn __repr__(&self) -> String {
        format!("Ising(num_vars={})", self.inner.num_vars())
    }
}

/// Opt-in wrapper that enables **cross-generation** memoisation of a Python cost
/// callable.
///
/// Passing `expectation_function=polypus.CachedCost(fn)` keeps each distinct
/// bitstring's value across the *whole* optimization, not just within its
/// batch — worth it when the population concentrates on a shrinking set of
/// bitstrings near convergence, driving the number of Python calls per
/// generation toward zero. A bare callable (`expectation_function=fn`) still
/// deduplicates within each batch but re-evaluates across generations.
///
/// Soundness: `fn` **must be pure** — a given bitstring must always map to the
/// same value, since a cached value is reused in later generations. The memo
/// holds at most `2**20` (1,048,576) values: when it is full it is emptied and
/// filled again, so in a run that measures more distinct bitstrings than that,
/// `fn` may be called again for one it has already seen.
///
/// With `qml.train(..., y_train=...)`, `fn` takes `(bitstring, label)` and the
/// memo is keyed by both, so the limit counts `(bitstring, label)` pairs.
#[pyclass(module = "polypus", name = "CachedCost", frozen)]
pub struct CachedCost {
    pub(crate) cost_fn: Py<PyAny>,
}

#[pymethods]
impl CachedCost {
    /// Wrap a `bitstring -> float` callable (`(bitstring, label) -> float` for
    /// supervised `qml.train`). Raises `TypeError` if not callable.
    #[new]
    fn new(cost_fn: Bound<'_, PyAny>) -> PyResult<Self> {
        if !cost_fn.is_callable() {
            return Err(pyo3::exceptions::PyTypeError::new_err(
                "CachedCost expects a callable (bitstring -> float)",
            ));
        }
        Ok(Self {
            cost_fn: cost_fn.unbind(),
        })
    }

    fn __repr__(&self) -> String {
        "CachedCost(<callable>)".to_string()
    }
}

/// A per-sample score for `qml.train(..., y_train=...)`: `fn(counts, label) ->
/// float` sees a sample's whole distribution (a `dict[str, int]` with sorted keys),
/// so non-linear losses such as a log-likelihood can be expressed. Scores are
/// maximised and must be finite. Requires `y_train`.
#[pyclass(module = "polypus", name = "SampleCost", frozen)]
pub struct SampleCost {
    pub(crate) cost_fn: Py<PyAny>,
}

#[pymethods]
impl SampleCost {
    /// Wrap a `(counts, label) -> float` callable. Raises `TypeError` if not
    /// callable.
    #[new]
    fn new(cost_fn: Bound<'_, PyAny>) -> PyResult<Self> {
        if !cost_fn.is_callable() {
            return Err(pyo3::exceptions::PyTypeError::new_err(
                "SampleCost expects a callable ((counts, label) -> float)",
            ));
        }
        Ok(Self {
            cost_fn: cost_fn.unbind(),
        })
    }

    fn __repr__(&self) -> String {
        "SampleCost(<callable>)".to_string()
    }
}

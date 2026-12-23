//! The circuit, cost and label arguments of the entry points, read into
//! their pyo3-free forms.

use std::sync::Arc;

use pyo3::exceptions::{PyAttributeError, PyOverflowError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyModule};

use super::circuit::Circuit;
use super::observable::{CachedCost, Ising, Qubo, SampleCost};
use crate::evaluation::{
    CircuitSource, CostObservable, Label, PyCallbackObservable, PyLabelledCost, PySampleCost,
    SupervisedObjective,
};
use crate::infrastructure::BoundCircuit;

/// Interpret the `qc` argument of an entry point as a parameterised circuit
/// template. A `polypus.Circuit` becomes [`CircuitSource::Native`] (binding
/// will run GIL-free); any other object is assumed to be a Qiskit
/// `QuantumCircuit`, preserving the original behaviour.
pub(super) fn extract_circuit_source(qc: &Bound<'_, PyAny>) -> PyResult<CircuitSource> {
    if let Ok(native) = qc.extract::<PyRef<'_, Circuit>>() {
        Ok(CircuitSource::Native(native.native()?.clone()))
    } else {
        Ok(CircuitSource::Qiskit(qc.clone().unbind()))
    }
}

/// The free parameters of `train`'s `qc`, which `source` was read from: a
/// `polypus.Circuit` counts its own, a Qiskit circuit is `len(qc.parameters)`.
/// Anything without `parameters` is neither, a `TypeError`; an error reading
/// them propagates as itself.
pub(super) fn circuit_parameter_count(
    qc: &Bound<'_, PyAny>,
    source: &CircuitSource,
) -> PyResult<usize> {
    if let Some(count) = source.num_params() {
        return Ok(count);
    }
    match qc.getattr("parameters") {
        Ok(parameters) => parameters.len(),
        Err(err) if err.is_instance_of::<PyAttributeError>(qc.py()) => {
            Err(PyTypeError::new_err(format!(
                "qc must be a polypus.Circuit or a Qiskit QuantumCircuit, got {}",
                qc.get_type().name()?
            )))
        }
        Err(err) => Err(err),
    }
}

/// Start of the `ValueError` message for a circuit with free parameters, the
/// same for a `polypus.Circuit` and a Qiskit `QuantumCircuit`.
const UNBOUND_PARAMETERS: &str = "circuit has unbound parameters and cannot be executed directly";

/// Interpret the `qc` argument of `run_quantum_circuit` as a fully bound,
/// executable circuit:
/// - `polypus.Circuit` → native circuit (must have no free parameters),
/// - `str` → raw OpenQASM 2.0 program,
/// - anything else → Qiskit `QuantumCircuit` (must have no free parameters:
///   no backend binds them, and Aer would fail with its own error, issue #308).
pub(super) fn extract_bound_circuit(qc: &Bound<'_, PyAny>) -> PyResult<BoundCircuit> {
    if let Ok(native) = qc.extract::<PyRef<'_, Circuit>>() {
        let concrete = native.native()?.assign_parameters(&[]).map_err(|e| {
            crate::exceptions::configuration_error(format!(
                "{UNBOUND_PARAMETERS}: {e}. \
                 Bind values first via to_qasm2(params) or use polypus.train"
            ))
        })?;
        return Ok(BoundCircuit::Native(concrete));
    }
    if let Ok(qasm) = qc.extract::<String>() {
        return Ok(BoundCircuit::Qasm2(qasm));
    }
    let free = free_parameter_names(qc)?;
    if !free.is_empty() {
        return Err(crate::exceptions::configuration_error(format!(
            "{UNBOUND_PARAMETERS}: {}. \
             Bind values first via QuantumCircuit.assign_parameters or use polypus.train",
            free.join(", ")
        )));
    }
    // Anything else is a Qiskit `QuantumCircuit`: carry it opaquely through the
    // pyo3-free `BoundCircuit` enum via its `Foreign` escape hatch, so the Aer/CUNQA
    // backends still receive the native Qiskit object unchanged.
    Ok(crate::infrastructure::QiskitCircuit::into_bound(
        qc.clone().unbind(),
    ))
}

/// The names of the free parameters of a Qiskit `QuantumCircuit` (its
/// `parameters`), in Qiskit's order. An object without that attribute has none.
fn free_parameter_names(qc: &Bound<'_, PyAny>) -> PyResult<Vec<String>> {
    let Ok(parameters) = qc.getattr(pyo3::intern!(qc.py(), "parameters")) else {
        return Ok(Vec::new());
    };
    parameters
        .try_iter()?
        .map(|parameter| Ok(parameter?.str()?.to_string()))
        .collect()
}

/// Interpret the `expectation_function` argument as a cost observable.
///
/// A `polypus.Qubo` / `polypus.Ising` becomes the corresponding native,
/// GIL-free evaluator; any other **callable** becomes a [`PyCallbackObservable`]
/// (the cost function is invoked once per unique bitstring per batch, then
/// aggregation runs in Rust). This is the dispatch mirror of
/// [`extract_circuit_source`], so the existing `expectation_function=<callable>`
/// API keeps working unchanged while native observables opt into the fast path.
pub(super) fn extract_cost_observable(obj: &Bound<'_, PyAny>) -> PyResult<Arc<dyn CostObservable>> {
    if let Ok(q) = obj.extract::<PyRef<'_, Qubo>>() {
        // Clone into the concrete Arc first, then coerce to the trait object
        // (`Arc::clone`'s generic is pinned by its `&Arc<T>` argument).
        let concrete = Arc::clone(&q.inner);
        let obs: Arc<dyn CostObservable> = concrete;
        return Ok(obs);
    }
    if let Ok(i) = obj.extract::<PyRef<'_, Ising>>() {
        let concrete = Arc::clone(&i.inner);
        let obs: Arc<dyn CostObservable> = concrete;
        return Ok(obs);
    }
    // A callable wrapped in polypus.CachedCost keeps a cross-generation memo;
    // a bare callable deduplicates only within each batch.
    if let Ok(cached) = obj.extract::<PyRef<'_, CachedCost>>() {
        let obs: Arc<dyn CostObservable> = Arc::new(PyCallbackObservable::new(
            cached.cost_fn.clone_ref(obj.py()),
            true,
        ));
        return Ok(obs);
    }
    if obj.is_callable() {
        let obs: Arc<dyn CostObservable> =
            Arc::new(PyCallbackObservable::new(obj.clone().unbind(), false));
        return Ok(obs);
    }
    // Not callable either; this only gives a better message than the one below.
    if obj.extract::<PyRef<'_, SampleCost>>().is_ok() {
        return Err(pyo3::exceptions::PyTypeError::new_err(
            "polypus.SampleCost scores each training sample against its label, so it needs \
             labels: use it with polypus.qml.train(..., y_train=...). Without labels, pass a \
             callable (bitstring -> float)",
        ));
    }
    Err(pyo3::exceptions::PyTypeError::new_err(
        "expectation_function must be a callable (bitstring -> float), a \
         polypus.CachedCost(callable), or a polypus.Qubo / polypus.Ising observable",
    ))
}

/// Interpret `qml.train`'s `expectation_function` when `y_train` is given: a
/// callable is a per-shot `f(bitstring, label)` ([`PyLabelledCost`]),
/// `polypus.CachedCost(f)` the same with a memo, and `polypus.SampleCost(g)` a
/// per-sample `g(counts, label)` ([`PySampleCost`]). A `Qubo`/`Ising` cannot read
/// labels, so it is a `TypeError` rather than silently training without them.
pub(super) fn extract_supervised_objective(
    obj: &Bound<'_, PyAny>,
) -> PyResult<Arc<dyn SupervisedObjective>> {
    if let Ok(sample) = obj.extract::<PyRef<'_, SampleCost>>() {
        let objective: Arc<dyn SupervisedObjective> =
            Arc::new(PySampleCost::new(sample.cost_fn.clone_ref(obj.py())));
        return Ok(objective);
    }
    if let Ok(cached) = obj.extract::<PyRef<'_, CachedCost>>() {
        let objective: Arc<dyn SupervisedObjective> = Arc::new(PyLabelledCost::new(
            cached.cost_fn.clone_ref(obj.py()),
            true,
        ));
        return Ok(objective);
    }
    if obj.extract::<PyRef<'_, Qubo>>().is_ok() || obj.extract::<PyRef<'_, Ising>>().is_ok() {
        return Err(pyo3::exceptions::PyTypeError::new_err(
            "a polypus.Qubo / polypus.Ising observable cannot read labels; with y_train, \
             expectation_function must be a callable (bitstring, label) -> float, a \
             polypus.CachedCost(callable) or a polypus.SampleCost(callable)",
        ));
    }
    if obj.is_callable() {
        let objective: Arc<dyn SupervisedObjective> =
            Arc::new(PyLabelledCost::new(obj.clone().unbind(), false));
        return Ok(objective);
    }
    Err(pyo3::exceptions::PyTypeError::new_err(
        "with y_train, expectation_function must be a callable (bitstring, label) -> float, \
         a polypus.CachedCost(callable) or a polypus.SampleCost((counts, label) -> float)",
    ))
}

/// Reads real numbers from Python as PyO3's `f64` extraction does (through
/// `float()`), except that a complex number is refused first, by its type,
/// whatever its imaginary part: Python's `complex`, anything with a NumPy
/// `dtype` of kind `c` (the scalars `complex64`, `complex128` and
/// `clongdouble`, and a 0-d array), or else one of `numbers.Complex` that is
/// not `numbers.Real`; and a 0-d NumPy object array holding any of these.
/// NumPy's complex scalars (and a `clongdouble` 0-d array, or an object one
/// holding a NumPy complex scalar) answer `float()` by dropping their
/// imaginary part with a `ComplexWarning`, so without this a complex value in
/// a NumPy array was taken cut while the same value in a list was a
/// `TypeError` (#602). The refusal is a `TypeError` naming the value's
/// position; a `bool`, Python's or NumPy's, is not complex and reads as 0
/// or 1. Shared by every native QML reader of `x`, `y` and the cotangent, by
/// [`extract_labels`], by `qml.train`/`qml.predict`'s feature rows and by a
/// gate angle ([`AngleArg`](super::circuit::AngleArg)), which call
/// [`refuse_complex`](Self::refuse_complex) alone and hand the values on as
/// they are, and, through [`ReadReal`] and the readers of [`real_arg`], by
/// the other real arguments and settable real attributes of the binding that
/// #637 lists (the operands of `Param`/`ParamExpr` arithmetic, read by
/// `Operand`, are not among them).
pub(super) struct RealReader<'py> {
    py: Python<'py>,
    /// `numbers.Complex` and `numbers.Real`, looked up the first time a value
    /// needs them: a float, an int, a `complex` or a NumPy value never does,
    /// so a reader that meets only those (a gate angle, most often) imports
    /// nothing.
    abcs: std::cell::OnceCell<(Bound<'py, PyAny>, Bound<'py, PyAny>)>,
}

impl<'py> RealReader<'py> {
    /// A reader. It looks nothing up yet, so it cannot fail today; the
    /// `PyResult` keeps its callers' `?` should it ever need to.
    pub(super) fn new(py: Python<'py>) -> PyResult<Self> {
        Ok(Self {
            py,
            abcs: std::cell::OnceCell::new(),
        })
    }

    /// `numbers.Complex` and `numbers.Real`, imported on the first call.
    fn abcs(&self) -> PyResult<&(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
        if let Some(abcs) = self.abcs.get() {
            return Ok(abcs);
        }
        let numbers = self.py.import("numbers")?;
        let abcs = (numbers.getattr("Complex")?, numbers.getattr("Real")?);
        Ok(self.abcs.get_or_init(|| abcs))
    }

    /// The `TypeError` naming `at` (as `x[0][1]`) when `value` is a complex
    /// number, before anything calls its `float()`.
    pub(super) fn refuse_complex(
        &self,
        value: &Bound<'py, PyAny>,
        at: impl FnOnce() -> String,
    ) -> PyResult<()> {
        use pyo3::exceptions::PyTypeError;

        if !self.is_complex(value, true)? {
            return Ok(());
        }
        // For the message only, so an unprintable value is not itself an error.
        let shown = value
            .repr()
            .map_or_else(|_| "a value".to_string(), |repr| repr.to_string());
        Err(PyTypeError::new_err(format!(
            "{} is {shown}, a complex number; it must be a real number (the imaginary part \
             is never dropped, even when it is zero)",
            at()
        )))
    }

    /// Whether `value` is a complex number, by its type. With `look_inside`, a
    /// 0-d NumPy object array is decided by the value it holds, since its
    /// `float()` is that value's: a NumPy complex scalar held in one would be
    /// cut. One level only: `numpy.array` unwraps a 0-d array it is given, so
    /// only an array filled by hand holds another, and one can hold itself.
    fn is_complex(&self, value: &Bound<'py, PyAny>, look_inside: bool) -> PyResult<bool> {
        use pyo3::types::{PyComplex, PyFloat, PyInt};

        // The common cases skip the ABCs: a float (`numpy.float64` is one), an
        // int or a bool; Python's `complex` (`numpy.complex128` is one).
        if value.is_instance_of::<PyFloat>() || value.is_instance_of::<PyInt>() {
            return Ok(false);
        }
        if value.is_instance_of::<PyComplex>() {
            return Ok(true);
        }
        match numpy_dtype_kind(value).as_deref() {
            Some("O") if look_inside && numpy_ndim(value) == Some(0) => {
                match value.call_method0("item") {
                    Ok(held) => self.is_complex(&held, false),
                    // Left to its `float()`, which reports it as before.
                    Err(_) => Ok(false),
                }
            }
            // A NumPy scalar or array: its dtype decides. A 0-d array is not
            // registered with `numbers.Complex`, so the ABCs would miss it.
            Some(kind) => Ok(kind == "c"),
            None => {
                let (complex, real) = self.abcs()?;
                Ok(value.is_instance(complex)? && !value.is_instance(real)?)
            }
        }
    }

    /// The flat sequence `values`, its `i`-th value named `name[i]`: the
    /// sequence read as PyO3 reads a `Vec<f64>` (a `str` or a non-sequence is
    /// its `TypeError`), then each value refused if complex, else read as an
    /// `f64`. `pyo3_err` maps PyO3's own errors (the sequence's and
    /// `float()`'s), never the refusal of a complex value. One value object at
    /// a time is converted, the sequence's items held only for this sequence.
    /// A NumPy array of a real or boolean dtype (kind `f`, `i`, `u` or `b`)
    /// holds no complex value, so its values skip the check: a `float32` or
    /// `int64` value would otherwise pay two ABC `isinstance` calls.
    pub(super) fn values(
        &self,
        values: &Bound<'py, PyAny>,
        name: &str,
        pyo3_err: impl Fn(PyErr) -> PyErr,
    ) -> PyResult<Vec<f64>> {
        let items: Vec<Bound<'py, PyAny>> = values.extract().map_err(&pyo3_err)?;
        let all_real = numpy_dtype_kind(values)
            .is_some_and(|kind| matches!(kind.as_str(), "f" | "i" | "u" | "b"));
        items
            .iter()
            .enumerate()
            .map(|(i, item)| {
                if !all_real {
                    self.refuse_complex(item, || format!("{name}[{i}]"))?;
                }
                item.extract::<f64>().map_err(&pyo3_err)
            })
            .collect()
    }

    /// The rows of `x`, the value in row `r`, column `c` named `name[r][c]`:
    /// `x` and each row read as PyO3 reads a `Vec<Vec<f64>>`, each row through
    /// [`values`](Self::values) in turn, so a row's value objects never outlive
    /// it. `pyo3_err` is as for `values`.
    pub(super) fn rows(
        &self,
        x: &Bound<'py, PyAny>,
        name: &str,
        pyo3_err: impl Fn(PyErr) -> PyErr,
    ) -> PyResult<Vec<Vec<f64>>> {
        let rows: Vec<Bound<'py, PyAny>> = x.extract().map_err(&pyo3_err)?;
        rows.iter()
            .enumerate()
            .map(|(r, row)| self.values(row, &format!("{name}[{r}]"), &pyo3_err))
            .collect()
    }

    /// The one real number `value`, named `name`: refused if complex, else
    /// read as PyO3 reads an `f64`, whose error (`float()`'s) is returned as
    /// it is.
    pub(super) fn value(&self, value: &Bound<'py, PyAny>, name: &str) -> PyResult<f64> {
        self.refuse_complex(value, || name.to_string())?;
        value.extract()
    }
}

/// A Rust type that a real argument or attribute of the binding is read into
/// by [`RealReader`]: what PyO3 reads into the same type, with the same
/// errors for the shape (a `str` or a non-sequence where a sequence goes, a
/// list or a tuple of another length where a tuple goes, an index that is not
/// an integer), but with each real number in it refused if complex, named
/// by its position under the argument's `name`: `name`, `name[i]`,
/// `name[i][j]`. The values are read in PyO3's order, item by item and slot by
/// slot, so of two errors the first is still the one PyO3 would raise; an
/// `Option` is `None` for Python's `None`.
pub(super) trait ReadReal<'py>: Sized {
    /// `value` as `Self`, its values named under `name`.
    fn read(reals: &RealReader<'py>, value: &Bound<'py, PyAny>, name: &str) -> PyResult<Self>;
}

impl<'py> ReadReal<'py> for f64 {
    fn read(reals: &RealReader<'py>, value: &Bound<'py, PyAny>, name: &str) -> PyResult<Self> {
        reals.value(value, name)
    }
}

impl<'py, T: ReadReal<'py>> ReadReal<'py> for Option<T> {
    fn read(reals: &RealReader<'py>, value: &Bound<'py, PyAny>, name: &str) -> PyResult<Self> {
        if value.is_none() {
            return Ok(None);
        }
        T::read(reals, value, name).map(Some)
    }
}

impl<'py> ReadReal<'py> for Vec<f64> {
    fn read(reals: &RealReader<'py>, value: &Bound<'py, PyAny>, name: &str) -> PyResult<Self> {
        reals.values(value, name, |e| e)
    }
}

impl<'py> ReadReal<'py> for Vec<Vec<f64>> {
    fn read(reals: &RealReader<'py>, value: &Bound<'py, PyAny>, name: &str) -> PyResult<Self> {
        reals.rows(value, name, |e| e)
    }
}

/// A pair such as `bounds`: a tuple of two, `name[0]` and `name[1]`.
impl<'py> ReadReal<'py> for (f64, f64) {
    fn read(reals: &RealReader<'py>, value: &Bound<'py, PyAny>, name: &str) -> PyResult<Self> {
        let (first, second): (Bound<'py, PyAny>, Bound<'py, PyAny>) = value.extract()?;
        Ok((
            reals.value(&first, &format!("{name}[0]"))?,
            reals.value(&second, &format!("{name}[1]"))?,
        ))
    }
}

/// A sequence of pairs such as `Dataset.scale_features_with`'s `ranges`,
/// `name[i][0]` and `name[i][1]`.
impl<'py> ReadReal<'py> for Vec<(f64, f64)> {
    fn read(reals: &RealReader<'py>, value: &Bound<'py, PyAny>, name: &str) -> PyResult<Self> {
        let items: Vec<Bound<'py, PyAny>> = value.extract()?;
        items
            .iter()
            .enumerate()
            .map(|(i, item)| <(f64, f64)>::read(reals, item, &format!("{name}[{i}]")))
            .collect()
    }
}

/// A tuple with one real slot, `SLOT`, among values of other types: read as
/// PyO3 reads it (a tuple of its length, its slots in order) with that slot
/// as the object it is, which [`with_real`](Self::with_real) then reads.
pub(super) trait RealSlot<'py>: Sized {
    /// The tuple with its real slot as an object.
    type Raw: for<'a> FromPyObject<'a, 'py, Error = PyErr>;
    /// The 0-based position of the real slot, which names it.
    const SLOT: usize;
    /// The tuple, with its real slot read by `read`.
    fn with_real(
        raw: Self::Raw,
        read: impl FnOnce(&Bound<'py, PyAny>) -> PyResult<f64>,
    ) -> PyResult<Self>;
}

/// `Qubo`'s `linear` and `Ising`'s `fields`: `(index, coefficient)`, the
/// index read as every builder integer is ([`UnsignedArg`]; contract C-11,
/// **Builder integers**), its range checked by the observable.
impl<'py> RealSlot<'py> for (UnsignedArg<usize>, f64) {
    type Raw = (UnsignedArg<usize>, Bound<'py, PyAny>);
    const SLOT: usize = 1;
    fn with_real(
        (index, value): Self::Raw,
        read: impl FnOnce(&Bound<'py, PyAny>) -> PyResult<f64>,
    ) -> PyResult<Self> {
        Ok((index, read(&value)?))
    }
}

/// `Qubo`'s `quadratic` and `Ising`'s `couplings`: `(i, j, weight)`, the
/// indices read as `(index, coefficient)`'s is.
impl<'py> RealSlot<'py> for (UnsignedArg<usize>, UnsignedArg<usize>, f64) {
    type Raw = (UnsignedArg<usize>, UnsignedArg<usize>, Bound<'py, PyAny>);
    const SLOT: usize = 2;
    fn with_real(
        (i, j, value): Self::Raw,
        read: impl FnOnce(&Bound<'py, PyAny>) -> PyResult<f64>,
    ) -> PyResult<Self> {
        Ok((i, j, read(&value)?))
    }
}

/// `qml.Observable`'s `terms`: `(coefficient, term)`.
impl<'py> RealSlot<'py> for (f64, Bound<'py, PyAny>) {
    type Raw = (Bound<'py, PyAny>, Bound<'py, PyAny>);
    const SLOT: usize = 0;
    fn with_real(
        (value, term): Self::Raw,
        read: impl FnOnce(&Bound<'py, PyAny>) -> PyResult<f64>,
    ) -> PyResult<Self> {
        Ok((read(&value)?, term))
    }
}

/// The sequence `value` of [`RealSlot`] tuples, the real slot of the `i`-th
/// named `name[i][SLOT]`, each tuple read whole before the next.
fn slotted<'py, T: RealSlot<'py>>(
    reals: &RealReader<'py>,
    value: &Bound<'py, PyAny>,
    name: &str,
) -> PyResult<Vec<T>> {
    let items: Vec<Bound<'py, PyAny>> = value.extract()?;
    items
        .iter()
        .enumerate()
        .map(|(i, item)| {
            T::with_real(item.extract()?, |real| {
                reals.value(real, &format!("{name}[{i}][{}]", T::SLOT))
            })
        })
        .collect()
}

impl<'py> ReadReal<'py> for Vec<(UnsignedArg<usize>, f64)> {
    fn read(reals: &RealReader<'py>, value: &Bound<'py, PyAny>, name: &str) -> PyResult<Self> {
        slotted(reals, value, name)
    }
}

impl<'py> ReadReal<'py> for Vec<(UnsignedArg<usize>, UnsignedArg<usize>, f64)> {
    fn read(reals: &RealReader<'py>, value: &Bound<'py, PyAny>, name: &str) -> PyResult<Self> {
        slotted(reals, value, name)
    }
}

impl<'py> ReadReal<'py> for Vec<(f64, Bound<'py, PyAny>)> {
    fn read(reals: &RealReader<'py>, value: &Bound<'py, PyAny>, name: &str) -> PyResult<Self> {
        slotted(reals, value, name)
    }
}

/// One reader per name of a real argument or settable real attribute of the
/// binding, for `#[pyo3(from_py_with = real_arg::<name>)]`: the argument read
/// into its own Rust type by [`ReadReal`], its values named under the
/// argument's name, so that the `TypeError` for a complex one names it on
/// every Python version. PyO3 names the argument only in a note
/// (`while processing '<name>'`), which Python 3.10 does not support. The
/// Rust type is the parameter's, so the signature, its defaults (which never
/// pass through a reader) and the field a setter writes stay as they were.
pub(super) mod real_arg {
    use super::{ReadReal, RealReader};
    use pyo3::prelude::*;

    /// A reader named `$name` per name given, reading the argument `$name`.
    macro_rules! readers {
        ($($name:ident),* $(,)?) => {$(
            #[doc = concat!(
                "The argument or attribute `", stringify!($name),
                "`, read by [`ReadReal`].",
            )]
            pub(in crate::bindings) fn $name<'py, T: ReadReal<'py>>(
                value: &Bound<'py, PyAny>,
            ) -> PyResult<T> {
                T::read(&RealReader::new(value.py())?, value, stringify!($name))
            }
        )*};
    }

    readers!(
        // Parameters and starting points.
        params,
        initial_point,
        // `qml.Observable`, `qml.Readout` and `qml.Dataset`.
        terms,
        threshold,
        test_fraction,
        lo,
        hi,
        ranges,
        // `Qubo` and `Ising`.
        linear,
        quadratic,
        fields,
        couplings,
        constant,
        scale,
        matrix,
        // The optimizers' settings, as arguments and as attributes.
        learning_rate,
        beta1,
        beta2,
        epsilon,
        bounds,
        tolerance,
        finite_difference_step,
        inertia_weight,
        cognitive_weight,
        social_weight,
        tikhonov_reg,
        mutation_factor,
        crossover_rate,
        sigma0,
        perturbation,
        target_step,
        alpha,
        gamma,
        stability_constant,
        // `StopCriteria`.
        fitness_tolerance,
        parameter_tolerance,
    );
}

/// The message for a feature `value` that is `NaN` or infinite, at `position`
/// (`x[1][0]`, `x_train[1][0]`, `x[1]` for one sample): every reader of rows
/// names one so, the Qiskit path (C-8) and the native one (C-11, #695).
pub(super) fn non_finite_feature(position: impl std::fmt::Display, value: f64) -> String {
    format!("{position} is {value}; every feature must be a finite number")
}

/// The message for a label `value` that is `NaN` or infinite, at `position`
/// (`y[1]`): [`extract_labels`] and `qml.Dataset(x, y)` name one so (#695).
pub(super) fn non_finite_label(position: impl std::fmt::Display, value: f64) -> String {
    format!("{position} is {value}; labels must be finite numbers")
}

/// The `dtype.kind` of a NumPy scalar or array (`"f"`, `"c"`, `"b"`, ...), or
/// `None` for anything without one, read by attribute so NumPy is never
/// imported.
fn numpy_dtype_kind(value: &Bound<'_, PyAny>) -> Option<String> {
    value
        .getattr("dtype")
        .and_then(|dtype| dtype.getattr("kind"))
        .and_then(|kind| kind.extract::<String>())
        .ok()
}

/// The `ndim` of a NumPy scalar or array, or `None` for anything without
/// one.
fn numpy_ndim(value: &Bound<'_, PyAny>) -> Option<usize> {
    value
        .getattr("ndim")
        .and_then(|ndim| ndim.extract::<usize>())
        .ok()
}

/// Normalise the labels `labels`, the argument `name` (`y_train`, or `y` for
/// `Model.fit`), into one [`Label`] per sample (contract C-8). If every
/// element is an integer (Python or NumPy ints and bools) they are `Class` labels,
/// otherwise all are `Real`. A non-number, a complex number (Python's or NumPy's,
/// whatever its imaginary part, refused by [`RealReader`] before its `float()`
/// drops that part) or a nested row is a `TypeError`, and `NaN`/`inf` a
/// `ValueError`, naming `name` and the index. The caller checks the count.
pub(super) fn extract_labels(labels: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<Label>> {
    use pyo3::exceptions::PyTypeError;
    use pyo3::types::PyString;

    enum Raw {
        Int(i64),
        Float(f64),
    }
    // For error messages only, so an unreadable name is not itself an error.
    let type_name = |item: &Bound<'_, PyAny>| {
        item.get_type()
            .name()
            .map_or_else(|_| "an unknown type".to_string(), |found| found.to_string())
    };
    let reals = RealReader::new(labels.py())?;
    let mut raw = Vec::new();
    for (idx, item) in labels.try_iter()?.enumerate() {
        let item = item?;
        if item.is_instance_of::<PyString>() {
            return Err(PyTypeError::new_err(format!(
                "{name}[{idx}] is a str; labels must be numbers (int class labels or float \
                 targets) — encode class names as integers first"
            )));
        }
        // Checked before the numeric reads: NumPy converts a length-1 array to a
        // float, which would silently accept a column vector.
        if let Ok(len) = item.len() {
            return Err(PyTypeError::new_err(format!(
                "{name}[{idx}] is a sequence ({} of length {len}), not a single label; pass \
                 one number per sample (class indices rather than one-hot rows; \
                 y.ravel() for a column vector)",
                type_name(&item)
            )));
        }
        // Before any numeric read: `float()` would drop the imaginary part of a
        // NumPy complex label.
        reals.refuse_complex(&item, || format!("{name}[{idx}]"))?;
        // Through `__index__`: accepts Python and NumPy integers, never truncates
        // a float.
        if let Ok(value) = item.extract::<i64>() {
            raw.push(Raw::Int(value));
            continue;
        }
        // A NumPy bool has no `__index__`, but a boolean mask is a natural binary
        // `y`. Detected through `dtype.kind`, so NumPy is never imported.
        let is_numpy_bool = numpy_dtype_kind(&item).is_some_and(|kind| kind == "b");
        if is_numpy_bool {
            raw.push(Raw::Int(i64::from(item.is_truthy()?)));
            continue;
        }
        match item.extract::<f64>() {
            Ok(value) if value.is_finite() => raw.push(Raw::Float(value)),
            Ok(value) => {
                return Err(crate::exceptions::configuration_error(non_finite_label(
                    format_args!("{name}[{idx}]"),
                    value,
                )));
            }
            Err(_) => {
                return Err(PyTypeError::new_err(format!(
                    "{name}[{idx}] has type {}; labels must be numbers (int class labels or \
                     float targets)",
                    type_name(&item)
                )));
            }
        }
    }
    let all_integers = raw.iter().all(|r| matches!(r, Raw::Int(_)));
    Ok(raw
        .into_iter()
        .map(|r| match r {
            Raw::Int(value) if all_integers => Label::Class(value),
            Raw::Int(value) => Label::Real(value as f64),
            Raw::Float(value) => Label::Real(value),
        })
        .collect())
}

// ─────────────────────────────────────────────────────────────────────────────
// Unsigned integers: the one reader of every count and execution integer of
// the binding (contract C-11), and the one test for NumPy's `bool_`.
// ─────────────────────────────────────────────────────────────────────────────

/// An integer (or an `__index__` one) that does not fit in the unsigned type
/// it is read as (a `usize` count, a `u32` such as `shots`, a `u64` seed), as
/// [`extract_unsigned`] finds it: the integer (what `__index__` returns, for
/// an object that is not an `int`) as Python prints it, and its sign, which
/// picks the message.
pub(super) struct OutOfRangeCount {
    pub(super) shown: String,
    negative: bool,
}

impl OutOfRangeCount {
    /// Why a count cannot be this value, the text of the `ValueError` of a
    /// count argument ([`CountArg`](super::qml::CountArg)).
    pub(super) fn message(&self) -> String {
        let shown = &self.shown;
        if self.negative {
            format!("expected a non-negative integer, got {shown}")
        } else {
            format!("expected an integer of at most {}, got {shown}", usize::MAX)
        }
    }

    /// Why the setting `name` cannot be this value: below zero,
    /// `"{name} must be {lowest}, got …"`, in the words of the setting's own
    /// lower bound; above `max`, the largest value its type holds,
    /// `"{name} must be at most {max}, got …"`.
    fn refusal(&self, name: &str, lowest: &str, max: impl std::fmt::Display) -> String {
        let shown = &self.shown;
        if self.negative {
            format!("{name} must be {lowest}, got {shown}")
        } else {
            format!("{name} must be at most {max}, got {shown}")
        }
    }
}

/// `ob` as the unsigned integer type `T` (`usize`, `u32` or `u64`): the value
/// when it fits, an [`OutOfRangeCount`] for an integer outside `T`, which each
/// caller refuses in its own words instead of PyO3's `OverflowError`, and
/// PyO3's own error for anything else (a `TypeError` for another type).
///
/// A `bool` is not an integer here, although Python makes it an `int`: it is a
/// `TypeError`. So is a NumPy `bool_`, which is not a Python `bool` and which
/// NumPy 2.0 still reads through `__index__` as `1`/`0`, with a
/// `DeprecationWarning`. An object with `__index__` (a NumPy integer, say) is
/// the integer it returns: an out-of-range one is described by that integer,
/// never compared or printed as the object itself, which may support neither.
pub(super) fn extract_unsigned<'py, T>(
    ob: &Bound<'py, PyAny>,
) -> PyResult<Result<T, OutOfRangeCount>>
where
    T: for<'a> FromPyObject<'a, 'py, Error = PyErr>,
{
    let py = ob.py();
    if ob.is_instance_of::<PyBool>() || is_numpy_bool(ob) {
        return Err(PyTypeError::new_err(format!(
            "expected an integer, got a bool ({})",
            ob.str()?
        )));
    }
    match ob.extract::<T>() {
        Ok(count) => Ok(Ok(count)),
        Err(err) if err.is_instance_of::<PyOverflowError>(py) => {
            let index = PyModule::import(py, "operator")?.call_method1("index", (ob,))?;
            Ok(Err(OutOfRangeCount {
                shown: index.str()?.to_string(),
                negative: index.lt(0)?,
            }))
        }
        Err(err) => Err(err),
    }
}

/// Whether `ob` is a NumPy boolean scalar (`numpy.bool_`, named `numpy.bool`
/// from NumPy 2), recognised by its type without importing NumPy. The one
/// such test of the binding: [`extract_unsigned`], the training callback's
/// return value and the rows an `External` optimizer asks for use it.
pub(super) fn is_numpy_bool(ob: &Bound<'_, PyAny>) -> bool {
    let kind = ob.get_type();
    let module = kind.module().map(|m| m.to_string()).unwrap_or_default();
    let name = kind.name().map(|n| n.to_string()).unwrap_or_default();
    module == "numpy" && (name == "bool_" || name == "bool")
}

/// An unsigned integer argument of the binding, read the one way it reads
/// them (contract C-11, **Execution integers**): `shots`, `n_qpus`, `nodes`
/// and `cores_per_qpu` (`T = u32`) and `seed` (`T = u64`) of every entry
/// point, native (`Model.fit`, `TrainedModel.predict`/`run`, the primitives)
/// and Qiskit (`run_quantum_circuit`, `train`, `qml.train`, `qml.predict`),
/// the `dimensions` of `train` and `qml.train`, `polypus.Cunqa`'s `nodes` and
/// `cores_per_qpu`, `final_shots`, `External.max_evaluations` (`u64`), the
/// `seed` of `Dataset.train_test_split`, and the integers of the builders
/// (contract C-11, **Builder integers**: the optimizers' settings,
/// `polypus.Circuit`, `Param`, `qft`, `shor_order_finding`, `Qubo`, `Ising`).
/// The value when it fits in `T`, or the integer that does not (negative or
/// oversized), kept so that the caller refuses it at its place in the order of
/// checks, naming the argument, rather than PyO3's `OverflowError` at the
/// call. A `bool` or any other type is a `TypeError`.
pub(crate) struct UnsignedArg<T>(Result<T, OutOfRangeCount>);

impl<'a, 'py, T> FromPyObject<'a, 'py> for UnsignedArg<T>
where
    T: for<'b> FromPyObject<'b, 'py, Error = PyErr>,
{
    type Error = PyErr;

    fn extract(ob: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        Ok(UnsignedArg(extract_unsigned(&ob)?))
    }
}

impl<T: Copy> UnsignedArg<T> {
    /// `value`, which fits: a signature's default. PyO3 shows a default that
    /// is not a literal as `...`, so each signature with one restates itself
    /// in a `text_signature`.
    pub(super) fn of(value: T) -> Self {
        UnsignedArg(Ok(value))
    }

    /// The integer, or why the setting `name` cannot be it
    /// ([`OutOfRangeCount::refusal`], with `max` the largest value of `T`).
    pub(super) fn in_range(
        &self,
        name: &str,
        lowest: &str,
        max: impl std::fmt::Display,
    ) -> Result<T, String> {
        match &self.0 {
            Ok(value) => Ok(*value),
            Err(out_of_range) => Err(out_of_range.refusal(name, lowest, max)),
        }
    }
}

/// What a setting read with [`UnsignedArg::at_least_one`] must be.
const AT_LEAST_ONE_INTEGER: &str = "an integer >= 1";

impl<T: Copy + PartialEq + From<u8> + std::fmt::Display> UnsignedArg<T> {
    /// The integer when it is at least 1, or why the setting `name` cannot be
    /// it: `"{name} must be an integer >= 1, got …"` for `0` and for a
    /// negative one, `"{name} must be at most {max}, got …"` above `max`, the
    /// largest value of `T`. `final_shots` and `External.max_evaluations`
    /// read their value this way.
    pub(super) fn at_least_one(
        &self,
        name: &str,
        max: impl std::fmt::Display,
    ) -> Result<T, String> {
        let value = self.in_range(name, AT_LEAST_ONE_INTEGER, max)?;
        if value == T::from(0) {
            return Err(format!(
                "{name} must be {AT_LEAST_ONE_INTEGER}, got {value}"
            ));
        }
        Ok(value)
    }
}

/// The integer as Python prints it, in range or not: what a log line written
/// before the argument is checked shows.
impl<T: std::fmt::Display> std::fmt::Display for UnsignedArg<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.0 {
            Ok(value) => value.fmt(f),
            Err(out_of_range) => f.write_str(&out_of_range.shown),
        }
    }
}

/// As [`Display`](std::fmt::Display), so that an `Option<UnsignedArg<T>>`
/// logs as an `Option<T>` does (`Some(5)`).
impl<T: std::fmt::Display> std::fmt::Debug for UnsignedArg<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Display::fmt(self, f)
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Builder integers (contract C-11): the integers of the optimizers, of
// `polypus.Circuit` and its templates, and of `Qubo`/`Ising`, checked against
// their type only, when they are passed or set.
// ─────────────────────────────────────────────────────────────────────────────

/// What a negative builder integer must be: the bound of its type, since the
/// binding takes `0` (a setting's own minimum is checked elsewhere, C-5).
const NON_NEGATIVE_INTEGER: &str = "an integer >= 0";

/// What a negative optimizer `seed` or `CMAES.population_size`, which also
/// take `None`, must be: the words of the execution `seed`'s refusal.
const NON_NEGATIVE_INTEGER_OR_NONE: &str = "an integer >= 0 or None";

/// An optimizer's integer setting `name` (`DE.generations`, `Adam.max_iters`,
/// …) within its type, whose largest value is `max`: otherwise a
/// `polypus.ConfigurationError`, as for the optimizer's `strategy` or `rule`,
/// `"{name} must be an integer >= 0, got -1"` or
/// `"{name} must be at most {max}, got …"`. The constructors and setters
/// check this much; the setting's own minimum (`max_iters >= 1`…) is a C-5
/// precondition, checked when `train` starts.
pub(super) fn setting<T: Copy>(
    name: &str,
    value: &UnsignedArg<T>,
    max: impl std::fmt::Display,
) -> PyResult<T> {
    value
        .in_range(name, NON_NEGATIVE_INTEGER, max)
        .map_err(crate::exceptions::configuration_error)
}

/// [`setting`] for a setting that also takes `None` (an optimizer's `seed`,
/// `CMAES.population_size`): `None` stays `None`, and a negative value is
/// `"{name} must be an integer >= 0 or None, got -1"`.
pub(super) fn optional_setting<T: Copy>(
    name: &str,
    value: Option<&UnsignedArg<T>>,
    max: impl std::fmt::Display,
) -> PyResult<Option<T>> {
    value
        .map(|value| value.in_range(name, NON_NEGATIVE_INTEGER_OR_NONE, max))
        .transpose()
        .map_err(crate::exceptions::configuration_error)
}

/// The unsigned type of an optimizer's integer setting, with its largest
/// value: what [`assign`] and [`assign_optional`] refuse above.
pub(super) trait SettingInteger: Copy + std::fmt::Display {
    const LARGEST: Self;
}

impl SettingInteger for u32 {
    const LARGEST: Self = u32::MAX;
}

impl SettingInteger for u64 {
    const LARGEST: Self = u64::MAX;
}

/// An optimizer's setter: [`setting`] within the whole of `T`, then the
/// assignment, so a refused value leaves `field` as it was.
pub(super) fn assign<T: SettingInteger>(
    field: &mut T,
    name: &str,
    value: &UnsignedArg<T>,
) -> PyResult<()> {
    *field = setting(name, value, T::LARGEST)?;
    Ok(())
}

/// [`assign`] for a setting that also takes `None`, through
/// [`optional_setting`].
pub(super) fn assign_optional<T: SettingInteger>(
    field: &mut Option<T>,
    name: &str,
    value: Option<&UnsignedArg<T>>,
) -> PyResult<()> {
    *field = optional_setting(name, value, T::LARGEST)?;
    Ok(())
}

/// The integer argument `name` of a circuit or observable builder (a qubit, a
/// classical bit, `num_vars`, an index of `Qubo`'s `linear`…) within its type,
/// whose largest value is `max`: otherwise a plain `ValueError`, as the
/// builders' other checks, `"{name} must be an integer >= 0, got -1"` or
/// `"{name} must be at most {max}, got …"`.
pub(super) fn builder_integer<T: Copy>(
    name: &str,
    value: &UnsignedArg<T>,
    max: impl std::fmt::Display,
) -> PyResult<T> {
    value
        .in_range(name, NON_NEGATIVE_INTEGER, max)
        .map_err(PyValueError::new_err)
}

/// A Python expression for an object whose only integer protocol is
/// `__index__`, returning `value`: no `__lt__`, and a `str` that is not
/// the integer. Shared by the tests of every reader built on
/// [`extract_unsigned`].
#[cfg(test)]
pub(super) fn index_only(value: &str) -> String {
    format!("type('IndexOnly', (), {{'__index__': lambda self: {value}}})()")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bindings::test_support::uniform3_qasm;
    use pyo3::exceptions::PyRuntimeError;
    use pyo3::types::{PyDict, PyString};

    #[test]
    fn extract_bound_circuit_reads_a_qasm_string() {
        pyo3::Python::initialize();
        Python::attach(|py| {
            let qasm = uniform3_qasm();
            let bound = extract_bound_circuit(&PyString::new(py, &qasm).into_any())
                .expect("a str is an OpenQASM 2.0 program");
            match bound {
                BoundCircuit::Qasm2(text) => assert_eq!(text, qasm),
                _ => panic!("a str must become BoundCircuit::Qasm2"),
            }
        });
    }

    #[test]
    fn extract_bound_circuit_treats_anything_else_as_a_qiskit_circuit() {
        // The classification is "not a polypus.Circuit and not a str", so any
        // other object lands on the Qiskit arm — which is exactly why the
        // native/qmio guards downstream can reject it without importing Qiskit.
        pyo3::Python::initialize();
        Python::attach(|py| {
            let bound = extract_bound_circuit(py.None().bind(py))
                .expect("a non-Circuit, non-str object is assumed to be a Qiskit circuit");
            // A Qiskit circuit rides through the pyo3-free enum's `Foreign` hatch.
            assert!(bound.is_foreign());
        });
    }

    #[test]
    fn extract_bound_circuit_rejects_a_qiskit_circuit_with_free_parameters() {
        // Stands in for a `QuantumCircuit` (only `parameters` is read), so the
        // test needs no Qiskit.
        pyo3::Python::initialize();
        Python::attach(|py| {
            let qc = py
                .eval(
                    c"type('QC', (), {'parameters': ['t', 'theta[0]']})()",
                    None,
                    None,
                )
                .expect("the stand-in builds");
            let err = match extract_bound_circuit(&qc) {
                Err(err) => err,
                Ok(_) => panic!("a circuit with free parameters cannot be executed directly"),
            };
            assert!(err.is_instance_of::<pyo3::exceptions::PyValueError>(py));
            let message = err.to_string();
            assert!(message.contains("unbound parameters"), "{message}");
            assert!(message.contains("directly: t, theta[0]."), "{message}");
            let unbound = py
                .eval(c"type('QC', (), {'parameters': []})()", None, None)
                .expect("the stand-in builds");
            assert!(extract_bound_circuit(&unbound).is_ok_and(|b| b.is_foreign()));
        });
    }

    #[test]
    fn extract_bound_circuit_reads_a_fully_bound_native_circuit() {
        pyo3::Python::initialize();
        Python::attach(|py| {
            let circuit = Py::new(
                py,
                Circuit {
                    inner: polypus_circuit::ParameterizedCircuit::new(1)
                        .x(0)
                        .measure_all(),
                    block: None,
                },
            )
            .expect("the pyclass instantiates");
            let bound = extract_bound_circuit(circuit.bind(py).as_any())
                .expect("a parameter-free polypus.Circuit is executable as-is");
            assert!(matches!(bound, BoundCircuit::Native(_)));
        });
    }

    #[test]
    fn extract_bound_circuit_rejects_a_native_circuit_with_free_parameters() {
        // An unbound `polypus.Circuit` cannot be executed directly; it must be a
        // clear ValueError pointing at `train`, not a panic inside binding.
        pyo3::Python::initialize();
        Python::attach(|py| {
            let circuit = Py::new(
                py,
                Circuit {
                    inner: polypus_circuit::ParameterizedCircuit::new(1)
                        .ry(0, polypus_circuit::GateParam::Param(0))
                        .measure_all(),
                    block: None,
                },
            )
            .expect("the pyclass instantiates");
            // `BoundCircuit` is not `Debug`, so unwrap the `Result` by hand
            // rather than widening a production type just for a test.
            let err = match extract_bound_circuit(circuit.bind(py).as_any()) {
                Err(err) => err,
                Ok(_) => panic!("an unbound template cannot be executed directly"),
            };
            assert!(err.is_instance_of::<pyo3::exceptions::PyValueError>(py));
            assert!(
                err.to_string().contains("unbound parameters"),
                "the message must explain what to do instead: {err}"
            );
        });
    }

    /// `extract_labels` over a Python expression (builtins only: no NumPy here).
    fn labels_of(py: Python<'_>, expr: &std::ffi::CStr) -> PyResult<Vec<Label>> {
        let y_train = py
            .eval(expr, None, None)
            .expect("the test expression evaluates");
        extract_labels(&y_train, "y_train")
    }

    /// The `(class, message)` of a rejected `y_train`.
    fn label_error(py: Python<'_>, expr: &std::ffi::CStr) -> (String, String) {
        let err = labels_of(py, expr).expect_err("these labels must be rejected");
        let class = err
            .get_type(py)
            .name()
            .expect("an exception type has a name")
            .to_string();
        (class, err.to_string())
    }

    #[test]
    fn extract_labels_keeps_all_integer_labels_as_classes() {
        pyo3::Python::initialize();
        Python::attach(|py| {
            assert_eq!(
                labels_of(py, c"[0, 2, -1, True]").expect("integers are labels"),
                [0, 2, -1, 1].map(Label::Class),
                "ints and bools stay class labels"
            );
            // y_train is only iterated, so a generator works too.
            assert_eq!(
                labels_of(py, c"(k % 2 for k in range(3))").expect("a generator is iterable"),
                [0, 1, 0].map(Label::Class)
            );
        });
    }

    #[test]
    fn extract_labels_makes_every_label_a_float_when_any_is_not_an_integer() {
        pyo3::Python::initialize();
        Python::attach(|py| {
            assert_eq!(
                labels_of(py, c"[0, 1.5, 2]").expect("mixed numbers are labels"),
                [0.0, 1.5, 2.0].map(Label::Real),
                "one float makes every label a float"
            );
            // The type decides, not the value.
            assert_eq!(
                labels_of(py, c"[1.0, 0.0]").expect("floats are labels"),
                [1.0, 0.0].map(Label::Real)
            );
        });
    }

    #[test]
    fn extract_labels_rejects_non_numbers_and_nested_rows_naming_the_index() {
        pyo3::Python::initialize();
        Python::attach(|py| {
            let (class, msg) = label_error(py, c"[0, 'cat']");
            assert_eq!(class, "TypeError");
            assert!(msg.contains("y_train[1] is a str"), "{msg}");

            let (class, msg) = label_error(py, c"[0, [1, 0]]");
            assert_eq!(class, "TypeError");
            assert!(
                msg.contains("y_train[1] is a sequence (list of length 2)"),
                "a one-hot row is not a label: {msg}"
            );

            let (class, msg) = label_error(py, c"[None]");
            assert_eq!(class, "TypeError");
            assert!(msg.contains("y_train[0] has type NoneType"), "{msg}");
        });
    }

    #[test]
    fn extract_labels_rejects_complex_numbers_naming_the_index() {
        pyo3::Python::initialize();
        Python::attach(|py| {
            // Python's `complex` (`numpy.complex128` is a subclass), even with
            // no imaginary part: the type decides, not the value.
            let (class, msg) = label_error(py, c"[0, 1+0j]");
            assert_eq!(class, "TypeError");
            assert!(
                msg.contains("y_train[1] is (1+0j), a complex number"),
                "{msg}"
            );

            // NumPy's `complex64` is no subclass of `complex`, only registered
            // with `numbers.Complex`, and its `float()` drops the imaginary
            // part (#602). NumPy is not installed where the Rust tests run, so
            // a registered stand-in plays it; the NumPy types themselves are
            // tested from Python.
            let scope = PyDict::new(py);
            py.run(
                c"import numbers\n\
                  class Complex64:\n\
                  \x20   def __float__(self):\n\
                  \x20       return 1.0\n\
                  \x20   def __repr__(self):\n\
                  \x20       return 'Complex64(1+0j)'\n\
                  numbers.Complex.register(Complex64)\n\
                  y = [1.5, Complex64()]\n",
                Some(&scope),
                None,
            )
            .expect("the stand-in is defined");
            let y = scope
                .get_item("y")
                .expect("the scope is a dict")
                .expect("y is defined");
            let err = extract_labels(&y, "y_train").expect_err("a complex label is refused");
            assert!(err.is_instance_of::<pyo3::exceptions::PyTypeError>(py));
            assert!(
                err.to_string()
                    .contains("y_train[1] is Complex64(1+0j), a complex number"),
                "{err}"
            );

            // A NumPy 0-d array (`numpy.array(1j)`) is not registered with
            // `numbers.Complex`, and a `clongdouble` one's `float()` drops the
            // imaginary part: its dtype's kind decides. A stand-in with only a
            // `dtype` plays it; the message names the argument it is given
            // (`y` for `Model.fit`). The same stand-in with a real dtype is a
            // label.
            py.run(
                c"from types import SimpleNamespace\n\
                  class ZeroDim:\n\
                  \x20   def __init__(self, kind):\n\
                  \x20       self.dtype = SimpleNamespace(kind=kind)\n\
                  \x20   def __float__(self):\n\
                  \x20       return 1.0\n\
                  \x20   def __repr__(self):\n\
                  \x20       return f'ZeroDim({self.dtype.kind!r})'\n\
                  y = [1.5, ZeroDim('c')]\n\
                  y_real = [1.5, ZeroDim('f')]\n",
                Some(&scope),
                None,
            )
            .expect("the stand-in is defined");
            let item = |name: &str| {
                scope
                    .get_item(name)
                    .expect("the scope is a dict")
                    .expect("the labels are defined")
            };
            let err = extract_labels(&item("y"), "y").expect_err("a complex dtype is refused");
            assert!(err.is_instance_of::<pyo3::exceptions::PyTypeError>(py));
            assert!(
                err.to_string()
                    .contains("y[1] is ZeroDim('c'), a complex number"),
                "{err}"
            );
            assert_eq!(
                extract_labels(&item("y_real"), "y").expect("a real dtype is a label"),
                [1.5, 1.0].map(Label::Real)
            );

            // A 0-d object array (`numpy.array(numpy.complex128(1j),
            // dtype=object)`) has kind `O`, and its `float()` is the held
            // value's, which drops a NumPy complex scalar's imaginary part: the
            // held value decides. A stand-in with a `dtype`, `ndim` and `item()`
            // plays it. One holding itself must still be read, not loop.
            py.run(
                c"class Held:\n\
                  \x20   dtype = SimpleNamespace(kind='O')\n\
                  \x20   ndim = 0\n\
                  \x20   def __init__(self, held):\n\
                  \x20       self.held = held\n\
                  \x20   def item(self):\n\
                  \x20       return self.held\n\
                  \x20   def __float__(self):\n\
                  \x20       return 1.0\n\
                  \x20   def __repr__(self):\n\
                  \x20       return 'Held(...)'\n\
                  y_held = [1.5, Held(ZeroDim('c'))]\n\
                  y_held_real = [1.5, Held(2.5)]\n\
                  itself = Held(None)\n\
                  itself.held = itself\n\
                  y_itself = [1.5, itself]\n",
                Some(&scope),
                None,
            )
            .expect("the stand-in is defined");
            let err = extract_labels(&item("y_held"), "y").expect_err("a held complex is refused");
            assert!(err.is_instance_of::<pyo3::exceptions::PyTypeError>(py));
            assert!(
                err.to_string()
                    .contains("y[1] is Held(...), a complex number"),
                "{err}"
            );
            assert_eq!(
                extract_labels(&item("y_held_real"), "y").expect("a held real is a label"),
                [1.5, 1.0].map(Label::Real)
            );
            assert_eq!(
                extract_labels(&item("y_itself"), "y").expect("one level is looked into"),
                [1.5, 1.0].map(Label::Real)
            );

            // A bool stays a class label, and a float stays a float.
            assert_eq!(
                labels_of(py, c"[True, False, 2]").expect("bools are labels"),
                [1, 0, 2].map(Label::Class)
            );
            assert_eq!(
                labels_of(py, c"[0.5, 1]").expect("reals are labels"),
                [0.5, 1.0].map(Label::Real)
            );
        });
    }

    #[test]
    fn extract_labels_rejects_non_finite_values_naming_the_index() {
        pyo3::Python::initialize();
        Python::attach(|py| {
            let (class, msg) = label_error(py, c"[0.5, float('nan')]");
            assert_eq!(class, "ConfigurationError");
            assert!(msg.contains("y_train[1] is NaN"), "{msg}");

            let (class, msg) = label_error(py, c"[float('-inf')]");
            assert_eq!(class, "ConfigurationError");
            assert!(msg.contains("y_train[0] is -inf"), "{msg}");
        });
    }

    #[test]
    fn extract_supervised_objective_accepts_callables_and_the_two_wrappers() {
        pyo3::Python::initialize();
        Python::attach(|py| {
            let callable = py
                .eval(c"lambda bitstring, label: 0.0", None, None)
                .expect("a lambda evaluates");
            let cached = Py::new(
                py,
                CachedCost {
                    cost_fn: callable.clone().unbind(),
                },
            )
            .expect("the pyclass instantiates");
            let sample = Py::new(
                py,
                SampleCost {
                    cost_fn: callable.clone().unbind(),
                },
            )
            .expect("the pyclass instantiates");
            for accepted in [
                callable,
                cached.into_bound(py).into_any(),
                sample.into_bound(py).into_any(),
            ] {
                assert!(
                    extract_supervised_objective(&accepted).is_ok(),
                    "{accepted:?} is a valid supervised objective"
                );
            }
        });
    }

    #[test]
    fn extract_supervised_objective_rejects_observables_that_cannot_read_labels() {
        pyo3::Python::initialize();
        Python::attach(|py| {
            let qubo = Py::new(
                py,
                Qubo {
                    inner: Arc::new(
                        polypus_observable::QuboObservable::new(
                            1,
                            vec![(0, 1.0)],
                            vec![],
                            0.0,
                            1.0,
                        )
                        .expect("a one-variable QUBO is valid"),
                    ),
                },
            )
            .expect("the pyclass instantiates");
            let err = extract_supervised_objective(qubo.bind(py).as_any())
                .err()
                .expect("a Qubo cannot read labels");
            assert!(err.is_instance_of::<pyo3::exceptions::PyTypeError>(py));
            assert!(err.to_string().contains("cannot read labels"), "{err}");

            let not_callable = 42i64.into_pyobject(py).expect("an int converts").into_any();
            let err = extract_supervised_objective(&not_callable)
                .err()
                .expect("a non-callable is not an objective");
            assert!(err.is_instance_of::<pyo3::exceptions::PyTypeError>(py));
            assert!(err.to_string().contains("with y_train"), "{err}");
        });
    }

    #[test]
    fn extract_cost_observable_rejects_a_sample_cost_without_labels() {
        // Without labels (polypus.train, or qml.train without y_train) a SampleCost
        // gets a TypeError that says why, not the generic message.
        pyo3::Python::initialize();
        Python::attach(|py| {
            let sample = Py::new(
                py,
                SampleCost {
                    cost_fn: py
                        .eval(c"lambda counts, label: 0.0", None, None)
                        .expect("a lambda evaluates")
                        .unbind(),
                },
            )
            .expect("the pyclass instantiates");
            let err = extract_cost_observable(sample.bind(py).as_any())
                .err()
                .expect("a SampleCost needs labels");
            assert!(err.is_instance_of::<pyo3::exceptions::PyTypeError>(py));
            assert!(err.to_string().contains("y_train"), "{err}");
        });
    }

    #[test]
    fn pyo3_overflows_on_an_integer_outside_u32_or_u64() {
        // What `extract_unsigned` relies on to tell "out of range" from
        // "not an integer": PyO3's own `u32`/`u64` conversion raises
        // `OverflowError`, never another exception, for both signs.
        Python::initialize();
        Python::attach(|py| {
            let eval = |source: &str| {
                py.eval(&std::ffi::CString::new(source).unwrap(), None, None)
                    .unwrap()
            };
            let index_huge = index_only("2**70");
            for source in ["-1", "2**32", "-2**70", index_huge.as_str()] {
                let err = eval(source).extract::<u32>().unwrap_err();
                assert!(err.is_instance_of::<PyOverflowError>(py), "{source}: {err}");
            }
            for source in ["-1", "2**64", "-2**70", index_huge.as_str()] {
                let err = eval(source).extract::<u64>().unwrap_err();
                assert!(err.is_instance_of::<PyOverflowError>(py), "{source}: {err}");
            }
        });
    }

    #[test]
    fn an_execution_integer_out_of_range_is_kept_for_the_entry_point_to_refuse() {
        Python::initialize();
        Python::attach(|py| {
            let eval = |source: &str| {
                py.eval(&std::ffi::CString::new(source).unwrap(), None, None)
                    .unwrap()
            };
            let as_u32 = |source: &str| eval(source).extract::<UnsignedArg<u32>>();
            let as_u64 = |source: &str| eval(source).extract::<UnsignedArg<u64>>();
            let shots = |arg: UnsignedArg<u32>| arg.in_range("shots", ">= 1", u32::MAX);
            let seed =
                |arg: UnsignedArg<u64>| arg.in_range("seed", "an integer >= 0 or None", u64::MAX);

            // In range: the value, the whole of each type included, and an
            // object with only `__index__` as the integer it returns.
            let index_three = index_only("3");
            for (source, value) in [
                ("0", 0),
                ("16", 16),
                ("2**32 - 1", u32::MAX),
                (index_three.as_str(), 3),
            ] {
                assert_eq!(shots(as_u32(source).unwrap()), Ok(value), "{source}");
            }
            for (source, value) in [("0", 0), ("2**64 - 1", u64::MAX), (index_three.as_str(), 3)] {
                assert_eq!(seed(as_u64(source).unwrap()), Ok(value), "{source}");
            }

            // Outside it: kept, never PyO3's `OverflowError`, and described by
            // the integer (never the object) with the setting's own words.
            let index_minus_one = index_only("-1");
            for (source, message) in [
                ("-1", "shots must be >= 1, got -1"),
                (index_minus_one.as_str(), "shots must be >= 1, got -1"),
                ("2**32", "shots must be at most 4294967295, got 4294967296"),
                (
                    "2**70",
                    "shots must be at most 4294967295, got 1180591620717411303424",
                ),
            ] {
                assert_eq!(
                    shots(as_u32(source).unwrap()),
                    Err(message.to_string()),
                    "{source}"
                );
            }
            for (source, message) in [
                ("-1", "seed must be an integer >= 0 or None, got -1"),
                (
                    "2**64",
                    "seed must be at most 18446744073709551615, got 18446744073709551616",
                ),
            ] {
                assert_eq!(
                    seed(as_u64(source).unwrap()),
                    Err(message.to_string()),
                    "{source}"
                );
            }

            // Another type is a `TypeError`, a `bool` included, for both.
            for source in ["True", "False", "4.0", "'4'", "None", "4j"] {
                let err = as_u32(source).err().unwrap();
                assert!(err.is_instance_of::<PyTypeError>(py), "{source}: {err}");
                let err = as_u64(source).err().unwrap();
                assert!(err.is_instance_of::<PyTypeError>(py), "{source}: {err}");
            }
            // An `__index__` that raises propagates its own exception.
            let raising = "type('Raising', (), {'__index__': \
                           lambda self: (_ for _ in ()).throw(RuntimeError('boom'))})()";
            let err = as_u32(raising).err().unwrap();
            assert!(err.is_instance_of::<PyRuntimeError>(py), "{err}");
            let err = as_u64(raising).err().unwrap();
            assert!(err.is_instance_of::<PyRuntimeError>(py), "{err}");
        });
    }

    /// An index of `Qubo`/`Ising`, as `observable.rs` reads it.
    type Index = UnsignedArg<usize>;

    /// A scope for the tests of [`real_arg`]: `Complex64` stands in for
    /// NumPy's `complex64`, which is not a subclass of `complex`, only
    /// registered with `numbers.Complex`, and whose `float()` drops the
    /// imaginary part. NumPy is not installed where the Rust tests run; the
    /// NumPy types themselves are tested from Python
    /// (`tests/python/test_complex_arguments.py`).
    ///
    /// `collections` is imported first because PyO3 looks up
    /// `collections.abc` to refuse a value that is not a sequence. On Python
    /// 3.13 that name exists only once `collections` has started to run, so
    /// the lookup fails while the thread of another test is still importing
    /// it. The import waits for that thread to finish.
    fn reader_scope(py: Python<'_>) -> Bound<'_, PyDict> {
        let scope = PyDict::new(py);
        py.run(
            c"import collections\n\
              import numbers\n\
              class Complex64:\n\
              \x20   def __float__(self):\n\
              \x20       return 1.0\n\
              \x20   def __repr__(self):\n\
              \x20       return 'Complex64(1+2j)'\n\
              numbers.Complex.register(Complex64)\n",
            Some(&scope),
            None,
        )
        .expect("the stand-in is defined");
        scope
    }

    /// The Python expression `expr`, evaluated in `scope`.
    fn eval_in<'py>(scope: &Bound<'py, PyDict>, expr: &str) -> Bound<'py, PyAny> {
        let code = std::ffi::CString::new(expr).expect("no NUL in a test expression");
        scope
            .py()
            .eval(&code, Some(scope), None)
            .expect("the test expression evaluates")
    }

    /// The `(class, message)` of the error of `read`.
    fn error_of<T: std::fmt::Debug>(py: Python<'_>, read: PyResult<T>) -> (String, String) {
        let err = read.expect_err("the value must be refused");
        let class = err
            .get_type(py)
            .name()
            .expect("an exception type has a name")
            .to_string();
        (class, err.to_string())
    }

    #[test]
    fn a_named_reader_refuses_a_complex_value_naming_its_position() {
        pyo3::Python::initialize();
        Python::attach(|py| {
            let scope = reader_scope(py);
            // Every discrepancy, so that one reader's failure does not hide
            // the next one's.
            let mut wrong: Vec<String> = Vec::new();
            // Python's `complex`, even with no imaginary part, and the
            // stand-in for NumPy's: the type decides, not the value.
            for (complex, shown) in [("0j", "0j"), ("Complex64()", "Complex64(1+2j)")] {
                let value = |expr: &str| eval_in(&scope, &expr.replace("{c}", complex));
                let mut refused = |read: PyResult<()>, at: &str| {
                    // The stand-in's `float()` is 1.0, so a reader that skips
                    // the check accepts it: that is a discrepancy too.
                    if read.is_ok() {
                        wrong.push(format!("{at}: {shown} accepted"));
                        return;
                    }
                    let (class, message) = error_of(py, read);
                    let expected = format!(
                        "TypeError: {at} is {shown}, a complex number; it must be a real \
                         number (the imaginary part is never dropped, even when it is zero)"
                    );
                    if class != "TypeError" || message != expected {
                        wrong.push(format!("{at}: {message}"));
                    }
                };
                refused(
                    real_arg::learning_rate::<f64>(&value("{c}")).map(drop),
                    "learning_rate",
                );
                refused(
                    real_arg::mutation_factor::<Option<f64>>(&value("{c}")).map(drop),
                    "mutation_factor",
                );
                refused(
                    real_arg::bounds::<(f64, f64)>(&value("(0.5, {c})")).map(drop),
                    "bounds[1]",
                );
                refused(
                    real_arg::params::<Vec<f64>>(&value("[0.5, 1.5, {c}]")).map(drop),
                    "params[2]",
                );
                refused(
                    real_arg::initial_point::<Option<Vec<f64>>>(&value("({c},)")).map(drop),
                    "initial_point[0]",
                );
                refused(
                    real_arg::matrix::<Vec<Vec<f64>>>(&value("[[0.5], [{c}]]")).map(drop),
                    "matrix[1][0]",
                );
                refused(
                    real_arg::ranges::<Vec<(f64, f64)>>(&value("[(0.0, 1.0), (0.0, {c})]"))
                        .map(drop),
                    "ranges[1][1]",
                );
                refused(
                    real_arg::linear::<Vec<(Index, f64)>>(&value("[(0, 0.5), (1, {c})]")).map(drop),
                    "linear[1][1]",
                );
                refused(
                    real_arg::quadratic::<Vec<(Index, Index, f64)>>(&value("[(0, 1, {c})]"))
                        .map(drop),
                    "quadratic[0][2]",
                );
                refused(
                    real_arg::terms::<Vec<(f64, Bound<'_, PyAny>)>>(&value(
                        "[(0.5, 'Z0'), ({c}, 'Z1')]",
                    ))
                    .map(drop),
                    "terms[1][0]",
                );
            }
            assert!(wrong.is_empty(), "{wrong:#?}");
        });
    }

    #[test]
    fn a_named_reader_reads_real_values_and_bools_as_pyo3_does() {
        pyo3::Python::initialize();
        Python::attach(|py| {
            let scope = reader_scope(py);
            let index_only = index_only("3");
            // PyO3's own extraction of the same type is the reference: the
            // readers only add the refusal of a complex value.
            for expr in ["0.25", "True", "False", "7", index_only.as_str()] {
                let value = eval_in(&scope, expr);
                assert_eq!(
                    real_arg::learning_rate::<f64>(&value).expect("a real number is read"),
                    value.extract::<f64>().expect("PyO3 reads it"),
                    "{expr}"
                );
            }
            assert_eq!(
                real_arg::learning_rate::<f64>(&eval_in(&scope, "True")).expect("a bool reads"),
                1.0
            );
            for expr in ["None", "0.5", "True"] {
                let value = eval_in(&scope, expr);
                assert_eq!(
                    real_arg::mutation_factor::<Option<f64>>(&value).expect("read"),
                    value.extract::<Option<f64>>().expect("PyO3 reads it"),
                    "{expr}"
                );
            }
            for expr in ["(True, 2)", "(-0.5, 1.5)"] {
                let value = eval_in(&scope, expr);
                assert_eq!(
                    real_arg::bounds::<(f64, f64)>(&value).expect("read"),
                    value.extract::<(f64, f64)>().expect("PyO3 reads it"),
                    "{expr}"
                );
            }
            assert_eq!(
                real_arg::bounds::<(f64, f64)>(&eval_in(&scope, "(True, 2)")).expect("read"),
                (1.0, 2.0)
            );
            for expr in ["None", "[0.5, True, 3]", "(0.5,)", "[]", "range(3)"] {
                let value = eval_in(&scope, expr);
                assert_eq!(
                    real_arg::params::<Option<Vec<f64>>>(&value).expect("read"),
                    value.extract::<Option<Vec<f64>>>().expect("PyO3 reads it"),
                    "{expr}"
                );
            }
            let value = eval_in(&scope, "[[0.5, True], (2, -1.5)]");
            assert_eq!(
                real_arg::matrix::<Vec<Vec<f64>>>(&value).expect("read"),
                value.extract::<Vec<Vec<f64>>>().expect("PyO3 reads it")
            );
            let value = eval_in(&scope, "[(0.0, True), (-1, 2.5)]");
            assert_eq!(
                real_arg::ranges::<Vec<(f64, f64)>>(&value).expect("read"),
                value.extract::<Vec<(f64, f64)>>().expect("PyO3 reads it")
            );
            // An index is read as every builder integer is (`UnsignedArg`,
            // which keeps a negative one for the observable to refuse); it
            // has no `PartialEq`, so the reads are compared as printed.
            for expr in ["[(0, True), (1, -2.5)]", "[(-1, 0.5)]"] {
                let value = eval_in(&scope, expr);
                assert_eq!(
                    format!(
                        "{:?}",
                        real_arg::fields::<Vec<(Index, f64)>>(&value).expect("read")
                    ),
                    format!(
                        "{:?}",
                        value.extract::<Vec<(Index, f64)>>().expect("PyO3 reads it")
                    ),
                    "{expr}"
                );
            }
            assert_eq!(
                format!(
                    "{:?}",
                    real_arg::fields::<Vec<(Index, f64)>>(&eval_in(&scope, "[(-1, 0.5)]"))
                        .expect("a negative index is read, for the observable to refuse")
                ),
                "[(-1, 0.5)]"
            );
            let value = eval_in(&scope, "[(0, 1, False), (1, 0, 4)]");
            assert_eq!(
                format!(
                    "{:?}",
                    real_arg::couplings::<Vec<(Index, Index, f64)>>(&value).expect("read")
                ),
                format!(
                    "{:?}",
                    value
                        .extract::<Vec<(Index, Index, f64)>>()
                        .expect("PyO3 reads it")
                )
            );
            let value = eval_in(&scope, "[(True, 'Z0'), (-0.5, 'Z1')]");
            let read: Vec<(f64, String)> = real_arg::terms::<Vec<(f64, Bound<'_, PyAny>)>>(&value)
                .expect("read")
                .into_iter()
                .map(|(c, term)| (c, term.extract::<String>().expect("a str")))
                .collect();
            assert_eq!(
                read,
                value
                    .extract::<Vec<(f64, String)>>()
                    .expect("PyO3 reads it")
            );
        });
    }

    #[test]
    fn a_named_reader_keeps_pyo3s_errors_for_what_is_not_complex() {
        pyo3::Python::initialize();
        Python::attach(|py| {
            let scope = reader_scope(py);
            // Each shape error, and `float()`'s for a value that is not a
            // number, is PyO3's own for the same type: same class, same
            // message. Of two errors, the first in PyO3's order is raised.
            macro_rules! same_as_pyo3 {
                ($reader:ident, $ty:ty, [$($expr:expr),* $(,)?]) => {$(
                    let value = eval_in(&scope, $expr);
                    assert_eq!(
                        error_of(py, real_arg::$reader::<$ty>(&value)),
                        error_of(py, value.extract::<$ty>()),
                        "{}", $expr
                    );
                )*};
            }
            same_as_pyo3!(learning_rate, f64, ["'x'", "None", "[0.5]", "(0.5,)"]);
            same_as_pyo3!(mutation_factor, Option<f64>, ["'x'", "[0.5]"]);
            same_as_pyo3!(
                bounds,
                (f64, f64),
                [
                    "[0, 1]",
                    "(0,)",
                    "(0, 1, 2)",
                    "'ab'",
                    "('a', 1)",
                    "(0, 'b')",
                    "None",
                    "3.0"
                ]
            );
            same_as_pyo3!(
                params,
                Vec<f64>,
                [
                    "'ab'",
                    "3.0",
                    "[1.0, 'x']",
                    "None",
                    "[None]",
                    "[[1.0]]",
                    "{'a': 1}"
                ]
            );
            same_as_pyo3!(params, Option<Vec<f64>>, ["'ab'", "[1.0, 'x']"]);
            same_as_pyo3!(
                matrix,
                Vec<Vec<f64>>,
                [
                    "[[1.0], 'ab']",
                    "'ab'",
                    "[1.0, 2.0]",
                    "[[1.0, 'x'], [0.0, 1.0]]"
                ]
            );
            same_as_pyo3!(
                ranges,
                Vec<(f64, f64)>,
                [
                    "[(0.0,)]",
                    "[(0.0, 1.0), 'ab']",
                    "[[0.0, 1.0]]",
                    "[(0.0, 'x'), (0,)]"
                ]
            );
            same_as_pyo3!(
                linear,
                Vec<(Index, f64)>,
                [
                    "[(0,)]",
                    "[(0, 1.0, 2)]",
                    "[('a', 1.0)]",
                    "[('a', 1j)]",
                    "[(0, 'x')]",
                    "[(0, 'x'), (0,)]",
                    "'ab'",
                    "[0]",
                    "3.0",
                    "[(True, 1.0)]",
                    "[(True, 1j)]",
                ]
            );
            same_as_pyo3!(
                quadratic,
                Vec<(Index, Index, f64)>,
                [
                    "[(0, 1)]",
                    "[(0, False, 1.0)]",
                    "[(0, 1, 'x')]",
                    "[(0, 'a', 1.0)]",
                    "[(0, 1, 2.0, 3)]"
                ]
            );
            same_as_pyo3!(
                terms,
                Vec<(f64, Bound<'_, PyAny>)>,
                [
                    "[(1.0,)]",
                    "[(1.0, 'Z', 3)]",
                    "'ab'",
                    "[('x', 'Z')]",
                    "[[1.0, 'Z']]",
                    "[(None, 'Z')]"
                ]
            );
        });
    }

    /// Contract C-11, **Builder integers**: an optimizer's setting out of its
    /// type is a `polypus.ConfigurationError`, a circuit's or an observable's
    /// integer a plain `ValueError`, both naming the argument and showing the
    /// integer (an `__index__` object's by the integer it returns); `None`
    /// stays `None` where the setting takes it.
    #[test]
    fn a_builder_integer_out_of_its_type_is_refused_by_name_with_its_class() {
        Python::initialize();
        Python::attach(|py| {
            let eval = |source: &str| {
                py.eval(&std::ffi::CString::new(source).unwrap(), None, None)
                    .unwrap()
            };
            let as_u32 = |source: &str| eval(source).extract::<UnsignedArg<u32>>().unwrap();
            let as_u64 = |source: &str| eval(source).extract::<UnsignedArg<u64>>().unwrap();
            let as_usize = |source: &str| eval(source).extract::<UnsignedArg<usize>>().unwrap();
            let configuration_error = crate::exceptions::configuration_error_type(py).unwrap();
            let is_configuration_error =
                |err: &PyErr| err.is_instance(py, configuration_error.as_any());
            let message = |err: &PyErr| err.value(py).to_string();

            // In range: the value, the whole of each type and `0` included.
            let index_three = index_only("3");
            for (source, value) in [("0", 0), ("2**32 - 1", u32::MAX), (index_three.as_str(), 3)] {
                assert_eq!(
                    setting("generations", &as_u32(source), u32::MAX).unwrap(),
                    value
                );
            }
            assert_eq!(
                optional_setting("seed", Some(&as_u64("2**64 - 1")), u64::MAX).unwrap(),
                Some(u64::MAX)
            );
            assert_eq!(
                optional_setting::<u64>("seed", None, u64::MAX).unwrap(),
                None
            );
            assert_eq!(
                builder_integer("qubit", &as_usize(&index_three), usize::MAX).unwrap(),
                3
            );

            // A setter assigns what fits and leaves the field as it was
            // otherwise.
            let mut generations = 7_u32;
            assign(&mut generations, "generations", &as_u32("9")).unwrap();
            assert_eq!(generations, 9);
            let err = assign(&mut generations, "generations", &as_u32("-1")).unwrap_err();
            assert!(is_configuration_error(&err), "{err}");
            assert_eq!(generations, 9);
            let mut seed = Some(7_u64);
            assign_optional(&mut seed, "seed", None).unwrap();
            assert_eq!(seed, None);
            assign_optional(&mut seed, "seed", Some(&as_u64("5"))).unwrap();
            assert_eq!(seed, Some(5));
            let err = assign_optional(&mut seed, "seed", Some(&as_u64("2**64"))).unwrap_err();
            assert!(is_configuration_error(&err), "{err}");
            assert_eq!(seed, Some(5));

            // An optimizer's setting: `polypus.ConfigurationError`.
            let index_minus_one = index_only("-1");
            for (source, text) in [
                ("-1", "generations must be an integer >= 0, got -1"),
                (
                    index_minus_one.as_str(),
                    "generations must be an integer >= 0, got -1",
                ),
                (
                    "2**32",
                    "generations must be at most 4294967295, got 4294967296",
                ),
            ] {
                let err = setting("generations", &as_u32(source), u32::MAX).unwrap_err();
                assert!(is_configuration_error(&err), "{source}: {err}");
                assert_eq!(message(&err), text, "{source}");
            }
            for (source, text) in [
                ("-1", "seed must be an integer >= 0 or None, got -1"),
                (
                    "2**64",
                    "seed must be at most 18446744073709551615, got 18446744073709551616",
                ),
            ] {
                let err = optional_setting("seed", Some(&as_u64(source)), u64::MAX).unwrap_err();
                assert!(is_configuration_error(&err), "{source}: {err}");
                assert_eq!(message(&err), text, "{source}");
            }

            // A circuit's or an observable's integer: a plain `ValueError`.
            for (source, text) in [
                ("-1", "qubit must be an integer >= 0, got -1"),
                (
                    index_minus_one.as_str(),
                    "qubit must be an integer >= 0, got -1",
                ),
                (
                    "2**64",
                    "qubit must be at most 18446744073709551615, got 18446744073709551616",
                ),
            ] {
                let err = builder_integer("qubit", &as_usize(source), usize::MAX).unwrap_err();
                assert!(err.is_instance_of::<PyValueError>(py), "{source}: {err}");
                assert!(!is_configuration_error(&err), "{source}: {err}");
                assert_eq!(message(&err), text, "{source}");
            }
        });
    }
}

//! Fixtures shared by the entry points' tests.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::types::{IntoPyDict, PyDict, PyModule};

use super::de::DE;
use super::extract::UnsignedArg;
use super::qml::{self, Ansatz, Encoder, Model, PyReadout};
use super::qml_entry::qml_train;
use super::training::train;
use crate::infrastructure::{
    BackendCapabilities, BackendError, BoundCircuit, Counts, Planner, QuantumBackend, RunParams,
    ShotDistributingPlanner,
};

/// 3-qubit uniform superposition as OpenQASM 2.0. Its eight equally likely
/// outcomes make "counts differ across unseeded runs" non-flaky (a 2-outcome
/// Bell state collides far too often to assert inequality reliably).
pub(super) fn uniform3_qasm() -> String {
    polypus_circuit::ParameterizedCircuit::new(3)
        .h(0)
        .h(1)
        .h(2)
        .measure_all()
        .assign_parameters(&[])
        .expect("no free parameters")
        .try_to_qasm2()
        .unwrap()
}

/// Register `name` as a backend whose factory counts its calls in `builds`
/// and fails, so a test can tell whether an entry point created it.
pub(super) fn register_sentinel_backend(
    name: &str,
    builds: &'static std::sync::atomic::AtomicUsize,
) {
    crate::infrastructure::register_backend(
        name,
        move |_ctx: &crate::infrastructure::BackendBuildContext| {
            builds.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Err(crate::infrastructure::BackendError::Conversion(
                "the sentinel backend was created".to_string(),
            ))
        },
    );
}

/// A `polypus.DE` built through its Python signature, so these tests do not
/// depend on the order of `DE::new`'s arguments.
pub(super) fn de<'py>(py: Python<'py>, population_size: u32) -> Bound<'py, PyAny> {
    let kwargs = [("generations", 1), ("population_size", population_size)]
        .into_py_dict(py)
        .expect("the kwargs build");
    py.get_type::<DE>()
        .call((), Some(&kwargs))
        .expect("the pyclass instantiates")
}

/// `train` with every argument but these fixed: one dimension, and a
/// stand-in for a Qiskit circuit with one free parameter (all `train` reads
/// of it before the backend exists).
pub(super) fn train_on<'py>(
    py: Python<'py>,
    infrastructure: &str,
    method: Bound<'py, PyAny>,
    expectation_function: Bound<'py, PyAny>,
) -> PyResult<Py<PyAny>> {
    train_with(py, infrastructure, method, expectation_function, None, None)
}

/// [`train_on`] with `final_shots` and `callback`, and no `trace`.
pub(super) fn train_with<'py>(
    py: Python<'py>,
    infrastructure: &str,
    method: Bound<'py, PyAny>,
    expectation_function: Bound<'py, PyAny>,
    final_shots: Option<UnsignedArg<u32>>,
    callback: Option<Bound<'py, PyAny>>,
) -> PyResult<Py<PyAny>> {
    let qc = py
        .eval(c"type('QC', (), {'parameters': ['theta']})()", None, None)
        .expect("the stand-in builds");
    train(
        qc,
        method,
        UnsignedArg::of(16),
        UnsignedArg::of(1),
        Some(UnsignedArg::of(1)),
        expectation_function,
        Some(infrastructure.to_string()),
        Some(UnsignedArg::of(1)),
        Some(UnsignedArg::of(1)),
        "edge".to_string(),
        "automatic",
        None,
        "aer",
        Some(UnsignedArg::of(3)),
        None,
        None,
        None,
        None,
        final_shots,
        callback,
        None,
        None,
        None,
        "wrap",
        None,
        false,
    )
}

/// Stand-ins for a Qiskit feature map and ansatz: what `qml.train` reads of
/// them before the backend exists (`parameters`, `compose`, `num_clbits`,
/// `assign_parameters`).
pub(super) fn fake_qml_circuits(py: Python<'_>) -> (Bound<'_, PyAny>, Bound<'_, PyAny>) {
    let module = PyModule::from_code(
        py,
        c"class Circuit:
    num_clbits = 1
    def __init__(self, *parameters):
        self.parameters = list(parameters)
    def compose(self, other):
        return Circuit(*self.parameters, *other.parameters)
    def assign_parameters(self, values, inplace=False):
        return self
",
        c"fake_qml_circuits.py",
        c"fake_qml_circuits",
    )
    .expect("the module compiles");
    let circuit = module.getattr("Circuit").expect("the class exists");
    (
        circuit.call1(("x",)).expect("a feature map"),
        circuit.call1(("w",)).expect("an ansatz"),
    )
}

/// `qml.train` with every argument but these fixed: one feature, one weight,
/// two training rows.
pub(super) fn qml_train_on<'py>(
    py: Python<'py>,
    infrastructure: &str,
    method: Bound<'py, PyAny>,
    expectation_function: Bound<'py, PyAny>,
) -> PyResult<Py<PyAny>> {
    qml_train_with(py, infrastructure, method, expectation_function, None, None)
}

/// [`qml_train_on`] with `final_shots` and `callback`.
pub(super) fn qml_train_with<'py>(
    py: Python<'py>,
    infrastructure: &str,
    method: Bound<'py, PyAny>,
    expectation_function: Bound<'py, PyAny>,
    final_shots: Option<UnsignedArg<u32>>,
    callback: Option<Bound<'py, PyAny>>,
) -> PyResult<Py<PyAny>> {
    let (feature_map, ansatz) = fake_qml_circuits(py);
    let rows = py.eval(c"[[0.1], [0.2]]", None, None).expect("the rows");
    qml_train(
        feature_map,
        ansatz,
        rows,
        method,
        UnsignedArg::of(16),
        UnsignedArg::of(1),
        Some(UnsignedArg::of(1)),
        expectation_function,
        Some(infrastructure.to_string()),
        Some(UnsignedArg::of(1)),
        Some(UnsignedArg::of(1)),
        "edge".to_string(),
        "automatic",
        None,
        "aer",
        Some(UnsignedArg::of(3)),
        None,
        None,
        None,
        None,
        final_shots,
        callback,
        None,
        None,
        "wrap",
        None,
        false,
    )
}

/// The names the native QML tests build their arguments from: the classes
/// `Encoder`, `Ansatz`, `Readout`, `Model` and `DE`, and `model`, a native
/// one-qubit model (an angle encoder, a `RealAmplitudes` ansatz and a `Z(0)`
/// readout) built through the classes' Python signatures.
pub(super) fn native_qml_globals(py: Python<'_>) -> Bound<'_, PyDict> {
    let globals = [
        ("Encoder", py.get_type::<Encoder>().into_any()),
        ("Ansatz", py.get_type::<Ansatz>().into_any()),
        ("Readout", py.get_type::<PyReadout>().into_any()),
        ("Model", py.get_type::<Model>().into_any()),
        ("DE", py.get_type::<DE>().into_any()),
    ]
    .into_py_dict(py)
    .expect("the globals build");
    let model = py
        .eval(
            c"Model(Encoder(1).angle_encoder('ry'), Ansatz(1).real_amplitudes(1), \
              Readout([[('z', 0)]]))",
            Some(&globals),
            None,
        )
        .expect("the model builds");
    globals.set_item("model", model).expect("model is set");
    globals
}

/// A scratch module holding `qml.expval`, `qml.jacobian`, `qml.vjp` and
/// `qml.kernel_matrix`, so the tests call them through Python with keyword
/// arguments and do not depend on the order of their Rust arguments.
pub(super) fn native_qml_functions(py: Python<'_>) -> Bound<'_, PyModule> {
    let module = PyModule::new(py, "native_qml").expect("the module builds");
    module
        .add_function(wrap_pyfunction!(qml::expval, &module).expect("expval wraps"))
        .expect("expval is added");
    module
        .add_function(wrap_pyfunction!(qml::jacobian, &module).expect("jacobian wraps"))
        .expect("jacobian is added");
    module
        .add_function(wrap_pyfunction!(qml::vjp, &module).expect("vjp wraps"))
        .expect("vjp is added");
    module
        .add_function(wrap_pyfunction!(qml::kernel_matrix, &module).expect("kernel wraps"))
        .expect("kernel_matrix is added");
    module
}

/// A backend whose own default planner it cannot serve (shot distribution it
/// does not support), so no scheduler can be built over it; it counts its
/// closes.
pub(super) struct UnpairableBackend {
    pub(super) closes: Arc<AtomicUsize>,
}

impl QuantumBackend for UnpairableBackend {
    fn run_circuits(
        &self,
        qcs: &[BoundCircuit],
        _params: &RunParams,
    ) -> Result<Vec<Counts>, BackendError> {
        Ok(qcs.iter().map(|_| Counts::new()).collect())
    }

    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities {
            max_concurrency: 1,
            supports_shot_distribution: false,
        }
    }

    fn default_planner(&self) -> Arc<dyn Planner> {
        Arc::new(ShotDistributingPlanner::new(2))
    }

    fn close(&self) {
        self.closes.fetch_add(1, Ordering::SeqCst);
    }
}

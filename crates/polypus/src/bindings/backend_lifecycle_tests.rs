//! Every entry point creates, runs, closes and drops its backend inside
//! `py.detach` (#657, docs/ENGINEERING.md §3).
//!
//! A backend's construction, `close` or `Drop` may wait for a thread of its own
//! that attaches to the interpreter, or that logs while
//! `polypus.log_to_python()` is installed (its sink attaches). Done with the
//! GIL held, that wait never ends. The backend registered here stands in for
//! such a backend: its construction, its `close` and its `Drop` each start a
//! thread that attaches and wait for it for up to [`PROBE_TIMEOUT`]. A wait
//! that times out counts as blocked and the backend goes on, so a regression
//! fails the test instead of hanging it; the probe thread finishes once the GIL
//! is released. Nothing here needs Qiskit, Aer, CUNQA, QMIO or a network.

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use pyo3::prelude::*;
use pyo3::types::{IntoPyDict, PyModule};

use super::circuit::Circuit;
use super::qml::{Ansatz, Encoder, Model, PyReadout};
use super::qml_entry::{qml_predict, qml_train};
use super::run::run_quantum_circuit;
use super::session::Session;
use super::targets::{Aer, Native};
use super::test_support::{de, fake_qml_circuits};
use super::training::train;
use crate::infrastructure::{
    attach_or, register_backend, BackendBuildContext, BackendCapabilities, BackendError,
    BoundCircuit, QuantumBackend, RunParams,
};

/// How long the factory, `close` or `Drop` waits for the probe thread before
/// calling the wait blocked: far more than an uncontended attach takes, even on
/// a loaded runner where other tests take the GIL in between.
const PROBE_TIMEOUT: Duration = Duration::from_secs(5);

/// Taken by every case for its whole run. A case whose backend is created,
/// closed or dropped with the GIL held keeps the GIL for up to three
/// [`PROBE_TIMEOUT`]s (one per probe), which would starve the probes of the
/// cases running beside it and fail them too, hiding which entry point
/// regressed.
fn one_case_at_a_time() -> MutexGuard<'static, ()> {
    static SERIAL: Mutex<()> = Mutex::new(());
    SERIAL.lock().unwrap_or_else(PoisonError::into_inner)
}

/// What happened to the backends one test case registered.
struct Lifecycle {
    /// Backends the factory built.
    builds: AtomicUsize,
    /// `run_circuits` calls.
    runs: AtomicUsize,
    /// `begin_run` calls.
    begins: AtomicUsize,
    /// `close` calls.
    closes: AtomicUsize,
    /// Backends dropped.
    drops: AtomicUsize,
    /// Probes, from the factory, `close` or `Drop`, that did not get the GIL in
    /// time.
    blocked: AtomicUsize,
    /// Run, once, by the first `run_circuits`, while the call holds the
    /// backend.
    on_run: Mutex<Option<Box<dyn FnOnce() + Send>>>,
}

impl Lifecycle {
    const fn new() -> Self {
        Lifecycle {
            builds: AtomicUsize::new(0),
            runs: AtomicUsize::new(0),
            begins: AtomicUsize::new(0),
            closes: AtomicUsize::new(0),
            drops: AtomicUsize::new(0),
            blocked: AtomicUsize::new(0),
            on_run: Mutex::new(None),
        }
    }
}

/// Start a thread that attaches to the interpreter and wait for it, for up to
/// [`PROBE_TIMEOUT`]. It attaches through `attach_or`, as code that runs while
/// detached must (docs/ENGINEERING.md §9).
fn probe(life: &Lifecycle) {
    let (done, finished) = mpsc::channel();
    std::thread::spawn(move || {
        attach_or(|| (), |_py| ());
        // The receiver is gone if the wait timed out.
        let _ = done.send(());
    });
    if finished.recv_timeout(PROBE_TIMEOUT).is_err() {
        life.blocked.fetch_add(1, Ordering::SeqCst);
    }
}

/// A backend that answers every circuit with all its shots on `0`, and whose
/// construction, `close` and `Drop` wait for a thread that attaches.
struct ProbedBackend {
    life: &'static Lifecycle,
    /// `false` offers a concurrency of 0, which the default planner (the
    /// `SequentialPlanner`, which needs at least 1) refuses, so pairing the
    /// backend fails right after it is built.
    pairable: bool,
}

impl QuantumBackend for ProbedBackend {
    fn run_circuits(
        &self,
        qcs: &[BoundCircuit],
        params: &RunParams,
    ) -> Result<Vec<HashMap<String, u64>>, BackendError> {
        self.life.runs.fetch_add(1, Ordering::SeqCst);
        let on_run = self
            .life
            .on_run
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        if let Some(on_run) = on_run {
            on_run();
        }
        Ok(qcs
            .iter()
            .map(|_| HashMap::from([("0".to_string(), u64::from(params.shots))]))
            .collect())
    }

    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities {
            max_concurrency: if self.pairable { usize::MAX } else { 0 },
            supports_shot_distribution: true,
        }
    }

    fn close(&self) {
        self.life.closes.fetch_add(1, Ordering::SeqCst);
        probe(self.life);
    }

    fn begin_run(&self, _params: &RunParams) {
        self.life.begins.fetch_add(1, Ordering::SeqCst);
    }
}

impl Drop for ProbedBackend {
    fn drop(&mut self) {
        self.life.drops.fetch_add(1, Ordering::SeqCst);
        probe(self.life);
    }
}

/// Register `name` as a [`ProbedBackend`] reporting to `life`, whose factory
/// waits for a thread that attaches before returning the backend.
fn register_probed(name: &str, life: &'static Lifecycle, pairable: bool) {
    register_backend(name, move |_ctx: &BackendBuildContext| {
        life.builds.fetch_add(1, Ordering::SeqCst);
        probe(life);
        Ok(Arc::new(ProbedBackend { life, pairable }) as Arc<dyn QuantumBackend>)
    });
}

/// Register `name` as a [`ProbedBackend`] the default planner accepts.
fn register_probed_backend(name: &str, life: &'static Lifecycle) {
    register_probed(name, life, true);
}

/// Register `name` as a [`ProbedBackend`] the default planner refuses.
fn register_unpairable_backend(name: &str, life: &'static Lifecycle) {
    register_probed(name, life, false);
}

/// Assert that the entry point reached the backend, and created, closed and
/// dropped it before returning, with the GIL released each time. `what` names
/// the case.
fn assert_detached_lifecycle(what: &str, life: &Lifecycle) {
    assert_eq!(
        life.builds.load(Ordering::SeqCst),
        1,
        "{what}: backends built"
    );
    assert!(
        life.runs.load(Ordering::SeqCst) >= 1,
        "{what}: the backend never ran a circuit, so this case checks nothing"
    );
    assert!(life.closes.load(Ordering::SeqCst) >= 1, "{what}: closes");
    assert_eq!(
        life.begins.load(Ordering::SeqCst),
        1,
        "{what}: a backend built for one run sees begin_run once"
    );
    assert_eq!(
        life.drops.load(Ordering::SeqCst),
        1,
        "{what}: the backend must be dropped before the entry point returns"
    );
    assert_eq!(
        life.blocked.load(Ordering::SeqCst),
        0,
        "{what}: the backend was created, closed or dropped with the GIL held"
    );
}

/// Assert that the entry point failed pairing its backend (`err`), built the
/// backend once, ran nothing and dropped it before returning, closing it
/// `closes` times, with the GIL released throughout. `what` names the case.
fn assert_detached_failed_creation(what: &str, err: &PyErr, life: &Lifecycle, closes: usize) {
    assert!(
        err.to_string().contains("needs a concurrency of at least"),
        "{what}: the call must fail pairing the backend, not before: {err}"
    );
    assert_eq!(
        life.builds.load(Ordering::SeqCst),
        1,
        "{what}: backends built"
    );
    assert_eq!(life.runs.load(Ordering::SeqCst), 0, "{what}: runs");
    assert_eq!(life.closes.load(Ordering::SeqCst), closes, "{what}: closes");
    assert_eq!(
        life.drops.load(Ordering::SeqCst),
        1,
        "{what}: the backend must be dropped before the entry point returns"
    );
    assert_eq!(
        life.blocked.load(Ordering::SeqCst),
        0,
        "{what}: the backend was created, closed or dropped with the GIL held"
    );
}

/// A scratch module holding the entry points under test, so each is called
/// through Python with keyword arguments and these tests do not depend on the
/// order of its Rust arguments.
fn entry_points(py: Python<'_>) -> Bound<'_, PyModule> {
    let module = PyModule::new(py, "backend_lifecycle").expect("the module builds");
    module
        .add_function(wrap_pyfunction!(train, &module).expect("train wraps"))
        .expect("train is added");
    module
        .add_function(wrap_pyfunction!(run_quantum_circuit, &module).expect("run wraps"))
        .expect("run is added");
    let qml = PyModule::new(py, "qml").expect("the module builds");
    qml.add_function(wrap_pyfunction!(qml_train, &qml).expect("qml.train wraps"))
        .expect("qml.train is added");
    qml.add_function(wrap_pyfunction!(qml_predict, &qml).expect("qml.predict wraps"))
        .expect("qml.predict is added");
    module.add_submodule(&qml).expect("qml is added");
    module
}

/// `n` as a Python `int`.
fn int(py: Python<'_>, n: u32) -> Bound<'_, PyAny> {
    n.into_pyobject(py).expect("an int converts").into_any()
}

/// `s` as a Python `str`.
fn text<'py>(py: Python<'py>, s: &str) -> Bound<'py, PyAny> {
    s.into_pyobject(py).expect("a str converts").into_any()
}

/// A one-qubit `polypus.Circuit` with one free parameter.
fn one_parameter_circuit(py: Python<'_>) -> Bound<'_, PyAny> {
    let inner = polypus_circuit::ParameterizedCircuit::new(1)
        .ry(0, polypus_circuit::GateParam::Param(0))
        .measure_all();
    Py::new(py, Circuit { inner })
        .expect("the pyclass instantiates")
        .into_bound(py)
        .into_any()
}

/// A native one-qubit model: an angle encoder, a `RealAmplitudes` ansatz and a
/// `Z(0)` readout, built through the classes' Python signatures.
fn native_model(py: Python<'_>) -> Bound<'_, PyAny> {
    let globals = [
        ("Encoder", py.get_type::<Encoder>().into_any()),
        ("Ansatz", py.get_type::<Ansatz>().into_any()),
        ("Readout", py.get_type::<PyReadout>().into_any()),
        ("Model", py.get_type::<Model>().into_any()),
    ]
    .into_py_dict(py)
    .expect("the globals build");
    py.eval(
        c"Model(Encoder(1).angle_encoder('ry'), Ansatz(1).real_amplitudes(1), \
          Readout([[('z', 0)]]))",
        Some(&globals),
        None,
    )
    .expect("the model builds")
}

/// `train` creates, closes and drops its backend with the GIL released. Fails
/// before #657: it created the backend before `py.detach`, closed it after and
/// dropped it on return.
#[test]
fn train_closes_and_drops_its_backend_detached() {
    static LIFE: Lifecycle = Lifecycle::new();
    register_probed_backend("lifecycle-train", &LIFE);
    let _serial = one_case_at_a_time();
    Python::initialize();
    Python::attach(|py| {
        let cost = py.eval(c"lambda bits: 0.0", None, None).unwrap();
        let kwargs = [
            ("qc", one_parameter_circuit(py)),
            ("method", de(py, 4)),
            ("shots", int(py, 16)),
            ("n_qpus", int(py, 1)),
            ("dimensions", int(py, 1)),
            ("expectation_function", cost),
            ("infrastructure", text(py, "lifecycle-train")),
            ("nodes", int(py, 1)),
            ("cores_per_qpu", int(py, 1)),
            ("id", text(py, "lifecycle")),
            ("seed", int(py, 3)),
        ]
        .into_py_dict(py)
        .unwrap();
        let result = entry_points(py)
            .getattr("train")
            .unwrap()
            .call((), Some(&kwargs));
        result.expect("train completes on the probed backend");
        assert_detached_lifecycle("train", &LIFE);
    });
}

/// `qml.train` creates, closes and drops its backend with the GIL released.
/// Fails before #657, as `train` does.
#[test]
fn qml_train_closes_and_drops_its_backend_detached() {
    static LIFE: Lifecycle = Lifecycle::new();
    register_probed_backend("lifecycle-qml-train", &LIFE);
    let _serial = one_case_at_a_time();
    Python::initialize();
    Python::attach(|py| {
        let (feature_map, ansatz) = fake_qml_circuits(py);
        let rows = py.eval(c"[[0.1], [0.2]]", None, None).unwrap();
        let cost = py.eval(c"lambda bits: 0.0", None, None).unwrap();
        let kwargs = [
            ("feature_map", feature_map),
            ("ansatz", ansatz),
            ("x_train", rows),
            ("method", de(py, 4)),
            ("shots", int(py, 16)),
            ("n_qpus", int(py, 1)),
            ("dimensions", int(py, 1)),
            ("expectation_function", cost),
            ("infrastructure", text(py, "lifecycle-qml-train")),
            ("nodes", int(py, 1)),
            ("cores_per_qpu", int(py, 1)),
            ("id", text(py, "lifecycle")),
            ("seed", int(py, 3)),
        ]
        .into_py_dict(py)
        .unwrap();
        let qml = entry_points(py).getattr("qml").unwrap();
        let result = qml.getattr("train").unwrap().call((), Some(&kwargs));
        result.expect("qml.train completes on the probed backend");
        assert_detached_lifecycle("qml.train", &LIFE);
    });
}

/// `Model.fit` creates, closes and drops its backend with the GIL released.
/// Fails before #657, as `train` does.
#[test]
fn model_fit_closes_and_drops_its_backend_detached() {
    static LIFE: Lifecycle = Lifecycle::new();
    register_probed_backend("lifecycle-fit", &LIFE);
    let _serial = one_case_at_a_time();
    Python::initialize();
    Python::attach(|py| {
        let rows = py.eval(c"[[0.1], [0.2]]", None, None).unwrap();
        let kwargs = [
            ("method", de(py, 4)),
            ("shots", int(py, 16)),
            ("infrastructure", text(py, "lifecycle-fit")),
            ("seed", int(py, 3)),
        ]
        .into_py_dict(py)
        .unwrap();
        let result = native_model(py).call_method("fit", (rows,), Some(&kwargs));
        result.expect("Model.fit completes on the probed backend");
        assert_detached_lifecycle("Model.fit", &LIFE);
    });
}

/// `train` creates and drops a backend it cannot pair with its planner with
/// the GIL released, before the pairing error returns; `prepare::scheduler`
/// drops that backend without closing it. Fails before #657: it created the
/// backend, and dropped it on that error, before `py.detach`.
#[test]
fn train_drops_an_unpairable_backend_detached() {
    static LIFE: Lifecycle = Lifecycle::new();
    register_unpairable_backend("lifecycle-train-unpairable", &LIFE);
    let _serial = one_case_at_a_time();
    Python::initialize();
    Python::attach(|py| {
        let cost = py.eval(c"lambda bits: 0.0", None, None).unwrap();
        let kwargs = [
            ("qc", one_parameter_circuit(py)),
            ("method", de(py, 4)),
            ("shots", int(py, 16)),
            ("n_qpus", int(py, 1)),
            ("dimensions", int(py, 1)),
            ("expectation_function", cost),
            ("infrastructure", text(py, "lifecycle-train-unpairable")),
            ("nodes", int(py, 1)),
            ("cores_per_qpu", int(py, 1)),
            ("id", text(py, "lifecycle")),
            ("seed", int(py, 3)),
        ]
        .into_py_dict(py)
        .unwrap();
        let result = entry_points(py)
            .getattr("train")
            .unwrap()
            .call((), Some(&kwargs));
        let err = result.expect_err("train cannot pair the backend");
        assert_detached_failed_creation("train", &err, &LIFE, 0);
    });
}

/// `qml.train` creates and drops a backend it cannot pair with its planner
/// with the GIL released, before the pairing error returns, without closing
/// it, as `train` does. Fails before #657, as `train` does.
#[test]
fn qml_train_drops_an_unpairable_backend_detached() {
    static LIFE: Lifecycle = Lifecycle::new();
    register_unpairable_backend("lifecycle-qml-train-unpairable", &LIFE);
    let _serial = one_case_at_a_time();
    Python::initialize();
    Python::attach(|py| {
        let (feature_map, ansatz) = fake_qml_circuits(py);
        let rows = py.eval(c"[[0.1], [0.2]]", None, None).unwrap();
        let cost = py.eval(c"lambda bits: 0.0", None, None).unwrap();
        let kwargs = [
            ("feature_map", feature_map),
            ("ansatz", ansatz),
            ("x_train", rows),
            ("method", de(py, 4)),
            ("shots", int(py, 16)),
            ("n_qpus", int(py, 1)),
            ("dimensions", int(py, 1)),
            ("expectation_function", cost),
            ("infrastructure", text(py, "lifecycle-qml-train-unpairable")),
            ("nodes", int(py, 1)),
            ("cores_per_qpu", int(py, 1)),
            ("id", text(py, "lifecycle")),
            ("seed", int(py, 3)),
        ]
        .into_py_dict(py)
        .unwrap();
        let qml = entry_points(py).getattr("qml").unwrap();
        let result = qml.getattr("train").unwrap().call((), Some(&kwargs));
        let err = result.expect_err("qml.train cannot pair the backend");
        assert_detached_failed_creation("qml.train", &err, &LIFE, 0);
    });
}

/// `Model.fit` creates, closes and drops a backend it cannot pair with its
/// planner with the GIL released, before the pairing error returns;
/// `scheduler_over` closes that backend so nothing it holds outlives the call.
/// Fails before #657: it created, closed and dropped the backend on that error
/// before `py.detach`.
#[test]
fn model_fit_closes_and_drops_an_unpairable_backend_detached() {
    static LIFE: Lifecycle = Lifecycle::new();
    register_unpairable_backend("lifecycle-fit-unpairable", &LIFE);
    let _serial = one_case_at_a_time();
    Python::initialize();
    Python::attach(|py| {
        let rows = py.eval(c"[[0.1], [0.2]]", None, None).unwrap();
        let kwargs = [
            ("method", de(py, 4)),
            ("shots", int(py, 16)),
            ("infrastructure", text(py, "lifecycle-fit-unpairable")),
            ("seed", int(py, 3)),
        ]
        .into_py_dict(py)
        .unwrap();
        let result = native_model(py).call_method("fit", (rows,), Some(&kwargs));
        let err = result.expect_err("Model.fit cannot pair the backend");
        assert_detached_failed_creation("Model.fit", &err, &LIFE, 1);
    });
}

/// `run_quantum_circuit` creates, closes and drops its backend with the GIL
/// released. Regression guard: already detached before #657, so this passes
/// there too; it keeps the backend's life from moving out of the `detach`.
#[test]
fn run_quantum_circuit_closes_and_drops_its_backend_detached() {
    static LIFE: Lifecycle = Lifecycle::new();
    register_probed_backend("lifecycle-run", &LIFE);
    let _serial = one_case_at_a_time();
    Python::initialize();
    Python::attach(|py| {
        let qasm = "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[1];\ncreg c[1];\n\
                    measure q -> c;\n";
        let kwargs = [
            ("qc", text(py, qasm)),
            ("shots", int(py, 16)),
            ("infrastructure", text(py, "lifecycle-run")),
            ("seed", int(py, 3)),
        ]
        .into_py_dict(py)
        .unwrap();
        let result = entry_points(py)
            .getattr("run_quantum_circuit")
            .unwrap()
            .call((), Some(&kwargs));
        result.expect("run_quantum_circuit completes on the probed backend");
        assert_detached_lifecycle("run_quantum_circuit", &LIFE);
    });
}

/// `qml.predict` creates, closes and drops its backend with the GIL released.
/// Regression guard: already detached before #657, so this passes there too;
/// it keeps the backend's life from moving out of the `detach`.
#[test]
fn qml_predict_closes_and_drops_its_backend_detached() {
    static LIFE: Lifecycle = Lifecycle::new();
    register_probed_backend("lifecycle-qml-predict", &LIFE);
    let _serial = one_case_at_a_time();
    Python::initialize();
    Python::attach(|py| {
        let (feature_map, ansatz) = fake_qml_circuits(py);
        let rows = py.eval(c"[[0.1], [0.2]]", None, None).unwrap();
        let kwargs = [
            ("feature_map", feature_map),
            ("ansatz", ansatz),
            ("x", rows),
            ("params", vec![0.5].into_pyobject(py).unwrap().into_any()),
            ("shots", int(py, 16)),
            ("infrastructure", text(py, "lifecycle-qml-predict")),
            ("seed", int(py, 3)),
        ]
        .into_py_dict(py)
        .unwrap();
        let qml = entry_points(py).getattr("qml").unwrap();
        let result = qml.getattr("predict").unwrap().call((), Some(&kwargs));
        result.expect("qml.predict completes on the probed backend");
        assert_detached_lifecycle("qml.predict", &LIFE);
    });
}

/// A scheduler holding a [`ProbedBackend`] reporting to `life`, over
/// `target`, that a call running on it closes from its first
/// `run_circuits`, as another thread would.
fn closed_mid_call<'py>(
    py: Python<'py>,
    target: Bound<'py, PyAny>,
    life: &'static Lifecycle,
) -> Bound<'py, Session> {
    let backend = Arc::new(ProbedBackend {
        life,
        pairable: true,
    });
    let scheduler = Bound::new(py, Session::holding(target, 1, backend)).unwrap();
    let handle = scheduler.clone().unbind();
    *life.on_run.lock().unwrap_or_else(PoisonError::into_inner) = Some(Box::new(move || {
        attach_or(
            || panic!("the probed run cannot attach to close its scheduler"),
            |py| {
                handle
                    .bind(py)
                    .call_method0("close")
                    .expect("close succeeds");
            },
        );
    }));
    scheduler
}

/// Assert that the scheduler's backend ran, then was closed once and dropped
/// when the call returned, with the GIL released, and never built by the
/// factory. `what` names the case.
fn assert_closed_mid_call(what: &str, scheduler: &Bound<'_, Session>, life: &Lifecycle) {
    let closed: bool = scheduler.getattr("closed").unwrap().extract().unwrap();
    assert!(closed, "{what}: the scheduler is closed");
    assert_eq!(life.builds.load(Ordering::SeqCst), 0, "{what}: builds");
    assert!(life.runs.load(Ordering::SeqCst) >= 1, "{what}: runs");
    assert_eq!(life.begins.load(Ordering::SeqCst), 1, "{what}: begin_run");
    assert_eq!(life.closes.load(Ordering::SeqCst), 1, "{what}: closes");
    assert_eq!(
        life.drops.load(Ordering::SeqCst),
        1,
        "{what}: the backend must be dropped before the entry point returns"
    );
    assert_eq!(
        life.blocked.load(Ordering::SeqCst),
        0,
        "{what}: the scheduler's backend was closed or dropped with the GIL held"
    );
}

/// `train` on a `polypus.Scheduler` closed while it runs closes and drops
/// the scheduler's backend when it returns, with the GIL released (#437).
#[test]
fn train_closes_and_drops_a_scheduler_closed_mid_call_detached() {
    static LIFE: Lifecycle = Lifecycle::new();
    let _serial = one_case_at_a_time();
    Python::initialize();
    Python::attach(|py| {
        let target = py.get_type::<Native>().call0().unwrap();
        let scheduler = closed_mid_call(py, target, &LIFE);
        let cost = py.eval(c"lambda bits: 0.0", None, None).unwrap();
        let kwargs = [
            ("qc", one_parameter_circuit(py)),
            ("method", de(py, 4)),
            ("shots", int(py, 16)),
            ("dimensions", int(py, 1)),
            ("expectation_function", cost),
            ("id", text(py, "lifecycle")),
            ("seed", int(py, 3)),
            ("scheduler", scheduler.clone().into_any()),
        ]
        .into_py_dict(py)
        .unwrap();
        let result = entry_points(py)
            .getattr("train")
            .unwrap()
            .call((), Some(&kwargs));
        result.expect("train completes on the scheduler's backend");
        assert_closed_mid_call("train", &scheduler, &LIFE);
    });
}

/// `qml.train` on a `polypus.Scheduler` closed while it runs closes and
/// drops the scheduler's backend when it returns, with the GIL released
/// (#437).
#[test]
fn qml_train_closes_and_drops_a_scheduler_closed_mid_call_detached() {
    static LIFE: Lifecycle = Lifecycle::new();
    let _serial = one_case_at_a_time();
    Python::initialize();
    Python::attach(|py| {
        let target = py.get_type::<Aer>().call0().unwrap();
        let scheduler = closed_mid_call(py, target, &LIFE);
        let (feature_map, ansatz) = fake_qml_circuits(py);
        let rows = py.eval(c"[[0.1], [0.2]]", None, None).unwrap();
        let cost = py.eval(c"lambda bits: 0.0", None, None).unwrap();
        let kwargs = [
            ("feature_map", feature_map),
            ("ansatz", ansatz),
            ("x_train", rows),
            ("method", de(py, 4)),
            ("shots", int(py, 16)),
            ("dimensions", int(py, 1)),
            ("expectation_function", cost),
            ("id", text(py, "lifecycle")),
            ("seed", int(py, 3)),
            ("scheduler", scheduler.clone().into_any()),
        ]
        .into_py_dict(py)
        .unwrap();
        let qml = entry_points(py).getattr("qml").unwrap();
        let result = qml.getattr("train").unwrap().call((), Some(&kwargs));
        result.expect("qml.train completes on the scheduler's backend");
        assert_closed_mid_call("qml.train", &scheduler, &LIFE);
    });
}

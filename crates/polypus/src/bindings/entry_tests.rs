//! What the four Python entry points (`run_quantum_circuit`, `train`,
//! `qml.train`, `qml.predict`) raise when a circuit cannot run where it is
//! sent, and in which order their checks fail; and the order in which the
//! native QML entry points (`Model.fit`, `TrainedModel.predict` and `run`,
//! `qml.expval`, `qml.jacobian`, `qml.vjp` and `qml.kernel_matrix`) check
//! their arguments, every one before the backend exists.
//!
//! The messages are pinned in full and per entry point, so a shared helper
//! cannot change one without a test failing. A circuit that is accepted is
//! sent to a registered sentinel backend, whose creation fails with a known
//! message, or stopped by the next check, so nothing here needs Qiskit, Aer,
//! CUNQA or a QPU. A rejection on the native backend or QMIO builds no
//! sentinel, so the rejection tests on those two also count, with
//! `prepare::take_backend_builds`, every backend the entry point tried to
//! build on the test's thread. On QMIO that count proves the order only with
//! `--features qmio` (`just test-qmio`): without it QMIO cannot be built at
//! all, and a check moved behind the backend changes the message instead.

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};

use pyo3::types::PyString;

use super::extract::UnsignedArg;
use super::prepare::take_backend_builds;
use super::test_support::{
    de, fake_qml_circuits, native_qml_functions, native_qml_globals, qml_train_on, qml_train_with,
    register_sentinel_backend, train_on, train_with,
};
use super::*;

/// The class name and the text (`str(exc)`) of `err`.
fn class_and_message(py: Python<'_>, err: &PyErr) -> (String, String) {
    let class = err
        .get_type(py)
        .name()
        .expect("an exception type has a name")
        .to_string();
    (class, err.value(py).to_string())
}

/// The `(class, message)` of a call that must fail.
fn failure(py: Python<'_>, result: PyResult<Py<PyAny>>) -> (String, String) {
    match result {
        Ok(_) => panic!("the call must fail"),
        Err(err) => class_and_message(py, &err),
    }
}

/// Assert that `result` failed with a `polypus.ConfigurationError` reading
/// exactly `message`.
fn assert_rejected(py: Python<'_>, result: PyResult<Py<PyAny>>, message: &str) {
    let (class, text) = failure(py, result);
    assert_eq!(class, "ConfigurationError", "{text}");
    assert_eq!(text, message);
}

/// What a backend registered with [`register_sentinel_backend`] fails with.
const SENTINEL_MESSAGE: &str = "the sentinel backend was created";

/// Assert that `result` failed creating the sentinel backend: the circuit
/// passed every check before it.
fn assert_reached_backend(py: Python<'_>, result: PyResult<Py<PyAny>>) {
    let (_, text) = failure(py, result);
    assert!(text.contains(SENTINEL_MESSAGE), "{text}");
}

/// A stand-in for a Qiskit `QuantumCircuit` with no free parameters: neither a
/// `polypus.Circuit` nor a `str`, which is all the entry points look at.
fn qiskit_circuit(py: Python<'_>) -> Bound<'_, PyAny> {
    py.eval(c"type('QC', (), {'parameters': []})()", None, None)
        .expect("the stand-in builds")
}

/// A stand-in for a Qiskit `QuantumCircuit` with one free parameter, the
/// template `train` binds a one-dimensional candidate to.
fn qiskit_template(py: Python<'_>) -> Bound<'_, PyAny> {
    py.eval(c"type('QC', (), {'parameters': ['theta']})()", None, None)
        .expect("the stand-in builds")
}

/// A `polypus.Circuit` wrapping `circuit`.
fn native_circuit(
    py: Python<'_>,
    circuit: polypus_circuit::ParameterizedCircuit,
) -> Bound<'_, PyAny> {
    Py::new(
        py,
        Circuit {
            inner: circuit,
            block: None,
        },
    )
    .expect("the pyclass instantiates")
    .into_bound(py)
    .into_any()
}

/// A one-qubit, parameter-free `polypus.Circuit`.
fn bound_native_circuit(py: Python<'_>) -> Bound<'_, PyAny> {
    native_circuit(
        py,
        polypus_circuit::ParameterizedCircuit::new(1)
            .x(0)
            .measure_all(),
    )
}

/// A one-parameter `polypus.Circuit` that `polypus.Rotosolve` refuses (a
/// controlled rotation), so a `train` that gets past the circuit checks stops
/// at the Rotosolve check, before any backend exists.
fn rotosolve_refused_circuit(py: Python<'_>) -> Bound<'_, PyAny> {
    native_circuit(
        py,
        polypus_circuit::ParameterizedCircuit::new(2)
            .crx(0, 1, polypus_circuit::GateParam::Param(0))
            .measure_all(),
    )
}

/// The start of the Rotosolve rejection of [`rotosolve_refused_circuit`].
const ROTOSOLVE_REFUSED: &str = "polypus.Rotosolve cannot train this circuit";

/// A `polypus.Rotosolve` with its defaults but the seed.
fn rotosolve_method(py: Python<'_>) -> Bound<'_, PyAny> {
    Py::new(
        py,
        Rotosolve::new(
            UnsignedArg::of(7),
            UnsignedArg::of(3),
            0.25,
            UnsignedArg::of(4),
            None,
        )
        .expect("valid settings"),
    )
    .expect("the pyclass instantiates")
    .into_bound(py)
    .into_any()
}

/// `run_quantum_circuit(qc, shots, infrastructure, backend=backend, seed=seed)`.
fn run_case(
    qc: Bound<'_, PyAny>,
    shots: u32,
    infrastructure: &str,
    backend: &str,
    seed: Option<u64>,
) -> PyResult<Py<PyAny>> {
    run_quantum_circuit(
        qc,
        UnsignedArg::of(shots),
        Some(infrastructure.to_string()),
        UnsignedArg::of(1),
        None,
        None,
        "automatic",
        None,
        backend,
        seed.map(UnsignedArg::of),
        None,
        None,
        None,
        None,
        None,
    )
}

/// `train` of a one-dimensional `qc` with `method`, a callable cost and
/// `callback`, on `infrastructure`/`backend`.
fn train_case<'py>(
    py: Python<'py>,
    qc: Bound<'py, PyAny>,
    method: Bound<'py, PyAny>,
    shots: u32,
    infrastructure: &str,
    backend: &str,
    callback: Option<Bound<'py, PyAny>>,
) -> PyResult<Py<PyAny>> {
    let cost = py.eval(c"lambda bits: 0.0", None, None).unwrap();
    train(
        qc,
        method,
        UnsignedArg::of(shots),
        UnsignedArg::of(1),
        Some(UnsignedArg::of(1)),
        cost,
        Some(infrastructure.to_string()),
        Some(UnsignedArg::of(1)),
        Some(UnsignedArg::of(1)),
        "edge".to_string(),
        "automatic",
        None,
        backend,
        Some(UnsignedArg::of(3)),
        None,
        None,
        None,
        None,
        None,
        callback,
        None,
        None,
        None,
        "wrap",
        None,
        false,
    )
}

/// `qml.train` of the [`fake_qml_circuits`] on two rows, with `method` and
/// `dimensions`.
fn qml_train_case<'py>(
    py: Python<'py>,
    method: Bound<'py, PyAny>,
    shots: u32,
    dimensions: u32,
    infrastructure: &str,
    backend: &str,
) -> PyResult<Py<PyAny>> {
    let (feature_map, ansatz) = fake_qml_circuits(py);
    let rows = py.eval(c"[[0.1], [0.2]]", None, None).unwrap();
    let cost = py.eval(c"lambda bits: 0.0", None, None).unwrap();
    qml_train(
        feature_map,
        ansatz,
        rows,
        method,
        UnsignedArg::of(shots),
        UnsignedArg::of(1),
        Some(UnsignedArg::of(dimensions)),
        cost,
        Some(infrastructure.to_string()),
        Some(UnsignedArg::of(1)),
        Some(UnsignedArg::of(1)),
        "edge".to_string(),
        "automatic",
        None,
        backend,
        Some(UnsignedArg::of(3)),
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        "wrap",
        None,
        false,
    )
}

/// `qml.predict` of the [`fake_qml_circuits`] on two rows, with `params`.
fn qml_predict_case(
    py: Python<'_>,
    params: Vec<f64>,
    shots: u32,
    infrastructure: &str,
    backend: &str,
) -> PyResult<Py<PyAny>> {
    let (feature_map, ansatz) = fake_qml_circuits(py);
    let rows = py.eval(c"[[0.1], [0.2]]", None, None).unwrap();
    qml_predict(
        feature_map,
        ansatz,
        rows,
        params,
        UnsignedArg::of(shots),
        Some(infrastructure.to_string()),
        UnsignedArg::of(1),
        None,
        None,
        "automatic",
        None,
        backend,
        Some(UnsignedArg::of(3)),
        None,
        None,
    )
}

const RUN_NATIVE: &str = "the native 'polypus' backend cannot execute a Qiskit QuantumCircuit; \
     pass a polypus.Circuit or an OpenQASM 2.0 string, or use backend=\"aer\"";
const RUN_QMIO: &str = "the 'qmio' infrastructure runs entirely in Rust (GIL-free) and cannot \
     serialize a Qiskit QuantumCircuit; pass a polypus.Circuit or an OpenQASM 2.0 string";
const TRAIN_NATIVE: &str = "the native 'polypus' backend requires a native polypus.Circuit; \
     got a Qiskit circuit. Build it with polypus.Circuit or use backend=\"aer\"";
const TRAIN_QMIO: &str = "the 'qmio' infrastructure requires a native polypus.Circuit (GIL-free \
     serialization); got a Qiskit circuit. Build it with polypus.Circuit";
const QML_TRAIN_NATIVE: &str = "the native 'polypus' backend is not supported for qml.train \
     (feature maps and ansätze are Qiskit circuits); use backend=\"aer\"";
const QML_PREDICT_NATIVE: &str = "the native 'polypus' backend is not supported for qml.predict \
     (feature maps and ansätze are Qiskit circuits); use backend=\"aer\"";
const QML_QMIO: &str = "the 'qmio' infrastructure runs entirely in Rust (GIL-free) and cannot \
     serialize the Qiskit circuits of a QML model";

/// `run_quantum_circuit`: a Qiskit circuit is refused on the native backend
/// and on QMIO with each one's message, and reaches any other backend; a
/// native circuit is accepted everywhere.
#[test]
fn run_quantum_circuit_refuses_a_qiskit_circuit_on_native_and_qmio() {
    static BUILDS: AtomicUsize = AtomicUsize::new(0);
    register_sentinel_backend("sentinel-rule-run", &BUILDS);
    take_backend_builds();
    Python::initialize();
    Python::attach(|py| {
        let qasm = PyString::new(py, "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[1];\ncreg c[1];\nx q[0];\nmeasure q -> c;\n").into_any();

        // Native backend.
        assert_rejected(
            py,
            run_case(qiskit_circuit(py), 8, "local", "polypus", Some(1)),
            RUN_NATIVE,
        );
        assert_eq!(take_backend_builds(), 0, "refused, then built a backend");
        for native in [bound_native_circuit(py), qasm.clone()] {
            let result = run_case(native, 8, "local", "polypus", Some(1))
                .expect("a native circuit runs on the native backend");
            let counts = result
                .bind(py)
                .getattr("merged_counts")
                .unwrap()
                .extract::<HashMap<String, u64>>()
                .unwrap();
            assert_eq!(counts, HashMap::from([("1".to_string(), 8)]));
            assert_eq!(take_backend_builds(), 1, "one native backend per run");
        }

        // QMIO: a native circuit passes the rule and is stopped by the seed
        // check right after it, before anything is built.
        assert_rejected(
            py,
            run_case(qiskit_circuit(py), 8, "qmio", "openqasm", None),
            RUN_QMIO,
        );
        assert_eq!(take_backend_builds(), 0, "refused, then built a backend");
        for native in [bound_native_circuit(py), qasm.clone()] {
            assert_rejected(
                py,
                run_case(native, 8, "qmio", "openqasm", Some(1)),
                "seed is not supported for the 'qmio' infrastructure (real quantum hardware)",
            );
            assert_eq!(take_backend_builds(), 0, "refused, then built a backend");
        }

        // Any other backend: every circuit reaches it, once.
        for qc in [qiskit_circuit(py), bound_native_circuit(py), qasm] {
            assert_reached_backend(py, run_case(qc, 8, "sentinel-rule-run", "aer", Some(1)));
        }
        assert_eq!(BUILDS.load(Ordering::SeqCst), 3);
        assert_eq!(take_backend_builds(), 3);
    });
}

/// `run_quantum_circuit` checks, in this order: `shots`/`n_qpus`, that the
/// circuit is bound, QMIO, the native backend, and last the QMIO seed.
#[test]
fn run_quantum_circuit_checks_in_a_fixed_order() {
    take_backend_builds();
    Python::initialize();
    Python::attach(|py| {
        assert_rejected(
            py,
            run_case(qiskit_circuit(py), 0, "local", "polypus", Some(1)),
            "shots must be >= 1, got 0",
        );
        let unbound = py
            .eval(c"type('QC', (), {'parameters': ['t']})()", None, None)
            .unwrap();
        assert_rejected(
            py,
            run_case(unbound, 8, "local", "polypus", Some(1)),
            "circuit has unbound parameters and cannot be executed directly: t. Bind values \
             first via QuantumCircuit.assign_parameters or use polypus.train",
        );
        // On QMIO `backend` is a program format, not a device, and the QMIO
        // rule comes before the native one (#617).
        assert_rejected(
            py,
            run_case(qiskit_circuit(py), 8, "qmio", "polypus", Some(1)),
            RUN_QMIO,
        );
        assert_rejected(
            py,
            run_case(qiskit_circuit(py), 8, "qmio", "openqasm", Some(1)),
            RUN_QMIO,
        );
        assert_eq!(take_backend_builds(), 0, "a refused call built a backend");
    });
}

/// `train`: a Qiskit circuit is refused on the native backend and on QMIO
/// with each one's message, and reaches any other backend; a native circuit
/// is accepted everywhere.
#[test]
fn train_refuses_a_qiskit_circuit_on_native_and_qmio() {
    static BUILDS: AtomicUsize = AtomicUsize::new(0);
    register_sentinel_backend("sentinel-rule-train", &BUILDS);
    take_backend_builds();
    Python::initialize();
    Python::attach(|py| {
        for (infrastructure, backend, message) in [
            ("local", "polypus", TRAIN_NATIVE),
            ("qmio", "openqasm", TRAIN_QMIO),
        ] {
            assert_rejected(
                py,
                train_case(
                    py,
                    qiskit_template(py),
                    de(py, 4),
                    16,
                    infrastructure,
                    backend,
                    None,
                ),
                message,
            );
            assert_eq!(
                take_backend_builds(),
                0,
                "{infrastructure}: refused, then built a backend"
            );
            // A native circuit passes the rule and is stopped by the
            // Rotosolve check right after it, before anything is built.
            let (class, text) = failure(
                py,
                train_case(
                    py,
                    rotosolve_refused_circuit(py),
                    rotosolve_method(py),
                    16,
                    infrastructure,
                    backend,
                    None,
                ),
            );
            assert_eq!(class, "ConfigurationError", "{text}");
            assert!(text.starts_with(ROTOSOLVE_REFUSED), "{text}");
            assert_eq!(
                take_backend_builds(),
                0,
                "{infrastructure}: refused, then built a backend"
            );
        }
        for qc in [qiskit_template(py), rotosolve_refused_circuit(py)] {
            assert_reached_backend(
                py,
                train_case(py, qc, de(py, 4), 16, "sentinel-rule-train", "aer", None),
            );
        }
        assert_eq!(BUILDS.load(Ordering::SeqCst), 2);
        assert_eq!(take_backend_builds(), 2);
    });
}

/// `train` checks, in this order: `shots`/`n_qpus`, the optimizer, the
/// `callback`, QMIO and the native backend.
#[test]
fn train_checks_in_a_fixed_order() {
    take_backend_builds();
    Python::initialize();
    Python::attach(|py| {
        let not_callable = py.eval(c"'checkpoint.json'", None, None).unwrap();
        assert_rejected(
            py,
            train_case(
                py,
                qiskit_template(py),
                de(py, 3),
                0,
                "local",
                "polypus",
                Some(not_callable.clone()),
            ),
            "shots must be >= 1, got 0",
        );
        let (class, text) = failure(
            py,
            train_case(
                py,
                qiskit_template(py),
                de(py, 3),
                16,
                "local",
                "polypus",
                Some(not_callable.clone()),
            ),
        );
        assert_eq!(class, "ConfigurationError", "{text}");
        assert!(text.contains("population_size"), "{text}");
        let (class, text) = failure(
            py,
            train_case(
                py,
                qiskit_template(py),
                de(py, 4),
                16,
                "local",
                "polypus",
                Some(not_callable),
            ),
        );
        assert_eq!(class, "TypeError", "{text}");
        assert!(
            text.starts_with("callback must be a callable or None"),
            "{text}"
        );
        assert_rejected(
            py,
            train_case(
                py,
                qiskit_template(py),
                de(py, 4),
                16,
                "qmio",
                "polypus",
                None,
            ),
            TRAIN_QMIO,
        );
        assert_eq!(take_backend_builds(), 0, "a refused call built a backend");
    });
}

/// `qml.train` and `qml.predict` refuse the native backend and QMIO with
/// their own messages, whatever the model, and reach any other backend.
#[test]
fn qml_entry_points_refuse_native_and_qmio() {
    static BUILDS: AtomicUsize = AtomicUsize::new(0);
    register_sentinel_backend("sentinel-rule-qml", &BUILDS);
    take_backend_builds();
    Python::initialize();
    Python::attach(|py| {
        assert_rejected(
            py,
            qml_train_case(py, de(py, 4), 16, 1, "local", "polypus"),
            QML_TRAIN_NATIVE,
        );
        assert_eq!(take_backend_builds(), 0, "refused, then built a backend");
        assert_rejected(
            py,
            qml_train_case(py, de(py, 4), 16, 1, "qmio", "openqasm"),
            QML_QMIO,
        );
        assert_eq!(take_backend_builds(), 0, "refused, then built a backend");
        assert_reached_backend(
            py,
            qml_train_case(py, de(py, 4), 16, 1, "sentinel-rule-qml", "aer"),
        );
        assert_eq!(BUILDS.load(Ordering::SeqCst), 1);
        assert_eq!(take_backend_builds(), 1);

        assert_rejected(
            py,
            qml_predict_case(py, vec![0.5], 16, "local", "polypus"),
            QML_PREDICT_NATIVE,
        );
        assert_eq!(take_backend_builds(), 0, "refused, then built a backend");
        assert_rejected(
            py,
            qml_predict_case(py, vec![0.5], 16, "qmio", "openqasm"),
            QML_QMIO,
        );
        assert_eq!(take_backend_builds(), 0, "refused, then built a backend");
        assert_reached_backend(
            py,
            qml_predict_case(py, vec![0.5], 16, "sentinel-rule-qml", "aer"),
        );
        assert_eq!(BUILDS.load(Ordering::SeqCst), 2);
        assert_eq!(take_backend_builds(), 1);
    });
}

/// `qml.train` checks `shots`/`n_qpus` before the backend rules, and those
/// before `dimensions` and the optimizer; `qml.predict` checks them before
/// `params`.
#[test]
fn qml_entry_points_check_in_a_fixed_order() {
    take_backend_builds();
    Python::initialize();
    Python::attach(|py| {
        assert_rejected(
            py,
            qml_train_case(py, de(py, 4), 0, 1, "local", "polypus"),
            "shots must be >= 1, got 0",
        );
        // A wrong `dimensions` and a population too small, both after the rule.
        assert_rejected(
            py,
            qml_train_case(py, de(py, 3), 16, 2, "local", "polypus"),
            QML_TRAIN_NATIVE,
        );
        assert_rejected(
            py,
            qml_train_case(py, de(py, 3), 16, 2, "qmio", "polypus"),
            QML_QMIO,
        );

        assert_rejected(
            py,
            qml_predict_case(py, vec![0.5], 0, "local", "polypus"),
            "shots must be >= 1, got 0",
        );
        // Two weights for a one-parameter ansatz, checked after the rule.
        assert_rejected(
            py,
            qml_predict_case(py, vec![0.5, 0.5], 16, "local", "polypus"),
            QML_PREDICT_NATIVE,
        );
        assert_rejected(
            py,
            qml_predict_case(py, vec![0.5, 0.5], 16, "qmio", "polypus"),
            QML_QMIO,
        );
        assert_eq!(take_backend_builds(), 0, "a refused call built a backend");
    });
}

/// `train` and `qml.train` reject a `callback` that is neither callable
/// nor `None` with `TypeError`, right after `final_shots` and before they
/// create the backend; a callable one reaches the backend.
#[test]
fn a_callback_is_checked_after_final_shots_and_before_the_backend() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static TRAIN_BUILDS: AtomicUsize = AtomicUsize::new(0);
    static QML_BUILDS: AtomicUsize = AtomicUsize::new(0);
    register_sentinel_backend("sentinel-train-500", &TRAIN_BUILDS);
    register_sentinel_backend("sentinel-qml-train-500", &QML_BUILDS);
    Python::initialize();
    Python::attach(|py| {
        let cost = py.eval(c"lambda bits: 0.0", None, None).unwrap();
        let not_callable = py.eval(c"'checkpoint.json'", None, None).unwrap();
        let callable = py.eval(c"lambda progress: None", None, None).unwrap();
        type Run = for<'py> fn(
            Python<'py>,
            &str,
            Bound<'py, PyAny>,
            Bound<'py, PyAny>,
            Option<UnsignedArg<u32>>,
            Option<Bound<'py, PyAny>>,
        ) -> PyResult<Py<PyAny>>;
        let entry_points: [(&str, &str, &AtomicUsize, Run); 2] = [
            ("train", "sentinel-train-500", &TRAIN_BUILDS, train_with),
            (
                "qml.train",
                "sentinel-qml-train-500",
                &QML_BUILDS,
                qml_train_with,
            ),
        ];
        for (name, infrastructure, builds, run) in entry_points {
            let err = run(
                py,
                infrastructure,
                de(py, 4),
                cost.clone(),
                None,
                Some(not_callable.clone()),
            )
            .expect_err("a callback that is not callable is rejected");
            assert!(
                err.is_instance_of::<pyo3::exceptions::PyTypeError>(py),
                "{name}: {err}"
            );
            assert!(
                err.to_string()
                    .contains("callback must be a callable or None, got 'checkpoint.json'"),
                "{name}: {err}"
            );

            // `final_shots` is checked first.
            let err = run(
                py,
                infrastructure,
                de(py, 4),
                cost.clone(),
                Some(UnsignedArg::of(0)),
                Some(not_callable.clone()),
            )
            .expect_err("final_shots=0 is rejected");
            crate::exceptions::tests::assert_configuration_error(&err, "final_shots");
            assert_eq!(
                builds.load(Ordering::SeqCst),
                0,
                "{name} created the backend"
            );

            // Control: a callable callback reaches the backend.
            let err = run(
                py,
                infrastructure,
                de(py, 4),
                cost.clone(),
                None,
                Some(callable.clone()),
            )
            .expect_err("the sentinel backend fails");
            assert!(
                err.to_string().contains("sentinel backend was created"),
                "{name}: {err}"
            );
            assert_eq!(builds.load(Ordering::SeqCst), 1, "{name}");
        }
    });
}

/// `train` and `qml.train` convert `expectation_function` and check the
/// optimizer before they create the backend, which on CUNQA requests a
/// SLURM allocation (issue #418).
#[test]
fn training_checks_the_configuration_before_creating_the_backend() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static TRAIN_BUILDS: AtomicUsize = AtomicUsize::new(0);
    static QML_BUILDS: AtomicUsize = AtomicUsize::new(0);
    register_sentinel_backend("sentinel-train-418", &TRAIN_BUILDS);
    register_sentinel_backend("sentinel-qml-train-418", &QML_BUILDS);
    Python::initialize();
    Python::attach(|py| {
        let not_an_observable = 42_i32.into_pyobject(py).unwrap().into_any();
        let cost = py.eval(c"lambda bits: 0.0", None, None).unwrap();
        type Run = for<'py> fn(
            Python<'py>,
            &str,
            Bound<'py, PyAny>,
            Bound<'py, PyAny>,
        ) -> PyResult<Py<PyAny>>;
        let entry_points: [(&str, &str, &AtomicUsize, Run); 2] = [
            ("train", "sentinel-train-418", &TRAIN_BUILDS, train_on),
            (
                "qml.train",
                "sentinel-qml-train-418",
                &QML_BUILDS,
                qml_train_on,
            ),
        ];
        for (name, infrastructure, builds, run) in entry_points {
            let err = run(py, infrastructure, de(py, 4), not_an_observable.clone())
                .expect_err("an invalid observable is rejected");
            assert!(
                err.is_instance_of::<pyo3::exceptions::PyTypeError>(py),
                "{name}: {err}"
            );
            assert!(
                err.to_string().contains("expectation_function"),
                "{name}: {err}"
            );

            let err = run(py, infrastructure, de(py, 3), cost.clone())
                .expect_err("a population too small is rejected");
            crate::exceptions::tests::assert_configuration_error(&err, "population_size");
            assert_eq!(
                builds.load(Ordering::SeqCst),
                0,
                "{name} created the backend"
            );

            // Control: a valid configuration does create it.
            let err = run(py, infrastructure, de(py, 4), cost.clone())
                .expect_err("the sentinel backend fails");
            assert!(
                err.to_string().contains("sentinel backend was created"),
                "{name}: {err}"
            );
            assert_eq!(builds.load(Ordering::SeqCst), 1, "{name}");
        }
    });
}

/// `qml.train` and `qml.predict` refuse `infrastructure="qmio"` before they
/// read the model, which QMIO could not serialize.
#[test]
fn qml_rejects_qmio_before_reading_the_model() {
    take_backend_builds();
    Python::initialize();
    Python::attach(|py| {
        let none = || py.None().into_bound(py);
        let cost = py.eval(c"lambda bits: 0.0", None, None).unwrap();
        let train_err = qml_train(
            none(),
            none(),
            none(),
            de(py, 4),
            UnsignedArg::of(16),
            UnsignedArg::of(1),
            Some(UnsignedArg::of(1)),
            cost,
            Some("qmio".to_string()),
            Some(UnsignedArg::of(1)),
            Some(UnsignedArg::of(1)),
            "edge".to_string(),
            "automatic",
            None,
            "aer",
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            "wrap",
            None,
            false,
        )
        .expect_err("qmio is rejected");
        let predict_err = qml_predict(
            none(),
            none(),
            none(),
            vec![0.0],
            UnsignedArg::of(16),
            Some("qmio".to_string()),
            UnsignedArg::of(1),
            Some(UnsignedArg::of(1)),
            Some(UnsignedArg::of(1)),
            "automatic",
            None,
            "aer",
            None,
            None,
            None,
        )
        .expect_err("qmio is rejected");
        for err in [train_err, predict_err] {
            crate::exceptions::tests::assert_configuration_error(
                &err,
                "cannot serialize the Qiskit circuits of a QML model",
            );
        }
        assert_eq!(take_backend_builds(), 0, "a refused call built a backend");
    });
}

/// One check of a native QML entry point: the call fails with `class` and
/// `message`, then `fix`, a Python `dict(...)`, is merged into its keyword
/// arguments, so the next call fails at the next check.
struct Check {
    class: &'static str,
    message: String,
    fix: &'static str,
}

/// A [`Check`] that raises `polypus.ConfigurationError`.
fn refused(message: impl Into<String>, fix: &'static str) -> Check {
    Check {
        class: "ConfigurationError",
        message: message.into(),
        fix,
    }
}

/// A [`Check`] that raises `TypeError`.
fn type_error(message: impl Into<String>, fix: &'static str) -> Check {
    Check {
        class: "TypeError",
        message: message.into(),
        fix,
    }
}

/// Call `entry`, a Python expression over [`native_qml_globals`], `qml` (the
/// [`native_qml_functions`]), `trained` (`model` bound to parameters) and
/// `sentinel` (the name `sentinel` is registered under), with the keyword
/// arguments `kwargs` evaluates to, once per check, each call failing as its
/// check says, in order. Returns the call and its keyword arguments with every
/// check's `fix` merged in.
fn native_checks_in_order<'py>(
    py: Python<'py>,
    sentinel: &str,
    entry: &str,
    kwargs: &str,
    checks: Vec<Check>,
) -> (Bound<'py, PyAny>, Bound<'py, pyo3::types::PyDict>) {
    let globals = native_qml_globals(py);
    globals.set_item("qml", native_qml_functions(py)).unwrap();
    let trained = py
        .eval(
            c"model.bind([0.5] * model.num_params)",
            Some(&globals),
            None,
        )
        .unwrap();
    globals.set_item("trained", trained).unwrap();
    globals.set_item("sentinel", sentinel).unwrap();
    let eval = |source: &str| {
        let source = std::ffi::CString::new(source).unwrap();
        py.eval(&source, Some(&globals), None)
            .unwrap_or_else(|e| panic!("{source:?} evaluates: {e}"))
    };
    let call = eval(entry);
    let kwargs = eval(kwargs).cast_into::<pyo3::types::PyDict>().unwrap();
    let mut got = Vec::new();
    let mut expected = Vec::new();
    for check in checks {
        let result = call.call((), Some(&kwargs)).map(Bound::unbind);
        got.push(failure(py, result));
        expected.push((check.class.to_string(), check.message));
        let fix = eval(check.fix).cast_into::<pyo3::types::PyDict>().unwrap();
        kwargs.update(fix.as_mapping()).unwrap();
    }
    assert_eq!(got, expected, "{entry}");
    (call, kwargs)
}

/// [`native_checks_in_order`], then one more call, which must reach the
/// sentinel backend. The sentinel is built only by that last call (`builds`),
/// so every check comes before the backend exists.
fn assert_native_checks_in_order(
    py: Python<'_>,
    sentinel: &str,
    builds: &AtomicUsize,
    entry: &str,
    kwargs: &str,
    checks: Vec<Check>,
) {
    let (call, kwargs) = native_checks_in_order(py, sentinel, entry, kwargs, checks);
    assert_eq!(builds.load(Ordering::SeqCst), 0, "{entry}: built too early");
    assert_reached_backend(py, call.call((), Some(&kwargs)).map(Bound::unbind));
    assert_eq!(builds.load(Ordering::SeqCst), 1, "{entry}");
}

/// The execution arguments' checks the native QML entry points share, from
/// [`native_exec_kwargs`]: `shots` and `n_qpus` (range, then `>= 1`),
/// `nodes`, `cores_per_qpu` and `walltime` on `cunqa`, then, moved to `qmio`,
/// the `exact` rule.
fn native_exec_checks() -> Vec<Check> {
    vec![
        refused("shots must be >= 1, got -1", "dict(shots=16)"),
        refused(
            "n_qpus must be at most 4294967295, got 4294967296",
            "dict(n_qpus=0)",
        ),
        refused("n_qpus must be >= 1, got 0", "dict(n_qpus=1)"),
        refused(
            "nodes must be >= 1 for the 'cunqa' infrastructure, got 0",
            "dict(nodes=1)",
        ),
        refused(
            "cores_per_qpu must be at most 4294967295, got 4294967296",
            "dict(cores_per_qpu=1)",
        ),
        refused(WALLTIME_SOON, "dict(walltime=None, infrastructure='qmio')"),
        refused(EXACT_NEEDS_NATIVE, "dict(exact=False)"),
    ]
}

/// The execution arguments of [`native_exec_checks`], every one wrong, with a
/// `seed` out of range and an unknown `backend`.
const NATIVE_EXEC_KWARGS: &str = "shots=-1, n_qpus=2**32, infrastructure='cunqa', nodes=0, \
     cores_per_qpu=2**32, walltime='soon', backend='nope', seed=2**64, exact=True";

/// The checks of an inference or a primitive once its data and its own
/// arguments pass: the `seed`'s range, the `seed` on `qmio` (before the
/// `qmio` backend is configured, so before `QMIO_NOT_COMPILED` in a build
/// without it), the `backend` string, and the `seed` against Aer (#393).
fn native_seed_and_backend_checks() -> Vec<Check> {
    vec![
        refused(
            "seed must be at most 18446744073709551615, got 18446744073709551616",
            "dict(seed=1)",
        ),
        refused(
            "seed is not supported for the 'qmio' infrastructure (real quantum hardware)",
            "dict(seed=2**63, infrastructure='local')",
        ),
        refused(UNKNOWN_BACKEND, "dict(backend='aer')"),
        refused(
            AER_SEED_RANGE,
            "dict(seed=3, infrastructure=sentinel, backend=None)",
        ),
    ]
}

const EXACT_NEEDS_NATIVE: &str = "exact=True needs infrastructure=\"local\" and \
     backend=\"polypus\": only the native simulator computes exact probabilities";
const WALLTIME_SOON: &str = "invalid walltime \"soon\": it must have exactly three \
     ':'-separated fields; expected \"HH:MM:SS\" (hours: one or more digits, minutes and \
     seconds: two digits below 60, total above zero), e.g. \"48:00:00\"";
const UNKNOWN_BACKEND: &str = "unknown local backend 'nope'; expected \"aer\" or \"polypus\"";
const AER_SEED_RANGE: &str = "seed 9223372036854775808 is out of range for Qiskit Aer \
     (backend=\"aer\" or target=polypus.Aer()): Aer takes a seed from 0 to \
     9223372036854775807 (below 2**63); only the native backend and registered backends take \
     any 64-bit seed";
/// What the rows `x=[[0.1], [nan]]` are refused with.
const NON_FINITE: &str = "x[1][0] is NaN; every feature must be a finite number";
/// What two features are refused with by the one-qubit angle encoder of the
/// native model.
const TOO_WIDE: &str = "layer needs 2 active qubit(s) but only 1 are available";

/// `Model.fit` checks, in this order: the execution integers and the CUNQA
/// allocation, its `id`, `loss`, `seed`, the optimizer, `final_shots`,
/// `callback`, the `exact` rule and `exact` with `final_shots`, the rows and
/// `batch_size`, then the `backend` string and the `seed` against Aer; all
/// before the backend exists.
#[test]
fn model_fit_checks_in_a_fixed_order() {
    static BUILDS: AtomicUsize = AtomicUsize::new(0);
    register_sentinel_backend("sentinel-order-fit", &BUILDS);
    Python::initialize();
    Python::attach(|py| {
        let mut checks = native_exec_checks();
        checks.truncate(5);
        checks.extend([
            refused(WALLTIME_SOON, "dict(walltime=None, infrastructure='local')"),
            refused(
                "id contains invalid character ' '; only ASCII letters, digits, '.', '_' and \
                 '-' are allowed (got \"a b\")",
                "dict(id='order')",
            ),
            refused(
                "unknown loss 'nope'; expected \"squared_error\", \"binary_cross_entropy\", \
                 \"hinge\", \"categorical_cross_entropy\" or \"expectation\"",
                "dict(loss=None)",
            ),
            refused(
                "seed must be at most 18446744073709551615, got 18446744073709551616",
                "dict(seed=2**63)",
            ),
            refused(
                "population_size must be at least 4 (each trial mutation samples 3 distinct \
                 other members), got 3",
                "dict(method=DE(generations=1, population_size=4))",
            ),
            refused(
                "final_shots must be an integer >= 1, got 0",
                "dict(final_shots=8)",
            ),
            type_error(
                "callback must be a callable or None, got 'checkpoint.json' (of type str)",
                "dict(callback=None)",
            ),
            refused(EXACT_NEEDS_NATIVE, "dict(backend='polypus')"),
            refused(
                "final_shots does not apply with exact=True: exact mode computes exact \
                 probabilities and uses no shots. Drop final_shots, or exact=True to train with \
                 shots",
                "dict(exact=False, backend='nope')",
            ),
            refused(NON_FINITE, "dict(x=[[0.1], [0.2]])"),
            refused(
                "batch_size must satisfy 1 <= batch_size < 2 (the number of training samples), \
                 got 2",
                "dict(batch_size=None)",
            ),
            refused(UNKNOWN_BACKEND, "dict(backend='aer')"),
            refused(
                AER_SEED_RANGE,
                "dict(seed=3, infrastructure=sentinel, backend=None)",
            ),
        ]);
        assert_native_checks_in_order(
            py,
            "sentinel-order-fit",
            &BUILDS,
            "model.fit",
            &format!(
                "dict(x=[[0.1], [float('nan')]], method=DE(generations=1, population_size=3), \
                 loss='nope', id='a b', batch_size=2, final_shots=0, \
                 callback='checkpoint.json', {NATIVE_EXEC_KWARGS})"
            ),
            checks,
        );
    });
}

/// `TrainedModel.predict` and `run` check, in this order: the execution
/// arguments, the rows (read, then against the model), then the `seed` and
/// the `backend`; all before the backend exists.
#[test]
fn trained_model_inference_checks_in_a_fixed_order() {
    static BUILDS: [AtomicUsize; 2] = [AtomicUsize::new(0), AtomicUsize::new(0)];
    Python::initialize();
    for (entry, sentinel, builds) in [
        ("trained.predict", "sentinel-order-predict", &BUILDS[0]),
        ("trained.run", "sentinel-order-run", &BUILDS[1]),
    ] {
        register_sentinel_backend(sentinel, builds);
        Python::attach(|py| {
            let mut checks = native_exec_checks();
            checks.extend([
                refused(NON_FINITE, "dict(x=[[0.1, 0.2]])"),
                refused(TOO_WIDE, "dict(x=[[0.1], [0.2]])"),
            ]);
            checks.extend(native_seed_and_backend_checks());
            assert_native_checks_in_order(
                py,
                sentinel,
                builds,
                entry,
                &format!("dict(x=[[0.1], [float('nan')]], {NATIVE_EXEC_KWARGS})"),
                checks,
            );
        });
    }
}

/// `qml.expval`, `qml.jacobian` and `qml.vjp` check, in this order: `model`,
/// `wrt` (`jacobian` and `vjp`), the execution arguments, the rows, `params`,
/// the `cotangent` (`vjp`), then the `seed` and the `backend`; all before the
/// backend exists.
///
/// `qml.vjp` is followed here only up to `params`: it reads the `cotangent`
/// through `numpy.asarray`, and the Rust tests run on an interpreter with no
/// package installed (docs/ENGINEERING.md). Its order from the `cotangent` on,
/// up to the backend, is pinned in `tests/python/test_qml_vjp_check_order.py`.
#[test]
fn native_qml_primitives_check_in_a_fixed_order() {
    static BUILDS: [AtomicUsize; 3] = [
        AtomicUsize::new(0),
        AtomicUsize::new(0),
        AtomicUsize::new(0),
    ];
    Python::initialize();
    for (name, sentinel, builds) in [
        ("expval", "sentinel-order-expval", &BUILDS[0]),
        ("jacobian", "sentinel-order-jacobian", &BUILDS[1]),
        ("vjp", "sentinel-order-vjp", &BUILDS[2]),
    ] {
        register_sentinel_backend(sentinel, builds);
        Python::attach(|py| {
            let mut checks = vec![type_error(
                format!(
                    "qml.{name} takes a polypus.qml.Model as model, got TrainedModel; for a \
                     TrainedModel, pass trained.model and trained.params"
                ),
                "dict(model=model)",
            )];
            if name != "expval" {
                checks.push(refused(
                    "unknown wrt 'nope'; expected \"params\", \"inputs\" or \"both\"",
                    "dict(wrt='params')",
                ));
            }
            checks.extend(native_exec_checks());
            checks.extend([
                refused(NON_FINITE, "dict(x=[[0.1, 0.2]])"),
                refused(TOO_WIDE, "dict(x=[[0.1], [0.2]])"),
                refused(
                    "params has 1 values, but the model has 2 trainable parameters",
                    "dict(params=trained.params)",
                ),
            ]);
            let own = match name {
                "expval" => "",
                "jacobian" => "wrt='nope', ",
                _ => "wrt='nope', cotangent=[[1.0]], ",
            };
            let entry = format!("qml.{name}");
            let kwargs = format!(
                "dict(model=trained, x=[[0.1], [float('nan')]], params=[0.5], {own}\
                 {NATIVE_EXEC_KWARGS})"
            );
            if name == "vjp" {
                // The next check reads the cotangent with NumPy: see the doc.
                native_checks_in_order(py, sentinel, &entry, &kwargs, checks);
                assert_eq!(builds.load(Ordering::SeqCst), 0, "{entry}: built too early");
            } else {
                checks.extend(native_seed_and_backend_checks());
                assert_native_checks_in_order(py, sentinel, builds, &entry, &kwargs, checks);
            }
        });
    }
}

/// `qml.kernel_matrix` checks, in this order: `encoder`, the execution
/// arguments, the rows of `x1`, the encoder's layers, `x1` against them,
/// `x2`, then the `seed` and the `backend`; all before the backend exists.
#[test]
fn qml_kernel_matrix_checks_in_a_fixed_order() {
    static BUILDS: AtomicUsize = AtomicUsize::new(0);
    register_sentinel_backend("sentinel-order-kernel", &BUILDS);
    Python::initialize();
    Python::attach(|py| {
        let mut checks = vec![type_error(
            "qml.kernel_matrix takes a polypus.qml.Encoder as encoder, got Model; pass the \
             polypus.qml.Encoder the model was built from",
            "dict(encoder=Encoder(1))",
        )];
        checks.extend(native_exec_checks());
        checks.extend([
            refused(
                "x1[1][0] is NaN; every feature must be a finite number",
                "dict(x1=[[0.1, 0.2]])",
            ),
            refused(
                "the Encoder has no layers: add an encoder (angle_encoder, iqp_encoder, \
                 amplitude_encoder or basis_encoder) to load the rows",
                "dict(encoder=Encoder(1).angle_encoder('ry'))",
            ),
            refused(format!("x1: {TOO_WIDE}"), "dict(x1=[[0.1], [0.2]])"),
            refused(
                "x2 has 2 feature(s) per row but x1 has 1; the kernel compares rows of the same \
                 width",
                "dict(x2=None)",
            ),
        ]);
        checks.extend(native_seed_and_backend_checks());
        assert_native_checks_in_order(
            py,
            "sentinel-order-kernel",
            &BUILDS,
            "qml.kernel_matrix",
            &format!(
                "dict(encoder=model, x1=[[0.1], [float('nan')]], x2=[[0.1, 0.2]], \
                 {NATIVE_EXEC_KWARGS})"
            ),
            checks,
        );
    });
}

/// Contract C-4 on CUNQA (ADR 0011): `run_quantum_circuit` and `train` refuse a
/// dynamic native circuit with `polypus.CunqaError` before building the
/// backend, so before `qraise` asks SLURM for anything. A terminal circuit is
/// not refused (it fails later, building the backend without CUNQA here).
#[test]
fn cunqa_rejects_dynamic_before_qraise() {
    take_backend_builds();
    Python::initialize();
    Python::attach(|py| {
        let reason = crate::infrastructure::CUNQA_REJECTS_DYNAMIC;
        let dynamic = native_circuit(
            py,
            polypus_circuit::ParameterizedCircuit::new(1)
                .measure(0, 0)
                .x(0),
        );
        let (class, text) = failure(py, run_case(dynamic, 8, "cunqa", "aer", Some(1)));
        assert_eq!((class.as_str(), text.as_str()), ("CunqaError", reason));
        assert_eq!(take_backend_builds(), 0, "refused, then built a backend");

        let template = native_circuit(
            py,
            polypus_circuit::ParameterizedCircuit::new(1)
                .ry(0, polypus_circuit::GateParam::Param(0))
                .measure(0, 0)
                .x(0),
        );
        let (class, text) = failure(
            py,
            train_case(py, template, de(py, 4), 16, "cunqa", "aer", None),
        );
        assert_eq!((class.as_str(), text.as_str()), ("CunqaError", reason));
        assert_eq!(take_backend_builds(), 0, "refused, then built a backend");

        // A terminal circuit passes the check and reaches the backend.
        let _ = run_case(bound_native_circuit(py), 8, "cunqa", "aer", Some(1));
        assert_eq!(take_backend_builds(), 1);
    });
}

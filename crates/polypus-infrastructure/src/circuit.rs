//! The Qiskit half of the circuit boundary: [`QiskitCircuit`], the concrete
//! [`ForeignCircuit`] that carries a Qiskit `QuantumCircuit` through the pyo3-free
//! [`BoundCircuit`] enum, and [`to_py_object`], the GIL-holding conversion of a
//! [`BoundCircuit`] to what the `polypus_python` seam takes. The Python-backed
//! backends (Aer/CUNQA) do the same in two steps, so that writing OpenQASM,
//! which needs no interpreter, happens before they attach: `prepare_for_seal`
//! and then `seal_list`.
//!
//! This is where PyO3 re-enters after `polypus-backend`'s clean, provider-agnostic
//! contract: `polypus-backend` knows only `Native`/`Qasm2`/`Foreign(Box<dyn
//! ForeignCircuit>)`, and *this* crate is the one that teaches it what a Qiskit
//! object is. A GIL-free backend (native, QMIO) never touches this module; it
//! rejects any `Foreign` variant up front.

use std::any::Any;
use std::sync::Arc;

use polypus_backend::{BackendError, BoundCircuit, ForeignCircuit};
use pyo3::prelude::*;
use pyo3::types::PyList;

use crate::transpiler::{TranspileOptions, Transpiler};

/// Box a Python exception from the `polypus_python` seam into the pyo3-free
/// [`BackendError::External`] variant, so it crosses the backend contract
/// type-erased and the FFI edge (`polypus::exceptions`) can downcast it back and
/// re-raise the original exception verbatim (preserving its
/// `ValueError`/`TypeError`/`KeyboardInterrupt` class — contract C-1). The edge
/// raises a Qiskit exception as `polypus.BackendError` instead, chaining the
/// original (issue #218); the box carries it unchanged either way.
///
/// The exception is boxed as a [`DisplaySafePyErr`](crate::DisplaySafePyErr), the
/// one type the edge downcasts to: the pyo3-free planner and `OracleErrorSlot`
/// log this error with `{e}` while detached, where formatting a bare `PyErr`
/// could panic at interpreter shutdown.
///
/// This replaces the pre-extraction `BackendError::Seam(PyErr)` variant: the same
/// downcast-and-re-raise, but the boxing keeps PyO3 out of `polypus-backend`.
pub fn seam_error(err: PyErr) -> BackendError {
    BackendError::External(Box::new(crate::DisplaySafePyErr::from(err)))
}

/// A bound Qiskit `QuantumCircuit`, wrapped so it can travel inside
/// [`BoundCircuit::Foreign`] without `polypus-backend` ever depending on PyO3.
///
/// The object is held in an [`Arc`], so [`clone_boxed`](ForeignCircuit::clone_boxed)
/// shares it without attaching to the interpreter: the planner
/// [`duplicate`](BoundCircuit::duplicate)s circuits between waves while the run
/// is detached, where an attach could panic or hang at interpreter shutdown
/// (docs/ENGINEERING.md §9). Dropping the last clone while detached is safe too:
/// PyO3 defers that reference-count decrement until a thread next attaches.
/// [`as_any`](ForeignCircuit::as_any) lets the Aer/CUNQA backends recover the
/// `Py<PyAny>` at submission time.
#[derive(Debug)]
pub struct QiskitCircuit(Arc<Py<PyAny>>);

impl QiskitCircuit {
    /// Wrap a bound Qiskit `QuantumCircuit` Python object.
    pub fn new(circuit: Py<PyAny>) -> Self {
        QiskitCircuit(Arc::new(circuit))
    }

    /// Borrow the wrapped Python object.
    pub fn object(&self) -> &Py<PyAny> {
        &self.0
    }

    /// Wrap a Qiskit circuit directly as a ready [`BoundCircuit::Foreign`].
    pub fn into_bound(circuit: Py<PyAny>) -> BoundCircuit {
        BoundCircuit::Foreign(Box::new(QiskitCircuit::new(circuit)))
    }
}

impl ForeignCircuit for QiskitCircuit {
    fn clone_boxed(&self) -> Box<dyn ForeignCircuit> {
        // An atomic `Arc` increment plus one small heap allocation for the box; no
        // attach, so it is safe while detached. Its hot-path relevance is the
        // planner's per-wave `duplicate()`: ~50 ns/call in a debug test build,
        // negligible next to one Aer/CUNQA submission (tens of microseconds and
        // up). See the `#[ignore]`d `bench_foreign_duplicate_overhead` in this file.
        Box::new(QiskitCircuit(Arc::clone(&self.0)))
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Recover the wrapped Qiskit object from a [`BoundCircuit::Foreign`], or `None`
/// if the foreign payload is some other provider type this crate does not own.
pub fn as_qiskit(circuit: &BoundCircuit) -> Option<&Py<PyAny>> {
    match circuit {
        BoundCircuit::Foreign(foreign) => foreign
            .as_any()
            .downcast_ref::<QiskitCircuit>()
            .map(QiskitCircuit::object),
        _ => None,
    }
}

/// Convert a [`BoundCircuit`] to the Python object expected by
/// `polypus_python.run_qcs`: the Qiskit circuit as-is, or the QASM program as a
/// `str` (the Python layer parses/forwards it per infrastructure).
///
/// A [`Foreign`](BoundCircuit::Foreign) payload that is **not** a
/// [`QiskitCircuit`] is a circuit representation the Python backends cannot submit,
/// so it is rejected as [`BackendError::UnsupportedCircuit`] rather than silently
/// mishandled. So is a native circuit that OpenQASM 2.0 cannot express (a gate
/// declared in OpenQASM 3 whose body uses `arcsin`, say), which would otherwise
/// panic in the export.
pub fn to_py_object(circuit: &BoundCircuit, py: Python<'_>) -> Result<Py<PyAny>, BackendError> {
    SealCircuit::of(circuit)?.into_object(py)
}

/// A circuit as the `polypus_python` seam takes it, obtained without the
/// interpreter: an OpenQASM 2.0 program, or a shared handle on a Qiskit
/// circuit. Turned into the Python object under the GIL by
/// [`into_object`](Self::into_object).
pub(crate) enum SealCircuit {
    /// An OpenQASM 2.0 program, sent as a `str`.
    Qasm(String),
    /// A Qiskit `QuantumCircuit`, sent as is. Cloning the [`Arc`] needs no
    /// interpreter, as in [`QiskitCircuit::clone_boxed`].
    Qiskit(Arc<Py<PyAny>>),
}

impl SealCircuit {
    /// `circuit` as the seam takes it; the errors of [`to_py_object`].
    fn of(circuit: &BoundCircuit) -> Result<Self, BackendError> {
        match circuit {
            BoundCircuit::Foreign(foreign) => foreign
                .as_any()
                .downcast_ref::<QiskitCircuit>()
                .map(|qc| SealCircuit::Qiskit(Arc::clone(&qc.0)))
                .ok_or_else(|| {
                    BackendError::UnsupportedCircuit(
                        "this backend received a foreign circuit it does not recognise; the \
                         Aer/CUNQA backends can only submit a Qiskit QuantumCircuit, a \
                         polypus.Circuit or an OpenQASM 2.0 string"
                            .to_string(),
                    )
                }),
            BoundCircuit::Qasm2(qasm) => Ok(SealCircuit::Qasm(qasm.clone())),
            // Native circuits reach a Python backend (Aer/CUNQA) as OpenQASM 2.0,
            // exactly like the `Qasm2` variant; the conversion is pure Rust.
            BoundCircuit::Native(circuit) => {
                circuit.try_to_qasm2().map(SealCircuit::Qasm).map_err(|e| {
                    BackendError::UnsupportedCircuit(format!(
                        "the Aer/CUNQA backends run circuits as OpenQASM 2.0, and this one cannot be written in it: {e}"
                    ))
                })
            }
        }
    }

    /// The Python object for the seam.
    fn into_object(self, py: Python<'_>) -> Result<Py<PyAny>, BackendError> {
        match self {
            SealCircuit::Qasm(qasm) => Ok(qasm
                .into_pyobject(py)
                .map_err(|e| BackendError::Conversion(PyErr::from(e).to_string()))?
                .into_any()
                .unbind()),
            SealCircuit::Qiskit(qc) => Ok(qc.clone_ref(py)),
        }
    }
}

/// Every circuit of `qcs` as the seam takes it, in order, prepared without
/// the interpreter: each one transpiled with `transpiler` (a Qiskit circuit
/// passes through untouched) and a native one written as OpenQASM 2.0. The
/// Python-backed backends call it before they attach, so the export does not
/// hold the GIL (docs/ENGINEERING.md §3, #430), and report its error only after
/// the checks they make once attached, in the order they always did. The error
/// is the first circuit's that cannot be prepared, that of [`to_py_object`].
pub(crate) fn prepare_for_seal(
    qcs: &[BoundCircuit],
    transpiler: &dyn Transpiler,
    opts: &TranspileOptions,
) -> Result<Vec<SealCircuit>, BackendError> {
    qcs.iter()
        .map(|qc| SealCircuit::of(&qc.transpiled(transpiler, opts)))
        .collect()
}

/// The Python list of the prepared `circuits`, in order: the `qcs` the seam
/// receives.
pub(crate) fn seal_list(
    py: Python<'_>,
    circuits: Vec<SealCircuit>,
) -> Result<Bound<'_, PyList>, BackendError> {
    let objects = circuits
        .into_iter()
        .map(|circuit| circuit.into_object(py))
        .collect::<Result<Vec<_>, _>>()?;
    PyList::new(py, objects).map_err(|e| BackendError::Conversion(e.to_string()))
}

/// Test support for the tests that the Python-backed backends write OpenQASM
/// without holding the GIL (#430).
#[cfg(test)]
pub(crate) mod gil_probe {
    use super::*;
    use polypus_circuit::{ConcreteCircuit, ParameterizedCircuit};
    use std::sync::mpsc;
    use std::sync::Mutex;
    use std::thread::JoinHandle;
    use std::time::Duration;

    /// How long the probe waits for its thread to attach: long enough that
    /// another test of this binary holding the GIL for a while (importing a
    /// package, say) does not fail it in a run where the backend lets go of
    /// the GIL; only a backend that holds it while transpiling waits it out.
    const WAIT: Duration = Duration::from_secs(30);

    /// What a [`GilProbe`] saw, shared with the test that installed it.
    #[derive(Default)]
    pub(crate) struct Seen {
        /// Whether the probe's thread attached while the backend transpiled,
        /// once the probe has run.
        attached: Mutex<Option<bool>>,
        thread: Mutex<Option<JoinHandle<()>>>,
    }

    impl Seen {
        /// Whether the probe's thread could attach while the backend was
        /// transpiling, after joining that thread (which a held GIL only
        /// delays until the backend lets go of it). `None` if the probe never
        /// ran.
        pub(crate) fn attached(&self) -> Option<bool> {
            let thread = self.thread.lock().unwrap_or_else(|p| p.into_inner()).take();
            if let Some(thread) = thread {
                thread.join().expect("the probe's thread does not panic");
            }
            *self.attached.lock().unwrap_or_else(|p| p.into_inner())
        }
    }

    /// A transpiler that, while it runs, starts a thread that attaches to the
    /// interpreter and notes whether it got in within [`WAIT`]: it can only if
    /// the backend does not hold the GIL while it transpiles, which is when it
    /// also writes the OpenQASM. It returns a circuit OpenQASM 2.0 cannot
    /// express, so the backend fails with `UnsupportedCircuit` before reaching
    /// `polypus_python`.
    pub(crate) struct GilProbe(pub(crate) std::sync::Arc<Seen>);

    impl Transpiler for GilProbe {
        fn transpile(&self, _: &ConcreteCircuit, _: &TranspileOptions) -> ConcreteCircuit {
            let (sender, receiver) = mpsc::channel();
            let thread = std::thread::spawn(move || {
                Python::attach(|_py| {
                    // The probe stops listening once it gives up; that is
                    // the failure the test reports, not this thread's.
                    let _ = sender.send(());
                });
            });
            let attached = receiver.recv_timeout(WAIT).is_ok();
            *self.0.attached.lock().unwrap_or_else(|p| p.into_inner()) = Some(attached);
            *self.0.thread.lock().unwrap_or_else(|p| p.into_inner()) = Some(thread);
            inexpressible()
        }
    }

    /// A circuit OpenQASM 2.0 cannot express: a declared gate whose body uses
    /// `arcsin`.
    pub(crate) fn inexpressible() -> ConcreteCircuit {
        ParameterizedCircuit::from_qasm3(
            "OPENQASM 3.0;\ninclude \"stdgates.inc\";\ngate g(t) a { rx(arcsin(t)) a; }\nqubit[1] q;\ng(0.5) q[0];\n",
        )
        .expect("the program parses")
        .assign_parameters(&[])
        .expect("it has no parameters")
    }

    /// A one-qubit native circuit for the probe to transpile.
    pub(crate) fn one_qubit() -> BoundCircuit {
        BoundCircuit::Native(
            ParameterizedCircuit::new(1)
                .x(0)
                .measure_all()
                .assign_parameters(&[])
                .expect("it has no parameters"),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use polypus_circuit::ParameterizedCircuit;

    #[test]
    fn qiskit_wrapper_round_trips_through_foreign() {
        pyo3::Python::initialize();
        Python::attach(|py| {
            let bound = QiskitCircuit::into_bound(py.None());
            assert!(bound.is_foreign());
            // Recoverable as a Qiskit object via the downcast helper.
            assert!(as_qiskit(&bound).is_some());
            // `duplicate` preserves the Qiskit payload (ref-count bump under GIL).
            assert!(as_qiskit(&bound.duplicate()).is_some());
        });
    }

    /// Duplicating a Qiskit circuit shares the wrapped object instead of taking a
    /// new Python reference: the planner duplicates circuits per wave while the
    /// run is detached, where attaching to bump the reference count could panic
    /// or hang at interpreter shutdown. The Python reference count is unchanged
    /// and both circuits hold the very same object.
    #[test]
    fn duplicate_shares_the_object_without_attaching() {
        pyo3::Python::initialize();
        Python::attach(|py| {
            let getrefcount = py.import("sys").unwrap().getattr("getrefcount").unwrap();
            let refcount = |object: &Py<PyAny>| -> usize {
                getrefcount.call1((object,)).unwrap().extract().unwrap()
            };
            let object: Py<PyAny> = pyo3::types::PyList::empty(py).into_any().unbind();
            let bound = QiskitCircuit::into_bound(object.clone_ref(py));
            let before = refcount(&object);
            let duplicate = bound.duplicate();
            assert_eq!(
                refcount(&object),
                before,
                "duplicate() must not take a new Python reference"
            );
            let original = as_qiskit(&bound).expect("a Qiskit payload");
            let copy = as_qiskit(&duplicate).expect("the duplicate keeps the payload");
            assert!(copy.is(original), "both circuits share one Python object");
            drop(duplicate);
            assert_eq!(refcount(&object), before);
        });
    }

    #[test]
    fn to_py_object_serialises_native_and_qasm_without_the_gil_payload() {
        pyo3::Python::initialize();
        let native = BoundCircuit::Native(
            ParameterizedCircuit::new(1)
                .x(0)
                .measure_all()
                .assign_parameters(&[])
                .unwrap(),
        );
        let qasm = BoundCircuit::Qasm2("OPENQASM 2.0;\nqreg q[1];\n".to_string());
        Python::attach(|py| {
            // Native → a QASM `str`.
            let obj = to_py_object(&native, py).unwrap();
            assert!(obj
                .bind(py)
                .extract::<String>()
                .unwrap()
                .contains("OPENQASM"));
            // Qasm2 → the same string, verbatim.
            let obj = to_py_object(&qasm, py).unwrap();
            assert_eq!(
                obj.bind(py).extract::<String>().unwrap(),
                "OPENQASM 2.0;\nqreg q[1];\n"
            );
            // A Qiskit foreign object is returned as-is (here `None` stands in).
            let obj = to_py_object(&QiskitCircuit::into_bound(py.None()), py).unwrap();
            assert!(obj.bind(py).is_none());
        });
    }

    #[test]
    fn to_py_object_rejects_a_circuit_openqasm2_cannot_express() {
        pyo3::Python::initialize();
        let circuit = ParameterizedCircuit::from_qasm3(
            "OPENQASM 3.0;\ninclude \"stdgates.inc\";\ngate g(t) a { rx(arcsin(t)) a; }\nqubit[1] q;\ng(0.5) q[0];\n",
        )
        .unwrap()
        .assign_parameters(&[])
        .unwrap();
        Python::attach(
            |py| match to_py_object(&BoundCircuit::Native(circuit), py) {
                Err(BackendError::UnsupportedCircuit(message)) => {
                    assert!(message.contains("declared gate 'g'"), "{message}");
                    assert!(message.contains("arcsin"), "{message}");
                }
                other => panic!("expected UnsupportedCircuit, got {other:?}"),
            },
        );
    }

    /// Perf evidence (issue #191 review, point 7): the `Foreign` variant's
    /// per-circuit cost versus the pre-extraction `BoundCircuit::Qiskit(Py<PyAny>)`.
    ///
    /// The only new cost the escape hatch adds on the hot Aer/CUNQA path is that a
    /// circuit `duplicate()` (which the planner does once per circuit per wave) goes
    /// from a bare `Py::clone_ref` (a ref-count bump, no allocation) to
    /// `Box::new(QiskitCircuit(Arc::clone))` — an atomic increment, with no
    /// attach, plus one small heap allocation for the `dyn` box. This isolates
    /// exactly that delta, side by side in one binary. It is
    /// `#[ignore]`d and assertion-free (it prints timings), like native.rs's
    /// `bench_identity_path_avoids_clone_and_qasm_roundtrip`.
    ///
    /// Run with:
    /// ```text
    /// LD_LIBRARY_PATH=~/miniconda3/lib cargo test -p polypus-infrastructure \
    ///   circuit::tests::bench_foreign_duplicate_overhead -- --ignored --nocapture
    /// ```
    #[test]
    #[ignore = "perf micro-benchmark: prints timings, run explicitly with --ignored --nocapture"]
    fn bench_foreign_duplicate_overhead() {
        use std::hint::black_box;
        use std::time::Instant;

        pyo3::Python::initialize();
        Python::attach(|py| {
            let obj: Py<PyAny> = py.None();
            const N: usize = 200_000;

            // (a) old cost: a bare `Py::clone_ref` per circuit `duplicate`.
            let t0 = Instant::now();
            for _ in 0..N {
                black_box(obj.clone_ref(py));
            }
            let old_ns = t0.elapsed().as_secs_f64() * 1e9 / N as f64;

            // (b) new cost: the `Foreign` variant's `duplicate` == `clone_boxed`,
            // i.e. a boxed `QiskitCircuit(Arc::clone)`.
            let foreign = QiskitCircuit::into_bound(obj.clone_ref(py));
            let t0 = Instant::now();
            for _ in 0..N {
                black_box(foreign.duplicate());
            }
            let new_ns = t0.elapsed().as_secs_f64() * 1e9 / N as f64;

            println!(
                "\nissue #191 Foreign duplicate overhead (mean over {N} calls):\n  \
                 clone_ref only (old Qiskit variant): {old_ns:8.1} ns/call\n  \
                 Foreign duplicate (clone_boxed)    : {new_ns:8.1} ns/call\n  \
                 delta (extra Box alloc + dyn)      : {:8.1} ns/call",
                new_ns - old_ns
            );
            println!(
                "  For scale: one Aer submission crosses the GIL and runs a circuit \
                 (>= tens of microseconds); the delta above is a few tens of ns."
            );
        });
    }
}

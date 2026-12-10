//! `polypus.Scheduler`: one backend for several entry-point calls (#437).
//!
//! `run_quantum_circuit`, `train`, `qml.train` and `qml.predict` given
//! `scheduler=` run on the backend the scheduler built, instead of building
//! and closing one each. On CUNQA that is one `qraise` for all of them and
//! one `qdrop` when the scheduler closes. Each call starts a run on it
//! ([`QuantumBackend::begin_run`]), so a seeded call gives what it gives on a
//! backend of its own (contract C-7).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};

use pyo3::prelude::*;

use super::extract::UnsignedArg;
use super::prepare::{self, TargetArgs};
use super::seeds::unique_id;
use super::targets::{extract_target, Target, DEFAULT_BACKEND, DEFAULT_SIM_METHOD};
use crate::exceptions::{configuration_error, infrastructure_error_to_pyerr};
use crate::infrastructure::{Infrastructure, InfrastructureError, QuantumBackend, RunParams};

/// Where a scheduler's backend is.
enum State {
    /// With the scheduler: not built yet (`None`) or built and free.
    Idle(Option<Arc<dyn QuantumBackend>>),
    /// With the [`Lease`] of the call running on it.
    Busy,
    /// With the [`Lease`] of the call running on it, closed: the lease
    /// closes the backend when the call returns.
    Closing,
    /// Closed, never to be built again.
    Closed,
}

fn lock(state: &Mutex<State>) -> MutexGuard<'_, State> {
    state.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Close the scheduler whose state this is: the backend to close now, if it
/// is free, or `None` when a call holds it (the call's lease closes it) or
/// there is none.
fn shut(state: &Mutex<State>) -> Option<Arc<dyn QuantumBackend>> {
    let mut state = lock(state);
    match std::mem::replace(&mut *state, State::Closed) {
        State::Idle(backend) => backend,
        State::Busy | State::Closing => {
            *state = State::Closing;
            None
        }
        State::Closed => None,
    }
}

/// The schedulers of the process, for [`close_open_schedulers`].
static SCHEDULERS: Mutex<Vec<Weak<Mutex<State>>>> = Mutex::new(Vec::new());

/// Whether [`close_open_schedulers`] is registered with `atexit`.
static EXIT_HOOK: AtomicBool = AtomicBool::new(false);

/// Whether [`close_open_schedulers`] has run: a backend built after it, from
/// a later `atexit` handler or a daemon thread, could not be released.
static EXITING: AtomicBool = AtomicBool::new(false);

/// Close every scheduler still open, from `atexit`: by the time the
/// interpreter finalizes, and drops them, calling Python is refused (3.13),
/// so a CUNQA family left open could not be dropped then.
#[pyfunction]
fn close_open_schedulers(py: Python<'_>) {
    EXITING.store(true, Ordering::Release);
    let open = std::mem::take(&mut *SCHEDULERS.lock().unwrap_or_else(PoisonError::into_inner));
    for state in open.iter().filter_map(Weak::upgrade) {
        if let Some(backend) = shut(&state) {
            py.detach(move || backend.close());
        }
    }
}

/// Register [`close_open_schedulers`] with `atexit`, once per process.
fn register_exit_hook(py: Python<'_>) -> PyResult<()> {
    if EXIT_HOOK.swap(true, Ordering::AcqRel) {
        return Ok(());
    }
    let registered = py.import("atexit").and_then(|atexit| {
        atexit.call_method1("register", (wrap_pyfunction!(close_open_schedulers, py)?,))
    });
    if let Err(err) = registered {
        EXIT_HOOK.store(false, Ordering::Release);
        return Err(err);
    }
    Ok(())
}

/// Close `backend` and drop it, both detached when the interpreter can be
/// attached to: closing a CUNQA backend calls Python (`qdrop`), and holding
/// the GIL across it would block the threads it waits on (#657).
fn close_backend(backend: Arc<dyn QuantumBackend>) {
    let mut pending = Some(backend);
    let _ = Python::try_attach(|py| {
        if let Some(backend) = pending.take() {
            py.detach(move || backend.close());
        }
    });
    if let Some(backend) = pending {
        backend.close();
    }
}

/// A backend for several calls: `with polypus.Scheduler(target, n_qpus=n) as
/// s:` and `scheduler=s` on the entry points. The backend is built on entry
/// to the `with` block (or on first use) and closed on exit, also on an
/// exception, by `close()`, when the scheduler is dropped, or at interpreter
/// exit. A closed scheduler, or one a call is running on, refuses a call with
/// `polypus.ConfigurationError`.
#[pyclass(name = "Scheduler", module = "polypus", frozen)]
pub struct Session {
    target: Py<PyAny>,
    n_qpus: u32,
    state: Arc<Mutex<State>>,
}

#[pymethods]
impl Session {
    #[new]
    #[pyo3(signature = (target, *, n_qpus = UnsignedArg::of(1)), text_signature = "(target, *, n_qpus=1)")]
    fn new(target: Bound<'_, PyAny>, n_qpus: UnsignedArg<u32>) -> PyResult<Self> {
        match extract_target(&target)? {
            Target::Aer { .. } | Target::Native { .. } | Target::Cunqa { .. } => {}
            _ => {
                return Err(configuration_error(
                    "polypus.Scheduler takes a polypus.Aer, polypus.Native or polypus.Cunqa \
                     target",
                ))
            }
        }
        let n_qpus = n_qpus
            .at_least_one("n_qpus", u32::MAX)
            .map_err(configuration_error)?;
        let state = Arc::new(Mutex::new(State::Idle(None)));
        let mut schedulers = SCHEDULERS.lock().unwrap_or_else(PoisonError::into_inner);
        schedulers.retain(|scheduler| scheduler.strong_count() > 0);
        schedulers.push(Arc::downgrade(&state));
        drop(schedulers);
        Ok(Self {
            target: target.unbind(),
            n_qpus,
            state,
        })
    }

    /// The target the calls run on.
    #[getter]
    fn target(&self, py: Python<'_>) -> Py<PyAny> {
        self.target.clone_ref(py)
    }

    /// The QPUs of every call (`n_qpus` of the entry points).
    #[getter]
    fn n_qpus(&self) -> u32 {
        self.n_qpus
    }

    /// Whether the scheduler is closed.
    #[getter]
    fn closed(&self) -> bool {
        matches!(*lock(&self.state), State::Closing | State::Closed)
    }

    /// Release the backend (on CUNQA, `qdrop` its QPUs). Closing a closed
    /// scheduler does nothing; closing one a call is running on releases the
    /// backend when that call returns.
    fn close(&self, py: Python<'_>) {
        if let Some(backend) = shut(&self.state) {
            py.detach(move || backend.close());
        }
    }

    fn __enter__(slf: Bound<'_, Self>) -> PyResult<Bound<'_, Self>> {
        // Build the backend now: on CUNQA, raise the QPUs.
        drop(slf.get().lease(slf.py())?);
        Ok(slf)
    }

    /// Close the scheduler, also when the block raised, which it lets
    /// propagate.
    #[pyo3(signature = (_kind, _value, _traceback, /))]
    fn __exit__(
        &self,
        py: Python<'_>,
        _kind: Bound<'_, PyAny>,
        _value: Bound<'_, PyAny>,
        _traceback: Bound<'_, PyAny>,
    ) {
        self.close(py);
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!(
            "Scheduler({}, n_qpus={})",
            self.target.bind(py).repr()?,
            self.n_qpus
        ))
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        if let Some(backend) = shut(&self.state) {
            close_backend(backend);
        }
    }
}

fn in_use() -> PyErr {
    configuration_error("this polypus.Scheduler is in use by another call; run one call at a time")
}

impl Session {
    /// A scheduler over `target` that already holds `backend`, for tests
    /// that stand a probe in for the backend `target` would build.
    #[cfg(test)]
    pub(super) fn holding(
        target: Bound<'_, PyAny>,
        n_qpus: u32,
        backend: Arc<dyn QuantumBackend>,
    ) -> Self {
        Self {
            target: target.unbind(),
            n_qpus,
            state: Arc::new(Mutex::new(State::Idle(Some(backend)))),
        }
    }

    /// The target object, for the call's selection.
    pub(super) fn target_object<'py>(&self, py: Python<'py>) -> Bound<'py, PyAny> {
        self.target.bind(py).clone()
    }

    /// The `n_qpus` of every call.
    pub(super) fn qpus(&self) -> u32 {
        self.n_qpus
    }

    /// The backend for one call, built on first use, held by the returned
    /// [`Lease`] until it drops. A closed scheduler, or one another call
    /// holds, is a `ConfigurationError`.
    pub(super) fn lease(&self, py: Python<'_>) -> PyResult<Lease> {
        let taken = {
            let mut state = lock(&self.state);
            match std::mem::replace(&mut *state, State::Busy) {
                State::Idle(backend) => backend,
                other => {
                    let err = match other {
                        State::Busy => in_use(),
                        _ => configuration_error("this polypus.Scheduler is closed"),
                    };
                    *state = other;
                    return Err(err);
                }
            }
        };
        let backend = match taken {
            Some(backend) => backend,
            None => {
                // Gives the state back should the build fail, or panic.
                let building = Building(&self.state);
                if EXITING.load(Ordering::Acquire) {
                    return Err(configuration_error(
                        "the interpreter is exiting: this polypus.Scheduler can no longer \
                         build its backend",
                    ));
                }
                register_exit_hook(py)?;
                let backend = self.build(py)?;
                std::mem::forget(building);
                backend
            }
        };
        Ok(Lease {
            state: Arc::clone(&self.state),
            backend,
        })
    }

    /// Build the backend of the target, as an entry point given `target=`
    /// would, under an id of its own (on CUNQA, the QPU family's name).
    fn build(&self, py: Python<'_>) -> PyResult<Arc<dyn QuantumBackend>> {
        let target = self.target.bind(py);
        let selection = prepare::select(TargetArgs {
            target: Some(target),
            infrastructure: None,
            backend: DEFAULT_BACKEND,
            sim_method: DEFAULT_SIM_METHOD,
            noise_model: None,
            fusion: None,
            nodes: None,
            cores_per_qpu: None,
            walltime: None,
        })?;
        let allocation = selection.validate_allocation()?;
        let infrastructure = selection.infrastructure.clone();
        let id = unique_id(&format!("session_{}_{infrastructure}", self.n_qpus))?;
        let (backend_config, _) = prepare::backend_config(py, selection, allocation, None, None)?;
        // `shots` and `seed` are each call's (`RunParams`); building the
        // backend reads neither.
        let config =
            prepare::execution_config(id, 1, self.n_qpus, infrastructure, backend_config, None);
        py.detach(|| Infrastructure::create_backend(&config))
            .map_err(|err| infrastructure_error_to_pyerr(InfrastructureError::Backend(err)))
    }
}

/// A scheduler's state while its backend is built; dropped, the build failed:
/// the scheduler has no backend, as before, or is closed if `close()` came
/// meanwhile.
struct Building<'a>(&'a Mutex<State>);

impl Drop for Building<'_> {
    fn drop(&mut self) {
        let mut state = lock(self.0);
        *state = match *state {
            State::Closing | State::Closed => State::Closed,
            State::Idle(_) | State::Busy => State::Idle(None),
        };
    }
}

/// A scheduler's backend while one call runs on it. Dropping it gives the
/// backend back to the scheduler, or closes it when the scheduler was closed
/// meanwhile or the call panicked.
pub(super) struct Lease {
    state: Arc<Mutex<State>>,
    backend: Arc<dyn QuantumBackend>,
}

impl Lease {
    /// The backend, with a run of `params` started on it.
    pub(super) fn begin_run(&self, params: &RunParams) -> Arc<dyn QuantumBackend> {
        self.backend.begin_run(params);
        Arc::clone(&self.backend)
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        let mut state = lock(&self.state);
        if matches!(*state, State::Busy) && !std::thread::panicking() {
            *state = State::Idle(Some(Arc::clone(&self.backend)));
            return;
        }
        // Closed meanwhile, or a call that panicked left the backend in a
        // state no later call should see.
        *state = State::Closed;
        drop(state);
        close_backend(Arc::clone(&self.backend));
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::atomic::AtomicUsize;

    use super::*;
    use crate::infrastructure::{BackendCapabilities, BackendError, BoundCircuit};

    /// A backend that counts its `close` calls.
    struct Counted(Arc<AtomicUsize>);

    impl QuantumBackend for Counted {
        fn run_circuits(
            &self,
            _qcs: &[BoundCircuit],
            _params: &RunParams,
        ) -> Result<Vec<HashMap<String, u64>>, BackendError> {
            Ok(Vec::new())
        }

        fn capabilities(&self) -> BackendCapabilities {
            BackendCapabilities {
                max_concurrency: 1,
                supports_shot_distribution: false,
            }
        }

        fn close(&self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    /// A busy scheduler's state, its lease, and the count of the backend's
    /// `close` calls.
    fn leased() -> (Arc<Mutex<State>>, Lease, Arc<AtomicUsize>) {
        let closes = Arc::new(AtomicUsize::new(0));
        let state = Arc::new(Mutex::new(State::Busy));
        let lease = Lease {
            state: Arc::clone(&state),
            backend: Arc::new(Counted(Arc::clone(&closes))),
        };
        (state, lease, closes)
    }

    #[test]
    fn a_lease_gives_the_backend_back_to_an_open_scheduler() {
        let (state, lease, closes) = leased();
        drop(lease);
        assert!(matches!(*lock(&state), State::Idle(Some(_))));
        assert_eq!(closes.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn a_scheduler_closed_during_a_call_closes_its_backend_once_after_it() {
        let (state, lease, closes) = leased();
        assert!(shut(&state).is_none(), "the call holds the backend");
        assert!(matches!(*lock(&state), State::Closing));
        assert!(shut(&state).is_none());
        assert_eq!(closes.load(Ordering::SeqCst), 0);
        drop(lease);
        assert!(matches!(*lock(&state), State::Closed));
        assert_eq!(closes.load(Ordering::SeqCst), 1);
        assert!(shut(&state).is_none());
    }

    #[test]
    fn a_call_that_panics_closes_the_scheduler_and_its_backend() {
        let (state, lease, closes) = leased();
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
            let _lease = lease;
            panic!("the call fails");
        }));
        assert!(outcome.is_err());
        assert!(matches!(*lock(&state), State::Closed));
        assert_eq!(closes.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn a_failed_build_leaves_the_scheduler_without_a_backend() {
        let state = Mutex::new(State::Busy);
        drop(Building(&state));
        assert!(matches!(*lock(&state), State::Idle(None)));
        let state = Mutex::new(State::Closing);
        drop(Building(&state));
        assert!(matches!(*lock(&state), State::Closed));
    }

    #[test]
    fn a_free_backend_is_closed_by_the_first_shut_only() {
        let closes = Arc::new(AtomicUsize::new(0));
        let state = Mutex::new(State::Idle(Some(
            Arc::new(Counted(Arc::clone(&closes))) as Arc<dyn QuantumBackend>
        )));
        assert!(shut(&state).is_some());
        assert!(shut(&state).is_none());
        assert!(matches!(*lock(&state), State::Closed));
    }
}

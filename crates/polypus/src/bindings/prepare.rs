//! What the entry points share to prepare a run: choosing the target and
//! checking the arguments every one of them takes, the rule that keeps a
//! Qiskit circuit off the native backend and QMIO, and building the backend
//! the run goes to and pairing it with its planner. The entry points are
//! `run_quantum_circuit`, `train`, `qml.train` and `qml.predict` (#419), and
//! the native QML API (#615): `Model.fit`, `TrainedModel.predict` and `run`,
//! `qml.expval`, `qml.jacobian`, `qml.vjp` and `qml.kernel_matrix`, which run
//! only native circuits and so never need the circuit rule.
//!
//! These are phases, not one call: each entry point calls them in its own
//! order, so its own checks (the optimizer, `final_shots`, the callback, the
//! labels, the dimensions…) still come where they always did, and every
//! check still comes before the backend exists, which on CUNQA requests a
//! SLURM allocation (#418). The seed and the run id stay each entry point's
//! own (contract C-7): only the id's prefix is chosen here.

use std::sync::Arc;

use pyo3::prelude::*;

use super::backend_config::{build_backend_config, checked_shots_and_qpus, validate_id};
use super::calibration;
use super::extract::UnsignedArg;
use super::options::OptionsArg;
use super::seeds::check_seed_for_backend;
use super::targets::{Allocation, Manifest, Selection};
use crate::evaluation::CircuitSource;
use crate::exceptions::configuration_error;
use crate::infrastructure::{
    BackendConfig, BoundCircuit, ExecutionConfig, Infrastructure, InfrastructureError, OptLevel,
    Planner, QuantumBackend, RunParams,
};
use crate::orchestration::{Resources, Scheduler};

/// Why `run_quantum_circuit(..., infrastructure="qmio")` rejects a Qiskit
/// `QuantumCircuit`; `backend_compatibility` reports the same text.
pub(super) const QMIO_REJECTS_QISKIT: &str =
    "the 'qmio' infrastructure runs entirely in Rust (GIL-free) and cannot \
     serialize a Qiskit QuantumCircuit; pass a polypus.Circuit or an OpenQASM \
     2.0 string";

/// Why `qml.train` and `qml.predict` reject `infrastructure="qmio"`.
const QMIO_REJECTS_QML: &str =
    "the 'qmio' infrastructure runs entirely in Rust (GIL-free) and cannot \
     serialize the Qiskit circuits of a QML model";

/// Why `run_quantum_circuit(..., backend="polypus")` rejects a Qiskit
/// `QuantumCircuit`; `backend_compatibility` reports the same text.
pub(super) const NATIVE_REJECTS_QISKIT: &str =
    "the native 'polypus' backend cannot execute a Qiskit QuantumCircuit; \
     pass a polypus.Circuit or an OpenQASM 2.0 string, or use backend=\"aer\"";

/// Why `train(..., backend="polypus")` rejects a Qiskit circuit template.
const TRAIN_NATIVE_REJECTS_QISKIT: &str =
    "the native 'polypus' backend requires a native polypus.Circuit; \
     got a Qiskit circuit. Build it with polypus.Circuit or use backend=\"aer\"";

/// Why `train(..., infrastructure="qmio")` rejects a Qiskit circuit template.
const TRAIN_QMIO_REJECTS_QISKIT: &str =
    "the 'qmio' infrastructure requires a native polypus.Circuit (GIL-free \
     serialization); got a Qiskit circuit. Build it with polypus.Circuit";

/// Why `qml.train(..., backend="polypus")` is rejected.
const QML_TRAIN_NATIVE: &str =
    "the native 'polypus' backend is not supported for qml.train (feature maps \
     and ansätze are Qiskit circuits); use backend=\"aer\"";

/// Why `qml.predict(..., backend="polypus")` is rejected.
const QML_PREDICT_NATIVE: &str =
    "the native 'polypus' backend is not supported for qml.predict (feature maps \
     and ansätze are Qiskit circuits); use backend=\"aer\"";

/// The entry point a run is prepared for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Entry {
    /// `polypus.run_quantum_circuit`.
    Run,
    /// `polypus.train`.
    Train,
    /// `polypus.qml.train`.
    QmlTrain,
    /// `polypus.qml.predict`.
    QmlPredict,
    /// `polypus.qml.Model.fit`.
    ModelFit,
    /// `polypus.qml.TrainedModel.predict`.
    TrainedPredict,
    /// `polypus.qml.TrainedModel.run`.
    TrainedRun,
    /// `polypus.qml.expval`.
    Expval,
    /// `polypus.qml.jacobian`.
    Jacobian,
    /// `polypus.qml.vjp`.
    Vjp,
    /// `polypus.qml.kernel_matrix`.
    KernelMatrix,
}

impl Entry {
    /// The label its generated run id starts with, or `None` when the
    /// caller's `id` is the run id. The id names the SLURM job family, the
    /// temporary files and the log stream, so a new entry point has to choose
    /// it here rather than inherit one.
    fn id_label(self) -> Option<&'static str> {
        match self {
            Entry::Run => Some("run"),
            Entry::QmlPredict => Some("predict"),
            Entry::TrainedPredict | Entry::TrainedRun => Some("qml"),
            Entry::Expval => Some("qml_expval"),
            Entry::Jacobian => Some("qml_jacobian"),
            Entry::Vjp => Some("qml_vjp"),
            Entry::KernelMatrix => Some("qml_kernel_matrix"),
            Entry::Train | Entry::QmlTrain | Entry::ModelFit => None,
        }
    }

    /// Why a Qiskit circuit cannot run on the native backend here. The
    /// native QML entry points run only native circuits and never call
    /// [`reject_foreign_circuit`], so they never show it; they name
    /// `run_quantum_circuit`'s message only to keep the `match` exhaustive.
    fn native_rejection(self) -> &'static str {
        match self {
            Entry::Run
            | Entry::ModelFit
            | Entry::TrainedPredict
            | Entry::TrainedRun
            | Entry::Expval
            | Entry::Jacobian
            | Entry::Vjp
            | Entry::KernelMatrix => NATIVE_REJECTS_QISKIT,
            Entry::Train => TRAIN_NATIVE_REJECTS_QISKIT,
            Entry::QmlTrain => QML_TRAIN_NATIVE,
            Entry::QmlPredict => QML_PREDICT_NATIVE,
        }
    }

    /// Why a Qiskit circuit cannot run on QMIO here. As for
    /// [`native_rejection`](Self::native_rejection), the native QML entry
    /// points never show it.
    fn qmio_rejection(self) -> &'static str {
        match self {
            Entry::Run
            | Entry::ModelFit
            | Entry::TrainedPredict
            | Entry::TrainedRun
            | Entry::Expval
            | Entry::Jacobian
            | Entry::Vjp
            | Entry::KernelMatrix => QMIO_REJECTS_QISKIT,
            Entry::Train => TRAIN_QMIO_REJECTS_QISKIT,
            Entry::QmlTrain | Entry::QmlPredict => QMIO_REJECTS_QML,
        }
    }
}

/// The arguments that choose where a run executes: `target=`, or the
/// `infrastructure`/`backend` strings and the provider arguments. An entry
/// point without one of them passes `None` (`fusion` in `qml.train` and
/// `qml.predict`).
pub(super) struct TargetArgs<'a, 'py> {
    pub(super) target: Option<&'a Bound<'py, PyAny>>,
    pub(super) infrastructure: Option<String>,
    pub(super) backend: &'a str,
    pub(super) sim_method: &'a str,
    pub(super) noise_model: Option<Bound<'py, PyAny>>,
    pub(super) fusion: Option<bool>,
    pub(super) nodes: Option<UnsignedArg<u32>>,
    pub(super) cores_per_qpu: Option<UnsignedArg<u32>>,
    pub(super) walltime: Option<String>,
}

/// The [`Selection`] `args` make, the first check of every entry point: a
/// `target=` next to a string argument is a `ConfigurationError`, and without
/// `target=` an omitted `infrastructure` is `"local"`. `nodes` and
/// `cores_per_qpu` are not checked here: [`check_arguments`] does, so an
/// out-of-range one given next to `target=` is the conflict.
pub(super) fn select(args: TargetArgs<'_, '_>) -> PyResult<Selection> {
    Selection::new(
        args.target,
        args.infrastructure,
        args.backend,
        args.sim_method,
        args.noise_model,
        args.fusion,
        args.nodes,
        args.cores_per_qpu,
        args.walltime,
    )
}

/// What [`check_arguments`] checked: the prefix of the run id, `shots` and
/// `n_qpus` in range and `>= 1`, and the CUNQA allocation the target is
/// resolved with.
pub(super) struct CheckedArguments {
    /// The prefix of the run id, which [`unique_id`](super::seeds::unique_id)
    /// suffixes with a UUID: the caller's `id` when training, else
    /// `{label}_{n_qpus}_{infrastructure}`, the label being `run` for
    /// `run_quantum_circuit`, `predict` for `qml.predict`, `qml` for
    /// `TrainedModel.predict` and `run`, and `qml_expval`, `qml_jacobian`,
    /// `qml_vjp` and `qml_kernel_matrix` for the primitives.
    pub(super) id: String,
    pub(super) shots: u32,
    pub(super) n_qpus: u32,
    pub(super) allocation: Allocation,
}

/// The argument checks every entry point makes right after [`select`], in
/// this order: `shots` and `n_qpus` (each its range, then its `>= 1`,
/// contracts C-3 and C-11), the CUNQA allocation (`nodes`, `cores_per_qpu`,
/// `walltime`), and the caller's `id` (training only, contract C-9), which an
/// entry point that trains always passes: Python requires it, and a missing
/// one is checked as the empty id C-9 refuses. Every refusal is a
/// `polypus.ConfigurationError`.
pub(super) fn check_arguments(
    entry: Entry,
    selection: &Selection,
    shots: &UnsignedArg<u32>,
    n_qpus: &UnsignedArg<u32>,
    id: Option<String>,
) -> PyResult<CheckedArguments> {
    let checked = |id: String| -> PyResult<CheckedArguments> {
        let (shots, n_qpus) = checked_shots_and_qpus(shots, n_qpus)?;
        let allocation = selection.validate_allocation()?;
        Ok(CheckedArguments {
            id,
            shots,
            n_qpus,
            allocation,
        })
    };
    match entry.id_label() {
        Some(label) => {
            let mut checked = checked(String::new())?;
            checked.id = format!("{label}_{}_{}", checked.n_qpus, selection.infrastructure);
            Ok(checked)
        }
        None => {
            let checked = checked(id.unwrap_or_default())?;
            validate_id(&checked.id)?;
            Ok(checked)
        }
    }
}

/// What an entry point runs, as far as where it can run is concerned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum CircuitKind {
    /// A `polypus.Circuit`.
    Native,
    /// An OpenQASM 2.0 string.
    Qasm,
    /// A Qiskit `QuantumCircuit`.
    Qiskit,
}

impl CircuitKind {
    /// The kind of a bound circuit `run_quantum_circuit` runs.
    pub(super) fn of_bound(circuit: &BoundCircuit) -> Self {
        match circuit {
            BoundCircuit::Native(_) => Self::Native,
            BoundCircuit::Qasm2(_) => Self::Qasm,
            BoundCircuit::Foreign(_) => Self::Qiskit,
        }
    }

    /// The kind of a template `train` binds.
    pub(super) fn of_source(source: &CircuitSource) -> Self {
        match source {
            CircuitSource::Native(_) => Self::Native,
            CircuitSource::Qiskit(_) => Self::Qiskit,
        }
    }
}

/// Where the `circuit` runs, once its kind is known: `backend="auto"` is
/// chosen first ([`Selection::choose_auto`]), then [`reject_foreign_circuit`]
/// applies to the chosen device.
pub(super) fn place_circuit(
    entry: Entry,
    selection: &mut Selection,
    circuit: CircuitKind,
) -> PyResult<()> {
    selection.choose_auto(circuit == CircuitKind::Native);
    reject_foreign_circuit(entry, selection, circuit == CircuitKind::Qiskit)
}

/// The one rule on where a circuit can run: a Qiskit circuit (`foreign`) runs
/// on neither the native backend nor QMIO, which read circuits in Rust,
/// without the interpreter. Each entry point raises its own message, QMIO's
/// first: on `qmio` the `backend` string is read as a program format, never
/// as a device, so a native device name there (`backend="polypus"`) does not
/// select the native simulator, and the native message's advice to use
/// `backend="aer"` does not apply (#617). Anywhere else a native name gets the
/// native message; on `cunqa` and the registered backends, which refuse that
/// name later in `resolve`, its advice is the one they need. `qml.train` and
/// `qml.predict` always pass `foreign`, since a QML model is a Qiskit circuit.
fn reject_foreign_circuit(entry: Entry, selection: &Selection, foreign: bool) -> PyResult<()> {
    if !foreign {
        return Ok(());
    }
    if selection.infrastructure == "qmio" {
        return Err(configuration_error(entry.qmio_rejection()));
    }
    if selection.names_native_backend() {
        return Err(configuration_error(entry.native_rejection()));
    }
    Ok(())
}

/// Contract C-4 on CUNQA (ADR 0011): a dynamic circuit is refused with
/// `polypus.CunqaError` before the backend exists, so before `qraise` asks
/// SLURM for anything. CUNQA's dynamic executor drops conditions and resets
/// without an error until the opt-in real test opens the gate. `dynamic` is
/// only evaluated on CUNQA, where it may parse an OpenQASM program.
pub(super) fn reject_dynamic_on_cunqa(
    selection: &Selection,
    dynamic: impl FnOnce() -> bool,
) -> PyResult<()> {
    if selection.infrastructure == "cunqa" && dynamic() {
        return Err(crate::exceptions::backend_error_to_pyerr(
            crate::infrastructure::BackendError::Cunqa(
                crate::infrastructure::CUNQA_REJECTS_DYNAMIC.to_string(),
            ),
        ));
    }
    Ok(())
}

/// The [`BackendConfig`] the run goes to, and the [`Manifest`] it reports:
/// `selection` resolved with the `allocation` [`check_arguments`] checked and
/// `options`, and mapped by [`build_backend_config`], with the run's resolved
/// `seed` checked against it ([`check_seed_for_backend`]: below `2^63` on Aer
/// and CUNQA, #393). When that is the native simulator, its gate-parallel
/// threshold is calibrated here, lazily, before the backend is built (#351);
/// no other backend reads it, so they never pay for it.
pub(super) fn backend_config(
    py: Python<'_>,
    selection: Selection,
    allocation: Allocation,
    options: Option<OptionsArg>,
    seed: Option<u64>,
) -> PyResult<(BackendConfig, Manifest)> {
    let backend = selection.backend.clone();
    let target = selection.resolve(allocation, options.map(OptionsArg::into_inner))?;
    let manifest = target.manifest(&backend);
    let config = build_backend_config(target)?;
    check_seed_for_backend(seed, &config)?;
    if matches!(config, BackendConfig::LocalNative { .. }) {
        calibration::prepare_native_threshold(py)?;
    }
    Ok((config, manifest))
}

/// The [`ExecutionConfig`] of a run: its effective `id`, its shots and QPUs,
/// where it goes and its base `seed` (`None` only on QMIO, which is not
/// seeded).
pub(super) fn execution_config(
    id: String,
    shots: u32,
    n_qpus: u32,
    infrastructure: String,
    backend_config: BackendConfig,
    seed: Option<u64>,
) -> ExecutionConfig {
    ExecutionConfig {
        id,
        shots,
        n_qpus,
        infrastructure,
        backend_config,
        opt_level: OptLevel::default(),
        seed,
    }
}

/// Create the backend `config` selects. Creating it is what requests a CUNQA
/// allocation, so every argument check comes before this. In tests, each
/// call counts as one attempt to build a backend on its thread, failed ones
/// included, which `take_backend_builds` reads.
pub(super) fn backend(
    config: &ExecutionConfig,
) -> Result<Arc<dyn QuantumBackend>, InfrastructureError> {
    #[cfg(test)]
    BACKEND_BUILDS.set(BACKEND_BUILDS.get() + 1);
    Infrastructure::create_backend(config).map_err(InfrastructureError::Backend)
}

/// A single-run scheduler over `backend`, for a run that owns it, with
/// `planner`, or the backend's default planner when `None`, paired and
/// checked up front. Should the pairing fail (`Resources::new`), the backend
/// is closed before the error returns, so no allocation it holds (a CUNQA
/// `qraise`) outlives the call.
pub(super) fn scheduler_over(
    backend: Arc<dyn QuantumBackend>,
    planner: Option<Arc<dyn Planner>>,
    params: RunParams,
) -> Result<Scheduler, InfrastructureError> {
    match Resources::new(Arc::clone(&backend), planner, Arc::new(params)) {
        Ok(resources) => Ok(Scheduler::ephemeral(resources)),
        Err(e) => {
            backend.close();
            Err(e)
        }
    }
}

/// The [`backend`] `config` selects and a single-run [`scheduler_over`] it,
/// with `planner`, or the backend's default planner when `None`: a backend
/// that cannot be paired is closed before the error returns.
pub(super) fn scheduler(
    config: &ExecutionConfig,
    planner: Option<Arc<dyn Planner>>,
) -> Result<Scheduler, InfrastructureError> {
    scheduler_over(backend(config)?, planner, config.run_params())
}

#[cfg(test)]
thread_local! {
    /// The backends [`backend`] has tried to build on this thread, counted
    /// before each attempt, so a backend that fails to build (the sentinel of
    /// the entry-point tests) counts too. The sentinel counts only its own
    /// builds, so this count is what shows that a rejection on the native
    /// backend or QMIO came before any backend. Thread-local, so tests
    /// running in parallel do not see each other's builds; `py.detach` runs
    /// its closure on the calling thread.
    static BACKEND_BUILDS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The backends [`backend`] has tried to build on this thread since the last
/// call, which resets the count.
#[cfg(test)]
pub(super) fn take_backend_builds() -> usize {
    BACKEND_BUILDS.replace(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bindings::targets::{Aer, Native, Qmio};
    use crate::bindings::test_support::{register_sentinel_backend, UnpairableBackend};
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// The selection of `infrastructure`/`backend` on the string path, or of
    /// `target` when given.
    fn selection(
        target: Option<&Bound<'_, PyAny>>,
        infrastructure: Option<&str>,
        backend: &str,
    ) -> Selection {
        select(TargetArgs {
            target,
            infrastructure: infrastructure.map(str::to_owned),
            backend,
            sim_method: "automatic",
            noise_model: None,
            fusion: None,
            nodes: None,
            cores_per_qpu: None,
            walltime: None,
        })
        .expect("a valid selection")
    }

    /// `backend="auto"` is chosen before the circuit rule: a Qiskit circuit
    /// goes to Aer, not to the native backend's refusal, and a native one to
    /// the native simulator (#434).
    #[test]
    fn auto_is_chosen_before_the_circuit_rule() {
        Python::initialize();
        Python::attach(|_| {
            for (circuit, device) in [
                (CircuitKind::Native, "polypus"),
                (CircuitKind::Qasm, "aer"),
                (CircuitKind::Qiskit, "aer"),
            ] {
                for entry in [Entry::Run, Entry::Train] {
                    let mut auto = selection(None, Some("local"), "auto");
                    place_circuit(entry, &mut auto, circuit).expect("auto runs every circuit");
                    assert_eq!(auto.backend, device);
                }
            }
            let mut native = selection(None, Some("local"), "polypus");
            let err = place_circuit(Entry::Run, &mut native, CircuitKind::Qiskit).unwrap_err();
            assert!(err.to_string().contains(NATIVE_REJECTS_QISKIT), "{err}");
        });
    }

    /// The circuit rule over every entry point, every kind of destination and
    /// both kinds of circuit: a Qiskit circuit is refused on QMIO and on the
    /// native backend, each entry point with its own message; a native
    /// circuit, and any circuit elsewhere, passes. QMIO's message comes first,
    /// even for a native device name (#617); anywhere else a native name gets
    /// the native message, `cunqa` and a registered backend included.
    #[test]
    fn a_qiskit_circuit_is_refused_on_native_and_qmio_with_each_entry_points_message() {
        Python::initialize();
        Python::attach(|py| {
            let native_target = py.get_type::<Native>().call0().unwrap();
            let qmio_target = py.get_type::<Qmio>().call1(("openqasm",)).unwrap();
            let entries = [
                (Entry::Run, NATIVE_REJECTS_QISKIT, QMIO_REJECTS_QISKIT),
                (
                    Entry::Train,
                    "the native 'polypus' backend requires a native polypus.Circuit; got a \
                     Qiskit circuit. Build it with polypus.Circuit or use backend=\"aer\"",
                    "the 'qmio' infrastructure requires a native polypus.Circuit (GIL-free \
                     serialization); got a Qiskit circuit. Build it with polypus.Circuit",
                ),
                (
                    Entry::QmlTrain,
                    "the native 'polypus' backend is not supported for qml.train (feature \
                     maps and ansätze are Qiskit circuits); use backend=\"aer\"",
                    QMIO_REJECTS_QML,
                ),
                (
                    Entry::QmlPredict,
                    "the native 'polypus' backend is not supported for qml.predict (feature \
                     maps and ansätze are Qiskit circuits); use backend=\"aer\"",
                    QMIO_REJECTS_QML,
                ),
            ];
            for (entry, native_message, qmio_message) in entries {
                let destinations = [
                    (
                        selection(None, Some("local"), "polypus"),
                        Some(native_message),
                    ),
                    (
                        selection(Some(&native_target), None, "aer"),
                        Some(native_message),
                    ),
                    (
                        selection(None, Some("cunqa"), "polypus"),
                        Some(native_message),
                    ),
                    (
                        selection(None, Some("a-registered-name"), "polypus"),
                        Some(native_message),
                    ),
                    (selection(None, Some("qmio"), "polypus"), Some(qmio_message)),
                    (
                        selection(None, Some("qmio"), "openqasm"),
                        Some(qmio_message),
                    ),
                    (
                        selection(Some(&qmio_target), None, "aer"),
                        Some(qmio_message),
                    ),
                    (selection(None, Some("local"), "aer"), None),
                    (selection(None, Some("cunqa"), "aer"), None),
                    (selection(None, Some("a-registered-name"), "aer"), None),
                ];
                for (selection, refusal) in destinations {
                    let place = format!(
                        "{entry:?} on {}/{}",
                        selection.infrastructure, selection.backend
                    );
                    assert!(
                        reject_foreign_circuit(entry, &selection, false).is_ok(),
                        "{place}: a native circuit must pass"
                    );
                    let outcome = reject_foreign_circuit(entry, &selection, true);
                    match refusal {
                        None => assert!(outcome.is_ok(), "{place}: a Qiskit circuit must pass"),
                        Some(message) => {
                            let err = outcome.expect_err(&place);
                            assert_eq!(err.value(py).to_string(), message, "{place}");
                            crate::exceptions::tests::assert_configuration_error(&err, message);
                        }
                    }
                }
            }
        });
    }

    /// The run id's prefix: the caller's `id` when training, checked after
    /// `shots` and the allocation; generated from `n_qpus` and the
    /// infrastructure otherwise.
    #[test]
    fn the_run_id_prefix_is_the_callers_id_or_generated() {
        Python::initialize();
        let of = UnsignedArg::of;
        let id_of = |entry, selection: &Selection, shots, n_qpus, id: Option<&str>| {
            check_arguments(
                entry,
                selection,
                &of(shots),
                &of(n_qpus),
                id.map(str::to_owned),
            )
            .map(|checked| checked.id)
        };
        let run = selection(None, Some("local"), "aer");
        assert_eq!(id_of(Entry::Run, &run, 8, 3, None).unwrap(), "run_3_local");
        let predict = selection(None, Some("cunqa"), "aer");
        assert_eq!(
            id_of(Entry::QmlPredict, &predict, 8, 2, None).unwrap(),
            "predict_2_cunqa"
        );
        let train = selection(None, Some("local"), "aer");
        assert_eq!(
            id_of(Entry::Train, &train, 8, 1, Some("run1")).unwrap(),
            "run1"
        );
        // `shots` before the `id` charset.
        let err = id_of(Entry::Train, &train, 0, 1, Some("a b")).expect_err("shots=0 is rejected");
        crate::exceptions::tests::assert_configuration_error(&err, "shots must be >= 1, got 0");
        let err = id_of(Entry::Train, &train, 8, 1, Some("a b")).expect_err("a space is rejected");
        crate::exceptions::tests::assert_configuration_error(&err, "invalid character ' '");
        // Python requires `id`; a training entry point without one is checked
        // as the empty id contract C-9 refuses, never given a generated one.
        let err = id_of(Entry::QmlTrain, &train, 8, 1, None).expect_err("no id is rejected");
        crate::exceptions::tests::assert_configuration_error(&err, "id must not be empty");

        // The native QML entry points (#615): the prefixes `TrainedModel` and
        // the primitives generated before, and `Model.fit`'s own `id`.
        let local = selection(None, Some("local"), "polypus");
        for entry in [Entry::TrainedPredict, Entry::TrainedRun] {
            assert_eq!(
                id_of(entry, &local, 8, 1, None).unwrap(),
                "qml_1_local",
                "{entry:?}"
            );
        }
        let cunqa = selection(None, Some("cunqa"), "aer");
        for (entry, prefix) in [
            (Entry::Expval, "qml_expval_2_cunqa"),
            (Entry::Jacobian, "qml_jacobian_2_cunqa"),
            (Entry::Vjp, "qml_vjp_2_cunqa"),
            (Entry::KernelMatrix, "qml_kernel_matrix_2_cunqa"),
        ] {
            assert_eq!(id_of(entry, &cunqa, 8, 2, None).unwrap(), prefix);
        }
        let fit = selection(None, Some("local"), "polypus");
        assert_eq!(
            id_of(Entry::ModelFit, &fit, 8, 1, Some("qml")).unwrap(),
            "qml"
        );
        let err = id_of(Entry::ModelFit, &fit, 8, 1, Some("a b")).expect_err("a space is rejected");
        crate::exceptions::tests::assert_configuration_error(&err, "invalid character ' '");
    }

    /// `qml.train` and `qml.predict` call [`backend_config`], which calibrates
    /// the native threshold for a `BackendConfig::LocalNative`, only after
    /// [`reject_foreign_circuit`] has refused every `names_native_backend()`
    /// selection. That keeps calibration out of them only while every
    /// selection that resolves to `LocalNative` is `names_native_backend()`,
    /// which this pins over the string path and the typed targets.
    /// `names_native_backend()` must keep covering every one of these.
    #[test]
    fn every_selection_that_resolves_to_the_native_backend_names_it() {
        Python::initialize();
        Python::attach(|py| {
            let targets = [
                py.get_type::<Native>().call0().unwrap(),
                py.get_type::<Aer>().call0().unwrap(),
                py.get_type::<Qmio>().call1(("openqasm",)).unwrap(),
            ];
            let mut resolved_native = 0;
            let mut check = |selection: Selection, what: &str| {
                let native = selection.names_native_backend();
                let Ok(allocation) = selection.validate_allocation() else {
                    return;
                };
                let Ok(target) = selection.resolve(allocation, None) else {
                    return;
                };
                let Ok(config) = build_backend_config(target) else {
                    return;
                };
                if matches!(config, BackendConfig::LocalNative { .. }) {
                    resolved_native += 1;
                    assert!(
                        native,
                        "{what} resolves to LocalNative but is not names_native_backend()"
                    );
                }
            };
            for infrastructure in ["local", "cunqa", "qmio"] {
                for backend in [
                    "aer",
                    "AerSimulator",
                    "polypus",
                    "statevector",
                    "polypus_statevector",
                    "openqasm",
                    "qir",
                ] {
                    let args = TargetArgs {
                        target: None,
                        infrastructure: Some(infrastructure.to_owned()),
                        backend,
                        sim_method: "automatic",
                        noise_model: None,
                        fusion: None,
                        nodes: Some(UnsignedArg::of(1)),
                        cores_per_qpu: Some(UnsignedArg::of(1)),
                        walltime: None,
                    };
                    if let Ok(selection) = select(args) {
                        check(selection, &format!("{infrastructure}/{backend}"));
                    }
                }
            }
            for target in &targets {
                let args = TargetArgs {
                    target: Some(target),
                    infrastructure: None,
                    backend: "aer",
                    sim_method: "automatic",
                    noise_model: None,
                    fusion: None,
                    nodes: None,
                    cores_per_qpu: None,
                    walltime: None,
                };
                if let Ok(selection) = select(args) {
                    check(selection, &format!("target {target}"));
                }
            }
            // The three native aliases on `local` and the typed `Native`. Fewer
            // would mean the loops above checked nothing.
            assert_eq!(resolved_native, 4);
        });
    }

    /// The manifest [`backend_config`] returns for `selection`.
    fn manifest_of(py: Python<'_>, selection: Selection) -> Manifest {
        let allocation = selection.validate_allocation().expect("in range");
        backend_config(py, selection, allocation, None, None)
            .expect("the backend config builds")
            .1
    }

    /// A run that is not on QMIO reports the `backend` string it was chosen
    /// with, or the typed target's equivalent, and no program format.
    #[test]
    fn a_run_off_qmio_reports_its_backend_and_no_program_format() {
        Python::initialize();
        Python::attach(|py| {
            let aer = py.get_type::<Aer>().call0().unwrap();
            for (selection, backend) in [
                (
                    selection(None, Some("local"), "AerSimulator"),
                    "AerSimulator",
                ),
                (selection(None, Some("cunqa"), "aer"), "aer"),
                (selection(Some(&aer), None, "aer"), "aer"),
            ] {
                let manifest = manifest_of(py, selection);
                assert_eq!(manifest.backend, backend);
                assert_eq!(manifest.program_format, None, "{backend}");
            }
        });
    }

    /// Every spelling that runs on QMIO reports `"qmio"` as the backend and
    /// the program format it chose, the entry-point default `"aer"` included
    /// (OpenQASM), and so does a typed `Qmio` (#434).
    #[cfg(feature = "qmio")]
    #[test]
    fn a_qmio_run_reports_qmio_and_its_program_format() {
        Python::initialize();
        Python::attach(|py| {
            for (backend, format) in [
                ("aer", "openqasm"),
                ("openqasm", "openqasm"),
                ("qasm", "openqasm"),
                ("qmio", "openqasm"),
                ("qir", "qir"),
                ("qir_text", "qir"),
                ("qir_bitcode", "qir_bitcode"),
                ("qir_compiled", "qir_bitcode"),
            ] {
                let manifest = manifest_of(py, selection(None, Some("qmio"), backend));
                assert_eq!(manifest.backend, "qmio", "{backend}");
                assert_eq!(manifest.program_format, Some(format), "{backend}");
            }
            let typed = py.get_type::<Qmio>().call1(("qir",)).unwrap();
            let manifest = manifest_of(py, selection(Some(&typed), None, "aer"));
            assert_eq!(manifest.backend, "qmio");
            assert_eq!(manifest.program_format, Some("qir"));
        });
    }

    /// The order of [`check_arguments`] with integers out of range, read from
    /// Python as the entry points read them: `shots`, then `n_qpus`, then
    /// `nodes`, then `cores_per_qpu`, each refused by its range at the place
    /// of its `0`, and a negative `nodes` in the words of `0`'s refusal on
    /// `cunqa` only. A refusal returns no [`Allocation`], so no target can be
    /// resolved from an unchecked value.
    #[test]
    fn out_of_range_integers_are_refused_in_order_before_any_allocation() {
        Python::initialize();
        Python::attach(|py| {
            let read = |source: &str| {
                py.eval(&std::ffi::CString::new(source).unwrap(), None, None)
                    .unwrap()
                    .extract::<UnsignedArg<u32>>()
                    .unwrap()
            };
            let message = |infrastructure: &str,
                           shots: &str,
                           n_qpus: &str,
                           nodes: &str,
                           cores_per_qpu: &str| {
                let selection = select(TargetArgs {
                    target: None,
                    infrastructure: Some(infrastructure.to_owned()),
                    backend: "aer",
                    sim_method: "automatic",
                    noise_model: None,
                    fusion: None,
                    nodes: Some(read(nodes)),
                    cores_per_qpu: Some(read(cores_per_qpu)),
                    walltime: Some("soon".to_owned()),
                })
                .expect("the selection does not check the integers");
                let err =
                    check_arguments(Entry::Run, &selection, &read(shots), &read(n_qpus), None)
                        .err()
                        .expect("refused");
                let text = err.value(py).to_string();
                crate::exceptions::tests::assert_configuration_error(&err, &text);
                text
            };
            assert_eq!(
                message("cunqa", "-1", "-1", "-1", "-1"),
                "shots must be >= 1, got -1"
            );
            assert_eq!(
                message("cunqa", "0", "2**32", "-1", "-1"),
                "shots must be >= 1, got 0"
            );
            assert_eq!(
                message("cunqa", "1", "2**32", "-1", "-1"),
                "n_qpus must be at most 4294967295, got 4294967296"
            );
            assert_eq!(
                message("cunqa", "1", "1", "-1", "2**32"),
                "nodes must be >= 1 for the 'cunqa' infrastructure, got -1"
            );
            assert_eq!(
                message("local", "1", "1", "-1", "2**32"),
                "nodes must be an integer >= 0, got -1"
            );
            assert_eq!(
                message("cunqa", "1", "1", "0", "2**32"),
                "nodes must be >= 1 for the 'cunqa' infrastructure, got 0"
            );
            assert_eq!(
                message("local", "1", "1", "0", "2**32"),
                "cores_per_qpu must be at most 4294967295, got 4294967296"
            );
            // The largest values pass their ranges: `walltime` is next.
            assert!(
                message("cunqa", "2**32 - 1", "2**32 - 1", "2**32 - 1", "2**32 - 1")
                    .contains("walltime"),
            );
        });
    }

    /// [`scheduler_over`], which every entry point pairs its backend with:
    /// a backend it cannot pair is closed exactly once, and the pairing's
    /// error returned.
    #[test]
    fn a_scheduler_that_cannot_be_built_closes_its_backend() {
        let closes = Arc::new(AtomicUsize::new(0));
        let backend = Arc::new(UnpairableBackend {
            closes: Arc::clone(&closes),
        });
        let params = execution_config(
            "unpairable".to_owned(),
            8,
            1,
            "local".to_owned(),
            BackendConfig::LocalNative { fusion: true },
            Some(1),
        )
        .run_params();
        match scheduler_over(backend, None, params) {
            Err(InfrastructureError::IncompatiblePlanner(_)) => {}
            Err(other) => panic!("expected IncompatiblePlanner, got {other:?}"),
            Ok(_) => panic!("the pairing must fail"),
        }
        assert_eq!(closes.load(Ordering::SeqCst), 1);
    }

    /// [`backend`] counts every attempt in [`take_backend_builds`], a backend
    /// that fails to build included, and [`scheduler`] builds through it.
    #[test]
    fn every_attempt_to_build_a_backend_is_counted() {
        static BUILDS: AtomicUsize = AtomicUsize::new(0);
        register_sentinel_backend("sentinel-prepare-builds", &BUILDS);
        take_backend_builds();
        let config = execution_config(
            "builds".to_owned(),
            8,
            1,
            "sentinel-prepare-builds".to_owned(),
            BackendConfig::Registered {
                name: "sentinel-prepare-builds".to_owned(),
                options: Default::default(),
            },
            Some(1),
        );
        assert!(backend(&config).is_err(), "the sentinel fails to build");
        assert_eq!(take_backend_builds(), 1);
        assert!(
            scheduler(&config, None).is_err(),
            "the sentinel fails to build"
        );
        assert_eq!(take_backend_builds(), 1);
        assert_eq!(BUILDS.load(Ordering::SeqCst), 2);
    }
}

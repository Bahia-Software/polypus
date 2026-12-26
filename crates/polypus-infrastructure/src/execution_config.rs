//! Construction-time execution configuration: [`ExecutionConfig`], the
//! provider-specific [`BackendConfig`] selected within it, and the OS-entropy
//! helpers used to draw a default seed or the random bytes of a run id.
//!
//! [`ExecutionConfig::run_params`] projects the per-call [`RunParams`] view a
//! backend reads; the construction-only fields never reach execution. This
//! module also owns the seed limit and dynamic-circuit rules shared with the
//! backends and the FFI edge: [`AER_SEED_LIMIT`] and
//! [`BackendConfig::check_seed`] reject an explicit seed Aer cannot represent
//! (contract C-7), and [`QMIO_REJECTS_DYNAMIC`] / [`qmio_rejects_as_dynamic`]
//! decide whether QMIO refuses a circuit as dynamic before serialising it (ADR
//! 0011).
//!
//! [`random_seed`] and [`random_id_bytes`] draw from OS entropy and return
//! [`EntropyError`] instead of panicking when the source is unavailable.

use std::collections::HashMap;

use pyo3::prelude::*;
use rand::TryRng;

use polypus_backend::{OptLevel, OptionValue, RunParams};

use crate::error::{EntropyError, SeedOutOfRange};

/// Seeds below this limit, `2^63`, are the ones Qiskit Aer accepts: its
/// `seed_simulator` is a signed 64-bit integer. A seed drawn from OS entropy
/// ([`random_seed`]) is always below it, so the seed a run reports is the one
/// Aer receives; an explicit seed at or above it is rejected on the backends
/// that run on Aer ([`BackendConfig::check_seed`]) (contract C-7).
pub const AER_SEED_LIMIT: u64 = 1 << 63;

/// **Construction-time** execution configuration: everything the
/// [`Infrastructure`](crate::Infrastructure) factory needs to *build* a backend,
/// including the provider-specific [`BackendConfig`] (Aer noise model, CUNQA node
/// count) and the `n_qpus` replica count.
///
/// This is deliberately distinct from [`RunParams`], the small, pyo3-free struct a
/// backend reads on *every* [`run_circuits`](crate::QuantumBackend::run_circuits)
/// call. The audit (plan Fase 1) confirmed no backend reads `backend_config`,
/// `infrastructure` or `n_qpus` at execution time — they are consumed once, here,
/// at construction (or, for `n_qpus`, by the shot-distributing planner it is passed
/// to). Deriving the per-call view is [`run_params`](Self::run_params).
#[derive(Debug, Clone)]
pub struct ExecutionConfig {
    /// Unique identifier for this run (logging, temp files, SLURM job names).
    ///
    /// Already validated when it comes from a Python entry point: `train` /
    /// `qml.train` restrict the caller-supplied *prefix* to `[A-Za-z0-9._-]`,
    /// non-empty and at most 64 characters (contract C-9, `validate_id` in
    /// `crate::bindings`) before appending the UUID v4 suffix, precisely because
    /// this string reaches CUNQA's SLURM `family_name`/`family_id` and the temp
    /// file / log stream names above. Constructing an `ExecutionConfig` directly
    /// from Rust bypasses that check — keep the same charset if the value can
    /// reach an external tool.
    pub id: String,
    /// Number of shots per circuit.
    pub shots: u32,
    /// Number of QPUs to target.
    pub n_qpus: u32,
    /// Human-readable infrastructure label (`"local"`, `"cunqa"`, …).
    ///
    /// Informational only: backend dispatch is driven by [`BackendConfig`],
    /// which is the single source of truth for *which* backend runs.
    pub infrastructure: String,
    /// Provider-specific configuration.
    pub backend_config: BackendConfig,
    /// Optimization effort for the backend's transpiler.
    ///
    /// Travels to [`crate::Transpiler::transpile`] as a
    /// [`TranspileOptions`](crate::TranspileOptions) *argument*
    /// (the *tuning*), while the transpilation *strategy* is injected into the
    /// backend by composition. Defaults to [`OptLevel::Light`]; with the default
    /// [`IdentityTranspiler`](crate::IdentityTranspiler) it has
    /// no effect on results.
    pub opt_level: OptLevel,
    /// Explicit RNG seed for shot sampling.
    ///
    /// Consumed by every backend that samples shots itself: the native
    /// statevector backend
    /// ([`NativeStatevectorBackend`](crate::NativeStatevectorBackend))
    /// seeds its per-circuit sampling stream directly, while [`Local`](BackendConfig::Local)
    /// and [`Cunqa`](BackendConfig::Cunqa) forward it to the underlying Aer
    /// (`seed_simulator`) and CUNQA `run(..., seed=...)` calls respectively.
    /// The Python-facing layer resolves it to `Some` whenever a seed-consuming
    /// backend runs (user-supplied value or a fresh OS-entropy draw), so the
    /// effective seed can be reported back in the run manifest (contract
    /// C-7). `None` means "no explicit seed", and each backend falls back to
    /// its own unseeded default. Decoupled from [`id`](Self::id), which is
    /// only a logging/temp-file/SLURM label.
    pub seed: Option<u64>,
}

impl ExecutionConfig {
    /// Project the per-call view a backend and planner actually read: the pyo3-free
    /// [`RunParams`]. Drops the construction-only fields (`backend_config`,
    /// `infrastructure`, `n_qpus`), which no `run_circuits` consults.
    pub fn run_params(&self) -> RunParams {
        RunParams {
            id: self.id.clone(),
            shots: self.shots,
            seed: self.seed,
            opt_level: self.opt_level,
        }
    }
}

/// Draw a fresh seed from OS entropy, below [`AER_SEED_LIMIT`] (63 random
/// bits).
///
/// Used as the default when no explicit seed is supplied, so an omitted seed
/// produces genuine (independent) shot noise across runs rather than repeating a
/// value derived from the run [`id`](ExecutionConfig::id). The top bit is
/// cleared so the same value is valid on every backend: on the run's first
/// call Aer receives exactly the seed the run manifest reports, so a one-call
/// run replays outside Polypus too (#393).
///
/// # Errors
///
/// [`EntropyError`] if the OS entropy source is unavailable. Unlikely, but this
/// is reachable from every Python entry point that defaults its seed, so it is
/// returned rather than panicked on (`ENGINEERING.md` §9).
pub fn random_seed() -> Result<u64, EntropyError> {
    random_seed_from(&mut rand::rngs::SysRng)
}

/// Draw a seed from `rng`: the body of [`random_seed`], with the entropy source
/// injectable so its failure path can be tested.
pub(crate) fn random_seed_from<R>(rng: &mut R) -> Result<u64, EntropyError>
where
    R: TryRng,
    R::Error: std::error::Error + Send + Sync + 'static,
{
    rng.try_next_u64()
        .map(|seed| seed & (AER_SEED_LIMIT - 1))
        .map_err(EntropyError::new)
}

/// Draw the 16 random bytes of a run id's UUID v4 suffix from OS entropy.
///
/// The FFI edge builds the UUID from these bytes rather than letting the `uuid`
/// crate draw them, which panics when `getrandom` fails (#264). Every run entry
/// point (`run_quantum_circuit`, `train`, `qml.train`, `qml.predict`) draws a
/// run id — with or without an explicit seed — so this is the one OS-entropy
/// read no call can skip.
///
/// # Errors
///
/// [`EntropyError`] if the OS entropy source is unavailable, returned rather
/// than panicked on (`ENGINEERING.md` §9).
pub fn random_id_bytes() -> Result<[u8; 16], EntropyError> {
    random_id_bytes_from(&mut rand::rngs::SysRng)
}

/// Fill run-id bytes from `rng`: the body of [`random_id_bytes`], with the
/// entropy source injectable so its failure path can be tested.
pub(crate) fn random_id_bytes_from<R>(rng: &mut R) -> Result<[u8; 16], EntropyError>
where
    R: TryRng,
    R::Error: std::error::Error + Send + Sync + 'static,
{
    let mut bytes = [0u8; 16];
    rng.try_fill_bytes(&mut bytes)
        .map_err(EntropyError::for_run_id)?;
    Ok(bytes)
}

/// Provider-specific configuration.
///
/// Each variant declares exactly the fields its backend needs. Supporting a new
/// provider (IBM, IQM, an HPC scheduler, …) means adding one variant here and
/// one [`crate::QuantumBackend`] implementation — existing
/// variants, backends, and every algorithm stay untouched.
#[derive(Debug)]
pub enum BackendConfig {
    /// Local Qiskit Aer simulator.
    Local {
        /// Aer simulation method: `"automatic"`, `"statevector"`, `"matrix_product_state"`, …
        sim_method: String,
        /// Optional Qiskit `NoiseModel` forwarded to the Aer backend.
        noise_model: Option<Py<PyAny>>,
    },
    /// Local pure-Rust statevector simulator (`polypus-sim`).
    ///
    /// Selected with `backend="polypus"`. Runs entirely in Rust (no GIL, no
    /// Qiskit) on a [`crate::NativeStatevectorBackend`]. It is
    /// noiseless by construction, so its only provider-specific field is
    /// `fusion`; the shot count and run id travel in [`ExecutionConfig`].
    LocalNative {
        /// Whether the backend may fuse gates (diagonal-run and dense
        /// connected-component fusion — see
        /// [`polypus_sim::StatevectorSimulator::fusion`]) before applying
        /// them. Defaults to `true`; `false` runs the circuit strictly
        /// gate-by-gate, exactly as written, for a caller that wants a pure
        /// simulation unaffected by the fusion heuristics.
        fusion: bool,
    },
    /// CUNQA distributed QPU platform (SLURM-managed HPC).
    Cunqa {
        /// Simulation method for CUNQA's simulated QPUs.
        sim_method: String,
        /// Number of cluster nodes to reserve.
        nodes: u32,
        /// CPU cores reserved per QPU.
        cores_per_qpu: u32,
        /// SLURM walltime of the QPUs, `HH:MM:SS` (see
        /// [`validate_walltime`](crate::cunqa::validate_walltime)).
        walltime: String,
    },
    /// A backend built through the **runtime registry**
    /// ([`polypus_backend::register_backend`]), selected by `name`. This is how a
    /// third-party backend — and Polypus's own registry-migrated backends (QMIO, the
    /// subprocess bridge) — are dispatched without a dedicated typed variant here.
    ///
    /// `options` is the provider-specific configuration — string keys mapped to a
    /// string or a list of strings ([`OptionValue`]) — handed to the factory in the
    /// [`BackendBuildContext`](polypus_backend::BackendBuildContext).
    /// It replaced the former hardcoded `Qmio { … }` variant: QMIO now registers a
    /// factory (`qmio::qmio_factory`) that reads its `endpoint`/`program_format`/…
    /// from here. Only the endpoints that carry a `Py<PyAny>` (Aer's noise model)
    /// still need a typed variant; everything pyo3-free flows through this one.
    Registered {
        /// The registered backend name (e.g. `"qmio"`, `"subprocess"`, or a third
        /// party's own).
        name: String,
        /// Provider-specific configuration, as documented per backend.
        options: HashMap<String, OptionValue>,
    },
}

impl BackendConfig {
    /// Check that `seed` is one this backend can take (contract C-7).
    ///
    /// The backends that run on Qiskit Aer, [`Local`](BackendConfig::Local)
    /// and [`Cunqa`](BackendConfig::Cunqa) (whose simulated QPUs are Aer), take
    /// a seed below [`AER_SEED_LIMIT`]; a larger one would reach Aer masked to
    /// 63 bits, so two seeds that differ only in bit 63 would give the same
    /// counts and the reported seed would not be the one Aer used (#393). The
    /// native backend and every [`Registered`](BackendConfig::Registered) one
    /// take any `u64`.
    ///
    /// # Errors
    ///
    /// [`SeedOutOfRange`] for a seed of `2^63` or more on Aer or CUNQA.
    pub fn check_seed(&self, seed: u64) -> Result<(), SeedOutOfRange> {
        let backend = match self {
            BackendConfig::Local { .. } => "Qiskit Aer (backend=\"aer\" or target=polypus.Aer())",
            BackendConfig::Cunqa { .. } => {
                "CUNQA's simulated QPUs (infrastructure=\"cunqa\" or \
                 target=polypus.Cunqa(...)), which run on Qiskit Aer"
            }
            BackendConfig::LocalNative { .. } | BackendConfig::Registered { .. } => return Ok(()),
        };
        if seed < AER_SEED_LIMIT {
            Ok(())
        } else {
            Err(SeedOutOfRange { seed, backend })
        }
    }
}

/// Manual [`Clone`]: the only non-`Clone` field is `BackendConfig::Local`'s
/// optional Qiskit `NoiseModel`, whose reference count must be bumped under the
/// GIL via `clone_ref` (the same pattern
/// [`Infrastructure::create_backend`](crate::Infrastructure::create_backend)
/// uses). Cloning a config is what lets an orchestration algorithm derive a
/// per-batch config that differs only in `shots` without mutating the caller's.
///
/// Clone a `Local` config with a noise model only while attached to the
/// interpreter (in a `#[pyfunction]`, outside `detach`): `Clone` cannot fail, so
/// this uses `Python::attach`, which can panic or hang when called from a thread
/// that is detached while the interpreter shuts down (docs/ENGINEERING.md §9).
/// No production path clones one today; code that runs while detached must not
/// start to.
impl Clone for BackendConfig {
    fn clone(&self) -> Self {
        match self {
            BackendConfig::Local {
                sim_method,
                noise_model,
            } => BackendConfig::Local {
                sim_method: sim_method.clone(),
                noise_model: noise_model
                    .as_ref()
                    .map(|nm| Python::attach(|py| nm.clone_ref(py))),
            },
            BackendConfig::LocalNative { fusion } => BackendConfig::LocalNative { fusion: *fusion },
            BackendConfig::Cunqa {
                sim_method,
                nodes,
                cores_per_qpu,
                walltime,
            } => BackendConfig::Cunqa {
                sim_method: sim_method.clone(),
                nodes: *nodes,
                cores_per_qpu: *cores_per_qpu,
                walltime: walltime.clone(),
            },
            BackendConfig::Registered { name, options } => BackendConfig::Registered {
                name: name.clone(),
                options: options.clone(),
            },
        }
    }
}

/// Why the QMIO path refuses a dynamic circuit (a mid-circuit measurement, a
/// reset or an `IfBit`), before it serializes or sends anything: the QPU takes
/// QIR Base Profile programs and terminal OpenQASM (ADR 0011). Defined outside
/// the `qmio` module so `polypus.backend_compatibility` reports it in every
/// build.
pub const QMIO_REJECTS_DYNAMIC: &str =
    "QMIO runs terminal circuits only (no mid-circuit measurement, reset or classically \
     controlled gate; QIR Base Profile), and this circuit is dynamic; see \
     docs/adr/0011-dynamic-circuits.md";

/// Whether QMIO refuses `circuit` as dynamic, with [`QMIO_REJECTS_DYNAMIC`],
/// before any program format serializes it: a dynamic `polypus.Circuit`, or
/// OpenQASM 2.0 text the native importer refuses as a dynamic program (a
/// `reset`, an `if`, a gate after a measurement). Text that fails to parse for
/// another reason is not refused here: the OpenQASM format forwards it unread,
/// as it always has. The QMIO run and `polypus.backend_compatibility` both
/// decide with this, so the check and the run agree.
pub fn qmio_rejects_as_dynamic(circuit: &polypus_backend::BoundCircuit) -> bool {
    use polypus_backend::BoundCircuit;
    match circuit {
        BoundCircuit::Native(cc) => cc.is_dynamic(),
        BoundCircuit::Qasm2(qasm) => {
            match polypus_circuit::ParameterizedCircuit::from_qasm2(qasm) {
                Ok(pc) => pc.is_dynamic(),
                // A parse failure is dynamic when the importer had read a
                // dynamic construct, or when the text has one it never reached.
                Err(err) => {
                    err.is_dynamic_program() || polypus_circuit::qasm2_has_dynamic_statement(qasm)
                }
            }
        }
        BoundCircuit::Foreign(_) => false,
    }
}

/// Representation of the program sent to the QMIO QPU.
///
/// The legible/compiled axis applies to QIR (a `.ll` text module vs assembled
/// `.bc` bitcode); OpenQASM has no standard binary form, so it is always text.
#[cfg(feature = "qmio")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QmioProgramFormat {
    /// OpenQASM text (`ConcreteCircuit::to_qasm2`, with the header retargeted to
    /// match the QMIO compiler — see `infrastructure::qmio`).
    OpenQasm,
    /// QIR Base Profile LLVM IR text (`ConcreteCircuit::to_qir`).
    QirText,
    /// Assembled QIR LLVM bitcode (`ConcreteCircuit::to_qir_bitcode`, needs
    /// `llvm-as` on `PATH`); travels as Python `bytes`.
    QirBitcode,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::BackendError;

    /// The RNG failure a broken entropy source reports.
    #[derive(Debug)]
    struct NoEntropy;
    impl std::fmt::Display for NoEntropy {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "getrandom: device not available")
        }
    }
    impl std::error::Error for NoEntropy {}

    /// An entropy source that always fails, like `SysRng` without a working
    /// `getrandom`.
    struct BrokenRng;
    impl TryRng for BrokenRng {
        type Error = NoEntropy;
        fn try_next_u32(&mut self) -> Result<u32, NoEntropy> {
            Err(NoEntropy)
        }
        fn try_next_u64(&mut self) -> Result<u64, NoEntropy> {
            Err(NoEntropy)
        }
        fn try_fill_bytes(&mut self, _dst: &mut [u8]) -> Result<(), NoEntropy> {
            Err(NoEntropy)
        }
    }

    /// A healthy, deterministic entropy source.
    struct ConstRng(u64);
    impl TryRng for ConstRng {
        type Error = NoEntropy;
        fn try_next_u32(&mut self) -> Result<u32, NoEntropy> {
            Ok(self.0 as u32)
        }
        fn try_next_u64(&mut self) -> Result<u64, NoEntropy> {
            Ok(self.0)
        }
        fn try_fill_bytes(&mut self, dst: &mut [u8]) -> Result<(), NoEntropy> {
            dst.fill(0);
            Ok(())
        }
    }

    /// A healthy entropy source with a non-zero, position-dependent pattern
    /// (byte `i` is `start + i`), so a test can tell its bytes from a zeroed
    /// buffer.
    struct CountingRng(u8);
    impl TryRng for CountingRng {
        type Error = NoEntropy;
        fn try_next_u32(&mut self) -> Result<u32, NoEntropy> {
            unreachable!("random_id_bytes_from must fill bytes, not draw a u32")
        }
        fn try_next_u64(&mut self) -> Result<u64, NoEntropy> {
            unreachable!("random_id_bytes_from must fill bytes, not draw a u64")
        }
        fn try_fill_bytes(&mut self, dst: &mut [u8]) -> Result<(), NoEntropy> {
            for byte in dst {
                *byte = self.0;
                self.0 = self.0.wrapping_add(1);
            }
            Ok(())
        }
    }

    fn broken_draw() -> EntropyError {
        random_seed_from(&mut BrokenRng).expect_err("a failing entropy source must be an Err")
    }

    #[test]
    fn failing_entropy_source_is_an_error_not_a_panic() {
        let err = broken_draw();
        let message = err.to_string();
        assert!(
            message.contains("OS entropy source unavailable"),
            "message must say what failed: {message}"
        );
        assert!(
            message.contains("getrandom: device not available"),
            "message must quote the underlying cause: {message}"
        );
        let source = std::error::Error::source(&err).expect("the cause is kept as source()");
        assert!(source.downcast_ref::<NoEntropy>().is_some());
    }

    #[test]
    fn healthy_entropy_source_yields_its_value() {
        assert_eq!(random_seed_from(&mut ConstRng(42)).unwrap(), 42);
    }

    /// A drawn seed is always one Aer accepts (#393): bit 63 is cleared, the
    /// other 63 bits are the entropy source's.
    #[test]
    fn a_drawn_seed_is_below_two_to_the_63_393() {
        assert_eq!(
            random_seed_from(&mut ConstRng(u64::MAX)).unwrap(),
            AER_SEED_LIMIT - 1
        );
        assert_eq!(random_seed_from(&mut ConstRng(1 << 63 | 7)).unwrap(), 7);
        for _ in 0..64 {
            assert!(random_seed().unwrap() < AER_SEED_LIMIT);
        }
    }

    fn local_aer() -> BackendConfig {
        BackendConfig::Local {
            sim_method: "automatic".to_string(),
            noise_model: None,
        }
    }

    fn cunqa() -> BackendConfig {
        BackendConfig::Cunqa {
            sim_method: "statevector".to_string(),
            nodes: 1,
            cores_per_qpu: 1,
            walltime: "00:10:00".to_string(),
        }
    }

    /// Aer and CUNQA take a seed below 2^63 and reject `2^63` and above,
    /// naming the backend and the limit (#393).
    #[test]
    fn aer_and_cunqa_reject_a_seed_of_two_to_the_63_or_more_393() {
        for (config, label) in [
            (
                local_aer(),
                "for Qiskit Aer (backend=\"aer\" or target=polypus.Aer()):",
            ),
            (
                cunqa(),
                "for CUNQA's simulated QPUs (infrastructure=\"cunqa\" or \
                 target=polypus.Cunqa(...)), which run on Qiskit Aer:",
            ),
        ] {
            assert!(config.check_seed(0).is_ok());
            assert!(config.check_seed(AER_SEED_LIMIT - 1).is_ok());
            for seed in [AER_SEED_LIMIT, u64::MAX] {
                let err = config
                    .check_seed(seed)
                    .expect_err("2^63 and above is rejected");
                let message = err.to_string();
                assert!(message.contains(&seed.to_string()), "{message}");
                assert!(message.contains(label), "{message}");
                assert!(message.contains("9223372036854775807"), "{message}");
            }
        }
    }

    /// The native backend and a registered one take any `u64` (#393).
    #[test]
    fn native_and_registered_backends_take_any_u64_seed_393() {
        let registered = BackendConfig::Registered {
            name: "subprocess".to_string(),
            options: HashMap::new(),
        };
        for config in [BackendConfig::LocalNative { fusion: true }, registered] {
            for seed in [0, AER_SEED_LIMIT, u64::MAX] {
                assert!(
                    config.check_seed(seed).is_ok(),
                    "{config:?} rejected {seed}"
                );
            }
        }
    }

    #[test]
    fn os_entropy_draws_independent_seeds() {
        assert_ne!(random_seed().unwrap(), random_seed().unwrap());
    }

    #[test]
    fn default_seed_failure_says_it_was_drawing_a_seed() {
        let message = broken_draw().to_string();
        assert!(
            message.contains("cannot draw a default seed"),
            "message must say what was being drawn: {message}"
        );
    }

    #[test]
    fn failing_entropy_source_for_a_run_id_is_an_error_not_a_panic() {
        let err = random_id_bytes_from(&mut BrokenRng)
            .expect_err("a failing entropy source must be an Err");
        let message = err.to_string();
        assert!(
            message.contains("OS entropy source unavailable: cannot draw a run id"),
            "message must say what failed and what was being drawn: {message}"
        );
        assert!(
            message.contains("getrandom: device not available"),
            "message must quote the underlying cause: {message}"
        );
        let source = std::error::Error::source(&err).expect("the cause is kept as source()");
        assert!(source.downcast_ref::<NoEntropy>().is_some());
    }

    #[test]
    fn healthy_entropy_source_yields_its_id_bytes() {
        let expected: [u8; 16] = std::array::from_fn(|i| 0x10 + i as u8);
        assert_eq!(
            random_id_bytes_from(&mut CountingRng(0x10)).unwrap(),
            expected
        );
    }

    #[test]
    fn os_entropy_draws_independent_id_bytes() {
        assert_ne!(random_id_bytes().unwrap(), random_id_bytes().unwrap());
    }

    #[test]
    fn entropy_error_crosses_the_contract_as_external() {
        let err = BackendError::from(broken_draw());
        let BackendError::External(boxed) = &err else {
            panic!("expected BackendError::External, got {err:?}");
        };
        assert!(
            boxed.downcast_ref::<EntropyError>().is_some(),
            "the edge must be able to recover the EntropyError"
        );
        // ...and through the standard `source()` chain.
        let source = std::error::Error::source(&err).expect("External exposes its payload");
        assert!(source.downcast_ref::<EntropyError>().is_some());
    }

    #[test]
    fn cloning_a_registered_config_keeps_string_and_list_options() {
        let options = HashMap::from([
            ("endpoint".to_string(), OptionValue::from("tcp://qpu:1")),
            (
                "command".to_string(),
                OptionValue::from(vec!["python3".to_string(), "/a b/w.py".to_string()]),
            ),
        ]);
        let config = BackendConfig::Registered {
            name: "acme".to_string(),
            options: options.clone(),
        };
        match config.clone() {
            BackendConfig::Registered {
                name,
                options: cloned,
            } => {
                assert_eq!(name, "acme");
                assert_eq!(cloned, options);
            }
            other => panic!("a Registered config must clone to Registered, got {other:?}"),
        }
    }
}

//! Typed execution targets (#434).
//!
//! A [`Target`] says where a run executes: Aer, the native simulator, CUNQA,
//! QMIO or a registered backend, with the settings each one reads. Python
//! builds one either from a target class (`polypus.Aer`, `Native`, `Cunqa`,
//! `Qmio`, `Registered`), each validating its own fields (a `sim_method` is
//! Aer's to check, when the run starts), or from the
//! `infrastructure`/`backend` strings through [`target_from_strings`], whose
//! aliases all live in [`ALIASES`].

use std::collections::{BTreeMap, HashMap};

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyString};

use super::backend_config::{checked_allocation, reject_aer_only_args};
use super::extract::UnsignedArg;
use super::options::OptionsArg;
use crate::exceptions::configuration_error;
use crate::infrastructure::{OptionValue, DEFAULT_CIRCUITS_PER_QPU};

/// Entry-point defaults of the string arguments. An argument that differs from
/// its default is "given", and conflicts with `target=`; `infrastructure`,
/// `nodes` and `cores_per_qpu` conflict whenever they are given at all.
pub(crate) const DEFAULT_INFRASTRUCTURE: &str = "local";
pub(crate) const DEFAULT_BACKEND: &str = "aer";
pub(crate) const DEFAULT_SIM_METHOD: &str = "automatic";
pub(crate) const DEFAULT_NODES: u32 = 1;
pub(crate) const DEFAULT_CORES_PER_QPU: u32 = 2;

/// The `backend` that leaves the device to the entry point, chosen by the
/// circuit ([`Selection::choose_auto`]).
pub(crate) const AUTO_BACKEND: &str = "auto";
/// The `backend` string of the native simulator.
const NATIVE_BACKEND: &str = "polypus";

/// The program representation submitted to the QMIO QPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ProgramFormat {
    OpenQasm,
    QirText,
    QirBitcode,
}

impl ProgramFormat {
    /// The name `polypus.Qmio(program_format=...)` reports.
    pub(crate) fn public_name(self) -> &'static str {
        match self {
            Self::OpenQasm => "openqasm",
            Self::QirText => "qir",
            Self::QirBitcode => "qir_bitcode",
        }
    }

    /// The value of the QMIO backend's `program_format` option.
    #[cfg_attr(not(feature = "qmio"), allow(dead_code))]
    pub(crate) fn option_value(self) -> &'static str {
        match self {
            Self::OpenQasm => "openqasm",
            Self::QirText => "qir_text",
            Self::QirBitcode => "qir_bitcode",
        }
    }
}

/// What an alias names: a `backend` device, or a QMIO program format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Scope {
    Device,
    ProgramFormat,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Canonical {
    Aer,
    Native,
    Format(ProgramFormat),
}

/// Every string accepted for `backend`, once. On `local` a device selects Aer
/// or the native simulator; `cunqa` accepts the Aer devices; on `qmio` the
/// string is a program format, and the entry-point default `"aer"` means
/// OpenQASM (see [`qmio_program_format`]), not an alias.
const ALIASES: &[(Scope, &str, Canonical)] = &[
    (Scope::Device, "aer", Canonical::Aer),
    (Scope::Device, "AerSimulator", Canonical::Aer),
    (Scope::Device, "polypus", Canonical::Native),
    (Scope::Device, "statevector", Canonical::Native),
    (Scope::Device, "polypus_statevector", Canonical::Native),
    (
        Scope::ProgramFormat,
        "openqasm",
        Canonical::Format(ProgramFormat::OpenQasm),
    ),
    (
        Scope::ProgramFormat,
        "qasm",
        Canonical::Format(ProgramFormat::OpenQasm),
    ),
    (
        Scope::ProgramFormat,
        "qmio",
        Canonical::Format(ProgramFormat::OpenQasm),
    ),
    (
        Scope::ProgramFormat,
        "qir",
        Canonical::Format(ProgramFormat::QirText),
    ),
    (
        Scope::ProgramFormat,
        "qir_text",
        Canonical::Format(ProgramFormat::QirText),
    ),
    (
        Scope::ProgramFormat,
        "qir_bitcode",
        Canonical::Format(ProgramFormat::QirBitcode),
    ),
    (
        Scope::ProgramFormat,
        "qir_compiled",
        Canonical::Format(ProgramFormat::QirBitcode),
    ),
];

fn lookup(scope: Scope, alias: &str) -> Option<Canonical> {
    ALIASES
        .iter()
        .find(|(s, a, _)| *s == scope && *a == alias)
        .map(|(_, _, canonical)| *canonical)
}

/// Whether `backend` names the native statevector simulator.
pub(crate) fn is_native_device(backend: &str) -> bool {
    lookup(Scope::Device, backend) == Some(Canonical::Native)
}

fn program_format(name: &str) -> PyResult<ProgramFormat> {
    match lookup(Scope::ProgramFormat, name) {
        Some(Canonical::Format(format)) => Ok(format),
        _ => Err(configuration_error(format!(
            "unknown qmio program format '{name}'; expected \"openqasm\", \"qir\", or \"qir_bitcode\""
        ))),
    }
}

/// The program format a `backend` string selects on `qmio`; the default
/// `"aer"` stands for OpenQASM.
#[cfg_attr(not(feature = "qmio"), allow(dead_code))]
fn qmio_program_format(backend: &str) -> PyResult<ProgramFormat> {
    if backend == DEFAULT_BACKEND {
        Ok(ProgramFormat::OpenQasm)
    } else {
        program_format(backend)
    }
}

/// Where a run reports it ran (contract C-7): `RunResult.backend` and
/// `RunResult.program_format`.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Manifest {
    /// The device: `"qmio"` on QMIO, else the `backend` string the run was
    /// chosen with.
    pub(crate) backend: String,
    /// The program format submitted to QMIO; `None` everywhere else.
    pub(crate) program_format: Option<&'static str>,
}

/// Where a run executes and the settings that backend reads.
pub(crate) enum Target {
    Aer {
        sim_method: String,
        noise_model: Option<Py<PyAny>>,
    },
    Native {
        fusion: Option<bool>,
    },
    Cunqa {
        nodes: u32,
        cores_per_qpu: u32,
        walltime: Option<String>,
        sim_method: String,
        circuits_per_qpu: u32,
    },
    /// `options` comes from the entry point's `options=` (endpoint, …).
    Qmio {
        program_format: ProgramFormat,
        options: HashMap<String, OptionValue>,
    },
    Registered {
        name: String,
        options: HashMap<String, OptionValue>,
    },
}

impl Target {
    /// The `infrastructure` string the equivalent string call passes.
    pub(crate) fn infrastructure_label(&self) -> String {
        match self {
            Self::Aer { .. } | Self::Native { .. } => "local".to_owned(),
            Self::Cunqa { .. } => "cunqa".to_owned(),
            Self::Qmio { .. } => "qmio".to_owned(),
            Self::Registered { name, .. } => name.clone(),
        }
    }

    /// The `backend` string the equivalent string call passes; the result
    /// reports [`manifest`](Self::manifest), which on QMIO differs.
    pub(crate) fn backend_label(&self) -> String {
        match self {
            Self::Native { .. } => NATIVE_BACKEND.to_owned(),
            Self::Qmio { program_format, .. } => program_format.public_name().to_owned(),
            Self::Aer { .. } | Self::Cunqa { .. } | Self::Registered { .. } => {
                DEFAULT_BACKEND.to_owned()
            }
        }
    }

    /// What a run on this target reports, `backend` being the string it was
    /// chosen with ([`Selection::backend`]). On QMIO that string is a program
    /// format, or the entry-point default, so the device is `"qmio"` and the
    /// format is reported apart (#434).
    pub(crate) fn manifest(&self, backend: &str) -> Manifest {
        match self {
            Self::Qmio { program_format, .. } => Manifest {
                backend: "qmio".to_owned(),
                program_format: Some(program_format.public_name()),
            },
            _ => Manifest {
                backend: backend.to_owned(),
                program_format: None,
            },
        }
    }

    fn equals(&self, other: &Self, py: Python<'_>) -> PyResult<bool> {
        Ok(match (self, other) {
            (
                Self::Aer {
                    sim_method: a,
                    noise_model: na,
                },
                Self::Aer {
                    sim_method: b,
                    noise_model: nb,
                },
            ) => {
                a == b
                    && match (na, nb) {
                        (None, None) => true,
                        (Some(x), Some(y)) => x.is(y) || x.bind(py).eq(y.bind(py))?,
                        _ => false,
                    }
            }
            (Self::Native { fusion: a }, Self::Native { fusion: b }) => a == b,
            (
                Self::Cunqa {
                    nodes: a1,
                    cores_per_qpu: a2,
                    walltime: a3,
                    sim_method: a4,
                    circuits_per_qpu: a5,
                },
                Self::Cunqa {
                    nodes: b1,
                    cores_per_qpu: b2,
                    walltime: b3,
                    sim_method: b4,
                    circuits_per_qpu: b5,
                },
            ) => a1 == b1 && a2 == b2 && a3 == b3 && a4 == b4 && a5 == b5,
            (
                Self::Qmio {
                    program_format: a,
                    options: oa,
                },
                Self::Qmio {
                    program_format: b,
                    options: ob,
                },
            ) => a == b && oa == ob,
            (
                Self::Registered {
                    name: a,
                    options: oa,
                },
                Self::Registered {
                    name: b,
                    options: ob,
                },
            ) => a == b && oa == ob,
            _ => false,
        })
    }

    fn repr(&self, py: Python<'_>) -> PyResult<String> {
        let text = |s: &str| -> PyResult<String> { Ok(PyString::new(py, s).repr()?.to_string()) };
        let optional = |s: &Option<String>| -> PyResult<String> {
            s.as_deref().map_or_else(|| Ok("None".to_owned()), text)
        };
        Ok(match self {
            Self::Aer {
                sim_method,
                noise_model,
            } => format!(
                "Aer(sim_method={}, noise_model={})",
                text(sim_method)?,
                match noise_model {
                    Some(model) => model.bind(py).repr()?.to_string(),
                    None => "None".to_owned(),
                }
            ),
            Self::Native { fusion } => format!(
                "Native(fusion={})",
                fusion.map_or("None", |f| if f { "True" } else { "False" })
            ),
            Self::Cunqa {
                nodes,
                cores_per_qpu,
                walltime,
                sim_method,
                circuits_per_qpu,
            } => format!(
                "Cunqa(nodes={nodes}, cores_per_qpu={cores_per_qpu}, walltime={}, sim_method={}, \
                 circuits_per_qpu={circuits_per_qpu})",
                optional(walltime)?,
                text(sim_method)?
            ),
            Self::Qmio { program_format, .. } => format!(
                "Qmio(program_format={})",
                text(program_format.public_name())?
            ),
            Self::Registered { name, options } => format!(
                "Registered({}, options={})",
                text(name)?,
                options_to_py(py, options)?.repr()?
            ),
        })
    }

    /// The Python target object for this target. `Qmio` drops `options`,
    /// which the entry point's `options=` carries.
    fn into_py(self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        Ok(match self {
            Self::Aer {
                sim_method,
                noise_model,
            } => Py::new(
                py,
                Aer {
                    sim_method,
                    noise_model,
                },
            )?
            .into_any(),
            Self::Native { fusion } => Py::new(py, Native { fusion })?.into_any(),
            Self::Cunqa {
                nodes,
                cores_per_qpu,
                walltime,
                sim_method,
                circuits_per_qpu,
            } => Py::new(
                py,
                Cunqa {
                    nodes,
                    cores_per_qpu,
                    walltime,
                    sim_method,
                    circuits_per_qpu,
                },
            )?
            .into_any(),
            Self::Qmio { program_format, .. } => Py::new(py, Qmio { program_format })?.into_any(),
            Self::Registered { name, options } => {
                Py::new(py, Registered { name, options })?.into_any()
            }
        })
    }
}

/// `options` as a `dict`, keys sorted so its repr is stable.
fn options_to_py<'py>(
    py: Python<'py>,
    options: &HashMap<String, OptionValue>,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    for (key, value) in options.iter().collect::<BTreeMap<_, _>>() {
        match value {
            OptionValue::Str(text) => dict.set_item(key, text)?,
            OptionValue::List(items) => dict.set_item(key, PyList::new(py, items)?)?,
            // `OptionValue` is `#[non_exhaustive]` in another crate, so the
            // match needs this arm: refuse a value it cannot show, never drop it.
            other => {
                return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                    "options['{key}'] holds an unsupported value {other:?}"
                )))
            }
        }
    }
    Ok(dict)
}

fn options_not_accepted(infrastructure: &str, count: usize) -> PyErr {
    configuration_error(format!(
        "the '{infrastructure}' infrastructure does not accept 'options' ({count} given); \
         the 'options' dict applies only to registry-backed backends (\"qmio\", \
         \"subprocess\", or a registered third-party backend)"
    ))
}

fn unknown_infrastructure(name: &str) -> PyErr {
    configuration_error(format!(
        "unknown infrastructure '{name}'; expected \"local\", \"cunqa\", \"qmio\", \
         or a registered backend name (see docs/backends.md)"
    ))
}

/// Map the `infrastructure` + `backend` strings and provider arguments to a
/// [`Target`], with the checks (and their order) the entry points always had.
///
/// `backend` selects the *device* within an infrastructure: on `local`, Aer or
/// the native simulator. CUNQA's QPUs always run Aer, with the simulator fixed
/// when they are raised, so `cunqa` accepts only an Aer device and rejects a
/// `noise_model`: both would otherwise be dropped silently. For the same
/// reason the native backend, `qmio` and registry-dispatched backends reject a
/// `noise_model` and a non-default `sim_method`, and registry backends a
/// non-default `backend`. On `qmio`, `backend` is the program format.
///
/// `fusion` is an `Option` so three cases stay distinct: omitted (`None`, each
/// backend does its own thing), `Some(false)` ("do not fuse", which every
/// backend honours) and `Some(true)` ("fuse", which only the native backend
/// can, so anywhere else it is rejected rather than silently ignored).
///
/// `options` is consumed only by registry-dispatched backends; a non-empty one
/// on `local`/`cunqa` is rejected. The CUNQA allocation is checked separately,
/// by `validate_cunqa_allocation`.
pub(crate) fn target_from_strings(
    infrastructure: &str,
    backend: &str,
    sim_method: &str,
    noise_model: Option<Py<PyAny>>,
    nodes: u32,
    cores_per_qpu: u32,
    walltime: Option<&str>,
    fusion: Option<bool>,
    options: Option<HashMap<String, OptionValue>>,
) -> PyResult<Target> {
    let is_native = infrastructure == "local" && is_native_device(backend);
    if fusion == Some(true) && !is_native {
        return Err(configuration_error(format!(
            "fusion=True applies only to the native backend=\"polypus\"; backend \"{backend}\" \
             on infrastructure \"{infrastructure}\" cannot fuse gates. Omit fusion, or pass \
             fusion=False for a gate-by-gate run."
        )));
    }
    if matches!(infrastructure, "local" | "cunqa") {
        if let Some(opts) = &options {
            if !opts.is_empty() {
                return Err(options_not_accepted(infrastructure, opts.len()));
            }
        }
    }
    if infrastructure == "cunqa" {
        if lookup(Scope::Device, backend) != Some(Canonical::Aer) {
            return Err(configuration_error(format!(
                "unknown cunqa backend '{backend}'; CUNQA's QPUs run Aer, expected \"aer\""
            )));
        }
        if noise_model.is_some() {
            return Err(configuration_error(
                "the 'cunqa' infrastructure does not accept a noise_model: its simulated QPUs \
                 are configured when they are raised, not per run; omit it, or use \
                 infrastructure=\"local\" with backend=\"aer\"",
            ));
        }
    }
    match infrastructure {
        "local" => match lookup(Scope::Device, backend) {
            Some(Canonical::Aer) => Ok(Target::Aer {
                sim_method: sim_method.to_owned(),
                noise_model,
            }),
            Some(Canonical::Native) => {
                if noise_model.is_some() {
                    return Err(configuration_error(
                        "the native 'polypus' backend is a noiseless statevector simulator \
                         and does not accept a noise_model; use backend=\"aer\"",
                    ));
                }
                // The native simulator has no simulation method to choose, so
                // a non-default `sim_method` would be dropped silently (#334).
                if sim_method != DEFAULT_SIM_METHOD {
                    return Err(configuration_error(format!(
                        "the native 'polypus' backend is a statevector simulator and does \
                         not accept sim_method=\"{sim_method}\"; omit it, or use \
                         backend=\"aer\""
                    )));
                }
                Ok(Target::Native { fusion })
            }
            _ => Err(configuration_error(format!(
                "unknown local backend '{backend}'; expected \"aer\" or \"polypus\""
            ))),
        },
        "cunqa" => Ok(Target::Cunqa {
            nodes,
            cores_per_qpu,
            walltime: walltime.map(str::to_owned),
            sim_method: sim_method.to_owned(),
            circuits_per_qpu: DEFAULT_CIRCUITS_PER_QPU,
        }),
        "qmio" => {
            #[cfg(not(feature = "qmio"))]
            {
                Err(configuration_error(
                    super::backend_config::QMIO_NOT_COMPILED,
                ))
            }
            #[cfg(feature = "qmio")]
            {
                let program_format = qmio_program_format(backend)?;
                reject_aer_only_args(infrastructure, sim_method, noise_model.as_ref())?;
                Ok(Target::Qmio {
                    program_format,
                    options: options.unwrap_or_default(),
                })
            }
        }
        // Any other name is dispatched through the runtime backend registry:
        // the built-in `"subprocess"` bridge, or a backend a Rust embedder
        // registered before this call.
        other => {
            crate::infrastructure::register_builtin_backends();
            if !crate::infrastructure::is_registered(other) {
                return Err(unknown_infrastructure(other));
            }
            reject_aer_only_args(other, sim_method, noise_model.as_ref())?;
            // `Registered` carries only `options`, so `backend` would be
            // dropped while `RunResult.backend` echoed it.
            if backend != DEFAULT_BACKEND {
                return Err(configuration_error(format!(
                    "the registered backend '{other}' does not accept backend=\"{backend}\"; \
                     omit it and pass backend-specific settings through 'options'"
                )));
            }
            Ok(Target::Registered {
                name: other.to_owned(),
                options: options.unwrap_or_default(),
            })
        }
    }
}

/// `target` with the entry point's `options=`: QMIO takes them; a registered
/// target takes them unless it already has its own; the typed built-ins reject
/// a non-empty `options` as the string path does.
fn with_options(target: Target, options: Option<HashMap<String, OptionValue>>) -> PyResult<Target> {
    let Some(options) = options.filter(|o| !o.is_empty()) else {
        return Ok(target);
    };
    match target {
        Target::Qmio { program_format, .. } => Ok(Target::Qmio {
            program_format,
            options,
        }),
        Target::Registered { name, options: own } => {
            if own.is_empty() {
                Ok(Target::Registered { name, options })
            } else {
                Err(configuration_error(format!(
                    "options were given both in polypus.Registered('{name}', options=...) and \
                     as options=; pass them once"
                )))
            }
        }
        builtin => Err(options_not_accepted(
            &builtin.infrastructure_label(),
            options.len(),
        )),
    }
}

/// The target an entry point runs on, chosen by `target=` or by the strings.
pub(crate) struct Selection {
    /// The infrastructure and backend strings: the caller's on the string
    /// path (`backend="auto"` until [`choose_auto`](Self::choose_auto)), those
    /// of the equivalent string call with `target=`. The run reports
    /// [`Target::manifest`] of them.
    pub(crate) infrastructure: String,
    pub(crate) backend: String,
    typed: Option<Target>,
    strings: StringArgs,
}

/// The provider arguments an entry point takes next to the `infrastructure`
/// and `backend` strings. `None` means "not given"; an entry point without
/// `fusion` passes `None`. `nodes` and `cores_per_qpu` are kept as read, in
/// range or not, until [`Selection::validate_allocation`] checks them.
struct StringArgs {
    sim_method: String,
    noise_model: Option<Py<PyAny>>,
    fusion: Option<bool>,
    nodes: Option<UnsignedArg<u32>>,
    cores_per_qpu: Option<UnsignedArg<u32>>,
    walltime: Option<String>,
}

/// The CUNQA allocation of a string selection once
/// [`Selection::validate_allocation`] has checked it: `nodes` and
/// `cores_per_qpu` in range, defaults filled in. Only that check builds one,
/// so [`Selection::resolve`] never sees an unchecked value.
pub(crate) struct Allocation {
    nodes: u32,
    cores_per_qpu: u32,
}

impl Selection {
    /// With `target`, any of `infrastructure`, `noise_model`, `fusion`,
    /// `nodes`, `cores_per_qpu` or `walltime` given, or `backend`/`sim_method`
    /// off its default, is a `ConfigurationError` naming each one: a given
    /// `nodes` or `cores_per_qpu` is a conflict even when it is out of range.
    /// Without `target`, an omitted `infrastructure` is `"local"`.
    pub(crate) fn new(
        target: Option<&Bound<'_, PyAny>>,
        infrastructure: Option<String>,
        backend: &str,
        sim_method: &str,
        noise_model: Option<Bound<'_, PyAny>>,
        fusion: Option<bool>,
        nodes: Option<UnsignedArg<u32>>,
        cores_per_qpu: Option<UnsignedArg<u32>>,
        walltime: Option<String>,
    ) -> PyResult<Self> {
        let strings = StringArgs {
            sim_method: sim_method.to_owned(),
            noise_model: noise_model.map(Bound::unbind),
            fusion,
            nodes,
            cores_per_qpu,
            walltime,
        };
        let Some(target) = target else {
            return Ok(Self {
                infrastructure: infrastructure.unwrap_or_else(|| DEFAULT_INFRASTRUCTURE.to_owned()),
                backend: backend.to_owned(),
                typed: None,
                strings,
            });
        };
        let target = extract_target(target)?;
        let given = [
            ("infrastructure", infrastructure.is_some()),
            ("backend", backend != DEFAULT_BACKEND),
            ("sim_method", strings.sim_method != DEFAULT_SIM_METHOD),
            ("noise_model", strings.noise_model.is_some()),
            ("fusion", strings.fusion.is_some()),
            ("nodes", strings.nodes.is_some()),
            ("cores_per_qpu", strings.cores_per_qpu.is_some()),
            ("walltime", strings.walltime.is_some()),
        ];
        let conflicts: Vec<&str> = given
            .iter()
            .filter_map(|&(name, set)| set.then_some(name))
            .collect();
        if !conflicts.is_empty() {
            return Err(configuration_error(format!(
                "target= cannot be combined with {}; the target already selects the \
                 infrastructure, the backend and their settings",
                conflicts.join(", ")
            )));
        }
        Ok(Self {
            infrastructure: target.infrastructure_label(),
            backend: target.backend_label(),
            typed: Some(target),
            strings,
        })
    }

    /// Check the CUNQA allocation (defaults where not given), as before
    /// targets, with [`checked_allocation`]: `nodes`, then `cores_per_qpu`,
    /// each its range and then its `>= 1` on `cunqa`, then `walltime`. A
    /// `Cunqa` target checked its own when built (and with it no `nodes` or
    /// `cores_per_qpu` is given, so the defaults pass). The checked values
    /// are what [`resolve`](Self::resolve) builds the target with.
    pub(crate) fn validate_allocation(&self) -> PyResult<Allocation> {
        let (default_nodes, default_cores) = (
            UnsignedArg::of(DEFAULT_NODES),
            UnsignedArg::of(DEFAULT_CORES_PER_QPU),
        );
        let (nodes, cores_per_qpu) = checked_allocation(
            &self.infrastructure,
            self.strings.nodes.as_ref().unwrap_or(&default_nodes),
            self.strings
                .cores_per_qpu
                .as_ref()
                .unwrap_or(&default_cores),
            self.strings.walltime.as_deref(),
        )?;
        Ok(Allocation {
            nodes,
            cores_per_qpu,
        })
    }

    /// Resolve `backend="auto"` once the circuit is known: on `local`, the
    /// native simulator for a `native_circuit` unless the call asks for what
    /// only Aer does (a `noise_model`, a `sim_method` other than
    /// `"automatic"`), Aer otherwise; on every other infrastructure the
    /// default, `"aer"` (OpenQASM on `qmio`). Any other `backend`, and a
    /// `target=` (next to which `"auto"` is a conflict), is left as it is.
    pub(crate) fn choose_auto(&mut self, native_circuit: bool) {
        if self.typed.is_some() || self.backend != AUTO_BACKEND {
            return;
        }
        let native = self.infrastructure == DEFAULT_INFRASTRUCTURE
            && native_circuit
            && self.strings.noise_model.is_none()
            && self.strings.sim_method == DEFAULT_SIM_METHOD;
        self.backend = if native {
            NATIVE_BACKEND
        } else {
            DEFAULT_BACKEND
        }
        .to_owned();
    }

    /// Whether the selection names the native simulator: a `Native` target,
    /// or on the string path a native device name in `backend`, whatever the
    /// infrastructure. It does not say whether the run goes to the native
    /// simulator: on `qmio` that string is read as a program format, and on
    /// `cunqa` and the registered backends `resolve` rejects it. That is why
    /// `reject_foreign_circuit` checks QMIO first.
    pub(crate) fn names_native_backend(&self) -> bool {
        match &self.typed {
            Some(target) => matches!(target, Target::Native { .. }),
            None => is_native_device(&self.backend),
        }
    }

    /// The final target: the typed one with `options` added, or the strings',
    /// with the `allocation` [`validate_allocation`](Self::validate_allocation)
    /// checked.
    pub(crate) fn resolve(
        self,
        allocation: Allocation,
        options: Option<HashMap<String, OptionValue>>,
    ) -> PyResult<Target> {
        if let Some(target) = self.typed {
            return with_options(target, options);
        }
        target_from_strings(
            &self.infrastructure,
            &self.backend,
            &self.strings.sim_method,
            self.strings.noise_model,
            allocation.nodes,
            allocation.cores_per_qpu,
            self.strings.walltime.as_deref(),
            self.strings.fusion,
            options,
        )
    }
}

/// Read a `target=` argument.
pub(crate) fn extract_target(obj: &Bound<'_, PyAny>) -> PyResult<Target> {
    let py = obj.py();
    if let Ok(t) = obj.cast::<Aer>() {
        let t = t.get();
        return Ok(Target::Aer {
            sim_method: t.sim_method.clone(),
            noise_model: t.noise_model.as_ref().map(|nm| nm.clone_ref(py)),
        });
    }
    if let Ok(t) = obj.cast::<Native>() {
        return Ok(Target::Native {
            fusion: t.get().fusion,
        });
    }
    if let Ok(t) = obj.cast::<Cunqa>() {
        let t = t.get();
        return Ok(Target::Cunqa {
            nodes: t.nodes,
            cores_per_qpu: t.cores_per_qpu,
            walltime: t.walltime.clone(),
            sim_method: t.sim_method.clone(),
            circuits_per_qpu: t.circuits_per_qpu,
        });
    }
    if let Ok(t) = obj.cast::<Qmio>() {
        return Ok(Target::Qmio {
            program_format: t.get().program_format,
            options: HashMap::new(),
        });
    }
    if let Ok(t) = obj.cast::<Registered>() {
        let t = t.get();
        return Ok(Target::Registered {
            name: t.name.clone(),
            options: t.options.clone(),
        });
    }
    Err(pyo3::exceptions::PyTypeError::new_err(format!(
        "target must be polypus.Aer, polypus.Native, polypus.Cunqa, polypus.Qmio or \
         polypus.Registered, got {}",
        obj.get_type().name()?
    )))
}

fn target_eq(this: &Bound<'_, PyAny>, other: &Bound<'_, PyAny>) -> PyResult<bool> {
    match extract_target(other) {
        Ok(other) => extract_target(this)?.equals(&other, this.py()),
        Err(_) => Ok(false),
    }
}

fn target_repr(this: &Bound<'_, PyAny>) -> PyResult<String> {
    extract_target(this)?.repr(this.py())
}

/// Qiskit Aer on this machine (`infrastructure="local"`, `backend="aer"`).
#[pyclass(module = "polypus", frozen)]
pub struct Aer {
    sim_method: String,
    noise_model: Option<Py<PyAny>>,
}

#[pymethods]
impl Aer {
    #[new]
    #[pyo3(signature = (sim_method="automatic", noise_model=None))]
    fn new(sim_method: &str, noise_model: Option<Py<PyAny>>) -> Self {
        Self {
            sim_method: sim_method.to_owned(),
            noise_model,
        }
    }

    #[getter]
    fn sim_method(&self) -> &str {
        &self.sim_method
    }

    #[getter]
    fn noise_model(&self, py: Python<'_>) -> Option<Py<PyAny>> {
        self.noise_model.as_ref().map(|nm| nm.clone_ref(py))
    }

    fn __eq__(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<bool> {
        target_eq(slf.as_any(), other)
    }

    fn __repr__(slf: &Bound<'_, Self>) -> PyResult<String> {
        target_repr(slf.as_any())
    }
}

/// The native statevector simulator (`infrastructure="local"`,
/// `backend="polypus"`).
#[pyclass(module = "polypus", frozen)]
pub struct Native {
    #[pyo3(get)]
    fusion: Option<bool>,
}

#[pymethods]
impl Native {
    #[new]
    #[pyo3(signature = (fusion=None))]
    fn new(fusion: Option<bool>) -> Self {
        Self { fusion }
    }

    fn __eq__(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<bool> {
        target_eq(slf.as_any(), other)
    }

    fn __repr__(slf: &Bound<'_, Self>) -> PyResult<String> {
        target_repr(slf.as_any())
    }
}

/// CUNQA's simulated QPUs, raised through SLURM (`infrastructure="cunqa"`).
///
/// Checked when built, as `run_quantum_circuit(..., infrastructure="cunqa")`
/// checks the same arguments (contract C-11, **Execution integers**):
/// `nodes`, then `cores_per_qpu`, each an integer from 1 to 4294967295, then
/// `walltime` (`"HH:MM:SS"`), and `circuits_per_qpu`, from 1 to 4294967295:
/// the circuits a wave sends to each QPU, which queues them (#437). Each
/// refusal is a `polypus.ConfigurationError` naming the argument and the
/// value; a `bool`, or a value that is not an integer, is a `TypeError`.
#[pyclass(module = "polypus", frozen)]
pub struct Cunqa {
    #[pyo3(get)]
    nodes: u32,
    #[pyo3(get)]
    cores_per_qpu: u32,
    #[pyo3(get)]
    walltime: Option<String>,
    #[pyo3(get)]
    sim_method: String,
    #[pyo3(get)]
    circuits_per_qpu: u32,
}

#[pymethods]
impl Cunqa {
    #[new]
    #[pyo3(
        signature = (
            nodes=UnsignedArg::of(DEFAULT_NODES),
            cores_per_qpu=UnsignedArg::of(DEFAULT_CORES_PER_QPU),
            walltime=None,
            sim_method="automatic",
            circuits_per_qpu=UnsignedArg::of(DEFAULT_CIRCUITS_PER_QPU),
        ),
        text_signature = "(nodes=1, cores_per_qpu=2, walltime=None, sim_method=\"automatic\", \
            circuits_per_qpu=2)"
    )]
    fn new(
        nodes: UnsignedArg<u32>,
        cores_per_qpu: UnsignedArg<u32>,
        walltime: Option<String>,
        sim_method: &str,
        circuits_per_qpu: UnsignedArg<u32>,
    ) -> PyResult<Self> {
        let (nodes, cores_per_qpu) =
            checked_allocation("cunqa", &nodes, &cores_per_qpu, walltime.as_deref())?;
        let circuits_per_qpu = circuits_per_qpu
            .at_least_one("circuits_per_qpu", u32::MAX)
            .map_err(configuration_error)?;
        Ok(Self {
            nodes,
            cores_per_qpu,
            walltime,
            sim_method: sim_method.to_owned(),
            circuits_per_qpu,
        })
    }

    fn __eq__(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<bool> {
        target_eq(slf.as_any(), other)
    }

    fn __repr__(slf: &Bound<'_, Self>) -> PyResult<String> {
        target_repr(slf.as_any())
    }
}

/// The CESGA QMIO QPU (`infrastructure="qmio"`); `program_format` is what
/// `backend` selected there.
#[pyclass(module = "polypus", frozen)]
pub struct Qmio {
    program_format: ProgramFormat,
}

#[pymethods]
impl Qmio {
    #[new]
    #[pyo3(signature = (program_format="openqasm"))]
    fn new(program_format: &str) -> PyResult<Self> {
        Ok(Self {
            program_format: self::program_format(program_format)?,
        })
    }

    #[getter]
    fn program_format(&self) -> &'static str {
        self.program_format.public_name()
    }

    fn __eq__(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<bool> {
        target_eq(slf.as_any(), other)
    }

    fn __repr__(slf: &Bound<'_, Self>) -> PyResult<String> {
        target_repr(slf.as_any())
    }
}

/// A backend from the runtime registry (the built-in `"subprocess"` bridge or
/// one a Rust embedder registered), configured by `options`.
#[pyclass(module = "polypus", frozen)]
pub struct Registered {
    #[pyo3(get)]
    name: String,
    options: HashMap<String, OptionValue>,
}

#[pymethods]
impl Registered {
    #[new]
    #[pyo3(signature = (name, options=None))]
    fn new(name: String, options: Option<OptionsArg>) -> PyResult<Self> {
        let typed = match name.as_str() {
            "" => return Err(configuration_error("Registered name must not be empty")),
            "local" => Some("polypus.Aer or polypus.Native"),
            "cunqa" => Some("polypus.Cunqa"),
            "qmio" => Some("polypus.Qmio"),
            _ => None,
        };
        if let Some(class) = typed {
            return Err(configuration_error(format!(
                "'{name}' is a built-in infrastructure, not a registered backend; use {class}"
            )));
        }
        crate::infrastructure::register_builtin_backends();
        if !crate::infrastructure::is_registered(&name) {
            return Err(unknown_infrastructure(&name));
        }
        Ok(Self {
            name,
            options: options.map(OptionsArg::into_inner).unwrap_or_default(),
        })
    }

    #[getter]
    fn options<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        options_to_py(py, &self.options)
    }

    fn __eq__(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<bool> {
        target_eq(slf.as_any(), other)
    }

    fn __repr__(slf: &Bound<'_, Self>) -> PyResult<String> {
        target_repr(slf.as_any())
    }
}

/// Test helper: the target the strings select, or the error the entry points
/// raise for them (`nodes` and `cores_per_qpu` checked as theirs are).
#[pyfunction(
    name = "_target_of",
    signature = (
        infrastructure, backend="aer", sim_method="automatic", noise_model=None,
        nodes=UnsignedArg::of(DEFAULT_NODES), cores_per_qpu=UnsignedArg::of(DEFAULT_CORES_PER_QPU),
        walltime=None, fusion=None, options=None,
    ),
    text_signature = "(infrastructure, backend=\"aer\", sim_method=\"automatic\", \
        noise_model=None, nodes=1, cores_per_qpu=2, walltime=None, fusion=None, options=None)"
)]
fn target_of(
    py: Python<'_>,
    infrastructure: &str,
    backend: &str,
    sim_method: &str,
    noise_model: Option<Py<PyAny>>,
    nodes: UnsignedArg<u32>,
    cores_per_qpu: UnsignedArg<u32>,
    walltime: Option<String>,
    fusion: Option<bool>,
    options: Option<OptionsArg>,
) -> PyResult<Py<PyAny>> {
    let (nodes, cores_per_qpu) =
        checked_allocation(infrastructure, &nodes, &cores_per_qpu, walltime.as_deref())?;
    target_from_strings(
        infrastructure,
        backend,
        sim_method,
        noise_model,
        nodes,
        cores_per_qpu,
        walltime.as_deref(),
        fusion,
        options.map(OptionsArg::into_inner),
    )?
    .into_py(py)
}

/// Add the target classes, and `_target_of` outside `__all__`.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Aer>()?;
    m.add_class::<Native>()?;
    m.add_class::<Cunqa>()?;
    m.add_class::<Qmio>()?;
    m.add_class::<Registered>()?;
    m.setattr("_target_of", wrap_pyfunction!(target_of, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aliases_have_no_duplicate_keys() {
        for (i, (scope, alias, _)) in ALIASES.iter().enumerate() {
            assert!(
                !ALIASES[i + 1..]
                    .iter()
                    .any(|(s, a, _)| s == scope && a == alias),
                "{alias:?} appears twice in {scope:?}"
            );
        }
    }

    #[test]
    fn every_alias_resolves_to_its_canonical_target() {
        for (scope, alias, canonical) in ALIASES {
            assert_eq!(lookup(*scope, alias), Some(*canonical));
        }
        assert!(is_native_device("statevector"));
        assert!(!is_native_device("AerSimulator"));
        assert_eq!(lookup(Scope::Device, "openqasm"), None);
        assert_eq!(lookup(Scope::ProgramFormat, "aer"), None);
    }

    #[test]
    fn the_qmio_default_backend_means_openqasm() {
        assert_eq!(
            qmio_program_format(DEFAULT_BACKEND).unwrap(),
            ProgramFormat::OpenQasm
        );
        assert_eq!(
            qmio_program_format("qir_compiled").unwrap(),
            ProgramFormat::QirBitcode
        );
        assert_eq!(ProgramFormat::QirText.option_value(), "qir_text");
        assert_eq!(ProgramFormat::QirText.public_name(), "qir");
    }

    fn endpoint() -> HashMap<String, OptionValue> {
        HashMap::from([(
            "endpoint".to_owned(),
            OptionValue::from("tcp://qmio.example:5556"),
        )])
    }

    #[test]
    fn options_are_added_to_a_qmio_target() {
        let target = with_options(
            Target::Qmio {
                program_format: program_format("qir").unwrap(),
                options: HashMap::new(),
            },
            Some(endpoint()),
        )
        .unwrap();
        assert!(matches!(
            target,
            Target::Qmio { program_format: ProgramFormat::QirText, ref options } if *options == endpoint()
        ));
    }

    /// `Qmio("qir")` and `infrastructure="qmio", backend="qir"` both submit
    /// `qir_text`, with `options=` merged over the defaults.
    #[cfg(feature = "qmio")]
    #[test]
    fn a_qir_qmio_target_builds_qir_text_with_the_options() {
        let typed = with_options(
            Target::Qmio {
                program_format: program_format("qir").unwrap(),
                options: HashMap::new(),
            },
            Some(endpoint()),
        )
        .unwrap();
        let strings = target_from_strings(
            "qmio",
            "qir",
            DEFAULT_SIM_METHOD,
            None,
            DEFAULT_NODES,
            DEFAULT_CORES_PER_QPU,
            None,
            None,
            Some(endpoint()),
        )
        .unwrap();
        for target in [typed, strings] {
            let crate::infrastructure::BackendConfig::Registered { name, options } =
                crate::bindings::backend_config::build_backend_config(target).unwrap()
            else {
                panic!("qmio must build a Registered config");
            };
            assert_eq!(name, "qmio");
            assert_eq!(
                options.get("program_format"),
                Some(&OptionValue::from("qir_text"))
            );
            assert_eq!(
                options.get("endpoint"),
                Some(&OptionValue::from("tcp://qmio.example:5556"))
            );
        }
    }

    #[test]
    fn labels_match_the_equivalent_string_call() {
        let cases = [
            (
                Target::Aer {
                    sim_method: "automatic".into(),
                    noise_model: None,
                },
                ("local", "aer"),
            ),
            (Target::Native { fusion: None }, ("local", "polypus")),
            (
                Target::Qmio {
                    program_format: ProgramFormat::QirBitcode,
                    options: HashMap::new(),
                },
                ("qmio", "qir_bitcode"),
            ),
            (
                Target::Registered {
                    name: "subprocess".into(),
                    options: HashMap::new(),
                },
                ("subprocess", "aer"),
            ),
        ];
        for (target, (infrastructure, backend)) in cases {
            assert_eq!(target.infrastructure_label(), infrastructure);
            assert_eq!(target.backend_label(), backend);
        }
    }

    /// `backend="auto"` picks the native simulator only on `local`, for a
    /// native circuit, when the call asks for nothing only Aer does; Aer
    /// otherwise. Any other `backend` is left as given (#434).
    #[test]
    fn auto_chooses_the_native_simulator_only_where_it_can_run() {
        Python::initialize();
        Python::attach(|py| {
            let chosen = |infrastructure: &str,
                          backend: &str,
                          sim_method: &str,
                          noisy: bool,
                          native_circuit: bool| {
                let noise_model = noisy.then(|| py.None().into_bound(py));
                let mut selection = Selection::new(
                    None,
                    Some(infrastructure.to_owned()),
                    backend,
                    sim_method,
                    noise_model,
                    None,
                    None,
                    None,
                    None,
                )
                .unwrap();
                selection.choose_auto(native_circuit);
                selection.backend
            };
            assert_eq!(chosen("local", "auto", "automatic", false, true), "polypus");
            assert_eq!(chosen("local", "auto", "automatic", false, false), "aer");
            assert_eq!(chosen("local", "auto", "statevector", false, true), "aer");
            assert_eq!(chosen("local", "auto", "automatic", true, true), "aer");
            for infrastructure in ["cunqa", "qmio", "subprocess"] {
                assert_eq!(
                    chosen(infrastructure, "auto", "automatic", false, true),
                    "aer",
                    "{infrastructure}"
                );
            }
            assert_eq!(
                chosen("local", "polypus", "automatic", false, false),
                "polypus"
            );
            assert_eq!(chosen("local", "aer", "automatic", false, true), "aer");
        });
    }

    /// QMIO is the device a QMIO run reports, whatever `backend` string chose
    /// its program format, and the format is reported apart (#434).
    #[test]
    fn a_qmio_run_reports_qmio_and_its_program_format() {
        for (program_format, name) in [
            (ProgramFormat::OpenQasm, "openqasm"),
            (ProgramFormat::QirText, "qir"),
            (ProgramFormat::QirBitcode, "qir_bitcode"),
        ] {
            let target = Target::Qmio {
                program_format,
                options: HashMap::new(),
            };
            for backend in ["aer", "openqasm", "qir_compiled"] {
                let manifest = target.manifest(backend);
                assert_eq!(manifest.backend, "qmio", "{backend}");
                assert_eq!(manifest.program_format, Some(name), "{backend}");
            }
        }
    }

    /// Any other run reports the `backend` string it was chosen with, and no
    /// program format.
    #[test]
    fn any_other_run_reports_its_backend_and_no_program_format() {
        let cases = [
            (
                Target::Aer {
                    sim_method: "automatic".into(),
                    noise_model: None,
                },
                "AerSimulator",
            ),
            (Target::Native { fusion: None }, "statevector"),
            (
                Target::Cunqa {
                    nodes: 1,
                    cores_per_qpu: 2,
                    walltime: None,
                    sim_method: "automatic".into(),
                    circuits_per_qpu: DEFAULT_CIRCUITS_PER_QPU,
                },
                "aer",
            ),
            (
                Target::Registered {
                    name: "subprocess".into(),
                    options: HashMap::new(),
                },
                "aer",
            ),
        ];
        for (target, backend) in cases {
            let manifest = target.manifest(backend);
            assert_eq!(manifest.backend, backend);
            assert_eq!(manifest.program_format, None, "{backend}");
        }
    }
}

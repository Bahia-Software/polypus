//! Error types for circuit construction and parameter binding.

use std::fmt;

/// Errors that can occur when building a circuit, binding parameter values
/// to a [`ParameterizedCircuit`](crate::ParameterizedCircuit), or importing
/// OpenQASM 2.0. `#[non_exhaustive]`: new failure modes are added as variants.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum CircuitError {
    /// The number of values passed to `assign_parameters` does not match the
    /// number of free parameters declared by the circuit.
    WrongNumberOfParams { expected: usize, got: usize },
    /// A gate references `Param(index)` but `index` is outside the range of
    /// the provided parameter values, or a [`ConcreteCircuit`](crate::ConcreteCircuit)
    /// is given a free `Param` (the fluent builder keeps `num_params` in sync).
    ParamIndexOutOfBounds { index: usize, num_params: usize },
    /// A gate parameter resolved to a non-finite value (`NaN` or infinity),
    /// which is not a valid rotation angle. Rejected both at construction (a
    /// `Fixed` angle) and at binding time (a caller-supplied value bound to a
    /// `Param`), matching the native simulator's reference behaviour
    /// (contract C-2).
    NonFiniteParam,
    /// A parameter expression divided by zero while it was evaluated (at
    /// binding time, or when exporting with parameter values). Division by
    /// zero is an error of its own, never an infinite angle.
    DivisionByZero,
    /// A gate refers to an expression ([`GateParam::Expr`](crate::GateParam::Expr))
    /// that is not stored in this circuit: an [`ExprId`](crate::ExprId) is
    /// only meaningful in the circuit that issued it
    /// ([`ParameterizedCircuit::add_expr`](crate::ParameterizedCircuit::add_expr))
    /// and its clones. Also reported by exports of a
    /// [`ConcreteCircuit`](crate::ConcreteCircuit), which holds no expressions.
    UnknownExpression,
    /// A parameter expression cannot be stored in a circuit: it is larger or
    /// nests deeper than a circuit allows (see
    /// [`ParameterizedCircuit::add_expr`](crate::ParameterizedCircuit::add_expr)).
    InvalidExpression {
        /// Human-readable description of the problem.
        reason: String,
    },
    /// A gate addresses a qubit index `>= num_qubits`.
    QubitOutOfRange { qubit: usize, num_qubits: usize },
    /// A measurement targets, or an `IfBit` reads, a classical bit index
    /// `>= max`, the bound on a circuit's classical bits (the importers'
    /// `MAX_REGISTER_BITS`).
    ClbitOutOfRange { cbit: usize, max: usize },
    /// A two-qubit gate was given the same qubit twice.
    IdenticalQubits { qubit: usize },
    /// An [`IfBit`](crate::GateInstruction::IfBit) conditions an instruction
    /// that is not a unitary: a measurement, a reset, a barrier or another
    /// `IfBit`.
    InvalidConditionalGate {
        /// Human-readable description of the problem.
        reason: String,
    },
    /// An operation that needs a terminal circuit (one final state, or a
    /// format without mid-circuit measurement) was given a dynamic one: a
    /// reset, an `IfBit`, or a gate after a measurement of one of its qubits
    /// (see [`is_dynamic`](crate::is_dynamic) and
    /// `docs/adr/0011-dynamic-circuits.md`).
    DynamicCircuit {
        /// The public method that refused the circuit, as users call it:
        /// `to_qasm2`, `to_qasm3`, `to_qir` (every QIR export) or `inverse`.
        operation: &'static str,
    },
    /// The OpenQASM 2.0 source could not be parsed
    /// (see [`ParameterizedCircuit::from_qasm2`](crate::ParameterizedCircuit::from_qasm2)).
    Parse {
        /// 1-based source line where the error was detected.
        line: usize,
        /// Human-readable description of the problem.
        message: String,
        /// Whether the importer had read a dynamic construct (a `reset`, an
        /// `if`, or a gate on a measured qubit) by the failing statement, so
        /// the program is dynamic whatever else is wrong with it. See
        /// [`CircuitError::is_dynamic_program`].
        dynamic: bool,
    },
    /// A call of a declared gate was given a different number of angles or
    /// qubits than the declaration takes
    /// ([`CustomGate::with_arguments`](crate::CustomGate::with_arguments)).
    GateSignature {
        /// The declared gate.
        name: String,
        /// Angles the declaration takes, and angles given (saturating at
        /// `u32::MAX`; 32-bit counts keep the error, which binding returns for
        /// every angle, as small as it was).
        params: (u32, u32),
        /// Qubits the declaration takes, and qubits given.
        qubits: (u32, u32),
    },
    /// A declared gate cannot be written in the target dialect: its body uses
    /// something the dialect lacks (for example a barrier in an OpenQASM 3
    /// gate body, or `arcsin` in OpenQASM 2.0). Export fails rather than change
    /// the gate.
    GateNotExpressible {
        /// The declared gate.
        name: String,
        /// What the dialect cannot express. A boxed `str` keeps the error as
        /// small as it was (see `GateSignature`).
        reason: Box<str>,
    },
    /// An OpenQASM 3 export would exceed one of the importer's budgets (its
    /// source size, inputs, declarations, register size, instructions,
    /// expression nodes, or the expansion of declared-gate calls), so it could
    /// not be read back.
    ExportLimit {
        /// The importer's budget, by the name its errors give it
        /// (`MAX_INSTRUCTIONS`).
        limit: &'static str,
        /// Its value.
        max: usize,
    },
    /// The circuit calls two different gates declared under the same name
    /// (only possible when combining calls from separately imported programs),
    /// which one OpenQASM 2.0 program cannot declare.
    ConflictingGateDefinitions { name: String },
    /// QIR bitcode export requires an external assembler (`llvm-as`) that is
    /// not available on `PATH`.
    QirAssemblyToolNotFound { tool: String },
    /// The external assembler failed while converting QIR text (`.ll`) to
    /// LLVM bitcode (`.bc`).
    QirAssemblyFailed { tool: String, message: String },
    /// A circuit template was asked for more qubits than it builds (see
    /// [`templates::MAX_QFT_QUBITS`](crate::templates::MAX_QFT_QUBITS)).
    TemplateTooLarge {
        /// The template (`qft` or `phase_adder`).
        template: &'static str,
        /// Qubits asked for.
        num_qubits: usize,
        /// Most qubits the template builds.
        max_qubits: usize,
    },
    /// A circuit template was given an argument it does not accept, such as a
    /// third control for [`phase_adder`](crate::templates::arithmetic::phase_adder).
    InvalidTemplateArgument {
        /// The template (`phase_adder`).
        template: &'static str,
        /// The argument at fault, by its parameter name.
        argument: &'static str,
        /// What the template accepts instead. Boxed twice: a thin pointer keeps
        /// the error at six words (see `GateNotExpressible`).
        reason: Box<Box<str>>,
    },
    /// The qubits given to
    /// [`ParameterizedCircuit::try_compose`](crate::ParameterizedCircuit::try_compose)
    /// do not map the composed circuit one-to-one onto the target: there are
    /// not as many as the composed circuit has qubits, or one is given twice.
    InvalidQubitMap {
        /// Human-readable description of the problem.
        reason: String,
    },
    /// The composed circuit names a parameter differently from the target
    /// circuit, or gives it a name that the target already gives to another
    /// parameter
    /// ([`ParameterizedCircuit::try_compose`](crate::ParameterizedCircuit::try_compose)).
    ConflictingParamNames {
        /// The first conflicting parameter of the composed circuit.
        index: usize,
        /// Its name in the composed circuit.
        name: String,
    },
    /// [`ConcreteCircuit::inverse`](crate::ConcreteCircuit::inverse) met an
    /// instruction whose inverse is not made of instructions of the vocabulary:
    /// a measurement, which is not unitary, or a call of a declared gate.
    NotInvertible {
        /// The instruction's position in the circuit (the first such one).
        position: usize,
        /// What it is (`measure`, `measure_all`, a call of a declared gate).
        instruction: &'static str,
    },
}

impl CircuitError {
    /// Whether this is an OpenQASM importer's refusal of a dynamic program: a
    /// `reset`, an `if`, or a gate on a qubit after its measurement, or one of those
    /// seen before the error that stops the parse, as
    /// the OpenQASM 3 importer refuses them, or an `if` form the OpenQASM 2.0
    /// importer cannot express (ADR 0011). A consumer that forwards OpenQASM
    /// text unread (QMIO's OpenQASM format) uses this, for text that does not
    /// parse, to refuse it as dynamic rather than send it on.
    pub fn is_dynamic_program(&self) -> bool {
        use crate::qasm_import::{
            GATE_AFTER_MEASURE, IF_FORM_UNSUPPORTED, IF_UNSUPPORTED, RESET_UNSUPPORTED,
        };
        match self {
            CircuitError::Parse {
                message, dynamic, ..
            } => {
                *dynamic
                    || message.starts_with(IF_UNSUPPORTED)
                    || message.starts_with(IF_FORM_UNSUPPORTED)
                    || message.starts_with(RESET_UNSUPPORTED)
                    || message.contains(GATE_AFTER_MEASURE)
            }
            _ => false,
        }
    }

    /// [`CircuitError::InvalidTemplateArgument`] for `argument` of `template`.
    pub(crate) fn invalid_template_argument(
        template: &'static str,
        argument: &'static str,
        reason: impl Into<Box<str>>,
    ) -> Self {
        CircuitError::InvalidTemplateArgument {
            template,
            argument,
            reason: Box::new(reason.into()),
        }
    }
}

impl fmt::Display for CircuitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CircuitError::WrongNumberOfParams { expected, got } => write!(
                f,
                "wrong number of parameter values: circuit declares {expected} free parameter(s) but {got} value(s) were provided"
            ),
            CircuitError::ParamIndexOutOfBounds { index, num_params } => write!(
                f,
                "gate references parameter index {index}, but only {num_params} parameter value(s) are available"
            ),
            CircuitError::NonFiniteParam => write!(
                f,
                "gate parameter resolved to a non-finite value (NaN or infinity)"
            ),
            CircuitError::DivisionByZero => {
                write!(f, "division by zero in parameter expression")
            }
            CircuitError::UnknownExpression => write!(
                f,
                "gate refers to an expression that is not part of this circuit (an ExprId belongs to the circuit that returned it from add_expr)"
            ),
            CircuitError::InvalidExpression { reason } => {
                write!(f, "invalid parameter expression: {reason}")
            }
            CircuitError::QubitOutOfRange { qubit, num_qubits } => write!(
                f,
                "qubit index {qubit} out of range for circuit with {num_qubits} qubits"
            ),
            CircuitError::ClbitOutOfRange { cbit, max } => write!(
                f,
                "classical bit index {cbit} out of range: a circuit has at most {max} classical bits (MAX_REGISTER_BITS)"
            ),
            CircuitError::IdenticalQubits { qubit } => write!(
                f,
                "two-qubit gate requires distinct qubits, got ({qubit}, {qubit})"
            ),
            CircuitError::InvalidConditionalGate { reason } => {
                write!(f, "invalid conditional gate (IfBit): {reason}")
            }
            CircuitError::DynamicCircuit { operation } => {
                write!(
                    f,
                    "{operation} does not support dynamic circuits (a mid-circuit measurement, reset or IfBit)"
                )?;
                match *operation {
                    "to_qir" => write!(f, ": the QIR Base Profile has none")?,
                    "to_qasm3" => write!(f, ": write a dynamic circuit with to_qasm2 (OpenQASM 2.0)")?,
                    _ => {}
                }
                write!(f, "; see docs/adr/0011-dynamic-circuits.md")
            }
            CircuitError::Parse { line, message, .. } => {
                write!(f, "QASM parse error at line {line}: {message}")
            }
            CircuitError::GateSignature {
                name,
                params,
                qubits,
            } => write!(
                f,
                "gate '{name}' takes {} angle(s) and {} qubit(s), got {} and {}",
                params.0, qubits.0, params.1, qubits.1
            ),
            CircuitError::GateNotExpressible { name, reason } => {
                write!(f, "declared gate '{name}' {reason}")
            }
            CircuitError::ExportLimit { limit, max } => write!(
                f,
                "the export would exceed the OpenQASM 3 importer's {limit} ({max}), so it could not be read back"
            ),
            CircuitError::ConflictingGateDefinitions { name } => write!(
                f,
                "the circuit calls two different gates declared as '{name}'; one OpenQASM 2.0 program cannot declare a gate twice"
            ),
            CircuitError::QirAssemblyToolNotFound { tool } => write!(
                f,
                "QIR bitcode export requires '{tool}', but it was not found on PATH"
            ),
            CircuitError::QirAssemblyFailed { tool, message } => write!(
                f,
                "QIR bitcode export failed while running '{tool}': {message}"
            ),
            CircuitError::TemplateTooLarge {
                template,
                num_qubits,
                max_qubits,
            } => write!(
                f,
                "the {template} template builds at most {max_qubits} qubits, got {num_qubits}"
            ),
            CircuitError::InvalidTemplateArgument {
                template,
                argument,
                reason,
            } => write!(f, "invalid {argument} for the {template} template: {reason}"),
            CircuitError::InvalidQubitMap { reason } => {
                write!(f, "invalid qubit map for compose: {reason}")
            }
            CircuitError::ConflictingParamNames { index, name } => write!(
                f,
                "cannot compose: the composed circuit names parameter {index} '{name}', which the target circuit names differently or gives to another parameter"
            ),
            CircuitError::NotInvertible {
                position,
                instruction,
            } => write!(
                f,
                "cannot invert the circuit: instruction {position} is {instruction}, which has no inverse in the gate vocabulary"
            ),
        }
    }
}

impl std::error::Error for CircuitError {}

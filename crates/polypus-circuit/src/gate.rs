//! Core gate data types: [`GateParam`] and [`GateInstruction`].

use crate::custom_gate::CustomGate;
use crate::error::CircuitError;
use crate::expr::{ExprArena, ExprId};
use std::collections::BTreeSet;

/// An angle argument of a rotation gate.
///
/// A concrete value ([`Fixed`](GateParam::Fixed)), a reference to the free
/// parameter at a given index ([`Param`](GateParam::Param)), or an expression
/// of free parameters ([`Expr`](GateParam::Expr)). Free parameters are bound
/// later, via [`ParameterizedCircuit::assign_parameters`](crate::ParameterizedCircuit::assign_parameters).
///
/// `GateParam` implements `From<f64>`, so builder methods accept plain floats:
///
/// ```
/// use polypus_circuit::{ParameterizedCircuit, Param};
///
/// let qc = ParameterizedCircuit::new(1)
///     .rx(0, 0.5)        // fixed angle
///     .rz(0, Param(0));  // free parameter #0
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GateParam {
    /// A concrete angle value (radians).
    Fixed(f64),
    /// A reference to the free parameter at this index.
    Param(usize),
    /// An expression of free parameters, stored in the circuit that returned
    /// this id from [`ParameterizedCircuit::add_expr`](crate::ParameterizedCircuit::add_expr).
    /// Binding evaluates it; it means nothing outside that circuit.
    Expr(ExprId),
}

impl From<f64> for GateParam {
    fn from(value: f64) -> Self {
        GateParam::Fixed(value)
    }
}

impl GateParam {
    /// Resolve to a concrete value, looking up `Param` indices in `params` and
    /// evaluating an `Expr` stored in `exprs` (`stack` is its scratch space).
    ///
    /// Rejects a non-finite result — whether from a `Fixed` angle, from a
    /// caller-supplied value bound to a `Param`, or from an expression — with
    /// [`CircuitError::NonFiniteParam`], since `NaN`/infinity is not a valid
    /// rotation angle (mirrors the simulator, contract C-2).
    ///
    /// Binding runs this for every angle of every candidate, so only a finite
    /// `Fixed` or `Param` value is resolved inline; expressions and errors
    /// take [`Self::resolve_slow`], out of line, and a `Fixed` or `Param`
    /// angle costs what it did before expressions existed.
    #[inline]
    pub(crate) fn resolve(
        &self,
        params: &[f64],
        exprs: &ExprArena,
        stack: &mut Vec<f64>,
    ) -> Result<f64, CircuitError> {
        let value = match *self {
            GateParam::Fixed(v) => v,
            GateParam::Param(i) => match params.get(i) {
                Some(&v) => v,
                None => return self.resolve_slow(params, exprs, stack),
            },
            GateParam::Expr(_) => return self.resolve_slow(params, exprs, stack),
        };
        if value.is_finite() {
            Ok(value)
        } else {
            self.resolve_slow(params, exprs, stack)
        }
    }

    /// [`Self::resolve`] off its fast path: expressions, and every error.
    #[cold]
    #[inline(never)]
    fn resolve_slow(
        &self,
        params: &[f64],
        exprs: &ExprArena,
        stack: &mut Vec<f64>,
    ) -> Result<f64, CircuitError> {
        let value = match *self {
            GateParam::Fixed(v) => v,
            GateParam::Param(i) => *params.get(i).ok_or(CircuitError::ParamIndexOutOfBounds {
                index: i,
                num_params: params.len(),
            })?,
            GateParam::Expr(id) => return exprs.evaluate(id, params, stack),
        };
        if value.is_finite() {
            Ok(value)
        } else {
            Err(CircuitError::NonFiniteParam)
        }
    }
}

/// A single instruction in a quantum circuit.
///
/// Gate names follow the standard `qelib1.inc` vocabulary of OpenQASM 2.0
/// (`h`, `cx`, `rz`, `rzz`, `u3`, …), so every variant maps one-to-one onto a
/// QASM statement.
///
/// `#[non_exhaustive]`: adding a gate is not a breaking change, so a backend
/// matching on it needs a wildcard arm that reports the gate as unsupported.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum GateInstruction {
    /// Hadamard gate.
    H(usize),
    /// Pauli-X gate.
    X(usize),
    /// Pauli-Y gate.
    Y(usize),
    /// Pauli-Z gate.
    Z(usize),
    /// Phase gate S (√Z).
    S(usize),
    /// T gate (√S).
    T(usize),
    /// Conjugate transpose of S.
    Sdg(usize),
    /// Conjugate transpose of T.
    Tdg(usize),
    /// Identity (`id`). It has no effect on the state, but it is an instruction
    /// of the circuit: kept (never dropped) so gate counts and depth match the
    /// source program and what Qiskit computes for it. As a unitary, it is
    /// subject to the terminal-measurement rule (contract C-4) like any gate.
    Id(usize),
    /// Rotation around the X axis.
    Rx { qubit: usize, theta: GateParam },
    /// Rotation around the Y axis.
    Ry { qubit: usize, theta: GateParam },
    /// Rotation around the Z axis.
    Rz { qubit: usize, theta: GateParam },
    /// Controlled-NOT: control, target.
    Cx(usize, usize),
    /// Controlled-Z: control, target.
    Cz(usize, usize),
    /// SWAP: exchange the states of two qubits.
    Swap(usize, usize),
    /// Two-qubit ZZ-interaction rotation, exp(-i θ/2 Z⊗Z).
    Rzz {
        q0: usize,
        q1: usize,
        theta: GateParam,
    },
    /// Two-qubit XX-interaction rotation, exp(-i θ/2 X⊗X).
    Rxx {
        q0: usize,
        q1: usize,
        theta: GateParam,
    },
    /// Controlled phase gate: control, target, angle.
    Cp {
        q0: usize,
        q1: usize,
        theta: GateParam,
    },
    /// Generic single-qubit gate `u3(theta, phi, lambda)`.
    U {
        qubit: usize,
        theta: GateParam,
        phi: GateParam,
        lam: GateParam,
    },
    /// √X (`sx`).
    Sx(usize),
    /// Conjugate transpose of √X (`sxdg`).
    Sxdg(usize),
    /// Controlled-Y (`cy`): control, target.
    Cy(usize, usize),
    /// Controlled-Hadamard (`ch`): control, target.
    Ch(usize, usize),
    /// Controlled-√X (`csx`): control, target.
    Csx(usize, usize),
    /// Toffoli (`ccx`): control, control, target.
    Ccx(usize, usize, usize),
    /// Fredkin (`cswap`): control, target, target.
    Cswap(usize, usize, usize),
    /// Controlled X-rotation (`crx`).
    Crx {
        control: usize,
        target: usize,
        theta: GateParam,
    },
    /// Controlled Y-rotation (`cry`).
    Cry {
        control: usize,
        target: usize,
        theta: GateParam,
    },
    /// Controlled Z-rotation (`crz`).
    Crz {
        control: usize,
        target: usize,
        theta: GateParam,
    },
    /// Controlled phase in its `cu1` spelling: the same operator as
    /// [`Cp`](GateInstruction::Cp), kept as its own variant so that a `cu1`
    /// statement is re-emitted as `cu1`, never rewritten to `cp`.
    Cu1 {
        q0: usize,
        q1: usize,
        theta: GateParam,
    },
    /// Controlled `u3(theta, phi, lambda)` (`cu3`).
    Cu3 {
        control: usize,
        target: usize,
        theta: GateParam,
        phi: GateParam,
        lam: GateParam,
    },
    /// Controlled `u(theta, phi, lambda)` with an extra phase `gamma` on the
    /// controlled branch (`cu`, Qiskit's `CUGate`): applies
    /// `e^{i·gamma} · U(theta, phi, lambda)` to the target when the control is 1.
    Cu {
        control: usize,
        target: usize,
        theta: GateParam,
        phi: GateParam,
        lam: GateParam,
        gamma: GateParam,
    },
    /// `u0(gamma)`: the identity, "idle for `gamma` units" in `qelib1.inc`.
    /// Kept (like [`Id`](GateInstruction::Id)) so gate counts and depth match.
    U0 { qubit: usize, gamma: GateParam },
    /// Phase gate `p(lambda)` = diag(1, e^{iλ}). The same operator as
    /// `u1(λ)` and `u3(0,0,λ)`, kept under its own spelling.
    P { qubit: usize, lam: GateParam },
    /// `u1(lambda)`: the phase gate in its `u1` spelling (see [`P`](GateInstruction::P)).
    U1 { qubit: usize, lam: GateParam },
    /// `u2(phi, lambda)` = `u3(π/2, φ, λ)`, kept under its own spelling.
    U2 {
        qubit: usize,
        phi: GateParam,
        lam: GateParam,
    },
    /// `u(theta, phi, lambda)` (Qiskit's `UGate`): the same operator as
    /// [`U`](GateInstruction::U), which is spelled `u3`; kept as its own
    /// variant so a `u` statement is re-emitted as `u`.
    UGate {
        qubit: usize,
        theta: GateParam,
        phi: GateParam,
        lam: GateParam,
    },
    /// Simplified Toffoli (`rccx`): a Toffoli up to relative phases, with
    /// controls `a`, `b` and target `c`.
    Rccx(usize, usize, usize),
    /// Simplified 3-controlled Toffoli (`rc3x`), up to relative phases: three
    /// controls, then the target.
    Rc3x(usize, usize, usize, usize),
    /// 3-controlled X (`c3x`): three controls, then the target.
    C3x(usize, usize, usize, usize),
    /// 3-controlled √X (`c3sqrtx`): three controls, then the target.
    C3sqrtx(usize, usize, usize, usize),
    /// 4-controlled X (`c4x`): four controls, then the target.
    C4x(usize, usize, usize, usize, usize),
    /// A call of a gate declared in the source program (an OpenQASM 2.0
    /// `gate` block), on qubits of any number. One instruction, like any other
    /// gate: it is re-emitted as the declaration plus the call, never as its
    /// expanded body (see [`CustomGate`]).
    Custom(CustomGate),
    /// Barrier. An empty vector means "all qubits" (`barrier q;`).
    Barrier(Vec<usize>),
    /// Measure one qubit into one classical bit.
    Measure { qubit: usize, cbit: usize },
    /// Measure every qubit `i` into classical bit `i` (`measure q -> c;`).
    MeasureAll,
    /// Reset a qubit to `|0⟩` (`reset q[k];`), at any point of the circuit.
    /// Makes the circuit dynamic (see [`is_dynamic`], ADR 0011).
    Reset(usize),
    /// Apply `gate` when classical bit `cbit` holds 1 (`if (c == 1) g;`); a
    /// bit no measurement has written reads 0. `gate` is a unitary
    /// instruction (a call of a declared gate included), never a measurement,
    /// a reset, a barrier or another `IfBit`: the builder rejects those with
    /// [`CircuitError::InvalidConditionalGate`]. Makes the circuit dynamic
    /// (see [`is_dynamic`], ADR 0011).
    IfBit {
        cbit: usize,
        gate: Box<GateInstruction>,
    },
}

/// The most qubits a built-in instruction acts on. Sized for the four- and
/// five-qubit multi-controlled gates of `qelib1.inc` (`c3x`, `c4x`, …) so that
/// adding them never forces [`Operands`] to change shape.
pub(crate) const MAX_GATE_ARITY: usize = 5;

/// The most angle parameters a built-in instruction takes (`cu`).
const MAX_GATE_PARAMS: usize = 4;

/// The first qubit that appears more than once in `qubits` (reported at its
/// second occurrence), or `None` when all are distinct. A unitary may never
/// name the same qubit twice, whatever its arity.
pub(crate) fn first_repeated_qubit(qubits: &[usize]) -> Option<usize> {
    qubits
        .iter()
        .enumerate()
        .find(|&(i, q)| qubits[..i].contains(q))
        .map(|(_, &q)| q)
}

/// The qubit operands of a unitary instruction, in operand order (control(s)
/// before target(s) for controlled gates).
///
/// A built-in gate's operands are stored inline rather than in a `Vec`:
/// [`GateInstruction::acts_on`] runs on every builder push and on every gate
/// the simulator applies, so building an operand list must not allocate. A
/// call of a declared gate, which may act on any number of qubits, lends its
/// own operand list.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Operands<'a> {
    Inline {
        qubits: [usize; MAX_GATE_ARITY],
        len: usize,
    },
    Borrowed(&'a [usize]),
}

impl Operands<'_> {
    fn new(qubits: &[usize]) -> Self {
        let mut buf = [0; MAX_GATE_ARITY];
        buf[..qubits.len()].copy_from_slice(qubits);
        Operands::Inline {
            qubits: buf,
            len: qubits.len(),
        }
    }

    /// The operands, in operand order.
    pub(crate) fn as_slice(&self) -> &[usize] {
        match self {
            Operands::Inline { qubits, len } => &qubits[..*len],
            Operands::Borrowed(qubits) => qubits,
        }
    }
}

/// The qubits an instruction evolves *unitarily*.
///
/// Used by the dynamic-circuit classifier ([`is_dynamic`]): only a unitary on
/// an already-measured qubit makes a circuit dynamic. `Barrier`, `Measure`,
/// `MeasureAll` and `Reset` are not unitaries and report [`ActsOn::None`]
/// (a `Reset` makes a circuit dynamic on its own). An `IfBit` reports its
/// inner gate's operands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ActsOn<'a> {
    /// A non-unitary instruction (barrier / measure / measure_all / reset).
    None,
    /// A unitary on these qubits, of any arity.
    Unitary(Operands<'a>),
}

impl ActsOn<'_> {
    /// The unitary operands, in operand order; empty for [`ActsOn::None`].
    pub(crate) fn qubits(&self) -> &[usize] {
        match self {
            ActsOn::None => &[],
            ActsOn::Unitary(operands) => operands.as_slice(),
        }
    }
}

/// The angle fields of a built-in instruction, in [`AngleRef`] order, as
/// `[Option<_>; MAX_GATE_PARAMS]`: `&GateParam`s for `&GateInstruction`,
/// `&mut GateParam`s for `&mut GateInstruction` (match ergonomics bind the
/// fields through whichever reference it is given). The one listing of a
/// gate's angles: [`GateInstruction::angles`] and
/// [`GateInstruction::angles_mut`] expand it, and everything else derives from
/// them.
///
/// Exhaustive over the vocabulary (no wildcard arm): a new instruction cannot
/// compile until it says which angles it has, in which order.
macro_rules! angle_fields {
    ($gate:expr) => {{
        use GateInstruction as G;
        match $gate {
            G::Rx { theta, .. }
            | G::Ry { theta, .. }
            | G::Rz { theta, .. }
            | G::Rzz { theta, .. }
            | G::Rxx { theta, .. }
            | G::Cp { theta, .. }
            | G::Crx { theta, .. }
            | G::Cry { theta, .. }
            | G::Crz { theta, .. }
            | G::Cu1 { theta, .. } => [Some(theta), None, None, None],
            G::U0 { gamma, .. } => [Some(gamma), None, None, None],
            G::P { lam, .. } | G::U1 { lam, .. } => [Some(lam), None, None, None],
            G::U2 { phi, lam, .. } => [Some(phi), Some(lam), None, None],
            G::U {
                theta, phi, lam, ..
            }
            | G::UGate {
                theta, phi, lam, ..
            }
            | G::Cu3 {
                theta, phi, lam, ..
            } => [Some(theta), Some(phi), Some(lam), None],
            G::Cu {
                theta,
                phi,
                lam,
                gamma,
                ..
            } => [Some(theta), Some(phi), Some(lam), Some(gamma)],
            // The call of a declared gate has no angle of a built-in gate: its
            // arguments live in `CustomGate`, which keeps them private so that
            // new ones go through `with_arguments`' checks.
            G::H(_)
            | G::X(_)
            | G::Y(_)
            | G::Z(_)
            | G::S(_)
            | G::T(_)
            | G::Sdg(_)
            | G::Tdg(_)
            | G::Id(_)
            | G::Sx(_)
            | G::Sxdg(_)
            | G::Cx(..)
            | G::Cz(..)
            | G::Swap(..)
            | G::Cy(..)
            | G::Ch(..)
            | G::Csx(..)
            | G::Ccx(..)
            | G::Cswap(..)
            | G::Rccx(..)
            | G::Rc3x(..)
            | G::C3x(..)
            | G::C3sqrtx(..)
            | G::C4x(..)
            | G::Custom(_)
            | G::Barrier(_)
            | G::Measure { .. }
            | G::MeasureAll
            | G::Reset(_) => [None, None, None, None],
            // Callers pass `unconditioned()`, which never is an `IfBit`.
            G::IfBit { .. } => [None, None, None, None],
        }
    }};
}

impl GateInstruction {
    /// The gate an [`IfBit`](GateInstruction::IfBit) conditions (through any
    /// nesting an unchecked circuit may hold), or this instruction itself.
    pub(crate) fn unconditioned(&self) -> &GateInstruction {
        match self {
            GateInstruction::IfBit { gate, .. } => gate.unconditioned(),
            other => other,
        }
    }

    /// [`Self::unconditioned`], mutably.
    fn unconditioned_mut(&mut self) -> &mut GateInstruction {
        match self {
            GateInstruction::IfBit { gate, .. } => gate.unconditioned_mut(),
            other => other,
        }
    }

    /// Largest classical-bit index used by this instruction, if any: a
    /// measurement's target or the bit an `IfBit` reads. `MeasureAll` is
    /// handled separately by the circuit (it needs `num_qubits`).
    pub(crate) fn max_cbit(&self) -> Option<usize> {
        match self {
            GateInstruction::Measure { cbit, .. } | GateInstruction::IfBit { cbit, .. } => {
                Some(*cbit)
            }
            _ => None,
        }
    }

    /// The angles of this built-in instruction, in [`AngleRef`] order: the
    /// order its fields and its OpenQASM 2.0 arguments list them (`θ, φ, λ`
    /// for `U`, then `Cu`'s `γ`; `U2`'s `φ, λ`). Empty for a parameter-free
    /// instruction, and for the call of a declared gate, whose arguments
    /// ([`CustomGate::params`](crate::CustomGate::params)) are not angles of
    /// a built-in gate.
    ///
    /// This is the definition of the order in which [`AngleRef`] numbers a
    /// gate's angles (contract C-2).
    ///
    /// ```
    /// use polypus_circuit::{GateInstruction, GateParam};
    ///
    /// let u = GateInstruction::U {
    ///     qubit: 0,
    ///     theta: GateParam::Fixed(0.1),
    ///     phi: GateParam::Param(0),
    ///     lam: GateParam::Fixed(0.3),
    /// };
    /// let angles: Vec<GateParam> = u.angles().copied().collect();
    /// assert_eq!(
    ///     angles,
    ///     [GateParam::Fixed(0.1), GateParam::Param(0), GateParam::Fixed(0.3)]
    /// );
    /// assert_eq!(GateInstruction::H(0).angles().count(), 0);
    /// ```
    pub fn angles(&self) -> impl Iterator<Item = &GateParam> + '_ {
        let fields: [Option<&GateParam>; MAX_GATE_PARAMS] = angle_fields!(self.unconditioned());
        fields.into_iter().flatten()
    }

    /// The angles of this built-in instruction, mutably, in the order of
    /// [`Self::angles`]. Empty for a parameter-free instruction and for the
    /// call of a declared gate, whose arguments are not rewritten this way:
    /// [`CustomGate::with_arguments`](crate::CustomGate::with_arguments)
    /// checks new ones against the declaration.
    ///
    /// ```
    /// use polypus_circuit::{GateInstruction, GateParam};
    ///
    /// let mut u = GateInstruction::U {
    ///     qubit: 0,
    ///     theta: GateParam::Fixed(0.1),
    ///     phi: GateParam::Fixed(0.2),
    ///     lam: GateParam::Fixed(0.3),
    /// };
    /// if let Some(phi) = u.angles_mut().nth(1) {
    ///     *phi = GateParam::Param(0);
    /// }
    /// assert_eq!(
    ///     u,
    ///     GateInstruction::U {
    ///         qubit: 0,
    ///         theta: GateParam::Fixed(0.1),
    ///         phi: GateParam::Param(0),
    ///         lam: GateParam::Fixed(0.3),
    ///     }
    /// );
    /// ```
    pub fn angles_mut(&mut self) -> impl Iterator<Item = &mut GateParam> + '_ {
        let fields: [Option<&mut GateParam>; MAX_GATE_PARAMS] =
            angle_fields!(self.unconditioned_mut());
        fields.into_iter().flatten()
    }

    /// The angle parameters of this instruction, in QASM argument order:
    /// [`Self::angles`], then the arguments of a call of a declared gate.
    /// Empty for parameter-free instructions.
    ///
    /// Derived from the exhaustive table of [`Self::angles`], so builder
    /// validation and `num_params` tracking can never silently skip a new
    /// parameterised gate.
    pub(crate) fn params(&self) -> impl Iterator<Item = &GateParam> + '_ {
        // A call of a declared gate takes any number of arguments.
        let call_params: &[GateParam] = match self.unconditioned() {
            GateInstruction::Custom(call) => call.params(),
            _ => &[],
        };
        self.angles().chain(call_params)
    }

    /// A copy of this instruction with every angle parameter replaced by
    /// `f(parameter)`, visited in QASM argument order (that of [`Self::params`]);
    /// the first error aborts. Used to bind free parameters
    /// ([`ParameterizedCircuit::assign_parameters`](crate::ParameterizedCircuit::assign_parameters)).
    ///
    /// Derived from the exhaustive table of [`Self::angles`], for the same
    /// reason as [`Self::params`]; a call of a declared gate rebuilds its
    /// argument list (`CustomGate::with_params`).
    pub(crate) fn try_map_params<E>(
        &self,
        mut f: impl FnMut(&GateParam) -> Result<GateParam, E>,
    ) -> Result<GateInstruction, E> {
        self.try_map_params_dyn(&mut f)
    }

    /// [`Self::try_map_params`] through a trait object, so that recursing
    /// into an `IfBit` does not instantiate a new closure type per level.
    fn try_map_params_dyn<E>(
        &self,
        f: &mut dyn FnMut(&GateParam) -> Result<GateParam, E>,
    ) -> Result<GateInstruction, E> {
        if let GateInstruction::IfBit { cbit, gate } = self {
            return Ok(GateInstruction::IfBit {
                cbit: *cbit,
                gate: Box::new(gate.try_map_params_dyn(f)?),
            });
        }
        if let GateInstruction::Custom(call) = self {
            return Ok(GateInstruction::Custom(
                call.with_params(
                    call.params()
                        .iter()
                        .map(&mut *f)
                        .collect::<Result<_, E>>()?,
                ),
            ));
        }
        let mut gate = self.clone();
        for angle in gate.angles_mut() {
            *angle = f(angle)?;
        }
        Ok(gate)
    }

    /// A copy of this instruction with every qubit `q` it refers to replaced
    /// by `map(q)`: unitary operands, a measurement target and barrier
    /// operands. Angles and classical bits are kept. A barrier over all qubits
    /// (`Barrier([])`) and [`MeasureAll`](GateInstruction::MeasureAll) name no
    /// qubit and are kept as they are. Used to compose a circuit onto chosen
    /// qubits of another
    /// ([`ParameterizedCircuit::try_compose`](crate::ParameterizedCircuit::try_compose)).
    ///
    /// Exhaustive over the vocabulary, for the same reason as [`Self::params`].
    pub(crate) fn map_qubits(&self, map: impl Fn(usize) -> usize) -> GateInstruction {
        self.map_qubits_dyn(&map)
    }

    /// [`Self::map_qubits`] through a trait object, for the same reason as
    /// [`Self::try_map_params_dyn`].
    fn map_qubits_dyn(&self, map: &dyn Fn(usize) -> usize) -> GateInstruction {
        use GateInstruction as G;
        match self {
            G::H(q) => G::H(map(*q)),
            G::X(q) => G::X(map(*q)),
            G::Y(q) => G::Y(map(*q)),
            G::Z(q) => G::Z(map(*q)),
            G::S(q) => G::S(map(*q)),
            G::T(q) => G::T(map(*q)),
            G::Sdg(q) => G::Sdg(map(*q)),
            G::Tdg(q) => G::Tdg(map(*q)),
            G::Id(q) => G::Id(map(*q)),
            G::Sx(q) => G::Sx(map(*q)),
            G::Sxdg(q) => G::Sxdg(map(*q)),
            G::Rx { qubit, theta } => G::Rx {
                qubit: map(*qubit),
                theta: *theta,
            },
            G::Ry { qubit, theta } => G::Ry {
                qubit: map(*qubit),
                theta: *theta,
            },
            G::Rz { qubit, theta } => G::Rz {
                qubit: map(*qubit),
                theta: *theta,
            },
            G::U {
                qubit,
                theta,
                phi,
                lam,
            } => G::U {
                qubit: map(*qubit),
                theta: *theta,
                phi: *phi,
                lam: *lam,
            },
            G::UGate {
                qubit,
                theta,
                phi,
                lam,
            } => G::UGate {
                qubit: map(*qubit),
                theta: *theta,
                phi: *phi,
                lam: *lam,
            },
            G::U0 { qubit, gamma } => G::U0 {
                qubit: map(*qubit),
                gamma: *gamma,
            },
            G::P { qubit, lam } => G::P {
                qubit: map(*qubit),
                lam: *lam,
            },
            G::U1 { qubit, lam } => G::U1 {
                qubit: map(*qubit),
                lam: *lam,
            },
            G::U2 { qubit, phi, lam } => G::U2 {
                qubit: map(*qubit),
                phi: *phi,
                lam: *lam,
            },
            G::Cx(a, b) => G::Cx(map(*a), map(*b)),
            G::Cz(a, b) => G::Cz(map(*a), map(*b)),
            G::Swap(a, b) => G::Swap(map(*a), map(*b)),
            G::Cy(a, b) => G::Cy(map(*a), map(*b)),
            G::Ch(a, b) => G::Ch(map(*a), map(*b)),
            G::Csx(a, b) => G::Csx(map(*a), map(*b)),
            G::Rzz { q0, q1, theta } => G::Rzz {
                q0: map(*q0),
                q1: map(*q1),
                theta: *theta,
            },
            G::Rxx { q0, q1, theta } => G::Rxx {
                q0: map(*q0),
                q1: map(*q1),
                theta: *theta,
            },
            G::Cp { q0, q1, theta } => G::Cp {
                q0: map(*q0),
                q1: map(*q1),
                theta: *theta,
            },
            G::Cu1 { q0, q1, theta } => G::Cu1 {
                q0: map(*q0),
                q1: map(*q1),
                theta: *theta,
            },
            G::Crx {
                control,
                target,
                theta,
            } => G::Crx {
                control: map(*control),
                target: map(*target),
                theta: *theta,
            },
            G::Cry {
                control,
                target,
                theta,
            } => G::Cry {
                control: map(*control),
                target: map(*target),
                theta: *theta,
            },
            G::Crz {
                control,
                target,
                theta,
            } => G::Crz {
                control: map(*control),
                target: map(*target),
                theta: *theta,
            },
            G::Cu3 {
                control,
                target,
                theta,
                phi,
                lam,
            } => G::Cu3 {
                control: map(*control),
                target: map(*target),
                theta: *theta,
                phi: *phi,
                lam: *lam,
            },
            G::Cu {
                control,
                target,
                theta,
                phi,
                lam,
                gamma,
            } => G::Cu {
                control: map(*control),
                target: map(*target),
                theta: *theta,
                phi: *phi,
                lam: *lam,
                gamma: *gamma,
            },
            G::Ccx(a, b, c) => G::Ccx(map(*a), map(*b), map(*c)),
            G::Cswap(a, b, c) => G::Cswap(map(*a), map(*b), map(*c)),
            G::Rccx(a, b, c) => G::Rccx(map(*a), map(*b), map(*c)),
            G::Rc3x(a, b, c, d) => G::Rc3x(map(*a), map(*b), map(*c), map(*d)),
            G::C3x(a, b, c, d) => G::C3x(map(*a), map(*b), map(*c), map(*d)),
            G::C3sqrtx(a, b, c, d) => G::C3sqrtx(map(*a), map(*b), map(*c), map(*d)),
            G::C4x(a, b, c, d, e) => G::C4x(map(*a), map(*b), map(*c), map(*d), map(*e)),
            G::Custom(call) => {
                G::Custom(call.with_qubits(call.qubits().iter().map(|&q| map(q)).collect()))
            }
            G::Barrier(qubits) => G::Barrier(qubits.iter().map(|&q| map(q)).collect()),
            G::Measure { qubit, cbit } => G::Measure {
                qubit: map(*qubit),
                cbit: *cbit,
            },
            G::MeasureAll => G::MeasureAll,
            G::Reset(q) => G::Reset(map(*q)),
            // The classical bit is not a qubit: it keeps its index.
            G::IfBit { cbit, gate } => G::IfBit {
                cbit: *cbit,
                gate: Box::new(gate.map_qubits_dyn(map)),
            },
        }
    }

    /// Append to `out` the inverse `U†` of this instruction as instructions of
    /// the vocabulary, in the order they are applied. `position` is where the
    /// instruction stands in its circuit, which [`CircuitError::NotInvertible`]
    /// reports.
    ///
    /// The one inverse table of the workspace: what
    /// [`ConcreteCircuit::inverse`](crate::ConcreteCircuit::inverse) builds on,
    /// and what the native simulator's adjoint gradient steps back through.
    /// Exact, global phase included:
    ///
    /// - a gate that is its own inverse (`h`, `x`, `cx`, `swap`, `ccx`, `rccx`,
    ///   `c4x`, …, and the identities `id` and `u0`) is copied;
    /// - `s`↔`sdg`, `t`↔`tdg`, `sx`↔`sxdg`;
    /// - a rotation or phase by `−θ`; `u3(θ, φ, λ)† = u3(−θ, −λ, −φ)` under each
    ///   spelling (`u`, `u3`, `cu3`, and `cu` with its phase `γ` negated too), and
    ///   `u2(φ, λ)† = u3(−π/2, −λ, −φ)`, which no `u2` spells;
    /// - `csx`, which has no inverse among the instructions, becomes `h`,
    ///   `cp(−π/2)`, `h` on its target (`H·P(−π/2)·H = SX†`, controlled);
    /// - `rc3x` and `c3sqrtx`, which have none either, become the inverse of
    ///   their [`lowering`](Self::lowering): its instructions in reverse order,
    ///   each inverted;
    /// - a barrier is copied.
    ///
    /// The match is exhaustive, with no wildcard: a new instruction does not
    /// compile until it says how it is inverted.
    ///
    /// ```
    /// use polypus_circuit::{GateInstruction as G, GateParam};
    ///
    /// let mut out = Vec::new();
    /// G::S(0).push_inverse(0, &mut out).unwrap();
    /// G::Csx(0, 1).push_inverse(1, &mut out).unwrap();
    /// let cp = G::Cp {
    ///     q0: 0,
    ///     q1: 1,
    ///     theta: GateParam::Fixed(-std::f64::consts::FRAC_PI_2),
    /// };
    /// assert_eq!(out, [G::Sdg(0), G::H(1), cp, G::H(1)]);
    /// ```
    ///
    /// # Errors
    ///
    /// - [`CircuitError::NotInvertible`] for a measurement (`measure`,
    ///   `measure_all`) or a call of a declared gate, whose inverse is not an
    ///   instruction of the vocabulary;
    /// - [`CircuitError::DynamicCircuit`] for a `reset` or an `IfBit`;
    /// - [`CircuitError::ParamIndexOutOfBounds`] / [`CircuitError::UnknownExpression`]
    ///   for an angle that is a free parameter or an expression, which a
    ///   concrete circuit cannot hold and which cannot be negated.
    ///
    /// On an error, `out` may already hold part of the inverse; discard it.
    pub fn push_inverse(
        &self,
        position: usize,
        out: &mut Vec<GateInstruction>,
    ) -> Result<(), CircuitError> {
        use GateInstruction as G;
        let neg = |p: &GateParam| match p {
            GateParam::Fixed(v) => Ok(GateParam::Fixed(-v)),
            GateParam::Param(index) => Err(CircuitError::ParamIndexOutOfBounds {
                index: *index,
                num_params: 0,
            }),
            GateParam::Expr(_) => Err(CircuitError::UnknownExpression),
        };
        let not_invertible = |instruction: &'static str| CircuitError::NotInvertible {
            position,
            instruction,
        };
        let inverse = match self {
            G::H(_)
            | G::X(_)
            | G::Y(_)
            | G::Z(_)
            | G::Id(_)
            | G::Cx(..)
            | G::Cz(..)
            | G::Swap(..)
            | G::Cy(..)
            | G::Ch(..)
            | G::Ccx(..)
            | G::Cswap(..)
            | G::Rccx(..)
            | G::C3x(..)
            | G::C4x(..)
            | G::U0 { .. }
            | G::Barrier(_) => self.clone(),
            G::S(q) => G::Sdg(*q),
            G::Sdg(q) => G::S(*q),
            G::T(q) => G::Tdg(*q),
            G::Tdg(q) => G::T(*q),
            G::Sx(q) => G::Sxdg(*q),
            G::Sxdg(q) => G::Sx(*q),
            G::Rx { qubit, theta } => G::Rx {
                qubit: *qubit,
                theta: neg(theta)?,
            },
            G::Ry { qubit, theta } => G::Ry {
                qubit: *qubit,
                theta: neg(theta)?,
            },
            G::Rz { qubit, theta } => G::Rz {
                qubit: *qubit,
                theta: neg(theta)?,
            },
            G::Rzz { q0, q1, theta } => G::Rzz {
                q0: *q0,
                q1: *q1,
                theta: neg(theta)?,
            },
            G::Rxx { q0, q1, theta } => G::Rxx {
                q0: *q0,
                q1: *q1,
                theta: neg(theta)?,
            },
            G::Cp { q0, q1, theta } => G::Cp {
                q0: *q0,
                q1: *q1,
                theta: neg(theta)?,
            },
            G::Cu1 { q0, q1, theta } => G::Cu1 {
                q0: *q0,
                q1: *q1,
                theta: neg(theta)?,
            },
            G::Crx {
                control,
                target,
                theta,
            } => G::Crx {
                control: *control,
                target: *target,
                theta: neg(theta)?,
            },
            G::Cry {
                control,
                target,
                theta,
            } => G::Cry {
                control: *control,
                target: *target,
                theta: neg(theta)?,
            },
            G::Crz {
                control,
                target,
                theta,
            } => G::Crz {
                control: *control,
                target: *target,
                theta: neg(theta)?,
            },
            G::P { qubit, lam } => G::P {
                qubit: *qubit,
                lam: neg(lam)?,
            },
            G::U1 { qubit, lam } => G::U1 {
                qubit: *qubit,
                lam: neg(lam)?,
            },
            G::U {
                qubit,
                theta,
                phi,
                lam,
            } => G::U {
                qubit: *qubit,
                theta: neg(theta)?,
                phi: neg(lam)?,
                lam: neg(phi)?,
            },
            G::UGate {
                qubit,
                theta,
                phi,
                lam,
            } => G::UGate {
                qubit: *qubit,
                theta: neg(theta)?,
                phi: neg(lam)?,
                lam: neg(phi)?,
            },
            G::U2 { qubit, phi, lam } => G::U {
                qubit: *qubit,
                theta: GateParam::Fixed(-std::f64::consts::FRAC_PI_2),
                phi: neg(lam)?,
                lam: neg(phi)?,
            },
            G::Cu3 {
                control,
                target,
                theta,
                phi,
                lam,
            } => G::Cu3 {
                control: *control,
                target: *target,
                theta: neg(theta)?,
                phi: neg(lam)?,
                lam: neg(phi)?,
            },
            G::Cu {
                control,
                target,
                theta,
                phi,
                lam,
                gamma,
            } => G::Cu {
                control: *control,
                target: *target,
                theta: neg(theta)?,
                phi: neg(lam)?,
                lam: neg(phi)?,
                gamma: neg(gamma)?,
            },
            G::Csx(control, target) => {
                out.extend([
                    G::H(*target),
                    G::Cp {
                        q0: *control,
                        q1: *target,
                        theta: GateParam::Fixed(-std::f64::consts::FRAC_PI_2),
                    },
                    G::H(*target),
                ]);
                return Ok(());
            }
            G::Rc3x(..) | G::C3sqrtx(..) => {
                for part in self.lowering().into_iter().flatten().rev() {
                    part.push_inverse(position, out)?;
                }
                return Ok(());
            }
            G::Custom(_) => return Err(not_invertible("a call of a declared gate")),
            G::Measure { .. } => return Err(not_invertible("measure")),
            G::MeasureAll => return Err(not_invertible("measure_all")),
            G::Reset(_) | G::IfBit { .. } => {
                return Err(CircuitError::DynamicCircuit {
                    operation: "inverse",
                })
            }
        };
        out.push(inverse);
        Ok(())
    }

    /// The exact decomposition of a composite `qelib1.inc` gate — `ccx`,
    /// `cswap`, `rccx`, `rc3x`, `c3x`, `c3sqrtx`, `c4x` — into simpler
    /// instructions: the gate's own definition in `qelib1.inc` (with `u1`/`u2`
    /// written as the equal `t`/`tdg`/`h` and `p` as the equal `u3(0,0,λ)`),
    /// exact including the global phase. An `IfBit` on one of them lowers to
    /// one `IfBit` per part. `None` for every other instruction.
    ///
    /// This is for backends with no native implementation of these gates (the
    /// native simulator, the QIR exporter) to *lower* them. It is never applied
    /// to the circuit itself: import and export keep each gate as one
    /// instruction under its own name. The result may contain composite gates
    /// again (`c4x` uses `c3x` and `c3sqrtx`), each lowered in turn.
    pub fn lowering(&self) -> Option<Vec<GateInstruction>> {
        use std::f64::consts::{FRAC_PI_2, FRAC_PI_8};
        use GateInstruction as G;
        // Each part of the inner gate's lowering under the same condition: no
        // part can write the bit, so this is exact.
        if let G::IfBit { cbit, gate } = self {
            return gate.lowering().map(|parts| {
                parts
                    .into_iter()
                    .map(|part| G::IfBit {
                        cbit: *cbit,
                        gate: Box::new(part),
                    })
                    .collect()
            });
        }
        let phase = |qubit: usize, lam: f64| G::U {
            qubit,
            theta: GateParam::Fixed(0.0),
            phi: GateParam::Fixed(0.0),
            lam: GateParam::Fixed(lam),
        };
        let cu1 = |q0: usize, q1: usize, theta: f64| G::Cu1 {
            q0,
            q1,
            theta: GateParam::Fixed(theta),
        };
        Some(match *self {
            G::Ccx(a, b, c) => vec![
                G::H(c),
                G::Cx(b, c),
                G::Tdg(c),
                G::Cx(a, c),
                G::T(c),
                G::Cx(b, c),
                G::Tdg(c),
                G::Cx(a, c),
                G::T(b),
                G::T(c),
                G::H(c),
                G::Cx(a, b),
                G::T(a),
                G::Tdg(b),
                G::Cx(a, b),
            ],
            G::Cswap(a, b, c) => vec![G::Cx(c, b), G::Ccx(a, b, c), G::Cx(c, b)],
            G::Rccx(a, b, c) => vec![
                G::H(c),
                G::T(c),
                G::Cx(b, c),
                G::Tdg(c),
                G::Cx(a, c),
                G::T(c),
                G::Cx(b, c),
                G::Tdg(c),
                G::H(c),
            ],
            G::Rc3x(a, b, c, d) => vec![
                G::H(d),
                G::T(d),
                G::Cx(c, d),
                G::Tdg(d),
                G::H(d),
                G::Cx(a, d),
                G::T(d),
                G::Cx(b, d),
                G::Tdg(d),
                G::Cx(a, d),
                G::T(d),
                G::Cx(b, d),
                G::Tdg(d),
                G::H(d),
                G::T(d),
                G::Cx(c, d),
                G::Tdg(d),
                G::H(d),
            ],
            G::C3x(a, b, c, d) => {
                let p = FRAC_PI_8;
                vec![
                    G::H(d),
                    phase(a, p),
                    phase(b, p),
                    phase(c, p),
                    phase(d, p),
                    G::Cx(a, b),
                    phase(b, -p),
                    G::Cx(a, b),
                    G::Cx(b, c),
                    phase(c, -p),
                    G::Cx(a, c),
                    phase(c, p),
                    G::Cx(b, c),
                    phase(c, -p),
                    G::Cx(a, c),
                    G::Cx(c, d),
                    phase(d, -p),
                    G::Cx(b, d),
                    phase(d, p),
                    G::Cx(c, d),
                    phase(d, -p),
                    G::Cx(a, d),
                    phase(d, p),
                    G::Cx(c, d),
                    phase(d, -p),
                    G::Cx(b, d),
                    phase(d, p),
                    G::Cx(c, d),
                    phase(d, -p),
                    G::Cx(a, d),
                    G::H(d),
                ]
            }
            G::C3sqrtx(a, b, c, d) => {
                let p = FRAC_PI_8;
                let mut ops = Vec::with_capacity(27);
                // h d; cu1(±π/8) ctrl,d; h d — interleaved with the cx ladder.
                let rotation = |ops: &mut Vec<G>, ctrl: usize, theta: f64| {
                    ops.extend([G::H(d), cu1(ctrl, d, theta), G::H(d)]);
                };
                rotation(&mut ops, a, p);
                ops.push(G::Cx(a, b));
                rotation(&mut ops, b, -p);
                ops.push(G::Cx(a, b));
                rotation(&mut ops, b, p);
                ops.push(G::Cx(b, c));
                rotation(&mut ops, c, -p);
                ops.push(G::Cx(a, c));
                rotation(&mut ops, c, p);
                ops.push(G::Cx(b, c));
                rotation(&mut ops, c, -p);
                ops.push(G::Cx(a, c));
                rotation(&mut ops, c, p);
                ops
            }
            G::C4x(a, b, c, d, e) => vec![
                G::H(e),
                cu1(d, e, FRAC_PI_2),
                G::H(e),
                G::C3x(a, b, c, d),
                G::H(e),
                cu1(d, e, -FRAC_PI_2),
                G::H(e),
                G::C3x(a, b, c, d),
                G::C3sqrtx(a, b, c, e),
            ],
            _ => return None,
        })
    }

    /// The qubits this instruction acts on as a unitary, in operand order
    /// (an `IfBit` reports its inner gate's); empty for `Barrier`, `Measure`,
    /// `MeasureAll` and `Reset`. The public face of the crate-internal
    /// `acts_on`, for simulators that plan around a dynamic circuit.
    pub fn unitary_qubits(&self) -> Vec<usize> {
        self.acts_on().qubits().to_vec()
    }

    /// Which qubits this instruction acts on *as a unitary* (see [`ActsOn`]).
    pub(crate) fn acts_on(&self) -> ActsOn<'_> {
        match self {
            // A declared gate is a unitary on all its qubits, whatever its body.
            GateInstruction::Custom(call) => ActsOn::Unitary(Operands::Borrowed(call.qubits())),
            GateInstruction::H(q)
            | GateInstruction::X(q)
            | GateInstruction::Y(q)
            | GateInstruction::Z(q)
            | GateInstruction::S(q)
            | GateInstruction::T(q)
            | GateInstruction::Sdg(q)
            | GateInstruction::Tdg(q)
            | GateInstruction::Id(q)
            | GateInstruction::Rx { qubit: q, .. }
            | GateInstruction::Ry { qubit: q, .. }
            | GateInstruction::Rz { qubit: q, .. }
            | GateInstruction::U { qubit: q, .. }
            | GateInstruction::Sx(q)
            | GateInstruction::Sxdg(q)
            | GateInstruction::U0 { qubit: q, .. }
            | GateInstruction::P { qubit: q, .. }
            | GateInstruction::U1 { qubit: q, .. }
            | GateInstruction::U2 { qubit: q, .. }
            | GateInstruction::UGate { qubit: q, .. } => ActsOn::Unitary(Operands::new(&[*q])),
            GateInstruction::Rccx(a, b, c) => ActsOn::Unitary(Operands::new(&[*a, *b, *c])),
            GateInstruction::Rc3x(a, b, c, d)
            | GateInstruction::C3x(a, b, c, d)
            | GateInstruction::C3sqrtx(a, b, c, d) => {
                ActsOn::Unitary(Operands::new(&[*a, *b, *c, *d]))
            }
            GateInstruction::C4x(a, b, c, d, e) => {
                ActsOn::Unitary(Operands::new(&[*a, *b, *c, *d, *e]))
            }
            GateInstruction::Cx(a, b)
            | GateInstruction::Cz(a, b)
            | GateInstruction::Swap(a, b)
            | GateInstruction::Rzz { q0: a, q1: b, .. }
            | GateInstruction::Rxx { q0: a, q1: b, .. }
            | GateInstruction::Cp { q0: a, q1: b, .. }
            | GateInstruction::Cy(a, b)
            | GateInstruction::Ch(a, b)
            | GateInstruction::Csx(a, b)
            | GateInstruction::Crx {
                control: a,
                target: b,
                ..
            }
            | GateInstruction::Cry {
                control: a,
                target: b,
                ..
            }
            | GateInstruction::Crz {
                control: a,
                target: b,
                ..
            }
            | GateInstruction::Cu1 { q0: a, q1: b, .. }
            | GateInstruction::Cu3 {
                control: a,
                target: b,
                ..
            }
            | GateInstruction::Cu {
                control: a,
                target: b,
                ..
            } => ActsOn::Unitary(Operands::new(&[*a, *b])),
            GateInstruction::Ccx(a, b, c) | GateInstruction::Cswap(a, b, c) => {
                ActsOn::Unitary(Operands::new(&[*a, *b, *c]))
            }
            GateInstruction::IfBit { gate, .. } => gate.acts_on(),
            GateInstruction::Barrier(_)
            | GateInstruction::Measure { .. }
            | GateInstruction::MeasureAll
            | GateInstruction::Reset(_) => ActsOn::None,
        }
    }
}

/// Incremental answer to [`is_dynamic`] for a circuit being built, used by
/// [`ParameterizedCircuit::try_push`](crate::ParameterizedCircuit::try_push)
/// and [`ParameterizedCircuit::is_dynamic`](crate::ParameterizedCircuit::is_dynamic).
///
/// Rescanning the whole instruction list on every push would make building a
/// circuit of `G` gates cost O(G²); this cache makes each push O(log G) in the
/// number of *distinct measured qubits* while the circuit is terminal, and O(1)
/// once it is dynamic (it stays dynamic).
///
/// The cache is derived state: it is *not* part of a circuit's identity (see the
/// `PartialEq` impl for [`ParameterizedCircuit`](crate::ParameterizedCircuit)),
/// and a default value means "not derived yet", so a circuit assembled
/// field-by-field — bypassing `try_push`, as the QASM importers and several
/// tests do — gets the same answer as a full scan.
#[derive(Debug, Clone, Default)]
pub(crate) struct DynamicCache {
    /// `false` in a freshly built value: [`Self::sync`] has not yet reconstructed
    /// the cache from the circuit's instruction list.
    derived: bool,
    /// Qubits covered by an explicit [`GateInstruction::Measure`].
    qubits: BTreeSet<usize>,
    /// Set by [`GateInstruction::MeasureAll`], which measures *every* qubit.
    all: bool,
    /// Whether the instructions recorded so far make a dynamic circuit.
    dynamic: bool,
}

impl DynamicCache {
    /// Reconstruct the cache from `gates` unless it is already up to date. O(G)
    /// once per circuit that was assembled without going through `try_push`,
    /// O(1) on every subsequent push.
    pub(crate) fn sync(&mut self, gates: &[GateInstruction]) {
        if self.derived {
            return;
        }
        for gate in gates {
            self.record(gate);
        }
        self.derived = true;
    }

    /// Whether the circuit is dynamic. Only meaningful after [`Self::sync`].
    pub(crate) fn is_dynamic(&self) -> bool {
        self.dynamic
    }

    /// Whether the cache was derived from the circuit's instructions.
    pub(crate) fn is_derived(&self) -> bool {
        self.derived
    }

    /// Fold one instruction into the cache. Called for every gate the builder
    /// accepts, on the success path only.
    pub(crate) fn record(&mut self, gate: &GateInstruction) {
        if self.dynamic {
            return;
        }
        match gate {
            GateInstruction::Measure { qubit, .. } => {
                self.qubits.insert(*qubit);
            }
            GateInstruction::MeasureAll => self.all = true,
            GateInstruction::Reset(_) | GateInstruction::IfBit { .. } => self.dynamic = true,
            _ => {
                self.dynamic = gate
                    .acts_on()
                    .qubits()
                    .iter()
                    .any(|q| self.all || self.qubits.contains(q));
            }
        }
    }
}

/// Whether `gates` make a *dynamic* circuit (ADR 0011): one that holds a
/// [`Reset`](GateInstruction::Reset), an [`IfBit`](GateInstruction::IfBit), or
/// a **unitary** on a qubit after a measurement of that qubit. Re-measuring a
/// qubit, a `Barrier` after a measurement and `MeasureAll` after `Measure`s
/// keep a circuit terminal.
///
/// The one classifier every consumer that needs a single final state (the
/// statevector, exact expectation values, adjoint gradients, the QIR and
/// OpenQASM 3 exporters, …) uses to reject a dynamic circuit.
///
/// ```
/// use polypus_circuit::{is_dynamic, ParameterizedCircuit};
///
/// let terminal = ParameterizedCircuit::new(1).h(0).measure(0, 0).barrier();
/// assert!(!is_dynamic(terminal.gates()));
/// let dynamic = ParameterizedCircuit::new(1).measure(0, 0).x(0);
/// assert!(is_dynamic(dynamic.gates()));
/// ```
pub fn is_dynamic(gates: &[GateInstruction]) -> bool {
    let mut cache = DynamicCache::default();
    for gate in gates {
        cache.record(gate);
        if cache.dynamic {
            return true;
        }
    }
    false
}

/// Whether `gates` hold a [`Measure`](GateInstruction::Measure) or
/// [`MeasureAll`](GateInstruction::MeasureAll). A `Reset` or an `IfBit` is not
/// a measurement (ruling R10): a circuit without one is read out in full.
///
/// Shared by the native simulator's dynamic engine and the native backend's
/// counts formatting so the two cannot disagree on the read-out width.
#[doc(hidden)]
pub fn measures_anything(gates: &[GateInstruction]) -> bool {
    gates.iter().any(|g| {
        matches!(
            g,
            GateInstruction::Measure { .. } | GateInstruction::MeasureAll
        )
    })
}

/// The first qubit index in `gates` that is out of range for a register of
/// `num_qubits` qubits (i.e. `>= num_qubits`), if any.
///
/// Every qubit *reference* is checked — unitary operands (an `IfBit`'s inner
/// gate's included), [`Measure`] and `Reset` targets and [`Barrier`] operands. ([`MeasureAll`] spans `0..num_qubits` by definition
/// and is always in range; classical-bit indices are a separate concern.) The
/// fluent builder already rejects an out-of-range qubit at push time
/// ([`CircuitError::QubitOutOfRange`](crate::CircuitError::QubitOutOfRange)), as
/// does [`ConcreteCircuit::try_new`](crate::ConcreteCircuit::try_new), but a lone
/// gate handed to a simulator, or a circuit from the hidden
/// `ConcreteCircuit::new_unchecked`, bypasses that. This is the shared
/// reference — the sibling of [`is_dynamic`] — that the
/// builder-free consumers (notably the native simulator) use to reject such a
/// circuit *before it reaches a kernel*, where an out-of-range index maps to an
/// out-of-bounds amplitude (`1 << qubit`) and is undefined behaviour in release.
///
/// [`Measure`]: GateInstruction::Measure
/// [`Barrier`]: GateInstruction::Barrier
/// [`MeasureAll`]: GateInstruction::MeasureAll
pub fn qubit_index_violation(gates: &[GateInstruction], num_qubits: usize) -> Option<usize> {
    for gate in gates {
        let offending = match gate.acts_on() {
            // The first out-of-range operand in operand order, for any arity.
            ActsOn::Unitary(operands) => operands
                .as_slice()
                .iter()
                .copied()
                .find(|&q| q >= num_qubits),
            // Whatever an `IfBit` conditions is range-checked like the bare
            // instruction, including a non-unitary one only a hand-assembled
            // circuit can hold.
            ActsOn::None => match gate.unconditioned() {
                GateInstruction::Measure { qubit, .. } | GateInstruction::Reset(qubit) => {
                    (*qubit >= num_qubits).then_some(*qubit)
                }
                GateInstruction::Barrier(qubits) => {
                    qubits.iter().copied().find(|&q| q >= num_qubits)
                }
                _ => None,
            },
        };
        if offending.is_some() {
            return offending;
        }
    }
    None
}

/// The first qubit that a unitary in `gates` names more than once (reported at
/// its second occurrence within that gate), if any — e.g. `Cx(0, 0)`.
///
/// The builder rejects such a gate at push time
/// ([`CircuitError::IdenticalQubits`](crate::CircuitError::IdenticalQubits)), but a
/// lone gate handed to a simulator, or a circuit from the hidden
/// `ConcreteCircuit::new_unchecked`, bypasses that.
/// The multi-qubit kernels assume distinct operands, so the builder-free
/// consumers (notably the native simulator) use this — alongside
/// [`qubit_index_violation`] — to reject such a circuit before any kernel runs.
/// `Barrier` and measurements are not unitaries and are not checked.
pub fn repeated_qubit_violation(gates: &[GateInstruction]) -> Option<usize> {
    gates
        .iter()
        .find_map(|gate| first_repeated_qubit(gate.acts_on().qubits()))
}

impl GateInstruction {
    /// Number of instruction kinds (variants) in [`GateInstruction`].
    #[doc(hidden)]
    pub const KINDS: usize = 48;

    /// This instruction's kind, numbered `0..KINDS`. The match is exhaustive
    /// (`#[non_exhaustive]` does not apply inside this crate), so adding a
    /// variant fails to build here until it is numbered; the vocabulary tests
    /// of this crate and of `polypus-sim` then fail until they cover it.
    #[doc(hidden)]
    pub fn kind_index(&self) -> usize {
        use GateInstruction as G;
        match self {
            G::H(_) => 0,
            G::X(_) => 1,
            G::Y(_) => 2,
            G::Z(_) => 3,
            G::S(_) => 4,
            G::T(_) => 5,
            G::Sdg(_) => 6,
            G::Tdg(_) => 7,
            G::Id(_) => 8,
            G::Rx { .. } => 9,
            G::Ry { .. } => 10,
            G::Rz { .. } => 11,
            G::Cx(..) => 12,
            G::Cz(..) => 13,
            G::Swap(..) => 14,
            G::Rzz { .. } => 15,
            G::Rxx { .. } => 16,
            G::Cp { .. } => 17,
            G::U { .. } => 18,
            G::Sx(_) => 19,
            G::Sxdg(_) => 20,
            G::Cy(..) => 21,
            G::Ch(..) => 22,
            G::Csx(..) => 23,
            G::Ccx(..) => 24,
            G::Cswap(..) => 25,
            G::Crx { .. } => 26,
            G::Cry { .. } => 27,
            G::Crz { .. } => 28,
            G::Cu1 { .. } => 29,
            G::Cu3 { .. } => 30,
            G::Cu { .. } => 31,
            G::Barrier(_) => 32,
            G::Measure { .. } => 33,
            G::MeasureAll => 34,
            G::Custom(_) => 35,
            G::U0 { .. } => 36,
            G::Rccx(..) => 37,
            G::Rc3x(..) => 38,
            G::C3x(..) => 39,
            G::C3sqrtx(..) => 40,
            G::C4x(..) => 41,
            G::P { .. } => 42,
            G::U1 { .. } => 43,
            G::U2 { .. } => 44,
            G::UGate { .. } => 45,
            G::Reset(_) => 46,
            G::IfBit { .. } => 47,
        }
    }
}

/// One angle of one gate of a circuit: a position in its instruction list and
/// which of that gate's angles. What the native simulator's adjoint gradient
/// (`polypus_sim::StatevectorSimulator::adjoint_gradient`) differentiates with
/// respect to.
///
/// `angle` counts the gate's angles in the order its fields (and its OpenQASM
/// arguments) list them, which [`GateInstruction::angles`] defines:
///
/// - `0`, the only one, for `Rx`, `Ry`, `Rz`, `Rxx`, `Rzz`, `Crx`, `Cry`,
///   `Crz`, `Cp`, `Cu1`, `P`, `U1` and `U0`;
/// - `θ, φ, λ` (`0, 1, 2`) for `U`, `UGate` and `Cu3`;
/// - `φ, λ` (`0, 1`) for `U2`, whose `θ` is fixed at `π/2`;
/// - `θ, φ, λ, γ` (`0, 1, 2, 3`) for `Cu`.
///
/// A call of a declared gate has none. It is only a reference: whether the
/// gate has that angle is checked where it is used.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct AngleRef {
    /// The gate's position in the circuit's instruction list.
    pub position: usize,
    /// Which of the gate's angles, in the order above.
    pub angle: usize,
}

impl AngleRef {
    /// Angle `angle` of the gate at `position`.
    pub const fn new(position: usize, angle: usize) -> Self {
        AngleRef { position, angle }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An `AngleRef` is its two indices, ordered by position, then angle.
    #[test]
    fn an_angle_ref_orders_by_position_then_angle() {
        let a = AngleRef::new(3, 1);
        assert_eq!((a.position, a.angle), (3, 1));
        let mut refs = [
            AngleRef::new(4, 0),
            AngleRef::new(3, 2),
            AngleRef::new(3, 0),
        ];
        refs.sort();
        assert_eq!(
            refs,
            [
                AngleRef::new(3, 0),
                AngleRef::new(3, 2),
                AngleRef::new(4, 0)
            ]
        );
    }

    /// Resolve a parameter of a circuit that holds no expressions.
    fn resolve(param: &GateParam, params: &[f64]) -> Result<f64, CircuitError> {
        param.resolve(params, &ExprArena::EMPTY, &mut Vec::new())
    }

    /// `Fixed` and `Param` are still one tag and one word: adding `Expr` did
    /// not grow the angle, nor any instruction that holds angles.
    #[cfg(target_pointer_width = "64")]
    #[test]
    fn gate_param_is_still_two_words() {
        assert_eq!(std::mem::size_of::<GateParam>(), 16);
        assert_eq!(std::mem::align_of::<GateParam>(), 8);
    }

    /// Binding returns a `Result` with this error for every angle it resolves;
    /// at 56 bytes it made binding circuits without expressions measurably
    /// slower than at the 48 it had before expressions existed.
    #[cfg(target_pointer_width = "64")]
    #[test]
    fn circuit_error_stays_six_words() {
        assert_eq!(std::mem::size_of::<CircuitError>(), 48);
    }

    #[test]
    fn test_param_eval_integration() {
        let param_fixed = GateParam::Fixed(1.5);
        let param_variable = GateParam::Param(0);
        let external_values = vec![3.0];

        let fixed_instruction = GateInstruction::Rx {
            qubit: 0,
            theta: param_fixed,
        };
        let variable_instruction = GateInstruction::Rx {
            qubit: 0,
            theta: param_variable,
        };

        let fixed_result = match fixed_instruction {
            GateInstruction::Rx { theta, .. } => resolve(&theta, &external_values),
            _ => panic!("Expected Rx"),
        };

        let variable_result = match variable_instruction {
            GateInstruction::Rx { theta, .. } => resolve(&theta, &external_values),
            _ => panic!("Expected Rx"),
        };

        assert_eq!(fixed_result.unwrap(), 1.5);
        assert_eq!(variable_result.unwrap(), 3.0);
    }

    #[test]
    fn test_param_multiple_index() {
        let params = vec![10.0, 20.0, 30.0];

        assert_eq!(resolve(&GateParam::Param(0), &params).unwrap(), 10.0);
        assert_eq!(resolve(&GateParam::Param(1), &params).unwrap(), 20.0);
        assert_eq!(resolve(&GateParam::Param(2), &params).unwrap(), 30.0);
    }

    #[test]
    fn test_param_eval_out_of_bounds() {
        let param_variable = GateParam::Param(1);
        let external_values = vec![3.0];

        let variable_instruction = GateInstruction::Rx {
            qubit: 0,
            theta: param_variable,
        };

        let variable_result = match variable_instruction {
            GateInstruction::Rx { theta, .. } => resolve(&theta, &external_values),
            _ => panic!("Expected Rx"),
        };

        match variable_result {
            Err(CircuitError::ParamIndexOutOfBounds { index, num_params }) => {
                assert_eq!(index, 1);
                assert_eq!(num_params, 1);
            }
            _ => panic!("Wrong error type"),
        }
    }

    #[test]
    fn test_param_resolve_empty_params() {
        let param = GateParam::Param(0);
        let params = vec![];

        let result = resolve(&param, &params);

        assert!(result.is_err());
    }

    #[test]
    fn test_resolve_keeps_original_values() {
        let param = GateParam::Param(0);
        let params = vec![42.3];

        let _ = resolve(&param, &params);

        assert_eq!(params, vec![42.3]);
    }

    #[test]
    fn test_resolve_special_values() {
        // A `Fixed` non-finite angle is rejected directly.
        assert_eq!(
            resolve(&GateParam::Fixed(f64::NAN), &[]),
            Err(CircuitError::NonFiniteParam)
        );
        assert_eq!(
            resolve(&GateParam::Fixed(f64::INFINITY), &[]),
            Err(CircuitError::NonFiniteParam)
        );

        // A caller-supplied non-finite value bound to a `Param` is also rejected.
        let params = vec![f64::INFINITY, f64::NAN];
        assert_eq!(
            resolve(&GateParam::Param(0), &params),
            Err(CircuitError::NonFiniteParam)
        );
        assert_eq!(
            resolve(&GateParam::Param(1), &params),
            Err(CircuitError::NonFiniteParam)
        );
    }

    #[test]
    fn test_max_cbit_measure() {
        let instruction = GateInstruction::Measure { qubit: 0, cbit: 5 };

        let result = instruction.max_cbit();

        assert_eq!(result, Some(5));
    }

    #[test]
    fn test_max_cbit_non_measure() {
        let instruction = GateInstruction::H(0);

        let result = instruction.max_cbit();

        assert_eq!(result, None);
    }

    #[test]
    fn test_max_cbit_measure_all() {
        let instruction = GateInstruction::MeasureAll;

        let result = instruction.max_cbit();

        assert_eq!(result, None);
    }

    // ── DynamicCache (push-time is_dynamic cache) ────────────────────────

    #[test]
    fn dynamic_cache_turns_dynamic_on_a_unitary_after_measure() {
        let mut cache = DynamicCache::default();
        cache.sync(&[]);
        cache.record(&GateInstruction::H(0));
        cache.record(&GateInstruction::Measure { qubit: 1, cbit: 0 });
        // Re-measuring and a barrier on a measured qubit keep it terminal.
        cache.record(&GateInstruction::Measure { qubit: 1, cbit: 1 });
        cache.record(&GateInstruction::Barrier(vec![1]));
        cache.record(&GateInstruction::X(0));
        assert!(!cache.is_dynamic());
        cache.record(&GateInstruction::Cx(0, 1));
        assert!(cache.is_dynamic());
        // Once dynamic, it stays dynamic.
        cache.record(&GateInstruction::H(5));
        assert!(cache.is_dynamic());
    }

    #[test]
    fn dynamic_cache_measure_all_covers_every_index() {
        let mut cache = DynamicCache::default();
        cache.sync(&[GateInstruction::MeasureAll]);
        cache.record(&GateInstruction::MeasureAll);
        assert!(!cache.is_dynamic());
        cache.record(&GateInstruction::H(7));
        assert!(cache.is_dynamic());
    }

    #[test]
    fn dynamic_cache_reset_and_ifbit_are_dynamic_alone() {
        for gate in [
            GateInstruction::Reset(0),
            GateInstruction::IfBit {
                cbit: 0,
                gate: Box::new(GateInstruction::X(0)),
            },
        ] {
            let mut cache = DynamicCache::default();
            cache.sync(&[]);
            cache.record(&gate);
            assert!(cache.is_dynamic(), "{gate:?}");
        }
    }

    #[test]
    fn dynamic_cache_sync_derives_from_an_existing_gate_list_once() {
        let mut cache = DynamicCache::default();
        assert!(!cache.is_derived());
        cache.sync(&[
            GateInstruction::Measure { qubit: 0, cbit: 0 },
            GateInstruction::X(0),
        ]);
        assert!(cache.is_derived());
        assert!(cache.is_dynamic());

        // A second sync is a no-op: once derived, the cache is maintained by
        // `record` alone and must not re-fold the (now stale) prefix.
        let mut cache = DynamicCache::default();
        cache.sync(&[]);
        cache.sync(&[GateInstruction::Reset(0)]);
        assert!(!cache.is_dynamic());
    }

    #[test]
    fn qubit_index_violation_flags_every_kind_of_reference() {
        // Unitary operands (one- and two-qubit), a measurement target and a
        // barrier operand are all checked; the offending index is returned.
        assert_eq!(qubit_index_violation(&[GateInstruction::H(5)], 2), Some(5));
        assert_eq!(
            qubit_index_violation(&[GateInstruction::Cx(0, 9)], 2),
            Some(9)
        );
        assert_eq!(
            qubit_index_violation(&[GateInstruction::Measure { qubit: 4, cbit: 0 }], 2),
            Some(4)
        );
        assert_eq!(
            qubit_index_violation(&[GateInstruction::Barrier(vec![0, 7])], 2),
            Some(7)
        );
    }

    // ── Per-gate parameter access ─────────────────────────────────────────

    #[test]
    fn params_are_listed_in_qasm_argument_order() {
        let u = GateInstruction::U {
            qubit: 0,
            theta: GateParam::Fixed(0.1),
            phi: GateParam::Param(2),
            lam: GateParam::Fixed(0.3),
        };
        let listed: Vec<GateParam> = u.params().copied().collect();
        assert_eq!(
            listed,
            [
                GateParam::Fixed(0.1),
                GateParam::Param(2),
                GateParam::Fixed(0.3)
            ]
        );
        let cp = GateInstruction::Cp {
            q0: 0,
            q1: 1,
            theta: GateParam::Param(0),
        };
        assert_eq!(
            cp.params().copied().collect::<Vec<_>>(),
            [GateParam::Param(0)]
        );
        for gate in [
            GateInstruction::H(0),
            GateInstruction::Cx(0, 1),
            GateInstruction::Barrier(vec![]),
            GateInstruction::Measure { qubit: 0, cbit: 0 },
            GateInstruction::MeasureAll,
        ] {
            assert_eq!(gate.params().count(), 0, "{gate:?}");
        }
    }

    #[test]
    fn try_map_params_rewrites_every_parameter_in_order() {
        let u = GateInstruction::U {
            qubit: 2,
            theta: GateParam::Param(0),
            phi: GateParam::Param(1),
            lam: GateParam::Fixed(0.5),
        };
        let mut seen = Vec::new();
        let mapped = u
            .try_map_params(|p| -> Result<GateParam, CircuitError> {
                seen.push(*p);
                Ok(GateParam::Fixed(resolve(p, &[10.0, 20.0])?))
            })
            .unwrap();
        assert_eq!(
            seen,
            [
                GateParam::Param(0),
                GateParam::Param(1),
                GateParam::Fixed(0.5)
            ]
        );
        assert_eq!(
            mapped,
            GateInstruction::U {
                qubit: 2,
                theta: GateParam::Fixed(10.0),
                phi: GateParam::Fixed(20.0),
                lam: GateParam::Fixed(0.5),
            }
        );
        // Parameter-free instructions come back unchanged.
        let barrier = GateInstruction::Barrier(vec![0, 1]);
        assert_eq!(
            barrier.try_map_params(|_| Err::<GateParam, ()>(())),
            Ok(barrier.clone())
        );
    }

    #[test]
    fn try_map_params_stops_at_the_first_error() {
        let rzz = GateInstruction::Rzz {
            q0: 0,
            q1: 1,
            theta: GateParam::Param(3),
        };
        assert_eq!(
            rzz.try_map_params(|p| resolve(p, &[]).map(GateParam::Fixed)),
            Err(CircuitError::ParamIndexOutOfBounds {
                index: 3,
                num_params: 0
            })
        );
    }

    /// A call of a declared gate with two arguments, `g(0.25, 0.5) q[0];`.
    fn declared_call() -> GateInstruction {
        let src = "OPENQASM 2.0;\ninclude \"qelib1.inc\";\n\
                   gate g(s, t) a { rz(s) a; ry(t) a; }\n\
                   qreg q[1];\ng(0.25, 0.5) q[0];\n";
        let imported = crate::ParameterizedCircuit::from_qasm2(src).unwrap();
        imported.gates()[0].clone()
    }

    /// One instruction of every kind, each with the number of angles it
    /// takes, written out here independently of `angle_fields!`: none for a
    /// parameter-free instruction, a barrier, a measurement or the call of a
    /// declared gate; two for `U2`; three for `U`, `UGate` and `Cu3`; four for
    /// `Cu`; one for every other kind. Fails if a kind is missing.
    fn every_kind_with_its_angle_count() -> Vec<(GateInstruction, usize)> {
        use GateInstruction as G;
        let a = GateParam::Fixed(0.5);
        let gates = vec![
            (G::H(0), 0),
            (G::X(0), 0),
            (G::Y(0), 0),
            (G::Z(0), 0),
            (G::S(0), 0),
            (G::T(0), 0),
            (G::Sdg(0), 0),
            (G::Tdg(0), 0),
            (G::Id(0), 0),
            (G::Rx { qubit: 0, theta: a }, 1),
            (G::Ry { qubit: 0, theta: a }, 1),
            (G::Rz { qubit: 0, theta: a }, 1),
            (G::Cx(0, 1), 0),
            (G::Cz(0, 1), 0),
            (G::Swap(0, 1), 0),
            (
                G::Rzz {
                    q0: 0,
                    q1: 1,
                    theta: a,
                },
                1,
            ),
            (
                G::Rxx {
                    q0: 0,
                    q1: 1,
                    theta: a,
                },
                1,
            ),
            (
                G::Cp {
                    q0: 0,
                    q1: 1,
                    theta: a,
                },
                1,
            ),
            (
                G::U {
                    qubit: 0,
                    theta: a,
                    phi: a,
                    lam: a,
                },
                3,
            ),
            (G::Sx(0), 0),
            (G::Sxdg(0), 0),
            (G::Cy(0, 1), 0),
            (G::Ch(0, 1), 0),
            (G::Csx(0, 1), 0),
            (G::Ccx(0, 1, 2), 0),
            (G::Cswap(0, 1, 2), 0),
            (
                G::Crx {
                    control: 0,
                    target: 1,
                    theta: a,
                },
                1,
            ),
            (
                G::Cry {
                    control: 0,
                    target: 1,
                    theta: a,
                },
                1,
            ),
            (
                G::Crz {
                    control: 0,
                    target: 1,
                    theta: a,
                },
                1,
            ),
            (
                G::Cu1 {
                    q0: 0,
                    q1: 1,
                    theta: a,
                },
                1,
            ),
            (
                G::Cu3 {
                    control: 0,
                    target: 1,
                    theta: a,
                    phi: a,
                    lam: a,
                },
                3,
            ),
            (
                G::Cu {
                    control: 0,
                    target: 1,
                    theta: a,
                    phi: a,
                    lam: a,
                    gamma: a,
                },
                4,
            ),
            (G::Barrier(vec![0, 1]), 0),
            (G::Measure { qubit: 0, cbit: 0 }, 0),
            (G::MeasureAll, 0),
            (G::Reset(0), 0),
            // An `IfBit` has its inner gate's angles.
            (
                G::IfBit {
                    cbit: 0,
                    gate: Box::new(G::Cu {
                        control: 0,
                        target: 1,
                        theta: a,
                        phi: a,
                        lam: a,
                        gamma: a,
                    }),
                },
                4,
            ),
            (declared_call(), 0),
            (G::U0 { qubit: 0, gamma: a }, 1),
            (G::Rccx(0, 1, 2), 0),
            (G::Rc3x(0, 1, 2, 3), 0),
            (G::C3x(0, 1, 2, 3), 0),
            (G::C3sqrtx(0, 1, 2, 3), 0),
            (G::C4x(0, 1, 2, 3, 4), 0),
            (G::P { qubit: 0, lam: a }, 1),
            (G::U1 { qubit: 0, lam: a }, 1),
            (
                G::U2 {
                    qubit: 0,
                    phi: a,
                    lam: a,
                },
                2,
            ),
            (
                G::UGate {
                    qubit: 0,
                    theta: a,
                    phi: a,
                    lam: a,
                },
                3,
            ),
        ];
        let mut seen = [false; G::KINDS];
        for (gate, _) in &gates {
            seen[gate.kind_index()] = true;
        }
        let missing: Vec<usize> = (0..G::KINDS).filter(|&k| !seen[k]).collect();
        assert!(missing.is_empty(), "instruction kinds missing: {missing:?}");
        gates
    }

    /// Each named angle field of a multi-angle gate holds `Param(k)` for its
    /// angle `k` (`U`/`UGate`/`Cu3`: `θ, φ, λ`; `U2`: `φ, λ`; `Cu`: `θ, φ, λ,
    /// γ`), written out here independently of `angle_fields!`.
    fn assert_named_fields_in_order(gate: &GateInstruction) {
        use GateInstruction as G;
        let p = GateParam::Param;
        match gate.unconditioned() {
            G::U {
                theta, phi, lam, ..
            }
            | G::UGate {
                theta, phi, lam, ..
            }
            | G::Cu3 {
                theta, phi, lam, ..
            } => assert_eq!([*theta, *phi, *lam], [p(0), p(1), p(2)], "{gate:?}"),
            G::U2 { phi, lam, .. } => assert_eq!([*phi, *lam], [p(0), p(1)], "{gate:?}"),
            G::Cu {
                theta,
                phi,
                lam,
                gamma,
                ..
            } => assert_eq!(
                [*theta, *phi, *lam, *gamma],
                [p(0), p(1), p(2), p(3)],
                "{gate:?}"
            ),
            _ => {}
        }
    }

    /// `angles` and `angles_mut` list each kind's angles, as many as the
    /// table above says, in the same order, and that order is the fields'
    /// (`AngleRef`'s): angle `k` written through `angles_mut` lands in the
    /// field named for it. A call of a declared gate has no angle, but keeps
    /// its arguments in `params`.
    #[test]
    fn angles_count_and_order_per_kind() {
        let p = GateParam::Param;
        for (mut gate, n) in every_kind_with_its_angle_count() {
            assert_eq!(gate.angles().count(), n, "{gate:?}");
            assert_eq!(gate.angles_mut().count(), n, "{gate:?}");
            for (k, angle) in gate.angles_mut().enumerate() {
                *angle = p(k);
            }
            assert_eq!(
                gate.angles().copied().collect::<Vec<_>>(),
                (0..n).map(p).collect::<Vec<_>>(),
                "{gate:?}"
            );
            assert_named_fields_in_order(&gate);
        }
        let call = declared_call();
        assert_eq!(call.angles().count(), 0);
        assert_eq!(
            call.params().copied().collect::<Vec<_>>(),
            [GateParam::Fixed(0.25), GateParam::Fixed(0.5)]
        );
    }

    /// `try_map_params` calls `f` once per parameter — a built-in gate's
    /// angles, a declared gate's arguments — and puts each result back where
    /// the parameter it was given came from: `f` returning `0, 1, …` gives a
    /// gate whose parameters read `0, 1, …` in order, on the same qubits, and
    /// each result lands in the named field it belongs to.
    #[test]
    fn try_map_params_visits_angles_then_call_arguments() {
        for (gate, angles) in every_kind_with_its_angle_count() {
            let n = match &gate {
                GateInstruction::Custom(call) => call.params().len(),
                _ => angles,
            };
            let mut calls = 0;
            let mapped = gate
                .try_map_params(|_| -> Result<GateParam, ()> {
                    calls += 1;
                    Ok(GateParam::Param(calls - 1))
                })
                .unwrap();
            assert_eq!(calls, n, "{gate:?}");
            assert_eq!(
                mapped.params().copied().collect::<Vec<_>>(),
                (0..n).map(GateParam::Param).collect::<Vec<_>>(),
                "{gate:?}"
            );
            assert_eq!(mapped.kind_index(), gate.kind_index(), "{gate:?}");
            assert_eq!(mapped.acts_on(), gate.acts_on(), "{gate:?}");
            assert_named_fields_in_order(&mapped);
        }
    }

    #[test]
    fn first_repeated_qubit_reports_the_second_occurrence() {
        assert_eq!(first_repeated_qubit(&[]), None);
        assert_eq!(first_repeated_qubit(&[0, 1, 2]), None);
        assert_eq!(first_repeated_qubit(&[1, 1]), Some(1));
        assert_eq!(first_repeated_qubit(&[2, 0, 1, 0, 2]), Some(0));
    }

    // ── ActsOn / Operands (arity-generic operand lists) ──────────────────

    #[test]
    fn operands_keep_operand_order_for_every_arity() {
        for qubits in [
            &[][..],
            &[4][..],
            &[3, 1][..],
            &[2, 0, 1][..],
            &[4, 3, 2, 1, 0][..],
        ] {
            assert_eq!(Operands::new(qubits).as_slice(), qubits);
        }
    }

    #[test]
    fn acts_on_reports_unitary_operands_in_operand_order() {
        assert_eq!(GateInstruction::H(3).acts_on().qubits(), &[3]);
        // Control before target: the order the C-4 and index checks report in.
        assert_eq!(GateInstruction::Cx(2, 0).acts_on().qubits(), &[2, 0]);
        let rzz = GateInstruction::Rzz {
            q0: 1,
            q1: 4,
            theta: GateParam::Fixed(0.1),
        };
        assert_eq!(rzz.acts_on().qubits(), &[1, 4]);
        // Non-unitary instructions have no unitary operands.
        for gate in [
            GateInstruction::Barrier(vec![0, 1]),
            GateInstruction::Measure { qubit: 0, cbit: 0 },
            GateInstruction::MeasureAll,
            GateInstruction::Reset(0),
        ] {
            assert_eq!(gate.acts_on(), ActsOn::None);
            assert!(gate.acts_on().qubits().is_empty());
        }
    }

    #[test]
    fn is_dynamic_matches_the_cache_at_every_arity() {
        // Only the target is measured.
        let gates = [
            GateInstruction::Measure { qubit: 1, cbit: 0 },
            GateInstruction::Cx(0, 1),
        ];
        assert!(is_dynamic(&gates));
        assert!(!is_dynamic(&gates[..1]));
        // After MeasureAll every operand is measured.
        let gates = [GateInstruction::MeasureAll, GateInstruction::Cz(2, 3)];
        assert!(is_dynamic(&gates));
        // An `IfBit` is dynamic whatever it conditions.
        let gates = [GateInstruction::IfBit {
            cbit: 3,
            gate: Box::new(GateInstruction::H(0)),
        }];
        assert!(is_dynamic(&gates));
        assert!(!is_dynamic(&[]));
    }

    #[test]
    fn measures_anything_sees_measure_and_measure_all_only() {
        let m = GateInstruction::Measure { qubit: 0, cbit: 0 };
        assert!(measures_anything(&[GateInstruction::H(0), m.clone()]));
        assert!(measures_anything(&[GateInstruction::MeasureAll]));
        assert!(!measures_anything(&[]));
        // Neither a reset nor a condition is a measurement (ruling R10).
        assert!(!measures_anything(&[
            GateInstruction::Reset(0),
            GateInstruction::IfBit {
                cbit: 0,
                gate: Box::new(GateInstruction::X(0)),
            },
        ]));
    }

    #[test]
    fn ifbit_delegates_qubits_lowering_and_cbit_to_its_gate() {
        let ccx = GateInstruction::IfBit {
            cbit: 4,
            gate: Box::new(GateInstruction::Ccx(0, 1, 2)),
        };
        assert_eq!(ccx.acts_on().qubits(), &[0, 1, 2]);
        assert_eq!(ccx.max_cbit(), Some(4));
        let parts = ccx.lowering().unwrap();
        assert_eq!(
            parts.len(),
            GateInstruction::Ccx(0, 1, 2).lowering().unwrap().len()
        );
        for (part, plain) in parts
            .iter()
            .zip(GateInstruction::Ccx(0, 1, 2).lowering().unwrap())
        {
            assert_eq!(
                part,
                &GateInstruction::IfBit {
                    cbit: 4,
                    gate: Box::new(plain)
                }
            );
        }
        assert_eq!(
            ccx.map_qubits(|q| q + 3),
            GateInstruction::IfBit {
                cbit: 4,
                gate: Box::new(GateInstruction::Ccx(3, 4, 5)),
            }
        );
        assert_eq!(
            qubit_index_violation(std::slice::from_ref(&ccx), 2),
            Some(2),
            "an IfBit's operands are range-checked"
        );
        assert_eq!(
            qubit_index_violation(&[GateInstruction::Reset(3)], 2),
            Some(3)
        );
    }

    #[test]
    fn qubit_index_violation_reports_first_out_of_range_operand() {
        assert_eq!(
            qubit_index_violation(&[GateInstruction::Cx(7, 9)], 2),
            Some(7)
        );
        assert_eq!(
            qubit_index_violation(&[GateInstruction::Cx(1, 9)], 2),
            Some(9)
        );
    }

    #[test]
    fn qubit_index_violation_accepts_in_range_circuits() {
        // In-range references (including `MeasureAll`, which spans 0..num_qubits
        // by definition) are clean; the boundary index `num_qubits` is not.
        let gates = vec![
            GateInstruction::H(0),
            GateInstruction::Cx(0, 1),
            GateInstruction::MeasureAll,
        ];
        assert_eq!(qubit_index_violation(&gates, 2), None);
        assert_eq!(qubit_index_violation(&[GateInstruction::X(2)], 2), Some(2));
        assert_eq!(qubit_index_violation(&[], 0), None);
    }
}

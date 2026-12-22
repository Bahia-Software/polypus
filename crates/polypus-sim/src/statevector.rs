//! The [`Statevector`] type and circuit-gate evolution.

use crate::error::SimError;
use crate::{gates, kernels, C64, DEFAULT_PARALLEL_THRESHOLD, MAX_QUBITS};
use polypus_circuit::{CircuitError, GateInstruction, GateParam};

/// A dense quantum state over `n` qubits: `2^n` complex amplitudes in the
/// computational basis, indexed **little-endian** (qubit 0 is the
/// least-significant bit), matching Qiskit.
///
/// Build one with [`Statevector::new`] (which starts in `|0…0⟩`), evolve it with
/// [`apply`](Self::apply), and read it out with [`amplitudes`](Self::amplitudes),
/// [`probabilities`](Self::probabilities), [`expectation_z`](Self::expectation_z)
/// or [`sample`](Self::sample).
#[derive(Debug, Clone, PartialEq)]
pub struct Statevector {
    pub(crate) n: usize,
    pub(crate) data: Vec<C64>,
    pub(crate) parallel_threshold: usize,
}

/// Resolve a gate angle, surfacing the two failure modes the simulator must not
/// silently propagate into the statevector.
pub(crate) fn angle(p: &GateParam) -> Result<f64, SimError> {
    match p {
        GateParam::Fixed(v) if v.is_finite() => Ok(*v),
        GateParam::Fixed(_) => Err(SimError::NonFiniteAmplitude),
        GateParam::Param(i) => Err(SimError::UnboundParameter { index: *i }),
        GateParam::Expr(_) => Err(SimError::UnboundExpression),
    }
}

/// The error for an instruction [`Statevector::apply`] does not know, the
/// vocabulary being `#[non_exhaustive]`, and for one a per-family function
/// receives by mistake.
fn unsupported(gate: &GateInstruction) -> SimError {
    SimError::UnsupportedInstruction {
        instruction: format!("{gate:?}"),
    }
}

/// The diagonal descriptor for `gate`, or `None` if `gate` is not one of the
/// nine diagonal instructions a fused run is built from (`Z, S, T, Sdg, Tdg, Rz`
/// and `Cz, Rzz, Cp`).
///
/// These nine arms mirror exactly the diagonal arms of [`Statevector::apply`],
/// so run detection and single-gate application always agree on what "diagonal"
/// means — this function is the single source of truth for that, and
/// [`is_diagonal`] is defined in terms of it precisely so the two cannot drift.
///
/// `Some(Err(..))` is a *diagonal* gate whose angle is invalid: it still belongs
/// to a run, but resolving its angle failed exactly as [`Statevector::apply`]
/// would fail on it. Building the descriptor is where a run's angle validation
/// happens, before any amplitude is touched — see
/// [`Statevector::apply_diagonal_ops`] and its caller.
pub(crate) fn diagonal_op(gate: &GateInstruction) -> Option<Result<kernels::DiagonalOp, SimError>> {
    use kernels::DiagonalOp;
    // A resolved angle that fails validation short-circuits the whole builder to
    // `Some(Err(..))`, exactly as `apply` would fail on the same gate.
    macro_rules! angle {
        ($theta:expr) => {
            match angle($theta) {
                Ok(t) => t,
                Err(e) => return Some(Err(e)),
            }
        };
    }
    let op = match gate {
        GateInstruction::Z(q) => {
            let (d0, d1) = gates::z();
            DiagonalOp::One {
                bit: 1 << *q,
                d0,
                d1,
            }
        }
        GateInstruction::S(q) => {
            let (d0, d1) = gates::s();
            DiagonalOp::One {
                bit: 1 << *q,
                d0,
                d1,
            }
        }
        GateInstruction::T(q) => {
            let (d0, d1) = gates::t();
            DiagonalOp::One {
                bit: 1 << *q,
                d0,
                d1,
            }
        }
        GateInstruction::Sdg(q) => {
            let (d0, d1) = gates::sdg();
            DiagonalOp::One {
                bit: 1 << *q,
                d0,
                d1,
            }
        }
        GateInstruction::Tdg(q) => {
            let (d0, d1) = gates::tdg();
            DiagonalOp::One {
                bit: 1 << *q,
                d0,
                d1,
            }
        }
        GateInstruction::Rz { qubit, theta } => {
            let (d0, d1) = gates::rz(angle!(theta));
            DiagonalOp::One {
                bit: 1 << *qubit,
                d0,
                d1,
            }
        }
        GateInstruction::Cz(c, t) => DiagonalOp::Two {
            b0: 1 << *c,
            b1: 1 << *t,
            diag: gates::cz_diag(),
        },
        GateInstruction::Rzz { q0, q1, theta } => DiagonalOp::Two {
            b0: 1 << *q0,
            b1: 1 << *q1,
            diag: gates::rzz_diag(angle!(theta)),
        },
        GateInstruction::Cp { q0, q1, theta } => DiagonalOp::Two {
            b0: 1 << *q0,
            b1: 1 << *q1,
            diag: gates::cp_diag(angle!(theta)),
        },
        // Every non-diagonal instruction: not part of a fused run.
        _ => return None,
    };
    Some(Ok(op))
}

/// Whether `gate` dispatches through a diagonal kernel — i.e. whether it can join
/// a fused diagonal run. Defined via [`diagonal_op`] so the predicate and the
/// builder are one source of truth (see [`diagonal_op`]).
pub(crate) fn is_diagonal(gate: &GateInstruction) -> bool {
    diagonal_op(gate).is_some()
}

/// The qubit set of a *dense-fusable* gate: the nine dense (non-diagonal,
/// non-boundary) instructions the connected-component fusion of issue #132 is
/// built from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DenseQubits {
    /// A dense one-qubit gate (`H, X, Y, Rx, Ry, U`).
    One(usize),
    /// A dense two-qubit gate (`Cx, Swap, Rxx`); the two qubits are distinct.
    Two(usize, usize),
}

/// The qubits `gate` touches if it is one of the nine dense-fusable instructions
/// (`H, X, Y, Rx, Ry, U` and `Cx, Swap, Rxx`), or `None` otherwise.
///
/// These nine are the dense gates fusion covers. Applied alone,
/// [`Statevector::apply`] sends `X`, `Cx` and `Swap` to the multi-controlled
/// walk, which only exchanges amplitudes ([`kernels::apply_mcx`],
/// [`kernels::apply_mc_swap`]), and the others to [`kernels::apply_1q`] /
/// [`kernels::apply_2q`]; composed, every one is a factor of one matrix.
/// They are disjoint from the nine [`diagonal_op`] classifies and from the
/// boundaries (every other instruction: the `Id`/`Barrier`/`Measure`/
/// `MeasureAll` no-ops, the other dense and controlled gates, calls of declared
/// gates), so a gate is dense-fusable, diagonal, or a boundary, never two of
/// those. A run of these fuses into one composed matrix per connected qubit
/// component; see
/// [`Statevector::apply_composed_1q`] / [`Statevector::apply_composed_2q`] and
/// their caller
/// [`StatevectorSimulator::run_cancellable`](crate::StatevectorSimulator).
pub(crate) fn dense_fusable_qubits(gate: &GateInstruction) -> Option<DenseQubits> {
    use GateInstruction as G;
    match gate {
        G::H(q) | G::X(q) | G::Y(q) => Some(DenseQubits::One(*q)),
        G::Rx { qubit, .. } | G::Ry { qubit, .. } | G::U { qubit, .. } => {
            Some(DenseQubits::One(*qubit))
        }
        G::Cx(a, b) | G::Swap(a, b) => Some(DenseQubits::Two(*a, *b)),
        G::Rxx { q0, q1, .. } => Some(DenseQubits::Two(*q0, *q1)),
        _ => None,
    }
}

/// The 2×2 matrix of a dense one-qubit gate, with its angles resolved (the same
/// resolution [`Statevector::apply`] performs, propagating the same [`SimError`]
/// on a `NaN`/unbound angle before any amplitude is touched).
///
/// Only ever called on a gate [`dense_fusable_qubits`] classified as
/// [`DenseQubits::One`]; any other variant is a caller bug, not a runtime error.
fn dense_matrix_1q(gate: &GateInstruction) -> Result<[[C64; 2]; 2], SimError> {
    use GateInstruction as G;
    let m = match gate {
        G::H(_) => gates::h(),
        G::X(_) => gates::x(),
        G::Y(_) => gates::y(),
        G::Rx { theta, .. } => gates::rx(angle(theta)?),
        G::Ry { theta, .. } => gates::ry(angle(theta)?),
        G::U {
            theta, phi, lam, ..
        } => gates::u(angle(theta)?, angle(phi)?, angle(lam)?),
        other => unreachable!("{other:?} is not a dense one-qubit gate"),
    };
    Ok(m)
}

/// The 4×4 matrix of a dense two-qubit gate over the component's qubits
/// `(qa, qb)` (`qa < qb`), in the `(bit_qb << 1) | bit_qa` basis that
/// [`kernels::apply_2q`] uses.
///
/// `Swap` and `Rxx` are symmetric in their operands, so their gate matrices are
/// already correct regardless of which operand is `qa`; only `Cx` needs its
/// control/target woven into this basis, which [`cx_4x4`] does. Only ever called
/// on a [`DenseQubits::Two`] gate acting on exactly `{qa, qb}`, where `qa` is the
/// low qubit (bit 0).
fn dense_matrix_2q(gate: &GateInstruction, qa: usize) -> Result<[[C64; 4]; 4], SimError> {
    use GateInstruction as G;
    let m = match gate {
        G::Cx(control, target) => cx_4x4(*control, *target, qa),
        G::Swap(..) => gates::swap(),
        G::Rxx { theta, .. } => gates::rxx(angle(theta)?),
        other => unreachable!("{other:?} is not a dense two-qubit gate"),
    };
    Ok(m)
}

/// Lift a dense one-qubit gate acting on one of a component's two qubits into the
/// joint 4×4 space over `(qa, qb)`, ready to compose with [`matmul4`].
///
/// A one-qubit gate embeds as `m` on its own qubit and identity on the other;
/// `dense_matrix_2q` handles the genuinely two-qubit members. `qa` is the
/// component's low qubit (bit 0); the other qubit is bit 1.
fn lifted_matrix_2q(gate: &GateInstruction, qa: usize) -> Result<[[C64; 4]; 4], SimError> {
    match dense_fusable_qubits(gate) {
        Some(DenseQubits::One(q)) => {
            let m = dense_matrix_1q(gate)?;
            // qa is the low bit (position 0), the other qubit the high bit (1).
            let target_pos = if q == qa { 0 } else { 1 };
            Ok(lift_1q_to_2q(&m, target_pos))
        }
        Some(DenseQubits::Two(..)) => dense_matrix_2q(gate, qa),
        None => unreachable!("a component gate is always dense-fusable"),
    }
}

/// Embed a 2×2 gate matrix `m` acting on bit `target_pos` (0 or 1) of the
/// two-qubit index into the 4×4 that acts as identity on the other bit, in the
/// `(bit1 << 1) | bit0` basis [`kernels::apply_2q`] expects.
fn lift_1q_to_2q(m: &[[C64; 2]; 2], target_pos: usize) -> [[C64; 4]; 4] {
    let other_pos = 1 - target_pos;
    let mut out = [[C64::new(0.0, 0.0); 4]; 4];
    for (r, row) in out.iter_mut().enumerate() {
        for (c, cell) in row.iter_mut().enumerate() {
            // Identity on the untouched bit: zero unless it matches across in/out.
            if (r >> other_pos) & 1 == (c >> other_pos) & 1 {
                *cell = m[(r >> target_pos) & 1][(c >> target_pos) & 1];
            }
        }
    }
    out
}

/// The 4×4 permutation of `Cx(control, target)` over a component's qubits
/// `(qa, qb)`, in the `(bit_qb << 1) | bit_qa` basis. Built directly rather than
/// through [`kernels::apply_controlled_1q`]'s control/target dispatch, because a
/// composed component needs a plain 4×4 for [`kernels::apply_2q`].
///
/// `qa` is the component's low qubit (bit 0 of the two-qubit index); the high
/// qubit is bit 1, so a qubit that is not `qa` is at position 1.
fn cx_4x4(control: usize, target: usize, qa: usize) -> [[C64; 4]; 4] {
    let control_pos = if control == qa { 0 } else { 1 };
    let target_pos = if target == qa { 0 } else { 1 };
    let mut out = [[C64::new(0.0, 0.0); 4]; 4];
    // `Cx` is its own inverse (it flips the target when the control is set, and
    // the control bit is untouched), so the single non-zero column of output
    // `row` is that same map applied to `row`.
    for (row, out_row) in out.iter_mut().enumerate() {
        let col = if (row >> control_pos) & 1 == 1 {
            row ^ (1 << target_pos)
        } else {
            row
        };
        out_row[col] = C64::new(1.0, 0.0);
    }
    out
}

/// `a · b` for 2×2 complex matrices (`a` applied after `b`).
fn matmul2(a: &[[C64; 2]; 2], b: &[[C64; 2]; 2]) -> [[C64; 2]; 2] {
    let mut out = [[C64::new(0.0, 0.0); 2]; 2];
    for (i, row) in out.iter_mut().enumerate() {
        for (j, cell) in row.iter_mut().enumerate() {
            let mut acc = C64::new(0.0, 0.0);
            for k in 0..2 {
                acc += a[i][k] * b[k][j];
            }
            *cell = acc;
        }
    }
    out
}

/// `a · b` for 4×4 complex matrices (`a` applied after `b`).
fn matmul4(a: &[[C64; 4]; 4], b: &[[C64; 4]; 4]) -> [[C64; 4]; 4] {
    let mut out = [[C64::new(0.0, 0.0); 4]; 4];
    for (i, row) in out.iter_mut().enumerate() {
        for (j, cell) in row.iter_mut().enumerate() {
            let mut acc = C64::new(0.0, 0.0);
            for k in 0..4 {
                acc += a[i][k] * b[k][j];
            }
            *cell = acc;
        }
    }
    out
}

/// `dim` zero amplitudes for a statevector of `num_qubits` qubits, reserved
/// with [`Vec::try_reserve_exact`] so a refused allocation is a
/// [`SimError::AllocationFailed`] rather than an abort.
fn zeroed_amplitudes(num_qubits: usize, dim: usize) -> Result<Vec<C64>, SimError> {
    let mut data = Vec::new();
    data.try_reserve_exact(dim)
        .map_err(|_| allocation_failed(num_qubits, dim))?;
    data.resize(dim, C64::new(0.0, 0.0));
    Ok(data)
}

/// The [`SimError::AllocationFailed`] for `dim` amplitudes.
pub(crate) fn allocation_failed(num_qubits: usize, dim: usize) -> SimError {
    SimError::AllocationFailed {
        num_qubits,
        bytes: (dim as u64).saturating_mul(std::mem::size_of::<C64>() as u64),
    }
}

impl Statevector {
    /// Allocate the `|0…0⟩` state over `num_qubits` qubits.
    ///
    /// # Errors
    ///
    /// [`SimError::TooManyQubits`] if `num_qubits > `[`MAX_QUBITS`], which also
    /// guarantees `1 << num_qubits` cannot overflow.
    /// [`SimError::AllocationFailed`] if the system refuses the `2^n`
    /// amplitudes, instead of aborting the process (issue #428). Whether a
    /// statevector *should* be allocated is a memory budget's decision, made
    /// by the caller before this.
    pub fn new(num_qubits: usize) -> Result<Self, SimError> {
        if num_qubits > MAX_QUBITS {
            return Err(SimError::TooManyQubits {
                requested: num_qubits,
                max: MAX_QUBITS,
            });
        }
        let mut data = zeroed_amplitudes(num_qubits, 1usize << num_qubits)?;
        data[0] = C64::new(1.0, 0.0);
        Ok(Statevector {
            n: num_qubits,
            data,
            parallel_threshold: DEFAULT_PARALLEL_THRESHOLD,
        })
    }

    /// A copy of this state, allocated fallibly like [`new`](Self::new): the
    /// adjoint gradient's second statevector, which [`Clone`] would abort on
    /// when the system refuses the memory.
    pub(crate) fn try_clone(&self) -> Result<Self, SimError> {
        let mut data = Vec::new();
        data.try_reserve_exact(self.data.len())
            .map_err(|_| allocation_failed(self.n, self.data.len()))?;
        data.extend_from_slice(&self.data);
        Ok(Statevector {
            n: self.n,
            data,
            parallel_threshold: self.parallel_threshold,
        })
    }

    /// Number of qubits.
    pub fn num_qubits(&self) -> usize {
        self.n
    }

    /// Dimension of the state space (`2^n`).
    pub fn dim(&self) -> usize {
        self.data.len()
    }

    /// Read-only view of the amplitudes, indexed by computational basis state.
    pub fn amplitudes(&self) -> &[C64] {
        &self.data
    }

    /// Consume the state and return ownership of its amplitude buffer.
    ///
    /// The counterpart of [`amplitudes`](Self::amplitudes) for callers that hand
    /// the buffer on and drop the state anyway: it moves the `2^n` amplitudes
    /// out instead of forcing a `to_vec()` copy of a vector that may be several
    /// GiB (see [`MAX_QUBITS`]).
    pub fn into_amplitudes(self) -> Vec<C64> {
        self.data
    }

    /// L2 norm of the state. A correctly evolved state stays at `1` up to
    /// floating-point error.
    pub fn norm(&self) -> f64 {
        self.data.iter().map(|a| a.norm_sqr()).sum::<f64>().sqrt()
    }

    /// Renormalize the state to unit norm. A no-op (within rounding) for states
    /// produced by unitary evolution; useful after manual surgery.
    pub fn normalize(&mut self) {
        let norm = self.norm();
        if norm > 0.0 {
            let inv = 1.0 / norm;
            for amp in &mut self.data {
                *amp = amp.scale(inv);
            }
        }
    }

    /// Set the qubit count at or above which gates run on the parallel kernels
    /// (only meaningful with the `parallel` feature). Used by
    /// [`StatevectorSimulator`](crate::StatevectorSimulator).
    pub(crate) fn set_parallel_threshold(&mut self, threshold: usize) {
        self.parallel_threshold = threshold;
    }

    /// Whether the next gate should use the parallel kernels.
    pub(crate) fn use_parallel(&self) -> bool {
        cfg!(feature = "parallel") && self.n >= self.parallel_threshold
    }

    /// Reject an out-of-range or repeated qubit operand before it reaches a
    /// kernel. The kernels' own `assert!`s would only panic; `apply` is a
    /// public entry point, so the typed error lives here rather than only in
    /// the simulator's whole-circuit pre-pass.
    fn check_operands(&self, gate: &GateInstruction) -> Result<(), SimError> {
        let one = std::slice::from_ref(gate);
        if let Some(qubit) = polypus_circuit::qubit_index_violation(one, self.n) {
            return Err(SimError::QubitIndexOutOfRange {
                qubit,
                num_qubits: self.n,
            });
        }
        if let Some(qubit) = polypus_circuit::repeated_qubit_violation(one) {
            return Err(SimError::RepeatedQubit { qubit });
        }
        Ok(())
    }

    /// Apply one circuit instruction in place.
    ///
    /// `Barrier`, `Measure` and `MeasureAll` are no-ops for the state: this
    /// backend never collapses mid-circuit; measurement statistics are taken
    /// from the final state via [`sample`](Self::sample).
    ///
    /// # Errors
    ///
    /// [`SimError::QubitIndexOutOfRange`] / [`SimError::RepeatedQubit`] if an
    /// operand is outside the register or a gate names a qubit twice,
    /// [`SimError::UnboundParameter`] / [`SimError::UnboundExpression`] if an
    /// angle is still a free parameter or an expression of them, or
    /// [`SimError::NonFiniteAmplitude`] if an angle is `NaN`/infinity.
    pub fn apply(&mut self, gate: &GateInstruction) -> Result<(), SimError> {
        use GateInstruction as G;
        self.check_operands(gate)?;
        match gate {
            G::H(_)
            | G::X(_)
            | G::Y(_)
            | G::Z(_)
            | G::S(_)
            | G::T(_)
            | G::Sdg(_)
            | G::Tdg(_)
            | G::Sx(_)
            | G::Sxdg(_) => self.apply_fixed_1q(gate),
            G::Rx { .. }
            | G::Ry { .. }
            | G::Rz { .. }
            | G::U { .. }
            | G::U0 { .. }
            | G::P { .. }
            | G::U1 { .. }
            | G::U2 { .. }
            | G::UGate { .. } => self.apply_rotation_1q(gate),
            G::Cx(..) | G::Cz(..) | G::Swap(..) | G::Rzz { .. } | G::Rxx { .. } | G::Cp { .. } => {
                self.apply_2q(gate)
            }
            G::Cy(..)
            | G::Ch(..)
            | G::Csx(..)
            | G::Crx { .. }
            | G::Cry { .. }
            | G::Crz { .. }
            | G::Cu1 { .. }
            | G::Cu3 { .. }
            | G::Cu { .. } => self.apply_controlled(gate),
            G::Ccx(..) | G::Cswap(..) | G::C3x(..) | G::C3sqrtx(..) | G::C4x(..) => {
                self.apply_multi_controlled(gate)
            }
            // `rccx` and `rc3x` carry relative phases (they are not
            // multi-controlled X), so they have no kernel of their own: each
            // is lowered here — the simulator's lowering boundary — to its
            // exact qelib1.inc definition (`GateInstruction::lowering`, exact
            // including the global phase), every part applied in turn. The
            // circuit itself, and its OpenQASM export, keep the gate. A run of
            // the simulator lowers each once (see
            // `StatevectorSimulator::run_cancellable` and the dynamic engine);
            // this arm serves a single `apply`, and a gate a dynamic run kept
            // past its expansion cap.
            G::Rccx(..) | G::Rc3x(..) => {
                #[cfg(test)]
                crate::simulator::counters::count_expansion();
                for part in gate.lowering().into_iter().flatten() {
                    self.apply(&part)?;
                }
                Ok(())
            }
            // A call of a gate declared in the source program: expanded here —
            // the simulator's lowering boundary — into built-in instructions,
            // each applied like any other. The call's own angles are resolved
            // first, so an unbound or non-finite one fails exactly as it would
            // on a built-in gate. A run of the simulator expands each call
            // once (see `StatevectorSimulator::run_cancellable` and the
            // dynamic engine); this arm serves a single `apply`, a call the
            // run could not expand, and one a dynamic run kept past its
            // expansion cap.
            G::Custom(call) => {
                for p in call.params() {
                    angle(p)?;
                }
                #[cfg(test)]
                crate::simulator::counters::count_expansion();
                let expanded = call.expand(&[]).map_err(|_| SimError::NonFiniteAmplitude)?;
                for g in &expanded {
                    self.apply(g)?;
                }
                Ok(())
            }
            // The identity leaves the state unchanged (the qubit index was
            // still range-checked above, like every operand).
            G::Id(_) => Ok(()),
            G::Barrier(_) | G::Measure { .. } | G::MeasureAll => Ok(()),
            // A single statevector cannot carry a reset or a classical
            // condition: never a no-op.
            G::Reset(_) | G::IfBit { .. } => Err(unsupported(gate)),
            // `GateInstruction` is `#[non_exhaustive]`; `every_instruction_is_
            // supported` in `tests/gate_matrices.rs` flags a gate missing here.
            other => Err(unsupported(other)),
        }
    }

    /// [`apply`](Self::apply) for the single-qubit gates without an angle:
    /// the dense ones on the 2×2 kernel, the phase ones on the diagonal one.
    /// Only ever called by [`apply`](Self::apply) on a gate of this family;
    /// any other, a dispatch bug in `apply`, is still the typed
    /// [`SimError::UnsupportedInstruction`] rather than a panic, since
    /// `polypus.statevector` reaches this path (`docs/ENGINEERING.md` §9).
    fn apply_fixed_1q(&mut self, gate: &GateInstruction) -> Result<(), SimError> {
        use GateInstruction as G;
        let par = self.use_parallel();
        let n = self.n;
        match gate {
            G::H(q) => kernels::apply_1q(&mut self.data, n, *q, &gates::h(), par),
            // A permutation: exchanged, not multiplied by its matrix.
            G::X(q) => kernels::apply_mcx(&mut self.data, n, &[], *q, par),
            G::Y(q) => kernels::apply_1q(&mut self.data, n, *q, &gates::y(), par),
            G::Sx(q) => kernels::apply_1q(&mut self.data, n, *q, &gates::sx(), par),
            G::Sxdg(q) => kernels::apply_1q(&mut self.data, n, *q, &gates::sxdg(), par),
            G::Z(q) => {
                let (d0, d1) = gates::z();
                kernels::apply_diagonal_1q(&mut self.data, *q, d0, d1, par);
            }
            G::S(q) => {
                let (d0, d1) = gates::s();
                kernels::apply_diagonal_1q(&mut self.data, *q, d0, d1, par);
            }
            G::T(q) => {
                let (d0, d1) = gates::t();
                kernels::apply_diagonal_1q(&mut self.data, *q, d0, d1, par);
            }
            G::Sdg(q) => {
                let (d0, d1) = gates::sdg();
                kernels::apply_diagonal_1q(&mut self.data, *q, d0, d1, par);
            }
            G::Tdg(q) => {
                let (d0, d1) = gates::tdg();
                kernels::apply_diagonal_1q(&mut self.data, *q, d0, d1, par);
            }
            other => return Err(unsupported(other)),
        }
        Ok(())
    }

    /// [`apply`](Self::apply) for the single-qubit gates with angles: `rz` on
    /// the diagonal kernel, every other on the 2×2 one with its exact matrix.
    /// `p`/`u1` take the dense path (not the diagonal one) so the diagonal
    /// arms stay exactly what `diagonal_op` classifies for run fusion.
    /// Only ever called by [`apply`](Self::apply) on a gate of this family;
    /// any other, a dispatch bug in `apply`, is still the typed
    /// [`SimError::UnsupportedInstruction`] rather than a panic, since
    /// `polypus.statevector` reaches this path (`docs/ENGINEERING.md` §9).
    fn apply_rotation_1q(&mut self, gate: &GateInstruction) -> Result<(), SimError> {
        use GateInstruction as G;
        let par = self.use_parallel();
        let n = self.n;
        let (qubit, m) = match gate {
            G::Rx { qubit, theta } => (qubit, gates::rx(angle(theta)?)),
            G::Ry { qubit, theta } => (qubit, gates::ry(angle(theta)?)),
            G::Rz { qubit, theta } => {
                let (d0, d1) = gates::rz(angle(theta)?);
                kernels::apply_diagonal_1q(&mut self.data, *qubit, d0, d1, par);
                return Ok(());
            }
            G::U {
                qubit,
                theta,
                phi,
                lam,
            }
            | G::UGate {
                qubit,
                theta,
                phi,
                lam,
            } => (qubit, gates::u(angle(theta)?, angle(phi)?, angle(lam)?)),
            // `u0(γ)` is the identity; its argument is still validated.
            G::U0 { gamma, .. } => {
                angle(gamma)?;
                return Ok(());
            }
            G::P { qubit, lam } | G::U1 { qubit, lam } => {
                (qubit, gates::diag_matrix(gates::phase(angle(lam)?)))
            }
            G::U2 { qubit, phi, lam } => (
                qubit,
                gates::u(std::f64::consts::FRAC_PI_2, angle(phi)?, angle(lam)?),
            ),
            other => return Err(unsupported(other)),
        };
        kernels::apply_1q(&mut self.data, n, *qubit, &m, par);
        Ok(())
    }

    /// [`apply`](Self::apply) for `cx`, `swap` (permutations, exchanged by the
    /// multi-controlled walk), `rxx` (dense) and `cz`, `rzz`, `cp` (diagonal).
    /// Only ever called by [`apply`](Self::apply) on a gate of this family;
    /// any other, a dispatch bug in `apply`, is still the typed
    /// [`SimError::UnsupportedInstruction`] rather than a panic, since
    /// `polypus.statevector` reaches this path (`docs/ENGINEERING.md` §9).
    fn apply_2q(&mut self, gate: &GateInstruction) -> Result<(), SimError> {
        use GateInstruction as G;
        let par = self.use_parallel();
        let n = self.n;
        match gate {
            G::Cx(c, t) => kernels::apply_mcx(&mut self.data, n, &[*c], *t, par),
            G::Cz(c, t) => {
                kernels::apply_diagonal_2q(&mut self.data, *c, *t, gates::cz_diag(), par);
            }
            G::Swap(q0, q1) => kernels::apply_mc_swap(&mut self.data, n, &[], *q0, *q1, par),
            G::Rzz { q0, q1, theta } => {
                let diag = gates::rzz_diag(angle(theta)?);
                kernels::apply_diagonal_2q(&mut self.data, *q0, *q1, diag, par);
            }
            G::Rxx { q0, q1, theta } => {
                let m = gates::rxx(angle(theta)?);
                kernels::apply_2q(&mut self.data, n, *q0, *q1, &m, par);
            }
            G::Cp { q0, q1, theta } => {
                let diag = gates::cp_diag(angle(theta)?);
                kernels::apply_diagonal_2q(&mut self.data, *q0, *q1, diag, par);
            }
            other => return Err(unsupported(other)),
        }
        Ok(())
    }

    /// [`apply`](Self::apply) for the controlled single-qubit gates: the
    /// target's exact 2×2 on the controlled kernel (for `cu`, including its
    /// phase γ).
    /// Only ever called by [`apply`](Self::apply) on a gate of this family;
    /// any other, a dispatch bug in `apply`, is still the typed
    /// [`SimError::UnsupportedInstruction`] rather than a panic, since
    /// `polypus.statevector` reaches this path (`docs/ENGINEERING.md` §9).
    fn apply_controlled(&mut self, gate: &GateInstruction) -> Result<(), SimError> {
        use GateInstruction as G;
        let par = self.use_parallel();
        let n = self.n;
        let (control, target, m) = match gate {
            G::Cy(c, t) => (c, t, gates::y()),
            G::Ch(c, t) => (c, t, gates::h()),
            G::Csx(c, t) => (c, t, gates::sx()),
            G::Crx {
                control,
                target,
                theta,
            } => (control, target, gates::rx(angle(theta)?)),
            G::Cry {
                control,
                target,
                theta,
            } => (control, target, gates::ry(angle(theta)?)),
            G::Crz {
                control,
                target,
                theta,
            } => (
                control,
                target,
                gates::diag_matrix(gates::rz(angle(theta)?)),
            ),
            // The same operator as `Cp`. It takes the controlled path rather
            // than `Cp`'s diagonal one so that the diagonal arms stay exactly
            // the ones `diagonal_op` classifies for run fusion.
            G::Cu1 { q0, q1, theta } => (q0, q1, gates::diag_matrix(gates::phase(angle(theta)?))),
            G::Cu3 {
                control,
                target,
                theta,
                phi,
                lam,
            } => (
                control,
                target,
                gates::u(angle(theta)?, angle(phi)?, angle(lam)?),
            ),
            G::Cu {
                control,
                target,
                theta,
                phi,
                lam,
                gamma,
            } => {
                let u = gates::u(angle(theta)?, angle(phi)?, angle(lam)?);
                let phase = C64::from_polar(1.0, angle(gamma)?);
                (control, target, u.map(|row| row.map(|entry| entry * phase)))
            }
            other => return Err(unsupported(other)),
        };
        kernels::apply_controlled_1q(&mut self.data, n, *control, *target, &m, par);
        Ok(())
    }

    /// [`apply`](Self::apply) for the composite gates with a kernel of their
    /// own (#425), all on the multi-controlled walk: `ccx`, `c3x` and `c4x`
    /// exchange the target pairs with every control set, `cswap` exchanges
    /// its two targets under its control, and `c3sqrtx` applies `√X` to the
    /// target pairs with its three controls set. Each is its `qelib1.inc`
    /// definition (`GateInstruction::lowering`) up to rounding, global phase
    /// included: those definitions are exactly these operators, which the
    /// walk applies without going through their `h`/`t`/`u` parts.
    /// Only ever called by [`apply`](Self::apply) on a gate of this family;
    /// any other, a dispatch bug in `apply`, is still the typed
    /// [`SimError::UnsupportedInstruction`] rather than a panic, since
    /// `polypus.statevector` reaches this path (`docs/ENGINEERING.md` §9).
    fn apply_multi_controlled(&mut self, gate: &GateInstruction) -> Result<(), SimError> {
        use GateInstruction as G;
        let par = self.use_parallel();
        let n = self.n;
        let data = &mut self.data;
        match *gate {
            G::Ccx(a, b, t) => kernels::apply_mcx(data, n, &[a, b], t, par),
            G::C3x(a, b, c, t) => kernels::apply_mcx(data, n, &[a, b, c], t, par),
            G::C4x(a, b, c, d, t) => kernels::apply_mcx(data, n, &[a, b, c, d], t, par),
            // `cswap a,b,c` swaps `b` and `c` when `a` is set.
            G::Cswap(a, b, c) => kernels::apply_mc_swap(data, n, &[a], b, c, par),
            G::C3sqrtx(a, b, c, t) => {
                kernels::apply_mc_1q(data, n, &[a, b, c], t, &gates::sx(), par)
            }
            _ => return Err(unsupported(gate)),
        }
        Ok(())
    }

    /// Append to `out` the instructions that undo `gate` on this register, in
    /// the order they are applied: the step back that adjoint differentiation
    /// takes through the circuit
    /// ([`StatevectorSimulator::adjoint_gradient`](crate::StatevectorSimulator::adjoint_gradient)),
    /// which applies them with [`apply`](Self::apply), so the kernels and the
    /// errors are exactly its.
    ///
    /// The inverses are `polypus-circuit`'s own table,
    /// [`GateInstruction::push_inverse`] (the one `ConcreteCircuit::inverse`
    /// builds on), so the adjoint and the quantum kernel's uncompute undo every
    /// instruction alike. What only a simulator undoes is handled here:
    /// `Barrier`, `Measure` and `MeasureAll`, no-ops for the state as in
    /// `apply`, are kept as they are, and a call of a declared gate is undone
    /// through its expansion, from its last instruction to its first. A gate the
    /// table does not know is [`SimError::UnsupportedInstruction`].
    ///
    /// # Errors
    ///
    /// The same as [`apply`](Self::apply) on the same instruction: an operand
    /// outside the register or named twice first, then an angle that is still
    /// a free parameter or an expression. A non-finite angle stays non-finite in
    /// the inverse, which `apply` then rejects as it rejects the gate. On an
    /// error, `out` may already hold part of the inverse; discard it.
    pub(crate) fn push_inverse(
        &self,
        gate: &GateInstruction,
        out: &mut Vec<GateInstruction>,
    ) -> Result<(), SimError> {
        use GateInstruction as G;
        self.check_operands(gate)?;
        match gate {
            G::Barrier(_) | G::Measure { .. } | G::MeasureAll => {
                out.push(gate.clone());
                Ok(())
            }
            // As in `apply`: the call's own angles first, then its expansion,
            // here undone from the last instruction to the first.
            G::Custom(call) => {
                for p in call.params() {
                    angle(p)?;
                }
                let expanded = call.expand(&[]).map_err(|_| SimError::NonFiniteAmplitude)?;
                for g in expanded.iter().rev() {
                    self.push_inverse(g, out)?;
                }
                Ok(())
            }
            _ => gate.push_inverse(0, out).map_err(|e| match e {
                CircuitError::ParamIndexOutOfBounds { index, .. } => {
                    SimError::UnboundParameter { index }
                }
                CircuitError::UnknownExpression => SimError::UnboundExpression,
                _ => SimError::UnsupportedInstruction {
                    instruction: format!("{gate:?}"),
                },
            }),
        }
    }

    /// Apply the inverse `U†` of one circuit instruction in place: the
    /// instructions [`push_inverse`](Self::push_inverse) gives, in order. For
    /// the tests; the adjoint builds each inverse once and applies it to both
    /// of its states.
    ///
    /// # Errors
    ///
    /// The same as [`apply`](Self::apply) on the same instruction; the state is
    /// untouched when the instruction itself is invalid.
    #[cfg(test)]
    pub(crate) fn apply_inverse(&mut self, gate: &GateInstruction) -> Result<(), SimError> {
        let mut inverse = Vec::new();
        self.push_inverse(gate, &mut inverse)?;
        inverse.iter().try_for_each(|part| self.apply(part))
    }

    /// Apply a run of consecutive diagonal operators in roughly one main-memory
    /// traversal of the amplitude buffer, instead of one per operator.
    ///
    /// Diagonal operators commute regardless of which qubits they touch, so a run
    /// of them is one combined diagonal whose per-index phase is the product of
    /// the individual phases; [`kernels::apply_diagonal_run`] applies that product
    /// tile by tile, carrying each cache tile through every op so the buffer is
    /// read and written through main memory about once for the whole run. The
    /// result is numerically what calling [`apply`](Self::apply) on each member of
    /// the run in turn gives, to rounding (the same per-amplitude multiplies,
    /// regrouped); the win is the saved memory traffic on a deep diagonal stretch.
    ///
    /// `ops` are the descriptors built from the run by [`diagonal_op`], where the
    /// run's angle validation has already happened — so this method itself is
    /// infallible and never partially applies. Its caller,
    /// [`StatevectorSimulator::run_cancellable`](crate::StatevectorSimulator),
    /// builds them (propagating any [`SimError`] before calling this) and takes a
    /// length-1 fast path through [`apply`](Self::apply), so an isolated diagonal
    /// gate never pays for a `Vec` or the per-index run loop.
    pub(crate) fn apply_diagonal_ops(&mut self, ops: &[kernels::DiagonalOp]) {
        let par = self.use_parallel();
        kernels::apply_diagonal_run(&mut self.data, ops, par);
    }

    /// Apply a component of two or more dense one-qubit gates, all on `qubit`, as
    /// a single composed 2×2 matrix in one buffer pass instead of one pass each.
    ///
    /// The gates are composed **in circuit order** — unlike a diagonal run they do
    /// not commute in general, so the order is load-bearing — and every angle is
    /// resolved (surfacing the same [`SimError`] [`apply`](Self::apply) would)
    /// *before* any amplitude is written, so an invalid angle fails the whole
    /// component untouched, matching [`diagonal_op`]'s pre-write validation.
    ///
    /// The single-gate case never reaches here: its caller,
    /// [`StatevectorSimulator::run_cancellable`](crate::StatevectorSimulator),
    /// dispatches a lone gate straight through [`apply`](Self::apply) so a
    /// component that never merged pays no composition overhead. `indices`
    /// (already in circuit order — sorting is the caller's job) therefore
    /// always holds at least two entries into `gates`.
    ///
    /// Takes `indices` + `gates` rather than a pre-built `&[&GateInstruction]`
    /// so the caller never has to materialize one just to hand the members
    /// over.
    pub(crate) fn apply_composed_1q(
        &mut self,
        qubit: usize,
        indices: &[usize],
        gates: &[GateInstruction],
    ) -> Result<(), SimError> {
        let (&first, rest) = indices
            .split_first()
            .expect("a composed component holds at least two gates");
        let mut combined = dense_matrix_1q(&gates[first])?;
        for &idx in rest {
            combined = matmul2(&dense_matrix_1q(&gates[idx])?, &combined);
        }
        let par = self.use_parallel();
        kernels::apply_1q(&mut self.data, self.n, qubit, &combined, par);
        Ok(())
    }

    /// Apply a component of two or more dense gates on exactly the two qubits
    /// `(qa, qb)` (`qa < qb`) as a single composed 4×4 matrix in one buffer pass.
    ///
    /// Each member is lifted into the joint two-qubit space (a one-qubit gate
    /// embeds as identity on the other qubit; `Cx`/`Swap`/`Rxx` are already
    /// two-qubit) and the lifts are composed in circuit order. Angle resolution
    /// and the "validate before any write" contract, and taking `indices` +
    /// `gates` rather than a pre-built `&[&GateInstruction]`, are exactly as
    /// for [`apply_composed_1q`](Self::apply_composed_1q).
    pub(crate) fn apply_composed_2q(
        &mut self,
        qa: usize,
        qb: usize,
        indices: &[usize],
        gates: &[GateInstruction],
    ) -> Result<(), SimError> {
        let (&first, rest) = indices
            .split_first()
            .expect("a composed component holds at least two gates");
        let mut combined = lifted_matrix_2q(&gates[first], qa)?;
        for &idx in rest {
            combined = matmul4(&lifted_matrix_2q(&gates[idx], qa)?, &combined);
        }
        let par = self.use_parallel();
        kernels::apply_2q(&mut self.data, self.n, qa, qb, &combined, par);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_refused_allocation_is_a_typed_error_not_an_abort() {
        // More amplitudes than any allocator can grant (the byte count exceeds
        // `isize::MAX`): `try_reserve_exact` fails without touching memory.
        let err = zeroed_amplitudes(62, usize::MAX / 2).unwrap_err();
        assert_eq!(
            err,
            SimError::AllocationFailed {
                num_qubits: 62,
                bytes: u64::MAX,
            }
        );
        assert!(err.to_string().contains("62 qubits"), "{err}");
        assert!(err.to_string().contains("refused the memory"), "{err}");
    }

    #[test]
    fn a_fallible_allocation_starts_in_the_zero_state() {
        let sv = Statevector::new(3).unwrap();
        assert_eq!(sv.dim(), 8);
        assert_eq!(sv.amplitudes()[0], C64::new(1.0, 0.0));
        assert!(sv.amplitudes()[1..]
            .iter()
            .all(|a| *a == C64::new(0.0, 0.0)));
        let copy = sv.try_clone().unwrap();
        assert_eq!(copy, sv);
    }

    /// `into_amplitudes` must hand out exactly the buffer `amplitudes` borrows —
    /// it is the copy-free alternative to `amplitudes().to_vec()`, not a
    /// different read-out.
    #[test]
    fn into_amplitudes_matches_the_borrowed_view() {
        let mut sv = Statevector::new(2).expect("2 qubits is well below MAX_QUBITS");
        sv.apply(&GateInstruction::H(0))
            .expect("H is unconditional");
        sv.apply(&GateInstruction::Cx(0, 1))
            .expect("Cx is unconditional");

        let borrowed = sv.amplitudes().to_vec();
        let owned = sv.into_amplitudes();
        assert_eq!(owned, borrowed);
    }

    /// One instruction of every kind (`GateInstruction::KINDS`), on 5 qubits,
    /// with fixed angles: the vocabulary list of `every_instruction_is_supported`
    /// in `tests/gate_matrices.rs`, including a call of a declared gate.
    fn one_of_every_kind() -> Vec<GateInstruction> {
        let declared = polypus_circuit::ParameterizedCircuit::from_qasm2(
            "OPENQASM 2.0;\ninclude \"qelib1.inc\";\n\
             gate g(t) a,b,c { rz(t) a; cx a,b; sx b; rccx a,b,c; }\nqreg q[3];\ng(0.3) q[1],q[0],q[2];\n",
        )
        .expect("a valid declared gate")
        .gates()[0]
            .clone();
        polypus_circuit::ParameterizedCircuit::new(5)
            .h(0)
            .x(1)
            .y(2)
            .z(0)
            .s(1)
            .t(2)
            .sdg(0)
            .tdg(1)
            .id(2)
            .rx(0, 0.25)
            .ry(1, 0.5)
            .rz(2, -1.5)
            .u(0, 0.1, 0.2, 0.3)
            .cx(0, 1)
            .cz(1, 2)
            .swap(0, 2)
            .rzz(0, 2, 0.4)
            .rxx(1, 2, 2.0)
            .cp(0, 1, 0.75)
            .sx(1)
            .sxdg(2)
            .cy(2, 0)
            .ch(1, 2)
            .csx(0, 2)
            .ccx(2, 0, 1)
            .cswap(1, 2, 0)
            .crx(1, 0, 0.6)
            .cry(2, 1, -0.6)
            .crz(0, 2, 1.1)
            .cu1(2, 1, 0.8)
            .cu3(1, 0, 0.2, -0.4, 0.9)
            .cu(0, 2, 0.3, 0.1, -0.1, 0.9)
            .u0(3, 0.7)
            .rccx(4, 0, 2)
            .rc3x(3, 1, 4, 0)
            .c3x(2, 4, 0, 3)
            .c3sqrtx(4, 3, 1, 2)
            .c4x(1, 4, 0, 3, 2)
            .p(4, 0.2)
            .u1(3, 0.45)
            .u2(2, -0.2, 0.6)
            .push(GateInstruction::UGate {
                qubit: 1,
                theta: GateParam::Fixed(0.1),
                phi: GateParam::Fixed(0.2),
                lam: GateParam::Fixed(-0.7),
            })
            .push(declared)
            .barrier()
            .measure(0, 0)
            .measure_all()
            .assign_parameters(&[])
            .expect("every angle is fixed")
            .gates()
            .to_vec()
    }

    /// A 5-qubit state with every amplitude distinct and non-zero, so a gate
    /// that is not undone exactly cannot hide in a zero or a symmetry.
    fn generic_state() -> Statevector {
        let mut sv = Statevector::new(5).expect("5 qubits is well below MAX_QUBITS");
        for (b, amp) in sv.data.iter_mut().enumerate() {
            *amp = C64::new(1.0 + b as f64, 0.5 - 0.3 * b as f64);
        }
        sv.normalize();
        sv
    }

    /// `apply_inverse` is the inverse of `apply` for every instruction kind:
    /// one after the other they leave a generic state where it was. The list
    /// must cover every kind, so a gate added to `polypus-circuit` fails here
    /// until the adjoint can step back through it (the wildcard arm of
    /// `push_inverse` would otherwise make it `UnsupportedInstruction` only
    /// at run time).
    #[test]
    fn apply_inverse_undoes_every_instruction_kind() {
        let mut seen = [false; GateInstruction::KINDS];
        // The dynamic kinds have no single-statevector meaning: both directions
        // are the typed error and leave the state alone, never a no-op.
        for gate in [
            GateInstruction::Reset(0),
            GateInstruction::IfBit {
                cbit: 0,
                gate: Box::new(GateInstruction::X(0)),
            },
        ] {
            seen[gate.kind_index()] = true;
            let start = generic_state();
            let mut sv = start.clone();
            assert!(matches!(
                sv.apply(&gate),
                Err(SimError::UnsupportedInstruction { .. })
            ));
            assert!(matches!(
                sv.apply_inverse(&gate),
                Err(SimError::UnsupportedInstruction { .. })
            ));
            assert_eq!(sv, start, "{gate:?} left the state alone");
        }
        for gate in one_of_every_kind() {
            seen[gate.kind_index()] = true;
            let start = generic_state();
            let mut sv = start.clone();
            sv.apply(&gate).expect("a valid instruction");
            sv.apply_inverse(&gate).expect("a valid instruction");
            for (b, (a, s)) in sv.data.iter().zip(&start.data).enumerate() {
                assert!((a - s).norm() < 1e-12, "{gate:?}: amplitude {b} {a} != {s}");
            }
            // And the other way round: U·U† is the identity too.
            let mut sv = start.clone();
            sv.apply_inverse(&gate).expect("a valid instruction");
            sv.apply(&gate).expect("a valid instruction");
            for (b, (a, s)) in sv.data.iter().zip(&start.data).enumerate() {
                assert!((a - s).norm() < 1e-12, "{gate:?}: amplitude {b} {a} != {s}");
            }
        }
        let missing: Vec<usize> = (0..GateInstruction::KINDS).filter(|&k| !seen[k]).collect();
        assert!(
            missing.is_empty(),
            "instruction kinds not exercised: {missing:?}"
        );
    }

    /// A gate sent to the wrong per-family function, a dispatch bug in `apply`,
    /// is the same typed error as an unknown gate and leaves the state alone:
    /// `polypus.statevector` reaches these functions, so a bug there must not
    /// become a panic across the FFI (`docs/ENGINEERING.md` §9).
    #[test]
    fn a_gate_routed_to_the_wrong_family_is_unsupported() {
        type Family = fn(&mut Statevector, &GateInstruction) -> Result<(), SimError>;
        let families: [(&str, Family); 4] = [
            ("apply_fixed_1q", Statevector::apply_fixed_1q),
            ("apply_rotation_1q", Statevector::apply_rotation_1q),
            ("apply_2q", Statevector::apply_2q),
            ("apply_controlled", Statevector::apply_controlled),
        ];
        // `Id` is handled in `apply` itself, by none of the four.
        let foreign = GateInstruction::Id(0);
        for (name, family) in families {
            let mut sv = Statevector::new(2).expect("2 qubits is well below MAX_QUBITS");
            let before = sv.clone();
            assert_eq!(
                family(&mut sv, &foreign),
                Err(SimError::UnsupportedInstruction {
                    instruction: "Id(0)".to_string()
                }),
                "{name}"
            );
            assert_eq!(sv, before, "{name} left the state alone");
        }
    }

    /// The inverse of a gate with an unresolved angle fails exactly as the gate
    /// itself does, and an operand outside the register is the typed error.
    #[test]
    fn apply_inverse_fails_like_apply() {
        let mut sv = Statevector::new(2).expect("2 qubits is well below MAX_QUBITS");
        let unbound = GateInstruction::Rx {
            qubit: 0,
            theta: GateParam::Param(3),
        };
        assert_eq!(sv.apply_inverse(&unbound), sv.apply(&unbound));
        assert_eq!(
            sv.apply_inverse(&unbound),
            Err(SimError::UnboundParameter { index: 3 })
        );
        let nan = GateInstruction::U2 {
            qubit: 1,
            phi: GateParam::Fixed(f64::NAN),
            lam: GateParam::Fixed(0.0),
        };
        assert_eq!(sv.apply_inverse(&nan), Err(SimError::NonFiniteAmplitude));
        assert_eq!(
            sv.apply_inverse(&GateInstruction::Csx(0, 4)),
            Err(SimError::QubitIndexOutOfRange {
                qubit: 4,
                num_qubits: 2
            })
        );
        assert_eq!(
            sv.apply_inverse(&GateInstruction::Rccx(0, 1, 7)),
            Err(SimError::QubitIndexOutOfRange {
                qubit: 7,
                num_qubits: 2
            })
        );
    }

    /// An inverse of several instructions (`csx`'s is `h`, `cp`, `h` on its
    /// target) is checked whole before any part is applied: a control outside
    /// the register fails with the state untouched, as `apply` leaves it.
    #[test]
    fn an_invalid_several_part_inverse_leaves_the_state_untouched() {
        let start = generic_state();
        let n = start.n;
        let mut sv = start.clone();
        assert_eq!(
            sv.apply_inverse(&GateInstruction::Csx(n, 0)),
            Err(SimError::QubitIndexOutOfRange {
                qubit: n,
                num_qubits: n
            })
        );
        assert_eq!(sv, start);
    }

    /// The classifier must accept exactly the nine instructions `apply`
    /// dispatches through a diagonal kernel, and reject everything else.
    #[test]
    fn is_diagonal_matches_the_diagonal_kernel_arms() {
        let diagonal = [
            GateInstruction::Z(0),
            GateInstruction::S(0),
            GateInstruction::T(0),
            GateInstruction::Sdg(0),
            GateInstruction::Tdg(0),
            GateInstruction::Rz {
                qubit: 0,
                theta: GateParam::Fixed(0.4),
            },
            GateInstruction::Cz(0, 1),
            GateInstruction::Rzz {
                q0: 0,
                q1: 1,
                theta: GateParam::Fixed(0.4),
            },
            GateInstruction::Cp {
                q0: 0,
                q1: 1,
                theta: GateParam::Fixed(0.4),
            },
        ];
        for gate in &diagonal {
            assert!(is_diagonal(gate), "{gate:?} should be diagonal");
        }

        let non_diagonal = [
            GateInstruction::H(0),
            GateInstruction::X(0),
            GateInstruction::Y(0),
            GateInstruction::Rx {
                qubit: 0,
                theta: GateParam::Fixed(0.4),
            },
            GateInstruction::Ry {
                qubit: 0,
                theta: GateParam::Fixed(0.4),
            },
            GateInstruction::Cx(0, 1),
            GateInstruction::Swap(0, 1),
            GateInstruction::Rxx {
                q0: 0,
                q1: 1,
                theta: GateParam::Fixed(0.4),
            },
            GateInstruction::U {
                qubit: 0,
                theta: GateParam::Fixed(0.4),
                phi: GateParam::Fixed(0.4),
                lam: GateParam::Fixed(0.4),
            },
            // A no-op: takes the single-gate path, never joins a fused run.
            GateInstruction::Id(0),
            GateInstruction::Barrier(vec![]),
            GateInstruction::Measure { qubit: 0, cbit: 0 },
            GateInstruction::MeasureAll,
        ];
        for gate in &non_diagonal {
            assert!(!is_diagonal(gate), "{gate:?} should not be diagonal");
        }
    }

    /// A diagonal gate with an unresolved angle is still diagonal (belongs to a
    /// run), but building its descriptor surfaces the same error `apply` would —
    /// this is where a run's angle validation lives, before any buffer write.
    #[test]
    fn diagonal_op_propagates_angle_errors() {
        let unbound = GateInstruction::Rz {
            qubit: 0,
            theta: GateParam::Param(2),
        };
        assert!(is_diagonal(&unbound));
        assert_eq!(
            diagonal_op(&unbound),
            Some(Err(SimError::UnboundParameter { index: 2 }))
        );

        let nan = GateInstruction::Cp {
            q0: 0,
            q1: 1,
            theta: GateParam::Fixed(f64::NAN),
        };
        assert!(is_diagonal(&nan));
        assert_eq!(diagonal_op(&nan), Some(Err(SimError::NonFiniteAmplitude)));

        // A non-diagonal gate is not classified as part of a run at all.
        assert!(diagonal_op(&GateInstruction::H(0)).is_none());
    }

    /// Fusing a run through `apply_diagonal_ops` must land on exactly the state
    /// that applying each member singly through `apply` does.
    #[test]
    fn apply_diagonal_ops_matches_gate_by_gate_apply() {
        let run = [
            GateInstruction::Rz {
                qubit: 1,
                theta: GateParam::Fixed(0.3),
            },
            GateInstruction::Cz(1, 3),
            GateInstruction::Rzz {
                q0: 0,
                q1: 2,
                theta: GateParam::Fixed(0.9),
            },
            GateInstruction::T(3),
            GateInstruction::Cp {
                q0: 2,
                q1: 3,
                theta: GateParam::Fixed(1.3),
            },
        ];

        // A non-trivial starting state, so diagonal phases actually matter.
        let mut base = Statevector::new(4).expect("4 qubits is well below MAX_QUBITS");
        for q in 0..4 {
            base.apply(&GateInstruction::H(q))
                .expect("H is unconditional");
        }

        let mut sequential = base.clone();
        for gate in &run {
            sequential.apply(gate).expect("run members are all valid");
        }

        let ops: Vec<_> = run
            .iter()
            .map(|g| {
                diagonal_op(g)
                    .expect("run member is diagonal")
                    .expect("run member has a valid angle")
            })
            .collect();
        let mut fused = base;
        fused.apply_diagonal_ops(&ops);

        for (i, (a, b)) in sequential
            .amplitudes()
            .iter()
            .zip(fused.amplitudes().iter())
            .enumerate()
        {
            assert!(
                (a - b).norm() < 1e-12,
                "amplitude {i} differs: sequential {a} vs fused {b}"
            );
        }
    }
}

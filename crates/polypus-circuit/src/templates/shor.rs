//! The order-finding circuit of Shor's algorithm, after Beauregard's
//! "Circuit for Shor's algorithm using 2n+3 qubits" (2003). The textbook
//! version keeps the counting register whole, so it runs on any backend
//! without mid-circuit measurement; the semiclassical version recycles one
//! counting qubit with measurements and classically conditioned gates.

use std::f64::consts::PI;

use super::arithmetic::{
    bit_length, emit_controlled_multiplication, gcd, mod_inverse, multiplier_gate_count,
};
use super::emit::{emit_qft, push_ops, Op};
use crate::{CircuitError, GateInstruction, ParameterizedCircuit};

/// Most bits of the modulus [`shor_order_finding`] and
/// [`shor_order_finding_semiclassical`] take. With the default `2n` counting
/// qubits or rounds, a 24-bit modulus builds 3,716,641 textbook instructions
/// and 3,716,712 semiclassical ones, within the 4,000,000 instructions the
/// OpenQASM importers read back; a 25-bit one would build 4,322,801 and
/// 4,322,875.
pub const MAX_SHOR_MODULUS_BITS: usize = 24;

const TEMPLATE: &str = "shor_order_finding";
const SEMICLASSICAL_TEMPLATE: &str = "shor_order_finding_semiclassical";

/// The quantum part of Shor's algorithm: estimate the order `r` of `a` modulo
/// `modulus`, the smallest `r > 0` with `a^r ≡ 1 (mod modulus)`.
///
/// With `n` the bit length of `modulus` and `t` counting qubits (`2n` by
/// default), the qubits are the counting register `0..t`, the work register
/// `x` on `t..t + n`, the accumulator `b` on `t + n..t + 2n + 1` and an
/// ancilla on `t + 2n + 1`: `t + 2n + 2` qubits in all. The circuit sets `x`
/// to `1`, puts the counting register in uniform superposition, multiplies
/// `x` by `a^(2^k) mod modulus` controlled by counting qubit `k` (Beauregard's
/// in-place multiplication), and ends with the inverse QFT, swaps included, of
/// the counting register. Read as an integer, least-significant bit on qubit
/// 0, the counting register then concentrates on the values closest to
/// `s · 2^t / r` for `s = 0..r`; `b` and the ancilla end at `0`.
///
/// The circuit uses only `h`, `x`, `p`, `cp`, `cx`, `swap` and `cswap`, with
/// fixed angles, and has no free parameters and no measurements: measure the
/// counting register before running it on a backend. It has
/// `1 + t + t · c + t(t + 1)/2 + ⌊t/2⌋` gates, where
/// `c = 2(m(m + 1) + n(2m² + 13m + 10)) + n` and `m = n + 1`; at the largest
/// modulus, [`MAX_SHOR_MODULUS_BITS`] bits, that is 3,716,641 gates on 98
/// qubits. With the default counting register,
/// [`to_qasm3`](ParameterizedCircuit::to_qasm3) exports moduli of up to 16
/// bits; from 17 bits on it returns [`CircuitError::ExportLimit`], as the
/// program text would pass the 32 MiB the importer reads.
///
/// ```
/// use polypus_circuit::templates::shor_order_finding;
///
/// let qc = shor_order_finding(7, 15, None).unwrap();
/// assert_eq!(qc.num_qubits(), 18); // 8 counting qubits, x, b and the ancilla
/// let qc = qc.measure(0, 0).measure(1, 1).measure(2, 2);
/// ```
///
/// # Errors
///
/// [`CircuitError::InvalidTemplateArgument`], checked in this order: a
/// `modulus` below 3 or of more than [`MAX_SHOR_MODULUS_BITS`] bits; an `a`
/// outside `1..modulus`, or one that shares a factor with `modulus` (that
/// factor already divides it); `counting_qubits` outside `1..=2n`.
pub fn shor_order_finding(
    a: u64,
    modulus: u64,
    counting_qubits: Option<usize>,
) -> Result<ParameterizedCircuit, CircuitError> {
    let Checked { n, a_inverse, t } =
        check_arguments(TEMPLATE, a, modulus, "counting_qubits", counting_qubits)?;

    let x: Vec<usize> = (t..t + n).collect();
    let b: Vec<usize> = (t + n..t + 2 * n + 1).collect();
    let anc = t + 2 * n + 1;
    let counting: Vec<usize> = (0..t).collect();
    let mut qc = ParameterizedCircuit::new(t + 2 * n + 2);
    qc.gates.reserve_exact(shor_gate_count(n, t));

    // One buffer, emptied and refilled for each block: every gate is written
    // once, and memory peaks at the circuit plus one multiplication.
    let multiplication_len = 2 * multiplier_gate_count(n) + n;
    let mut ops = Vec::with_capacity(multiplication_len.max(t * (t + 1) / 2 + t / 2));
    ops.push(Op::X(x[0]));
    ops.extend(counting.iter().map(|&k| Op::H(k)));
    push_ops(&mut qc, &ops)?;
    let (mut power, mut inverse_power) = (a, a_inverse);
    for k in 0..t {
        ops.clear();
        emit_controlled_multiplication(&mut ops, k, &x, &b, anc, power, inverse_power, modulus);
        push_ops(&mut qc, &ops)?;
        power = square_mod(power, modulus);
        inverse_power = square_mod(inverse_power, modulus);
    }
    ops.clear();
    emit_qft(&mut ops, &counting, true, true);
    push_ops(&mut qc, &ops)?;
    Ok(qc)
}

/// The order-finding circuit of [`shor_order_finding`] with a semiclassical
/// inverse QFT (Griffiths and Niu, 1996): one counting qubit, measured and
/// recycled once per round, instead of a counting register.
///
/// With `n` the bit length of `modulus` and `t` rounds (`2n` by default),
/// the qubits are the counting qubit `0`, the work register `x` on `1..n + 1`,
/// the accumulator `b` on `n + 1..2n + 2` and an ancilla on `2n + 2`: `2n + 3`
/// qubits for any `t`. The circuit sets `x` to `1`, then round `j` (`0..t`)
/// applies `h(0)`; the multiplication of `x` by `a^(2^(t-1-j)) mod modulus`
/// controlled by qubit 0; `IfBit(k, p(0, -π/2^(j-k)))` for every earlier
/// round `k`; `h(0)`; `measure(0 -> j)`; and, but for the last round,
/// `IfBit(j, x(0))`, which returns qubit 0 to `|0⟩`.
///
/// Bit order: round `j` writes bit `y_j` of the phase estimate
/// `y = Σ y_j 2^j` to classical bit `j`, least-significant bit first, so a
/// counts key read as an integer is `y`, with the distribution of the
/// textbook counting register measured qubit `k` into bit `k`.
///
/// The circuit is dynamic (see [`ParameterizedCircuit::is_dynamic`]) from two
/// rounds on, and has no free parameters. It has `t` multiplications, `t`
/// measurements and `t(t - 1)/2 + t - 1` conditionals:
/// `1 + t · c + 3t + t(t - 1)/2 + t - 1` instructions, with `c` the gates of
/// one multiplication as in [`shor_order_finding`]. At the largest modulus, [`MAX_SHOR_MODULUS_BITS`]
/// bits, that is 3,716,712 instructions, 1,175 of them conditionals, on 51
/// qubits.
///
/// ```
/// use polypus_circuit::templates::shor_order_finding_semiclassical;
///
/// let qc = shor_order_finding_semiclassical(7, 15, None).unwrap();
/// assert_eq!((qc.num_qubits(), qc.num_clbits()), (11, 8));
/// assert!(qc.is_dynamic());
/// ```
///
/// # Errors
///
/// Those of [`shor_order_finding`], in the same order, with `rounds` in place
/// of `counting_qubits`.
pub fn shor_order_finding_semiclassical(
    a: u64,
    modulus: u64,
    rounds: Option<usize>,
) -> Result<ParameterizedCircuit, CircuitError> {
    let Checked { n, a_inverse, t } =
        check_arguments(SEMICLASSICAL_TEMPLATE, a, modulus, "rounds", rounds)?;

    let x: Vec<usize> = (1..n + 1).collect();
    let b: Vec<usize> = (n + 1..2 * n + 2).collect();
    let anc = 2 * n + 2;
    let mut qc = ParameterizedCircuit::new(2 * n + 3);
    qc.gates
        .reserve_exact(semiclassical_instruction_count(n, t));

    // a^(2^k) and its inverse for k = 0..t, used from the highest power down.
    let mut powers = Vec::with_capacity(t);
    let (mut power, mut inverse_power) = (a, a_inverse);
    for _ in 0..t {
        powers.push((power, inverse_power));
        power = square_mod(power, modulus);
        inverse_power = square_mod(inverse_power, modulus);
    }

    let mut ops = Vec::with_capacity(2 * multiplier_gate_count(n) + n);
    qc.try_push(GateInstruction::X(x[0]))?;
    for (j, &(power, inverse_power)) in powers.iter().rev().enumerate() {
        qc.try_push(GateInstruction::H(0))?;
        ops.clear();
        emit_controlled_multiplication(&mut ops, 0, &x, &b, anc, power, inverse_power, modulus);
        push_ops(&mut qc, &ops)?;
        for k in 0..j {
            let correction = Op::P(0, -PI / 2f64.powi((j - k) as i32)).to_gate();
            qc.try_push(GateInstruction::IfBit {
                cbit: k,
                gate: Box::new(correction),
            })?;
        }
        qc.try_push(GateInstruction::H(0))?;
        qc.try_push(GateInstruction::Measure { qubit: 0, cbit: j })?;
        if j + 1 < t {
            qc.try_push(GateInstruction::IfBit {
                cbit: j,
                gate: Box::new(GateInstruction::X(0)),
            })?;
        }
    }
    Ok(qc)
}

/// The checked arguments of both order-finding templates.
struct Checked {
    /// Bits of the modulus.
    n: usize,
    /// `a⁻¹ mod modulus`.
    a_inverse: u64,
    /// Counting qubits or rounds.
    t: usize,
}

/// Validate the arguments the two templates share; `counting` names the
/// argument `t` comes from.
fn check_arguments(
    template: &'static str,
    a: u64,
    modulus: u64,
    counting: &'static str,
    t: Option<usize>,
) -> Result<Checked, CircuitError> {
    let invalid = |argument, reason: String| {
        Err(CircuitError::invalid_template_argument(
            template, argument, reason,
        ))
    };
    if modulus < 3 {
        return invalid("modulus", format!("must be at least 3, got {modulus}"));
    }
    let n = bit_length(modulus);
    if n > MAX_SHOR_MODULUS_BITS {
        return invalid(
            "modulus",
            format!(
                "{modulus} has {n} bits, more than MAX_SHOR_MODULUS_BITS = \
                 {MAX_SHOR_MODULUS_BITS}: its circuit would pass the 4,000,000 \
                 instructions the OpenQASM importers read back"
            ),
        );
    }
    if !(1..modulus).contains(&a) {
        return invalid(
            "a",
            format!("must be between 1 and {}, got {a}", modulus - 1),
        );
    }
    let Some(a_inverse) = mod_inverse(a, modulus) else {
        let factor = gcd(a, modulus);
        return invalid(
            "a",
            format!(
                "must be coprime with the modulus, but {a} and {modulus} share \
                 the factor {factor}, which already divides {modulus}"
            ),
        );
    };
    let t = t.unwrap_or(2 * n);
    if !(1..=2 * n).contains(&t) {
        return invalid(
            counting,
            format!(
                "must be between 1 and {} (twice the bits of the modulus), got {t}",
                2 * n
            ),
        );
    }
    Ok(Checked { n, a_inverse, t })
}

/// Gates of [`shor_order_finding`] for an `n`-bit modulus and `t` counting
/// qubits: the `X`, `t` Hadamards, `t` controlled multiplications and the
/// inverse QFT with its swaps.
pub(crate) fn shor_gate_count(modulus_bits: usize, counting_qubits: usize) -> usize {
    let (n, t) = (modulus_bits, counting_qubits);
    let multiplication = 2 * multiplier_gate_count(n) + n;
    1 + t + t * multiplication + t * (t + 1) / 2 + t / 2
}

/// Instructions of [`shor_order_finding_semiclassical`] for an `n`-bit
/// modulus and `t` rounds: the `X`, `t` multiplications, `2t` Hadamards, `t`
/// measurements and `t(t - 1)/2 + t - 1` conditionals.
pub(crate) fn semiclassical_instruction_count(modulus_bits: usize, rounds: usize) -> usize {
    let (n, t) = (modulus_bits, rounds);
    let multiplication = 2 * multiplier_gate_count(n) + n;
    1 + t * multiplication + 3 * t + t * (t - 1) / 2 + t - 1
}

/// `x² mod modulus`, squared in `u128` so it cannot overflow.
fn square_mod(x: u64, modulus: u64) -> u64 {
    (u128::from(x) * u128::from(x) % u128::from(modulus)) as u64
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::limits::MAX_INSTRUCTIONS;

    #[test]
    fn max_shor_modulus_bits_is_the_largest_within_max_instructions() {
        assert_eq!(shor_gate_count(24, 48), 3_716_641);
        assert!(
            shor_gate_count(MAX_SHOR_MODULUS_BITS, 2 * MAX_SHOR_MODULUS_BITS) <= MAX_INSTRUCTIONS
        );
        assert_eq!(shor_gate_count(25, 50), 4_322_801);
        assert!(
            shor_gate_count(MAX_SHOR_MODULUS_BITS + 1, 2 * MAX_SHOR_MODULUS_BITS + 2)
                > MAX_INSTRUCTIONS
        );
    }

    #[test]
    fn max_shor_modulus_bits_bounds_the_semiclassical_template() {
        assert_eq!(semiclassical_instruction_count(24, 48), 3_716_712);
        assert!(
            semiclassical_instruction_count(MAX_SHOR_MODULUS_BITS, 2 * MAX_SHOR_MODULUS_BITS)
                <= MAX_INSTRUCTIONS
        );
        assert_eq!(semiclassical_instruction_count(25, 50), 4_322_875);
        assert!(
            semiclassical_instruction_count(
                MAX_SHOR_MODULUS_BITS + 1,
                2 * MAX_SHOR_MODULUS_BITS + 2
            ) > MAX_INSTRUCTIONS
        );
    }

    #[test]
    fn semiclassical_instruction_count_matches_the_circuit() {
        for (a, modulus, rounds) in [(7, 15, 8), (7, 15, 1), (2, 21, 6)] {
            let qc = shor_order_finding_semiclassical(a, modulus, Some(rounds)).unwrap();
            assert_eq!(
                qc.gates.len(),
                semiclassical_instruction_count(bit_length(modulus), rounds)
            );
            assert_eq!(qc.gates.capacity(), qc.gates.len());
        }
    }
}

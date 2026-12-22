# ADR 0011 — Dynamic circuits: mid-circuit measurement, reset and single-bit feedforward

- **Status:** Accepted (2026-12)
- **Contracts:** [C-2 · Gate vocabulary symmetry](../CONTRACTS.md#c-2--gate-vocabulary-symmetry), [C-3 · Measurement counts format](../CONTRACTS.md#c-3--measurement-counts-format), [C-4 · Dynamic circuits](../CONTRACTS.md#c-4--dynamic-circuits), [C-7 · Seeding & run manifest](../CONTRACTS.md#c-7--seeding--run-manifest-python-entry-points), [C-10 · OpenQASM 3 profile](../CONTRACTS.md#c-10--openqasm-3-profile-with-qiskit-phase-conventions)
- **Supersedes:** [0001](0001-terminal-measurements.md) (terminal measurement model)
- **Issue / PRs:** none filed yet. This record is the first step of the delivery plan; the code follows in later pull requests.

## Context

ADR 0001 made every Polypus circuit terminal: no gate may act on a qubit after
it is measured, and `reset` and classically controlled gates do not exist. It
named its own reopening criterion: a real, integrated backend that needs
feedforward.

Two uses now ask for it.

1. **Shor with a semiclassical QFT.** The counting register shrinks to one
   qubit that is measured and recycled; each phase correction is one gate
   applied when one earlier outcome is 1. With `L = n.bit_length()`,
   `polypus.shor` uses `4L + 2` qubits today and the semiclassical circuit
   needs `2L + 3`. That saves `2L - 1` qubits, a statevector factor of
   `2^(2L-1)`: N = 15 goes from 18 to 11 qubits, a 24-bit modulus from 98 to 51.
2. **CUNQA dynamic circuits inside one vQPU.** CUNQA 3.x has a dynamic
   executor (`measure`, `reset`, `cif`), but Polypus users cannot write such
   circuits natively. They build Qiskit circuits by hand, which only Aer runs
   (#218, #254).

Native circuits have no way to express either, and the C-4 check is copied at
five places that must agree: the builder, the OpenQASM importer, the
simulator, the QIR exporter and the Qiskit-side copy in
`backend_compatibility`.

## Decision

Polypus circuits may be *dynamic*. Two new `GateInstruction` variants carry the
feature, and one classifier replaces the C-4 terminal check.

**IR.**

- `Reset(usize)`.
- `IfBit { cbit: usize, gate: Box<GateInstruction> }` applies `gate` when
  classical bit `cbit` holds 1. The inner gate is a unitary (`Custom`
  included). `Measure`, `MeasureAll`, `Reset`, `Barrier` and a nested `IfBit`
  are not allowed inside it.

Only the single-gate form exists. The builder's block helper expands a block
into one `IfBit` per gate, which is exact because no gate in a block can change
the guarding bit. The form maps one to one to OpenQASM 2.0 `if (c == 1) g;`,
Qiskit's `IfElseOp` and CUNQA's `cif`, so export followed by import is the
identity (C-2).

A flat encoding (a begin marker followed by plain gates) is rejected: every
consumer that has not learned the marker would apply the body unconditionally,
with no error. A boxed variant is a new enum arm, so the compiler flags every
exhaustive match.

**Classical semantics.** Every classical bit starts at 0, so an `IfBit` on a
bit no measurement has written reads 0, as OpenQASM 2.0, Qiskit/Aer and CUNQA
do. Last-write-wins (C-3) becomes ordinary semantics. The supported condition
is "bit == 1" only: no `else`, no other values, no register conditions, no
boolean combinations.

**Dynamic classification.** A circuit is dynamic if it contains a `Reset`, an
`IfBit`, or a unitary on a qubit after that qubit's measurement. Re-measuring a
qubit, a `Barrier` after a measurement and `MeasureAll` after `Measure`s stay
terminal. `ParameterizedCircuit::is_dynamic()` and
`ConcreteCircuit::is_dynamic()` are public, and replace
`terminal_measurement_violation` wherever it is used. Terminal circuits keep
today's path: one evolution, fusion, sampling and the same counts for a given
seed.

**Native simulator.** A dynamic circuit runs as a tree of branches, each with a
statevector, its classical bits, a shot count and an RNG key. At a measurement
or reset that must split, the branch draws a binomial split of its shots and
divides into a "1" child and a "0" child. A measurement is deferred to the leaf
only when nothing later acts on its qubit or reads its bit. A node's RNG key is
derived from the circuit seed and the sequence of split outcomes, and `p1` is
summed in a fixed order, so counts depend only on the seed and the circuit,
not on traversal order, thread count or memory budget. Traversal is depth-first
into the smaller child, which bounds the live statevectors by
`min(s, floor(log2 shots)) + 1`; when they do not fit the budget, pending
siblings are recomputed from the root, never replaced by per-shot trajectories.
`p1 <= 2^-40` is taken as 0 and `p1 >= 1 - 2^-40` as 1.

**OpenQASM 2.0.** An OpenQASM 2.0 condition compares a whole register. Export
of a dynamic circuit gives each bit that some `IfBit` reads its own one-bit
register and groups the other bits into contiguous registers, declared in
clbit order so that Qiskit's key flattens to C-3's order. The importer accepts
`reset` and `if (r == 1) g;` for a one-bit register `r`; a broadcast form
imports as one `IfBit` per qubit. Every other `if` form (`== 0`, a wider
register, a conditional `reset` or `measure`, a block) is rejected with its own
message that points here. A wide register is rejected because CUNQA turns
`if (d == 1)` on a two-bit `d` into a different condition.

**OpenQASM 3.** The profile does not change. `from_qasm3` keeps rejecting `if`
and `reset`, and `to_qasm3` rejects dynamic circuits with a typed error that
names the OpenQASM 2.0 path.

**Rejections.** Every consumer that needs one final state, or cannot run
dynamic instructions, rejects a dynamic circuit with a typed error before any
backend work, all through the one classifier: `polypus.statevector()` and
`Simulator::run`, the exact and fidelity paths, adjoint gradients and
kernels, `PauliSumOracleFactory`, `ConcreteCircuit::inverse`, the QIR and
OpenQASM 3 exporters, QMIO, CUNQA (until its gate opens, below) and a native
backend with a non-identity `Transpiler` that has not declared that it
preserves dynamic instructions. `backend_compatibility` reports them all.

**CUNQA.** Dynamic circuits are rejected with a typed error until the opt-in
real test (`tests/python/test_cunqa_real.py`) passes with a Polypus-side
rewrite of the IR the converter produces. CUNQA 3.0.0's converter and executor
disagree on the `cif` shape, a malformed instruction is dropped silently, and a
seeded run repeats one outcome per shot. The rewrite, key padding and the
seeded-run policy are a follow-up in the same epic; they need upstream answers
for two points and are not part of the first stage. Once the gate opens, a
seeded dynamic run is sent as `shots` single-shot jobs, each with its own
derived seed, and is rejected with a typed error above a shot cap if the real
test shows the round trips are too slow. No local CUNQA patch is carried: only
fixes merged upstream are used.

**Scope of the first stage.** Native backend, Aer and a semiclassical Shor.
QMIO and QIR stay on the Base Profile and reject dynamic circuits.

## Consequences

- One classifier replaces the four enforcement points of C-4 and the fifth copy
  in `backend_compatibility`; a consumer that does not know a dynamic
  instruction fails to compile (exhaustive matches) or rejects (the classifier),
  never runs a conditional gate unconditionally.
- Terminal circuits are untouched: same path, same counts for a given seed.
- Dynamic circuits cost a tree of statevector evolutions instead of one. For
  the semiclassical Shor distribution the branch counts are a few hundred, 0.2%
  to 5% of the work of the textbook circuit.
- Exact expectation values, `polypus.statevector()`, adjoint gradients, kernels
  and QML do not accept dynamic circuits. `polypus.train` with a counts-based
  cost works on them as it is, and parameter shift stays valid.
- Native and Aer accept the same circuits and give statistically equivalent
  counts; native counts are reproducible from the seed (C-7).
- ADR 0001 left control flow to OpenQASM 3. This record reverses that for the
  single-bit subset, which OpenQASM 2.0 expresses exactly and both Python seams
  already parse. OpenQASM 3 can adopt `if (c[k]) g;` later without an IR
  change.

## Alternatives considered

1. **Leave the IR terminal and document the Qiskit pass-through.** Almost
   free, and Aer users are already served, but CUNQA users hit the converter
   defects either way and Shor gains nothing.
2. **A full OpenQASM 3 dynamic subset (`if/else`, registers, `while`).** CUNQA
   cannot run most of it, and the importer and simulator surface is large.
3. **Deferred-measurement rewrite.** Measurements become CNOTs to ancillas and
   conditions become controlled gates. Exact probabilities, adjoint and kernels
   keep working, but it adds a qubit per measurement, which defeats Shor
   (`2L - 1` extra qubits) and CUNQA's purpose.
4. **A native-only semiclassical Shor driver.** A collapse-and-branch loop in
   `polypus-sim` with no IR change is the cheapest route to the first use. The
   branch engine is most of this decision's simulator cost anyway, and the
   driver would add a private representation that gives nothing for CUNQA or
   for #218.
5. **A flat `IfBitBegin { len }` encoding.** Rejected above: it fails open.
6. **Per-shot trajectories as the memory fallback.** Rejected: counts would
   depend on the memory budget.

## Reopening criteria

- **OpenQASM 3 `if`.** Revisit when the OpenQASM 3 profile adopts
  `if (c[k]) g;`, or when a use needs conditions beyond "bit == 1" (register
  values, `else`, boolean combinations).
- **QIR Adaptive Profile.** Revisit when a provider Polypus targets accepts it;
  QIR rejects dynamic circuits until then.
- **CUNQA gate.** The rejection is lifted when the opt-in real test passes
  (teleportation, active reset and a semiclassical phase estimation,
  chi-squared against Aer, keys at declared width, `shots > 1`) with the
  rewrite in place.
- **QMIO.** Revisit if its backend declares support for mid-circuit
  measurement, reset and fast feedforward.

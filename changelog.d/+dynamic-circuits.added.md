Rust: `GateInstruction::Reset` and `GateInstruction::IfBit`, with the builder
methods `reset`, `if_bit` and `if_bit_block`;
`Transpiler::preserves_dynamic_instructions` (default `false`, `true` for
`IdentityTranspiler`); `polypus_sim::reject_dynamic`; `StatevectorSimulator::run_and_sample`
runs dynamic circuits by branch splitting, and `polypus_sim::live_statevectors`
bounds the statevectors it keeps alive;
`PauliSumOracleError::DynamicTemplate`; `CircuitError::is_dynamic_program`;
`polypus_infrastructure::qmio_rejects_as_dynamic`; and the `CUNQA_REJECTS_DYNAMIC` and
`QMIO_REJECTS_DYNAMIC` messages in `polypus_infrastructure` (ADR 0011).
The native backend runs dynamic circuits: `run_circuits` and
`run_shots_distributed` (one branch tree per shot batch) sample them on the
branch engine, `check_circuit` and `polypus.backend_compatibility` accept them,
and the planner sizes waves and memory with `polypus_sim::statevectors_per_circuit`.
When a circuit's branches do not fit the memory budget, pending branches are
recomputed instead of stored, with the same counts.
`StatevectorSimulator::run_and_sample_within` caps the statevectors a dynamic
run keeps alive.
`ConcreteCircuit::try_to_qasm2` and `to_qasm2_with_params` export dynamic circuits
as OpenQASM 2.0 (encoding E1): a bit an `IfBit` reads gets a one-bit register, the
other bits share registers in bit order, and counts keep the declared width. Aer
runs a dynamic `polypus.Circuit` through that export. A batch Aer 0.17 cannot load
(a condition on a qubit no measurement depends on, which its qubit truncation drops)
is run again with its control-flow circuits untruncated, every circuit at its
original seed, so every batch Aer could load before keeps its seeded counts; a
user transpiler that does not declare
`preserves_dynamic_instructions` is refused as on the native backend.
A CI step (`just dynamic-aer`) compares native and Aer distributions on dynamic
circuits (teleportation, active reset, semiclassical phase estimation and random
circuits) with a chi-squared test at p = 1e-6.
`to_qasm3` still rejects dynamic circuits.
`ParameterizedCircuit::from_qasm2` imports `reset`, gates after a measurement and
the single-bit condition `if (f == 1) <gate>;` on a one-bit register (a broadcast
`if` conditions each expansion), so the output of `to_qasm2` reads back as the same
circuit. Classical bits are numbered by `creg` declaration order. `if` on `== 0`,
a register wider than one bit, or a `reset` or `measure` is refused with the reason;
`from_qasm3` still rejects dynamic programs.
`polypus_circuit::qasm2_has_dynamic_statement` reports whether OpenQASM 2.0 text has a
statement that starts with `reset` or `if`, without parsing it;
`CircuitError::is_dynamic_program` also holds for a parse error that follows a
dynamic construct.
Python: `polypus.Circuit.reset(qubit)`, the context manager `Circuit.if_bit(cbit)`
(each gate added inside the block is applied when that classical bit holds 1; the
block is atomic and refuses `measure`, `measure_all`, `reset`, `barrier`, `compose`
and a nested `if_bit` with `ValueError`), and the `Circuit.is_dynamic` property.
`repr` of a dynamic circuit ends with `dynamic=True`.
`shor_order_finding_semiclassical(a, modulus, rounds)` in
`polypus_circuit::templates` and `polypus.circuits.templates`: Shor's order
finding with a semiclassical inverse QFT on `2n + 3` qubits, one counting qubit
measured and recycled per round; classical bit `j` holds bit `j` of the phase
estimate.
Python: `polypus.shor.factor(..., semiclassical=True)` builds
`shor_order_finding_semiclassical` instead of the textbook circuit and skips the
per-qubit measure loop: `2n + 3` qubits whatever `counting_qubits` is, which
keeps its meaning as the number of phase bits. It runs on the native backend
and on Aer; `cunqa` and `qmio` reject it (with one round the circuit is terminal
and they accept it).

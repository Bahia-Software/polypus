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
runs a dynamic `polypus.Circuit` through that export; a user transpiler that does
not declare `preserves_dynamic_instructions` is refused as on the native backend.
`to_qasm3` still rejects dynamic circuits.

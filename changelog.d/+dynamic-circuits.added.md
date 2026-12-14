Rust: `GateInstruction::Reset` and `GateInstruction::IfBit`, with the builder
methods `reset`, `if_bit` and `if_bit_block`;
`Transpiler::preserves_dynamic_instructions` (default `false`, `true` for
`IdentityTranspiler`); `polypus_sim::reject_dynamic`; `StatevectorSimulator::run_and_sample`
runs dynamic circuits by branch splitting, and `polypus_sim::live_statevectors`
bounds the statevectors it keeps alive;
`PauliSumOracleError::DynamicTemplate`; `CircuitError::is_dynamic_program`;
`polypus_infrastructure::qmio_rejects_as_dynamic`; and the `CUNQA_REJECTS_DYNAMIC` and
`QMIO_REJECTS_DYNAMIC` messages in `polypus_infrastructure` (ADR 0011).

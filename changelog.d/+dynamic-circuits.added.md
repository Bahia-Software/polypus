Rust: `GateInstruction::Reset` and `GateInstruction::IfBit`, with the builder
methods `reset`, `if_bit` and `if_bit_block`;
`Transpiler::preserves_dynamic_instructions` (default `false`, `true` for
`IdentityTranspiler`); `polypus_sim::reject_dynamic`;
`PauliSumOracleError::DynamicTemplate`; and the `CUNQA_REJECTS_DYNAMIC` and
`QMIO_REJECTS_DYNAMIC` messages in `polypus_infrastructure` (ADR 0011).

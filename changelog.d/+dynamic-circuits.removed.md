**BREAKING (Rust):** `polypus_circuit::terminal_measurement_violation`,
`CircuitError::QubitAlreadyMeasured` and `SimError::GateAfterMeasure` are
removed; use `is_dynamic` (also on `ParameterizedCircuit` and
`ConcreteCircuit`), `CircuitError::DynamicCircuit` and
`SimError::DynamicCircuit` (ADR 0011).

**BREAKING:** circuits may be dynamic (ADR 0011, which supersedes ADR 0001;
contract C-4): the builder, and so `polypus.Circuit`, now accepts a gate after
a measurement instead of raising, and adds `reset` and single-bit `IfBit`
instructions in Rust. Every consumer that needs one final state, or cannot
run dynamic instructions yet, rejects such a circuit with a typed error before
any backend work: `polypus.statevector` (a `ValueError`), the native backend's
exact, fidelity and adjoint paths (`polypus.NativeCircuitError`), the OpenQASM 2.0
and 3, QIR and `inverse` exports (`CircuitError::DynamicCircuit`, whose
`operation` is the method's name: `to_qasm2`, `to_qasm3`, `to_qir` or
`inverse`), `PauliSumOracleFactory::new`, QMIO before it serializes anything (a
`reset`, `if` or gate after a measurement in OpenQASM text included, in every
program format),
CUNQA (`polypus.CunqaError`, before `qraise`, Qiskit circuits with `reset` or
classical control included, until its real test passes) and a native backend
whose `Transpiler` does not declare `preserves_dynamic_instructions`.
`polypus.backend_compatibility` reports each of these reasons instead of
raising on a dynamic `polypus.Circuit`.
**BREAKING (Rust):** `CircuitError::Parse` has a new public field `dynamic`, so a
struct pattern on it needs `..`; `max_statevector_concurrency` and `wave_concurrency` take
a `statevectors_per_circuit` argument (1 for terminal circuits).

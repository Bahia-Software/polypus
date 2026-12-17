# Architecture decision records

| ADR | Decision | Status |
|---|---|---|
| [0001](0001-terminal-measurements.md) | Terminal measurement model | Superseded by 0011 (2026-12) |
| [0002](0002-qml-supervised-labels.md) | Supervised labels for `qml.train` | Accepted (2026-09) |
| 0003 | Not used: the number was skipped and no ADR was ever written under it | — |
| [0004](0004-openqasm3-profile-and-angle-expressions.md) | OpenQASM 3 profile with Qiskit phase conventions, and angle expressions | Accepted (2026-10) |
| [0005](0005-registry-option-values.md) | Typed values in registry `options`: `str` or `list[str]` | Accepted (2026-10) |
| [0006](0006-declared-classical-registers.md) | The circuit carries its declared classical width | Accepted (2026-10) |
| [0007](0007-native-qml.md) | Native QML, with its own API beside `qml.train` | Proposed (2026-10) |
| [0008](0008-vector-jacobian-product.md) | `qml.vjp`: the vector-Jacobian product in one adjoint run per row | Proposed (2026-11) |
| [0009](0009-pauli-sum-oracle.md) | Pauli-sum oracle: one circuit per measurement group, in one planner call per window | Proposed (2026-11) |
| [0010](0010-planner-watches-interrupts-mid-wave.md) | The planner watches a wave in flight and stops it with `cancel()` | Proposed (2026-12) |
| [0011](0011-dynamic-circuits.md) | Dynamic circuits: mid-circuit measurement, reset and single-bit feedforward | Accepted (2026-12) |

Numbers are never reused or renumbered. A new ADR takes the next free number.

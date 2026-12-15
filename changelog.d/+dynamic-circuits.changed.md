ADR 0011 supersedes ADR 0001 and rewrites contract C-4 for dynamic circuits:
mid-circuit measurement, `reset` and a single classically controlled gate
(`if (c == 1) g;`), on the native backend and Aer. Documentation only so far;
the implementation follows in later changes. CUNQA support is gated behind its
opt-in real test, and QMIO, QIR and OpenQASM 3 reject dynamic circuits.

"""
Aer runs the OpenQASM 2.0 export of a dynamic circuit (encoding E1, ADR 0011).

The export gives each bit an ``if`` reads a one-bit register and groups the
others, so Qiskit prints the key as several space-separated registers; the
seam flattens it to the declared width in C-3's order.
"""

import pytest

# The export of the circuit built in
# `crates/polypus-circuit/tests/circuit_qasm.rs::dynamic_export_matches_aer_fixture`.
# Only bit 2 is read, in the middle of a five-bit register.
EXPORT = """OPENQASM 2.0;
include "qelib1.inc";
qreg q[5];
creg c0_2[2];
creg c2[1];
creg c3_2[2];
x q[0];
measure q[0] -> c0_2[0];
x q[1];
measure q[1] -> c2[0];
if (c2 == 1) x q[3];
measure q[3] -> c3_2[0];
measure q[4] -> c3_2[1];
"""


def test_condition_on_a_middle_bit_keeps_the_declared_width_and_order():
    from polypus_python.local import Local

    shots = 40
    [counts] = Local().run_qcs(qcs=[EXPORT], shots=shots, seed=3)
    # bit 0 = 1, bit 1 never written = 0, bit 2 = 1, bit 3 = 1 (the
    # condition), bit 4 = 0; clbit 0 is the rightmost character.
    assert counts == {"01101": shots}


def test_reset_without_a_condition_uses_one_register():
    from polypus_python.local import Local

    source = (
        'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[1];\ncreg c[1];\n'
        "x q[0];\nreset q[0];\nmeasure q[0] -> c[0];\n"
    )
    [counts] = Local().run_qcs(qcs=[source], shots=25, seed=1)
    assert counts == {"0": 25}


def test_one_qubit_active_reset_names_its_only_register():
    from polypus_python.local import Local

    source = (
        'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[1];\ncreg c0[1];\n'
        "x q[0];\nmeasure q -> c0;\nif (c0 == 1) x q[0];\n"
    )
    [counts] = Local().run_qcs(qcs=[source], shots=25, seed=1)
    assert counts == {"1": 25}


def test_condition_without_a_measurement_reads_out_every_qubit():
    from polypus_python.local import Local

    source = (
        'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\ncreg c0[1];\n'
        "x q[0];\nif (c0 == 1) x q[1];\n"
    )
    [counts] = Local().run_qcs(qcs=[source], shots=25, seed=1)
    assert counts == {"01": 25}


def test_condition_on_an_unmeasured_qubit_runs():
    """Aer 0.17's qubit truncation drops q[0], which no measured qubit depends
    on, but keeps the ``if`` that acts on it, and fails with
    ``_Map_base::at``. The seam turns truncation off for control flow."""
    from polypus_python.local import Local

    source = (
        'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[3];\ncreg c0[1];\n'
        "creg c1[1];\nif (c1 == 1) x q[0];\nx q[2];\nmeasure q[2] -> c0[0];\n"
    )
    [counts] = Local().run_qcs(qcs=[source], shots=25, seed=1)
    assert counts == {"01": 25}


# Seeded Aer counts captured on main (3c8ccfa7), before dynamic circuits. A
# terminal circuit with an idle qubit, which truncation drops, and a Qiskit
# circuit with an ``if_else`` that Aer could already run. Aer seeds experiment
# ``i`` of a batch from the run seed and ``i`` alone.
_TERMINAL = (
    'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[3];\ncreg c[2];\n'
    "h q[0];\nry(0.7) q[1];\nh q[2];\nmeasure q[0] -> c[0];\nmeasure q[1] -> c[1];\n"
)
_TERMINAL_AT_0 = {"11": 106, "10": 129, "00": 867, "01": 898}
_TERMINAL_AT_1 = {"11": 104, "10": 118, "00": 915, "01": 863}
_TERMINAL_AT_2 = {"11": 116, "01": 851, "10": 128, "00": 905}
_FLOW_AT_0 = {"11": 494, "00": 514, "10": 476, "01": 516}
_FLOW_AT_1 = {"11": 495, "10": 482, "00": 536, "01": 487}
# Aer 0.17 cannot load this one with truncation on (see above).
_UNLOADABLE = (
    'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[3];\ncreg c0[1];\n'
    "creg c1[1];\nif (c1 == 1) x q[0];\nx q[2];\nmeasure q[2] -> c0[0];\n"
)


def _flow():
    from qiskit import QuantumCircuit

    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(0)
    qc.h(1)
    qc.measure(1, 1)
    return qc


def _run(qcs):
    from polypus_python.local import Local

    return Local().run_qcs(qcs=qcs, shots=2000, seed=5)


def test_terminal_counts_alone_match_main():
    assert _run([_TERMINAL]) == [_TERMINAL_AT_0]


def test_counts_beside_control_flow_match_main():
    assert _run([_flow(), _TERMINAL]) == [_FLOW_AT_0, _TERMINAL_AT_1]
    assert _run([_TERMINAL, _flow(), _TERMINAL]) == [
        _TERMINAL_AT_0,
        _FLOW_AT_1,
        _TERMINAL_AT_2,
    ]


def test_retry_keeps_each_circuit_at_its_seed():
    """A batch Aer cannot load is run again: its terminal circuits truncated,
    its control flow untruncated, each at its own index, so the terminal
    circuits give the counts they would have beside a loadable circuit."""
    unloadable, terminal = _run([_UNLOADABLE, _TERMINAL])
    assert unloadable == {"01": 2000}
    assert terminal == _TERMINAL_AT_1
    *_, last = _run([_TERMINAL, _UNLOADABLE, _TERMINAL])
    assert last == _TERMINAL_AT_2


@pytest.mark.integration
def test_aer_and_native_agree_on_a_gate_after_a_measurement():
    """A dynamic ``polypus.Circuit`` runs on both backends."""
    import polypus

    qc = polypus.Circuit(2).x(0).measure(0, 0).x(0).measure(1, 1)
    shots = 30
    aer = polypus.run_quantum_circuit(qc, shots=shots, infrastructure="local")
    native = polypus.run_quantum_circuit(
        qc, shots=shots, infrastructure="local", backend="polypus"
    )
    assert aer.counts[0] == native.counts[0] == {"01": shots}

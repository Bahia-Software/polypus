"""Python API for dynamic circuits: ``reset``, ``if_bit`` and ``is_dynamic``."""

import polypus
import pytest


def _teleport_like():
    qc = polypus.Circuit(2).x(0).measure(0, 0)
    with qc.if_bit(0):
        qc.x(1)
    return qc.measure(1, 1)


def test_if_bit_context_wraps_each_gate():
    qc = polypus.Circuit(2).measure(0, 0)
    with qc.if_bit(0):
        qc.x(1)
        qc.h(1)
    text = qc.to_qasm2()
    assert text.count("if (") == 2


def test_if_bit_yields_the_circuit():
    qc = polypus.Circuit(2).measure(0, 0)
    with qc.if_bit(0) as inner:
        assert inner is qc


@pytest.mark.parametrize(
    "add",
    [
        lambda qc: qc.measure(1, 1),
        lambda qc: qc.measure_all(),
        lambda qc: qc.reset(1),
        lambda qc: qc.barrier(),
        lambda qc: qc.compose(polypus.Circuit(2).x(0)),
    ],
    ids=["measure", "measure_all", "reset", "barrier", "compose"],
)
def test_if_bit_rejects_non_unitary_inside(add):
    qc = polypus.Circuit(2).measure(0, 0)
    before = len(qc)
    with pytest.raises(ValueError):
        with qc.if_bit(0):
            qc.x(1)
            add(qc)
    assert len(qc) == before
    assert qc.num_params == 0


def test_error_message_names_the_refused_instruction():
    qc = polypus.Circuit(2)
    with pytest.raises(ValueError, match="only a unitary gate may be conditioned"):
        with qc.if_bit(0):
            qc.reset(1)


def test_nested_if_bit_rejected_at_entry():
    qc = polypus.Circuit(2).measure(0, 0)
    with pytest.raises(ValueError, match="nested"):
        with qc.if_bit(0):
            qc.x(1)
            with qc.if_bit(1):
                pytest.fail("the inner block must not be entered")
    assert len(qc) == 1
    # The circuit is back outside conditional mode.
    qc.x(1)
    assert len(qc) == 2 and "if (" not in qc.to_qasm2()


def test_nested_block_objects_rejected_at_entry():
    qc = polypus.Circuit(2)
    outer, inner = qc.if_bit(0), qc.if_bit(1)
    with pytest.raises(ValueError, match="nested"):
        with outer:
            with inner:
                pass
    assert len(qc) == 0


def test_exception_inside_block_adds_nothing():
    qc = polypus.Circuit(2).measure(0, 0)
    with pytest.raises(RuntimeError, match="boom"):
        with qc.if_bit(0):
            qc.x(1)
            raise RuntimeError("boom")
    assert len(qc) == 1
    assert not qc.is_dynamic
    qc.x(1)  # outside conditional mode again
    assert "if (" not in qc.to_qasm2()


def test_caught_refusal_still_discards_the_block():
    qc = polypus.Circuit(2).measure(0, 0)
    with pytest.raises(ValueError, match="discarded"):
        with qc.if_bit(0):
            qc.x(1)
            with pytest.raises(ValueError):
                qc.measure(1, 1)
    assert len(qc) == 1


def test_cbit_out_of_range_is_the_builders_error():
    qc = polypus.Circuit(2)
    with pytest.raises(ValueError, match="classical bit index"):
        qc.measure(0, 10**9)
    with pytest.raises(ValueError, match="classical bit index"):
        with qc.if_bit(10**9):
            qc.x(0)
    assert len(qc) == 0


def test_gate_qubit_out_of_range_inside_block():
    qc = polypus.Circuit(2)
    with pytest.raises(ValueError, match="qubit"):
        with qc.if_bit(0):
            qc.x(5)
    assert len(qc) == 0


def test_empty_block_adds_nothing():
    qc = polypus.Circuit(1)
    with qc.if_bit(0):
        pass
    assert len(qc) == 0 and not qc.is_dynamic


def test_block_cannot_be_reentered_while_open():
    qc = polypus.Circuit(1)
    block = qc.if_bit(0)
    with block:
        with pytest.raises(ValueError, match="already open"):
            block.__enter__()
        qc.x(0)
    assert len(qc) == 1


def test_parameterised_gate_inside_block_binds():
    theta = polypus.Param(0)
    qc = polypus.Circuit(2).x(0).measure(0, 0)
    with qc.if_bit(0):
        qc.rx(1, theta)
        qc.ry(1, theta * 2)
    qc.measure(1, 1)
    assert qc.num_params == 1
    assert qc.is_dynamic
    import math

    text = qc.to_qasm2([math.pi])
    assert text.count("if (") == 2
    result = polypus.run_quantum_circuit(
        polypus.Circuit.from_qasm2(text),
        shots=64,
        infrastructure="local",
        backend="polypus",
        seed=1,
    )
    # rx(pi) then ry(2 pi) on |0>: the bit is 1, so qubit 1 ends in |1>.
    assert result.merged_counts == {"11": 64}


def test_reset_returns_the_circuit_and_is_dynamic():
    qc = polypus.Circuit(1)
    assert qc.reset(0) is qc
    assert qc.is_dynamic
    with pytest.raises(ValueError):
        polypus.Circuit(1).reset(3)


@pytest.mark.parametrize(
    "build, expected",
    [
        (lambda c: c.h(0).cx(0, 1).measure_all(), False),
        (lambda c: c.h(0).measure(0, 0), False),
        (lambda c: c.measure(0, 0).measure(0, 0), False),
        (lambda c: c.measure(0, 0).barrier(), False),
        (lambda c: c.measure(0, 0).x(0), True),
        (lambda c: c.h(0).measure_all().x(1), True),
        (lambda c: c.reset(0), True),
        (lambda c: c.h(0).reset(0).measure(0, 0), True),
    ],
    ids=[
        "terminal",
        "measure_last",
        "remeasure",
        "barrier_after_measure",
        "gate_after_measure",
        "gate_after_measure_all",
        "reset",
        "active_reset",
    ],
)
def test_is_dynamic_property(build, expected):
    assert build(polypus.Circuit(2)).is_dynamic is expected


def test_is_dynamic_for_a_conditional_gate():
    assert _teleport_like().is_dynamic
    assert not polypus.Circuit(2).is_dynamic


def test_repr_and_drawing_show_the_dynamic_parts():
    qc = _teleport_like()
    assert "dynamic=True" in repr(qc)
    assert (
        repr(polypus.Circuit(1).x(0)) == "Circuit(num_qubits=1, num_params=0, gates=1)"
    )
    drawing = qc.draw()
    assert "if" in drawing.lower() or "c[0]" in drawing
    assert "svg" in qc.draw("svg").lower()


def test_statevector_rejects_dynamic():
    for qc in (polypus.Circuit(1).reset(0), _teleport_like()):
        with pytest.raises(ValueError, match="does not support dynamic circuits"):
            polypus.statevector(qc)


def test_active_reset_on_native_backend():
    qc = polypus.Circuit(1).x(0).reset(0).measure(0, 0)
    result = polypus.run_quantum_circuit(
        qc, shots=50, infrastructure="local", backend="polypus", seed=2
    )
    assert result.merged_counts == {"0": 50}


def test_conditional_flip_runs_natively_and_round_trips():
    qc = _teleport_like()
    result = polypus.run_quantum_circuit(
        qc, shots=40, infrastructure="local", backend="polypus", seed=3
    )
    assert result.merged_counts == {"11": 40}
    again = polypus.Circuit.from_qasm2(qc.to_qasm2())
    assert again.to_qasm2() == qc.to_qasm2()
    assert again.is_dynamic


def _open_block_circuit():
    qc = polypus.Circuit(2).x(0).measure(0, 0)
    return qc, qc.if_bit(0)


_READERS = {
    "to_qasm2": lambda qc: qc.to_qasm2(),
    "to_qasm3": lambda qc: qc.to_qasm3(),
    "to_qir": lambda qc: qc.to_qir(),
    "to_qir_bitcode": lambda qc: qc.to_qir_bitcode(),
    "draw": lambda qc: qc.draw(),
    "draw_svg": lambda qc: qc.draw("svg"),
    "str": lambda qc: str(qc),
    "repr_svg": lambda qc: qc._repr_svg_(),
    "len": lambda qc: len(qc),
    "is_dynamic": lambda qc: qc.is_dynamic,
    "param_names": lambda qc: qc.param_names,
    "num_params": lambda qc: qc.num_params,
    "num_clbits": lambda qc: qc.num_clbits,
    "clbits_width": lambda qc: qc.clbits_width,
    "statevector": lambda qc: polypus.statevector(qc),
    "run": lambda qc: polypus.run_quantum_circuit(
        qc, shots=10, infrastructure="local", backend="polypus", seed=1
    ),
    "compatibility": lambda qc: polypus.backend_compatibility(qc),
    "compose_source": lambda qc: polypus.Circuit(2).compose(qc),
    "compose_self": lambda qc: qc.compose(qc),
}


@pytest.mark.parametrize("name", list(_READERS))
def test_reading_inside_an_open_block_raises(name):
    qc, block = _open_block_circuit()
    with block:
        qc.x(1)
        with pytest.raises(ValueError, match=r"open if_bit\(0\) block"):
            _READERS[name](qc)
    # After a clean exit every reader sees the conditional gate.
    assert len(qc) == 3
    assert qc.is_dynamic
    assert "if (" in qc.to_qasm2()
    assert "c[0]==1" in qc.draw()


def test_train_inside_an_open_block_raises():
    qc = polypus.Circuit(1).rx(0, polypus.Param(0)).measure(0, 0)
    with qc.if_bit(0):
        qc.x(0)
        with pytest.raises(ValueError, match=r"open if_bit\(0\) block"):
            polypus.train(
                qc,
                polypus.DE(generations=1, population_size=4),
                expectation_function=lambda counts: 0.0,
                id="open_block",
                shots=10,
                n_qpus=1,
                dimensions=1,
                infrastructure="local",
                nodes=1,
                cores_per_qpu=1,
            )


def test_repr_inside_an_open_block_shows_the_block():
    qc, block = _open_block_circuit()
    with block:
        qc.x(1)
        assert "open if_bit(0) block with 1 pending" in repr(qc)
    assert "open" not in repr(qc)


def test_block_is_not_readable_after_a_discarded_block_either():
    qc, block = _open_block_circuit()
    with pytest.raises(RuntimeError):
        with block:
            qc.x(1)
            raise RuntimeError("boom")
    assert len(qc) == 2
    qc.to_qasm2()

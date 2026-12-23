"""
``stop`` and ``minimize`` in ``polypus.train`` and ``polypus.qml.train``
(issue #431, contract C-5).

``polypus.StopCriteria`` takes keyword-only fields and raises
``polypus.ConfigurationError`` for an invalid one. A ``stop`` that is not a
``StopCriteria`` or ``None``, and a ``minimize`` that is not a bool, raise
``TypeError`` before anything runs: with ``infrastructure="cunqa"``, before
``connect_to_infrastructure`` (and so ``qraise``) is reached.

The runs go on Aer with ``polypus_python.run_qcs`` replaced by a fake that
scores each circuit by its parameters and records every circuit, as in
``test_callback.py``. Each criterion, set to be met at the second iteration,
stops every optimizer there and names itself in ``stop_reason``; the
evaluation budget is passed by less than one iteration's batch; the callback
wins a stop at the same iteration. ``minimize=True`` on ``-f`` sends the
circuits that maximising ``f`` sends and reports every value negated. Criteria
that never fire leave a seeded result unchanged.
"""

import re
import sys

import pytest
from test_callback import (
    DIMENSIONS,
    FINAL_SHOTS,
    OPTIMIZERS,
    SHOTS,
    _assert_same_result,
    _circuit,
    _probability,
    _qml_candidate,
    _Stop,
    _vqc_candidate,
    _Watcher,
)
from test_callback import _method as _callback_method

# PyO3 names the argument in a note, which `match` reads only on Python 3.11 and
# later; before, the message has only the type it wanted.
MINIMIZE_TYPE_ERROR = (
    "minimize" if sys.version_info >= (3, 11) else "instance of 'bool'"
)


def _method(name):
    """The optimizer ``name`` of ``test_callback.py``, with SPSA measuring its
    parameters every iteration, so that a tolerance with any ``patience`` suits
    it."""
    import polypus

    if name == "spsa":
        return polypus.SPSA(max_iters=4, eval_interval=1)
    return _callback_method(name)


def _all_ones(bitstring):
    return float(all(b == "1" for b in bitstring))


def _no_all_ones(bitstring):
    return -_all_ones(bitstring)


def _train(method, *, infrastructure="local", expectation_function=_all_ones, **kwargs):
    import polypus

    return polypus.train(
        _circuit(),
        method,
        shots=SHOTS,
        n_qpus=1,
        dimensions=DIMENSIONS,
        expectation_function=expectation_function,
        infrastructure=infrastructure,
        nodes=1,
        cores_per_qpu=1,
        id="stop_criteria",
        backend="aer",
        seed=11,
        **kwargs,
    )


def _qml_train(
    method, *, infrastructure="local", expectation_function=_all_ones, **kwargs
):
    import polypus
    from qiskit.circuit import ParameterVector, QuantumCircuit

    x = ParameterVector("x", 1)
    theta = ParameterVector("theta", DIMENSIONS)
    feature_map = QuantumCircuit(1)
    feature_map.rx(x[0], 0)
    ansatz = QuantumCircuit(1)
    ansatz.ry(theta[0], 0)
    ansatz.rz(theta[1], 0)
    return polypus.qml.train(
        feature_map,
        ansatz,
        # One sample, so each candidate is one circuit.
        [[0.3]],
        method,
        shots=SHOTS,
        n_qpus=1,
        dimensions=DIMENSIONS,
        expectation_function=expectation_function,
        infrastructure=infrastructure,
        nodes=1,
        cores_per_qpu=1,
        id="stop_criteria_qml",
        seed=11,
        **kwargs,
    )


# The runner, how to read a recorded circuit's candidate, and its width.
ENTRY_POINTS = {
    "train": (_train, _vqc_candidate, DIMENSIONS),
    "qml.train": (_qml_train, _qml_candidate, 1),
}


@pytest.fixture
def sent(monkeypatch):
    """Replace the local seam with a fake that measures all ones on
    ``round(shots · p)`` shots, ``p`` a fixed function of the circuit's
    candidate, and record ``(candidate, shots)`` for every circuit in the
    order sent. The test sets ``sent.entry`` before running."""
    import polypus_python

    class Sent(list):
        entry = "train"

    record = Sent()

    def fake_run_qcs(infrastructure, **kwargs):
        _, candidate, width = ENTRY_POINTS[record.entry]
        shots, results = kwargs["shots"], []
        for qc in kwargs["qcs"]:
            params = candidate(qc)
            ones = round(shots * _probability(params))
            record.append((params, shots))
            results.append({"1" * width: ones, "0" * width: shots - ones})
        return [{k: v for k, v in r.items() if v} for r in results]

    monkeypatch.setattr(polypus_python, "run_qcs", fake_run_qcs)
    return record


@pytest.fixture
def seam_calls(monkeypatch):
    """Record every ``connect_to_infrastructure`` call (the one that raises
    CUNQA QPUs) and stop the run there."""
    import polypus_python

    calls = []

    def record(infrastructure, **kwargs):
        calls.append(infrastructure)
        raise _Stop

    monkeypatch.setattr(polypus_python, "connect_to_infrastructure", record)
    return calls


# ─────────────────────────────────────────────────────────────────────────────
# StopCriteria
# ─────────────────────────────────────────────────────────────────────────────


def test_unset_fields_never_stop_and_patience_defaults_to_twenty():
    import polypus

    stop = polypus.StopCriteria()
    assert stop.fitness_tolerance is None
    assert stop.parameter_tolerance is None
    assert stop.max_evaluations is None
    # Without a tolerance, nothing looks back.
    assert stop.patience is None
    assert repr(stop) == (
        "StopCriteria(fitness_tolerance=None, patience=None, "
        "parameter_tolerance=None, max_evaluations=None)"
    )
    assert polypus.StopCriteria(fitness_tolerance=0.1).patience == 20
    assert polypus.StopCriteria(parameter_tolerance=0.1).patience == 20


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"fitness_tolerance": 0.1},
        {"parameter_tolerance": 1e-3, "patience": 4},
        {"fitness_tolerance": 1e-3, "max_evaluations": 50},
    ],
)
def test_the_repr_builds_the_same_criteria(kwargs):
    import polypus

    stop = polypus.StopCriteria(**kwargs)
    assert eval(repr(stop), {"StopCriteria": polypus.StopCriteria}) == stop


def test_fields_read_back_and_compare_by_value():
    import polypus

    stop = polypus.StopCriteria(
        fitness_tolerance=1e-3,
        patience=5,
        parameter_tolerance=0.01,
        max_evaluations=100,
    )
    assert (
        stop.fitness_tolerance,
        stop.patience,
        stop.parameter_tolerance,
        stop.max_evaluations,
    ) == (1e-3, 5, 0.01, 100)
    assert stop == polypus.StopCriteria(
        fitness_tolerance=1e-3,
        patience=5,
        parameter_tolerance=0.01,
        max_evaluations=100,
    )
    assert stop != polypus.StopCriteria(fitness_tolerance=1e-3, patience=5)
    assert repr(stop) == (
        "StopCriteria(fitness_tolerance=0.001, patience=5, "
        "parameter_tolerance=0.01, max_evaluations=100)"
    )


def test_fields_are_keyword_only_and_read_only():
    import polypus

    with pytest.raises(TypeError):
        polypus.StopCriteria(1e-3)
    stop = polypus.StopCriteria(fitness_tolerance=1e-3)
    with pytest.raises(AttributeError):
        stop.patience = 3


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        (
            {"fitness_tolerance": -0.1},
            "invalid fitness_tolerance: must be finite and >= 0, got -0.1",
        ),
        (
            {"fitness_tolerance": float("nan")},
            "invalid fitness_tolerance: must be finite and >= 0, got NaN",
        ),
        (
            {"parameter_tolerance": float("inf")},
            "invalid parameter_tolerance: must be finite and >= 0, got inf",
        ),
        (
            {"fitness_tolerance": 0.1, "patience": 0},
            "patience must be an integer >= 1, got 0",
        ),
        (
            {"fitness_tolerance": 0.1, "patience": -1},
            "patience must be an integer >= 1, got -1",
        ),
        (
            {"fitness_tolerance": 0.1, "patience": 2**32},
            "patience must be at most 4294967295, got 4294967296",
        ),
        ({"max_evaluations": -1}, "max_evaluations must be an integer >= 1, got -1"),
        (
            {"max_evaluations": 2**64},
            "max_evaluations must be at most 18446744073709551615, "
            "got 18446744073709551616",
        ),
        (
            {"patience": 3, "max_evaluations": 10},
            "invalid patience: needs fitness_tolerance or parameter_tolerance",
        ),
        ({"max_evaluations": 0}, "max_evaluations must be an integer >= 1, got 0"),
    ],
)
def test_an_invalid_field_raises_configuration_error(kwargs, message):
    import polypus

    with pytest.raises(polypus.ConfigurationError, match=re.escape(message)):
        polypus.StopCriteria(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"fitness_tolerance": 0.1, "patience": True},
        {"max_evaluations": True},
        {"max_evaluations": 10.0},
    ],
)
def test_a_count_that_is_not_an_integer_raises_type_error(kwargs):
    import polypus

    with pytest.raises(TypeError):
        polypus.StopCriteria(**kwargs)


@pytest.mark.parametrize("name", ["fitness_tolerance", "parameter_tolerance"])
def test_a_complex_tolerance_is_a_type_error_naming_it(name):
    """As for every other real argument (C-5), not cut to its real part."""
    import numpy as np
    import polypus

    with pytest.raises(TypeError, match=name):
        polypus.StopCriteria(**{name: np.complex128(0.1)})


# ─────────────────────────────────────────────────────────────────────────────
# Validation, before anything runs
# ─────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("entry", ENTRY_POINTS)
class TestValidation:
    @pytest.mark.parametrize(
        ("value", "shown"),
        [
            ({"max_evaluations": 10}, "{'max_evaluations': 10} (of type dict)"),
            (10, "10 (of type int)"),
        ],
    )
    def test_a_stop_that_is_not_stop_criteria_raises_before_anything_runs(
        self, seam_calls, entry, value, shown
    ):
        import polypus

        run, _, _ = ENTRY_POINTS[entry]
        with pytest.raises(
            TypeError,
            match=re.escape(
                f"stop must be a polypus.StopCriteria or None, got {shown}"
            ),
        ):
            run(polypus.DE(), infrastructure="cunqa", stop=value)
        assert seam_calls == []

    @pytest.mark.parametrize("value", [1, "yes", None])
    def test_a_minimize_that_is_not_a_bool_raises_before_anything_runs(
        self, seam_calls, entry, value
    ):
        import polypus

        run, _, _ = ENTRY_POINTS[entry]
        with pytest.raises(TypeError, match=MINIMIZE_TYPE_ERROR) as raised:
            run(polypus.DE(), infrastructure="cunqa", minimize=value)
        assert "unexpected keyword" not in str(raised.value)
        assert seam_calls == []

    @pytest.mark.parametrize(
        "stop",
        [
            {"fitness_tolerance": 1e-3, "patience": 5},
            {"parameter_tolerance": 1e-3, "patience": 19},
        ],
    )
    def test_a_tolerance_spsa_cannot_see_raises_before_anything_runs(
        self, seam_calls, entry, stop
    ):
        import polypus

        run, _, _ = ENTRY_POINTS[entry]
        patience = stop["patience"]
        message = (
            "invalid patience: SPSA measures its best every eval_interval (20) "
            f"iterations, so a tolerance needs patience >= 20, got {patience}"
        )
        with pytest.raises(polypus.ConfigurationError, match=re.escape(message)):
            run(
                polypus.SPSA(eval_interval=20),
                infrastructure="cunqa",
                stop=polypus.StopCriteria(**stop),
            )
        assert seam_calls == []

    @pytest.mark.parametrize(
        "stop",
        [{"fitness_tolerance": 1e-3}, {"max_evaluations": 5}],
    )
    def test_a_stop_spsa_can_see_gets_to_the_seam(self, seam_calls, entry, stop):
        # The control for the test above: patience 20 by default.
        import polypus

        run, _, _ = ENTRY_POINTS[entry]
        with pytest.raises(_Stop):
            run(
                polypus.SPSA(eval_interval=20),
                infrastructure="cunqa",
                stop=polypus.StopCriteria(**stop),
            )
        assert seam_calls == ["cunqa"]

    @pytest.mark.parametrize("minimize", [False, True])
    @pytest.mark.parametrize("stop", [None, "criteria"])
    def test_valid_values_get_to_the_seam(self, seam_calls, entry, stop, minimize):
        # The control for the tests above.
        import polypus

        if stop == "criteria":
            stop = polypus.StopCriteria(max_evaluations=10)
        run, _, _ = ENTRY_POINTS[entry]
        with pytest.raises(_Stop):
            run(polypus.DE(), infrastructure="cunqa", stop=stop, minimize=minimize)
        assert seam_calls == ["cunqa"]


# ─────────────────────────────────────────────────────────────────────────────
# Stopping
# ─────────────────────────────────────────────────────────────────────────────


def _full_run(sent, entry, optimizer):
    """The run without criteria, and what its callback saw."""
    run, _, _ = ENTRY_POINTS[entry]
    sent.entry = entry
    watcher = _Watcher()
    result = run(_method(optimizer), callback=watcher)
    assert len(watcher.seen) >= 3, "the run has 3 iterations"
    return result, watcher.seen


@pytest.mark.parametrize("optimizer", OPTIMIZERS)
@pytest.mark.parametrize("entry", ENTRY_POINTS)
def test_criteria_that_never_fire_change_nothing(sent, entry, optimizer):
    import polypus

    run, _, _ = ENTRY_POINTS[entry]
    sent.entry = entry
    plain = run(_method(optimizer))
    circuits = list(sent)
    sent.clear()
    watched = run(
        _method(optimizer),
        stop=polypus.StopCriteria(max_evaluations=2**63),
        minimize=False,
    )
    _assert_same_result(watched, plain)
    assert (watched.stop_reason, watched.n_evaluations) == (
        plain.stop_reason,
        plain.n_evaluations,
    )
    assert list(sent) == circuits


@pytest.mark.parametrize("optimizer", OPTIMIZERS)
@pytest.mark.parametrize("entry", ENTRY_POINTS)
@pytest.mark.parametrize(
    ("field", "reason"),
    [
        ("fitness_tolerance", "fitness_tolerance"),
        ("parameter_tolerance", "parameter_tolerance"),
    ],
)
def test_a_tolerance_stops_the_run_and_names_itself(
    sent, entry, optimizer, field, reason
):
    import polypus

    full, seen = _full_run(sent, entry, optimizer)
    run, _, _ = ENTRY_POINTS[entry]
    watcher = _Watcher()
    # Any change over one iteration is below the tolerance.
    stop = polypus.StopCriteria(patience=1, **{field: 1e300})
    result = run(_method(optimizer), stop=stop, callback=watcher)
    assert result.stop_reason == reason
    assert result.converged
    assert result.fitness_history == full.fitness_history[:2]
    assert len(watcher.seen) == 2


@pytest.mark.parametrize("optimizer", OPTIMIZERS)
@pytest.mark.parametrize("entry", ENTRY_POINTS)
def test_the_budget_is_passed_by_less_than_one_batch(sent, entry, optimizer):
    import polypus

    full, seen = _full_run(sent, entry, optimizer)
    first, second = seen[0].evaluations, seen[1].evaluations
    budget = first + 1
    run, _, _ = ENTRY_POINTS[entry]
    result = run(_method(optimizer), stop=polypus.StopCriteria(max_evaluations=budget))
    assert result.stop_reason == "evaluation_budget"
    assert not result.converged
    assert result.fitness_history == full.fitness_history[:2]
    assert budget <= result.n_evaluations < budget + (second - first)


@pytest.mark.parametrize("optimizer", OPTIMIZERS)
@pytest.mark.parametrize("entry", ENTRY_POINTS)
def test_the_callback_wins_a_stop_at_the_same_iteration(sent, entry, optimizer):
    import polypus

    _, seen = _full_run(sent, entry, optimizer)
    run, _, _ = ENTRY_POINTS[entry]
    stop = polypus.StopCriteria(max_evaluations=seen[1].evaluations)
    result = run(_method(optimizer), stop=stop, callback=_Watcher(stop_at=2))
    assert result.stop_reason == "callback"
    assert not result.converged


@pytest.mark.parametrize("entry", ENTRY_POINTS)
def test_a_stop_still_sends_the_final_batch(sent, entry):
    import polypus

    run, _, _ = ENTRY_POINTS[entry]
    sent.entry = entry
    stop = polypus.StopCriteria(fitness_tolerance=1e300, patience=1)
    result = run(_method("rand1bin"), stop=stop, final_shots=FINAL_SHOTS)
    assert result.stop_reason == "fitness_tolerance"
    assert result.final_fitness is not None
    assert sent[-1][1] == FINAL_SHOTS


# ─────────────────────────────────────────────────────────────────────────────
# Minimizing
# ─────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("stop", [False, True])
@pytest.mark.parametrize("optimizer", OPTIMIZERS)
@pytest.mark.parametrize("entry", ENTRY_POINTS)
def test_minimizing_minus_f_is_maximizing_f_in_the_callers_sign(
    sent, entry, optimizer, stop
):
    import polypus

    run, _, _ = ENTRY_POINTS[entry]
    sent.entry = entry

    def train(expectation_function, minimize):
        watcher = _Watcher()
        result = run(
            _method(optimizer),
            expectation_function=expectation_function,
            minimize=minimize,
            final_shots=FINAL_SHOTS,
            callback=watcher,
            stop=polypus.StopCriteria(fitness_tolerance=1e-3, patience=2)
            if stop
            else None,
        )
        return result, watcher.seen

    maximized, seen_max = train(_all_ones, False)
    circuits = list(sent)
    sent.clear()
    minimized, seen_min = train(_no_all_ones, True)
    assert list(sent) == circuits, "the same circuits"
    assert minimized.best_params == maximized.best_params
    assert minimized.best_fitness == -maximized.best_fitness
    assert minimized.fitness_history == [-f for f in maximized.fitness_history]
    assert minimized.final_params == maximized.final_params
    assert minimized.final_fitness == -maximized.final_fitness
    assert (
        minimized.iterations_run,
        minimized.converged,
        minimized.stop_reason,
        minimized.n_evaluations,
    ) == (
        maximized.iterations_run,
        maximized.converged,
        maximized.stop_reason,
        maximized.n_evaluations,
    )
    assert [p.best_fitness for p in seen_min] == [-p.best_fitness for p in seen_max]
    assert [p.best_fitness for p in seen_min] == minimized.fitness_history

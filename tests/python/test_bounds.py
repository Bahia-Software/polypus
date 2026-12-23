"""
``bounds`` and ``bounds_mode`` in ``polypus.train`` and ``polypus.qml.train``
(issue #431, contract C-5).

A box that is not one ``(lower, upper)`` pair per dimension, an interval with
``lower >= upper`` or a non-finite end, an unknown ``bounds_mode``,
``bounds_mode="clip"`` without ``bounds``, and ``bounds`` next to an
explicitly set scalar ``bounds`` of PSO, QNG or Adam raise
``polypus.ConfigurationError`` before anything runs: with
``infrastructure="cunqa"``, before ``connect_to_infrastructure`` (and so
``qraise``) is reached. The batch tests read every candidate back from the
circuits the optimizer sends (``polypus_python.run_qcs`` replaced by a
recorder) and check that each lies in the box.
"""

import math
import re

import pytest
from test_initial_point import (
    DIMENSIONS,
    ENTRY_POINTS,
    OPTIMIZERS,
    _method,
    _record_batches,
    _Stop,
)

# Off-centre in both coordinates, narrower than every default step.
LOWER = [0.2, -2.5]
UPPER = [0.9, -2.0]
BOX = list(zip(LOWER, UPPER))


# Rotosolve's parameters have period 2π, so under "wrap" its box spans one.
WHOLE_PERIODS = [(lo, lo + 2 * math.pi) for lo in LOWER]


def _inside(candidate, box=BOX):
    # The recorded angles went through OpenQASM / Qiskit as text, so allow
    # for the last digit.
    return all(lo - 1e-9 <= x <= hi + 1e-9 for x, (lo, hi) in zip(candidate, box))


@pytest.fixture
def seam_calls(monkeypatch):
    """Record every ``connect_to_infrastructure`` call (the one that raises
    CUNQA QPUs) and stop the run there."""
    import polypus_python

    calls = []

    def record(infrastructure, **kwargs):
        calls.append((infrastructure, kwargs))
        raise _Stop

    monkeypatch.setattr(polypus_python, "connect_to_infrastructure", record)
    return calls


def _configuration_error():
    import polypus

    return polypus.ConfigurationError


@pytest.mark.parametrize("entry", ENTRY_POINTS)
class TestValidation:
    """Rejected at the edge, before any QPU is requested."""

    @pytest.mark.parametrize(
        ("bounds", "message"),
        [
            (
                [(0.0, 1.0)],
                "invalid bounds: must have one interval per dimension (2), got 1",
            ),
            (
                [(0.0, 1.0)] * 3,
                "invalid bounds: must have one interval per dimension (2), got 3",
            ),
            (
                [(0.0, 1.0), (2.0, 2.0)],
                "invalid bounds: lower must be below upper, got [2, 2] at index 1",
            ),
            (
                [(1.0, 0.5), (0.0, 1.0)],
                "invalid bounds: lower must be below upper, got [1, 0.5] at index 0",
            ),
            (
                [(0.0, 1.0), (0.0, float("nan"))],
                "invalid bounds: every value must be finite, got NaN at index 1",
            ),
            (
                [(0.0, 1.0), (float("-inf"), 0.0)],
                "invalid bounds: every value must be finite, got -inf at index 1",
            ),
            (
                [(0.0, float("inf")), (0.0, 1.0)],
                "invalid bounds: every value must be finite, got inf at index 0",
            ),
            (
                [(0.0, 1.0), (0.0, 1.0, 2.0)],
                "invalid bounds: every interval must be a (lower, upper) pair, got 3 values at index 1",
            ),
            (
                [(0.0,), (0.0, 1.0)],
                "invalid bounds: every interval must be a (lower, upper) pair, got 1 values at index 0",
            ),
        ],
    )
    def test_an_invalid_box_raises_before_anything_runs(
        self, seam_calls, entry, bounds, message
    ):
        import polypus

        run, _ = ENTRY_POINTS[entry]
        with pytest.raises(_configuration_error(), match=re.escape(message)):
            run(polypus.DE(), infrastructure="cunqa", bounds=bounds)
        assert seam_calls == []

    def test_a_complex_end_is_a_type_error_naming_its_position(self, seam_calls, entry):
        """As for every other real argument (C-5), not cut to its real part."""
        import numpy as np
        import polypus

        run, _ = ENTRY_POINTS[entry]
        bounds = [(0.0, 1.0), (0.0, np.complex128(1.0))]
        with pytest.raises(TypeError, match=re.escape("bounds[1][1]")):
            run(polypus.DE(), infrastructure="cunqa", bounds=bounds)
        assert seam_calls == []

    def test_an_unknown_mode_raises_before_anything_runs(self, seam_calls, entry):
        import polypus

        run, _ = ENTRY_POINTS[entry]
        with pytest.raises(
            _configuration_error(),
            match=re.escape(
                'invalid bounds_mode: must be "wrap" or "clip", got "periodic"'
            ),
        ):
            run(
                polypus.DE(), infrastructure="cunqa", bounds=BOX, bounds_mode="periodic"
            )
        assert seam_calls == []

    def test_clip_without_bounds_raises_before_anything_runs(self, seam_calls, entry):
        import polypus

        run, _ = ENTRY_POINTS[entry]
        with pytest.raises(
            _configuration_error(),
            match=re.escape('invalid bounds_mode: "clip" needs bounds'),
        ):
            run(polypus.DE(), infrastructure="cunqa", bounds_mode="clip")
        assert seam_calls == []

    @pytest.mark.parametrize("name", ["PSO", "QNG", "Adam"])
    def test_an_explicit_scalar_bounds_conflicts(self, seam_calls, entry, name):
        import polypus

        method = {
            "PSO": lambda: polypus.PSO(bounds=(-1.0, 1.0)),
            "QNG": lambda: polypus.QNG(lambda theta, a: 1.0, bounds=(-1.0, 1.0)),
            "Adam": lambda: polypus.Adam(bounds=(-1.0, 1.0)),
        }[name]()
        run, _ = ENTRY_POINTS[entry]
        with pytest.raises(
            _configuration_error(),
            match=re.escape(
                f"invalid bounds: {name}'s bounds and the per-parameter bounds cannot "
                f"both be set; leave {name}'s bounds unset"
            ),
        ):
            run(method, infrastructure="cunqa", bounds=BOX)
        assert seam_calls == []

    @pytest.mark.parametrize("name", ["PSO", "QNG", "Adam"])
    def test_a_scalar_bounds_set_after_construction_conflicts(
        self, seam_calls, entry, name
    ):
        import polypus

        method = {
            "PSO": polypus.PSO,
            "QNG": lambda: polypus.QNG(lambda theta, a: 1.0),
            "Adam": polypus.Adam,
        }[name]()
        method.bounds = (-1.0, 1.0)
        run, _ = ENTRY_POINTS[entry]
        with pytest.raises(_configuration_error(), match="cannot both be set"):
            run(method, infrastructure="cunqa", bounds=BOX)
        assert seam_calls == []

    def test_a_point_outside_a_clip_box_raises_before_anything_runs(
        self, seam_calls, entry
    ):
        import polypus

        run, _ = ENTRY_POINTS[entry]
        with pytest.raises(
            _configuration_error(),
            match=re.escape(
                "invalid initial_point: every value must lie within bounds [-2.5, -2], got -1.5 at index 1"
            ),
        ):
            run(
                polypus.DE(),
                infrastructure="cunqa",
                bounds=BOX,
                bounds_mode="clip",
                initial_point=[0.5, -1.5],
            )
        assert seam_calls == []

    def test_a_configuration_error_comes_first(self, seam_calls, entry):
        # As in Rust: the optimizer's configuration before the box's length.
        import polypus

        run, _ = ENTRY_POINTS[entry]
        with pytest.raises(
            _configuration_error(), match="population_size must be at least 4"
        ):
            run(
                polypus.DE(population_size=2),
                infrastructure="cunqa",
                bounds=[(0.0, 1.0)],
            )
        assert seam_calls == []

    @pytest.mark.parametrize("bounds", [0.5, (0.0, 1.0), "ab"])
    def test_a_box_that_is_not_pairs_raises_type_error(self, seam_calls, entry, bounds):
        import polypus

        run, _ = ENTRY_POINTS[entry]
        with pytest.raises(TypeError):
            run(polypus.DE(), infrastructure="cunqa", bounds=bounds)
        assert seam_calls == []

    @pytest.mark.parametrize("mode", ["wrap", "clip"])
    @pytest.mark.parametrize("shape", ["list", "tuple", "numpy"])
    def test_a_valid_box_gets_to_the_seam(self, seam_calls, entry, mode, shape):
        # The control for the tests above.
        import numpy as np
        import polypus

        bounds = {
            "list": [list(pair) for pair in BOX],
            "tuple": tuple(BOX),
            "numpy": np.array(BOX),
        }[shape]
        run, _ = ENTRY_POINTS[entry]
        with pytest.raises(_Stop):
            run(polypus.DE(), infrastructure="cunqa", bounds=bounds, bounds_mode=mode)
        assert len(seam_calls) == 1

    def test_rotosolve_under_wrap_needs_whole_periods(self, seam_calls, entry):
        import polypus

        run, _ = ENTRY_POINTS[entry]
        with pytest.raises(
            _configuration_error(),
            match=re.escape(
                "invalid bounds: under wrap every width must be a multiple of 2π, "
                "Rotosolve's period, got 0.7"
            ),
        ):
            run(polypus.Rotosolve(), infrastructure="cunqa", bounds=BOX)
        assert seam_calls == []
        with pytest.raises(_Stop):
            run(polypus.Rotosolve(), infrastructure="cunqa", bounds=WHOLE_PERIODS)
        assert len(seam_calls) == 1

    @pytest.mark.parametrize("name", ["PSO", "QNG", "Adam"])
    def test_an_unset_scalar_bounds_lets_the_box_through(self, seam_calls, entry, name):
        import polypus

        method = {
            "PSO": lambda: polypus.PSO(bounds=None),
            "QNG": lambda: polypus.QNG(lambda theta, a: 1.0),
            "Adam": polypus.Adam,
        }[name]()
        run, _ = ENTRY_POINTS[entry]
        with pytest.raises(_Stop):
            run(method, infrastructure="cunqa", bounds=BOX)
        assert len(seam_calls) == 1


@pytest.mark.parametrize("name", ["PSO", "QNG", "Adam"])
def test_the_scalar_bounds_still_reads_its_default(name):
    import polypus

    method = {
        "PSO": polypus.PSO,
        "QNG": lambda: polypus.QNG(lambda theta, a: 1.0),
        "Adam": polypus.Adam,
    }[name]()
    assert method.bounds == (-math.pi, math.pi)
    method.bounds = (-1.0, 2.0)
    assert method.bounds == (-1.0, 2.0)
    method.bounds = None
    assert method.bounds == (-math.pi, math.pi)


@pytest.mark.parametrize(
    ("name", "attribute", "start"),
    [
        ("PSO", "bounds", "Range the initial positions"),
        ("QNG", "bounds", "Range θ₀ is drawn from"),
        ("Adam", "bounds", "Range the initial parameters"),
        ("Adam", "rule", "How the gradient becomes a step"),
    ],
)
def test_each_property_keeps_its_own_docstring(name, attribute, start):
    import polypus

    doc = getattr(getattr(polypus, name), attribute).__doc__
    assert doc is not None and doc.startswith(start), doc


@pytest.mark.integration
@pytest.mark.vqc
class TestEveryCandidateInTheBox:
    """Every circuit the optimizer sends is bound to a point of the box, its
    probes and the final point included."""

    @pytest.mark.parametrize("entry", ENTRY_POINTS)
    @pytest.mark.parametrize("mode", ["wrap", "clip"])
    @pytest.mark.parametrize("name", OPTIMIZERS + ["external"])
    def test_every_candidate_lies_in_the_box(self, monkeypatch, entry, mode, name):
        run, candidate = ENTRY_POINTS[entry]
        batches = _record_batches(monkeypatch)
        if name == "external":
            import polypus
            from ask_tell_helpers import RandomSearch

            # Asks all over [0, 2π)², far outside the box.
            method = polypus.External(RandomSearch(DIMENSIONS, batches=3), 12)
        else:
            method = _method(name)
        box = WHOLE_PERIODS if (name, mode) == ("rotosolve", "wrap") else BOX
        result = run(method, bounds=box, bounds_mode=mode, final_shots=64)
        sent = [candidate(qc) for batch in batches for qc in batch]
        assert sent
        outside = [c for c in sent if not _inside(c, box)]
        assert outside == [], f"{name}: {outside[:3]}"
        assert _inside(result.best_params, box)

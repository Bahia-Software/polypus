"""
Seed reproducibility & run manifest — public-API end-to-end tests (contract C-7).

These exercise issue #34 / #56's acceptance criteria from Python:

* ``run_quantum_circuit(..., seed=...)`` on every *simulated* backend (native
  ``"polypus"`` and Aer, both under ``infrastructure="local"``): same seed ⇒
  identical counts; no seed ⇒ different counts; the effective seed and manifest
  are returned. A seed is rejected for ``infrastructure="qmio"`` (real hardware).
* ``train`` / ``qml.train`` seed: same seed ⇒ identical outcome; no seed ⇒
  different outcome; the outcome now exposes fitness / iterations / convergence
  / seed, and the ``DE``/``PSO``/``QNG``/``CMAES``/``Adam``/``SPSA``/``Rotosolve``
  ``seed`` field feeds the precedence. ``External`` has no ``seed`` field: its
  library owns its seed, and the run's seed fixes the shot sampling only.
* A seeded ``train`` replays bit-for-bit in a fresh interpreter, including costs
  whose count-weighted sums are inexact.

CUNQA's simulated QPUs (``infrastructure="cunqa"``) get the same seed forwarding
as Aer, offset per QPU. It is pinned against a fake CUNQA SDK in
``test_cunqa_run_flow.py`` and was checked on a real CUNQA 3.0.0 family with
the opt-in ``test_cunqa_real.py``; CI has no CUNQA, so there is no test here.

The native backend is fully seeded by Polypus, so its reproducibility tests need
no mocking; Aer is genuinely seeded too (via `seed_simulator`, forwarded across
the C-1 seam), so its tests run for real as well. ``qml.train`` additionally
mocks ``polypus_python.run_qcs`` to make the oracle's expectation values fixed
regardless of the (still-seeded) Aer sampling underneath, isolating the
assertions to the optimizer RNG that ``seed`` controls.
"""

import json
import subprocess
import sys

import pytest

# ─────────────────────────────────────────────────────────────────────────────
# run_quantum_circuit — native and Aer are seeded; qmio (real hardware) rejects
# ─────────────────────────────────────────────────────────────────────────────


def _uniform3():
    """3-qubit uniform superposition: eight outcomes, so two independent
    samplings differ with overwhelming probability (non-flaky inequality)."""
    import polypus

    return polypus.Circuit(3).h(0).h(1).h(2).measure_all()


@pytest.mark.integration
class TestRunQuantumCircuitSeed:
    @pytest.mark.parametrize("n_qpus", [1, 4])
    @pytest.mark.parametrize("backend_name", ["polypus", "aer"])
    def test_same_seed_reproduces_counts(self, backend_name, n_qpus):
        import polypus

        qc = _uniform3()
        kwargs = dict(
            shots=2000,
            infrastructure="local",
            backend=backend_name,
            n_qpus=n_qpus,
            seed=42,
        )
        r1 = polypus.run_quantum_circuit(qc, **kwargs)
        r2 = polypus.run_quantum_circuit(qc, **kwargs)
        assert r1.seed == 42 and r2.seed == 42
        # Both the per-QPU breakdown and the merged total replay exactly.
        assert r1.counts == r2.counts
        assert r1.merged_counts == r2.merged_counts

    @pytest.mark.parametrize("backend_name", ["polypus", "aer"])
    def test_no_seed_differs_across_calls(self, backend_name):
        import polypus

        qc = _uniform3()
        r1 = polypus.run_quantum_circuit(
            qc, shots=2000, infrastructure="local", backend=backend_name
        )
        r2 = polypus.run_quantum_circuit(
            qc, shots=2000, infrastructure="local", backend=backend_name
        )
        # An entropy seed is generated, reported, and fresh on every call.
        assert isinstance(r1.seed, int) and isinstance(r2.seed, int)
        assert r1.seed != r2.seed
        assert r1.counts != r2.counts

    def test_manifest_fields(self):
        import polypus

        qc = polypus.Circuit(2).h(0).cx(0, 1).measure_all()
        r = polypus.run_quantum_circuit(
            qc, shots=100, infrastructure="local", backend="polypus", seed=7
        )
        assert r.seed == 7
        assert r.backend == "polypus"
        # Only a QMIO run has a program format (the Rust tests pin that one).
        assert r.program_format is None
        assert r.infrastructure == "local"
        # The id keeps the human-readable `run_{n_qpus}_{infra}_` prefix but is
        # suffixed with a per-call UUID for uniqueness (see test_id_is_unique),
        # so only the stable prefix is asserted here.
        assert r.id.startswith("run_1_local_")
        assert isinstance(r.counts, list) and len(r.counts) == 1

    def test_id_is_unique_across_identical_calls(self):
        # Regression for #45: the auto-generated run id must be unique per call.
        # Two runs with identical arguments used to collide on `run_{n}_{infra}`,
        # which names SLURM families/allocations, temp files and log streams.
        import polypus

        qc = polypus.Circuit(2).h(0).cx(0, 1).measure_all()
        kwargs = dict(shots=100, infrastructure="local", backend="polypus", seed=7)
        r1 = polypus.run_quantum_circuit(qc, **kwargs)
        r2 = polypus.run_quantum_circuit(qc, **kwargs)
        assert r1.id.startswith("run_1_local_")
        assert r2.id.startswith("run_1_local_")
        assert r1.id != r2.id

    def test_seed_rejected_for_qmio(self):
        import polypus

        qc = polypus.Circuit(2).h(0).cx(0, 1).measure_all()
        with pytest.raises(ValueError, match="seed is not supported"):
            polypus.run_quantum_circuit(qc, shots=100, infrastructure="qmio", seed=1)

    def test_aer_without_seed_reports_entropy_seed(self):
        import polypus

        qc = polypus.Circuit(2).h(0).cx(0, 1).measure_all()
        r = polypus.run_quantum_circuit(
            qc, shots=100, infrastructure="local", backend="aer"
        )
        assert isinstance(r.seed, int)
        assert r.backend == "aer"


# ─────────────────────────────────────────────────────────────────────────────
# DE / PSO / QNG `seed` field (no backend needed)
# ─────────────────────────────────────────────────────────────────────────────


class TestOptimizerSeedField:
    def test_defaults_to_none(self):
        import polypus

        assert polypus.DE().seed is None
        assert polypus.PSO().seed is None
        assert polypus.QNG(lambda theta, a: 0.5).seed is None

    def test_getter_setter_roundtrip(self):
        import polypus

        de = polypus.DE(seed=5)
        assert de.seed == 5
        de.seed = 8
        assert de.seed == 8

    def test_cmaes_seed_field(self):
        import polypus

        assert polypus.CMAES().seed is None
        cmaes = polypus.CMAES(seed=5)
        assert cmaes.seed == 5
        cmaes.seed = 8
        assert cmaes.seed == 8

    def test_adam_seed_field(self):
        import polypus

        assert polypus.Adam().seed is None
        adam = polypus.Adam(seed=5)
        assert adam.seed == 5
        adam.seed = 8
        assert adam.seed == 8

    def test_spsa_seed_field(self):
        import polypus

        assert polypus.SPSA().seed is None
        spsa = polypus.SPSA(seed=5)
        assert spsa.seed == 5
        spsa.seed = 8
        assert spsa.seed == 8

    def test_rotosolve_seed_field(self):
        import polypus

        assert polypus.Rotosolve().seed is None
        rotosolve = polypus.Rotosolve(seed=5)
        assert rotosolve.seed == 5
        rotosolve.seed = 8
        assert rotosolve.seed == 8


# ─────────────────────────────────────────────────────────────────────────────
# train — native backend is fully reproducible from a single seed
# ─────────────────────────────────────────────────────────────────────────────


def _all_ones(bitstring):
    return float(all(b == "1" for b in bitstring))


@pytest.mark.integration
@pytest.mark.vqc
class TestTrainSeed:
    @staticmethod
    def _train(seed=None, method=None, ident="train_seed"):
        import polypus

        qc = polypus.Circuit(1).ry(0, polypus.Param(0)).measure_all()
        return polypus.train(
            qc,
            method or polypus.DE(generations=5, population_size=8, tolerance=1e-12),
            shots=256,
            n_qpus=1,
            dimensions=1,
            expectation_function=_all_ones,
            infrastructure="local",
            nodes=1,
            cores_per_qpu=1,
            id=ident,
            backend="polypus",
            seed=seed,
        )

    def test_same_seed_reproduces_outcome(self):
        r1 = self._train(seed=2024)
        r2 = self._train(seed=2024)
        assert r1.seed == 2024 and r2.seed == 2024
        assert r1.best_params == r2.best_params
        assert r1.best_fitness == r2.best_fitness
        assert r1.iterations_run == r2.iterations_run
        assert r1.converged == r2.converged
        # The full outcome is exposed now, not just the parameters (C-7).
        assert isinstance(r1.best_fitness, float)
        assert isinstance(r1.iterations_run, int)
        assert isinstance(r1.converged, bool)

    @pytest.mark.parametrize("strategy", ["shade", "lshade"])
    def test_same_seed_reproduces_adaptive_de(self, strategy):
        import polypus

        def method():
            return polypus.DE(
                generations=5, population_size=8, tolerance=1e-12, strategy=strategy
            )

        r1 = self._train(seed=2024, method=method(), ident="train_seed_strategy")
        r2 = self._train(seed=2024, method=method(), ident="train_seed_strategy")
        assert r1.seed == 2024 and r2.seed == 2024
        assert r1.best_params == r2.best_params
        assert r1.best_fitness == r2.best_fitness
        assert r1.iterations_run == r2.iterations_run
        assert r1.converged == r2.converged
        assert r1.fitness_history == r2.fitness_history

    def test_no_seed_differs_across_calls(self):
        r1 = self._train(seed=None, ident="train_seed_none")
        r2 = self._train(seed=None, ident="train_seed_none")
        assert r1.seed != r2.seed
        assert r1.best_params != r2.best_params

    def test_optimizer_field_seed_is_used(self):
        import polypus

        # No kwarg seed → the seed pinned on the optimizer object drives the run.
        m1 = polypus.DE(generations=5, population_size=8, tolerance=1e-12, seed=99)
        m2 = polypus.DE(generations=5, population_size=8, tolerance=1e-12, seed=99)
        r1 = self._train(seed=None, method=m1, ident="train_field_seed")
        r2 = self._train(seed=None, method=m2, ident="train_field_seed")
        assert r1.seed == 99 and r2.seed == 99
        assert r1.best_params == r2.best_params

    def test_kwarg_seed_overrides_field(self):
        import polypus

        # The explicit kwarg wins over the optimizer object's field.
        m = polypus.DE(generations=5, population_size=8, tolerance=1e-12, seed=1)
        r = self._train(seed=777, method=m, ident="train_override")
        assert r.seed == 777

    def test_id_is_unique_across_identical_calls(self):
        # Regression for #75: two training runs with byte-identical arguments —
        # crucially the same id="..." — must not share an effective id. The id
        # names SLURM families/allocations, temp files and log streams, so a
        # collision could make two concurrent runs clobber one another. The
        # supplied string is kept as a prefix and a UUID v4 is appended, so the
        # returned TrainResult.id differs from what was passed in.
        r1 = self._train(seed=7, ident="train_id")
        r2 = self._train(seed=7, ident="train_id")
        assert r1.id.startswith("train_id_")
        assert r2.id.startswith("train_id_")
        assert r1.id != r2.id

    # CMA-ES: the same seed replays the run on the same platform (C-7). Its
    # steps use the platform's libm, so no cross-platform golden values.
    @staticmethod
    def _cmaes(**kwargs):
        import polypus

        return polypus.CMAES(generations=6, tolerance=1e-12, restarts=1, **kwargs)

    def test_same_seed_reproduces_cmaes(self):
        r1 = self._train(seed=2024, method=self._cmaes(), ident="train_seed_cmaes")
        r2 = self._train(seed=2024, method=self._cmaes(), ident="train_seed_cmaes")
        assert r1.seed == 2024 and r2.seed == 2024
        assert r1.best_params == r2.best_params
        assert r1.best_fitness == r2.best_fitness
        assert r1.iterations_run == r2.iterations_run
        assert r1.converged == r2.converged
        assert r1.fitness_history == r2.fitness_history

    def test_no_seed_differs_across_cmaes_calls(self):
        r1 = self._train(seed=None, method=self._cmaes(), ident="train_cmaes_none")
        r2 = self._train(seed=None, method=self._cmaes(), ident="train_cmaes_none")
        assert r1.seed != r2.seed
        assert r1.best_params != r2.best_params

    def test_cmaes_field_seed_is_used_and_the_kwarg_wins(self):
        r1 = self._train(seed=None, method=self._cmaes(seed=99), ident="cmaes_field")
        r2 = self._train(seed=None, method=self._cmaes(seed=99), ident="cmaes_field")
        assert r1.seed == 99 and r2.seed == 99
        assert r1.best_params == r2.best_params
        r3 = self._train(seed=777, method=self._cmaes(seed=1), ident="cmaes_field")
        assert r3.seed == 777

    # Adam: the seed draws the initial θ; its finite-difference gradient then
    # follows the seeded shots.
    @staticmethod
    def _adam(**kwargs):
        import polypus

        return polypus.Adam(max_iters=4, tolerance=1e-12, **kwargs)

    def test_same_seed_reproduces_adam(self):
        r1 = self._train(seed=2024, method=self._adam(), ident="train_seed_adam")
        r2 = self._train(seed=2024, method=self._adam(), ident="train_seed_adam")
        assert r1.seed == 2024 and r2.seed == 2024
        assert r1.best_params == r2.best_params
        assert r1.best_fitness == r2.best_fitness
        assert r1.iterations_run == r2.iterations_run
        assert r1.converged == r2.converged
        assert r1.fitness_history == r2.fitness_history

    def test_adam_field_seed_is_used_and_the_kwarg_wins(self):
        r1 = self._train(seed=None, method=self._adam(seed=99), ident="adam_field")
        r2 = self._train(seed=None, method=self._adam(seed=99), ident="adam_field")
        assert r1.seed == 99 and r2.seed == 99
        assert r1.best_params == r2.best_params
        r3 = self._train(seed=777, method=self._adam(seed=1), ident="adam_field")
        assert r3.seed == 777

    # SPSA: the seed draws the initial θ and every perturbation. Its gains use
    # the platform's libm (`powf`), so, like CMA-ES, no cross-platform golden
    # values.
    @staticmethod
    def _spsa(**kwargs):
        import polypus

        return polypus.SPSA(max_iters=6, eval_interval=2, **kwargs)

    def test_same_seed_reproduces_spsa(self):
        r1 = self._train(seed=2024, method=self._spsa(), ident="train_seed_spsa")
        r2 = self._train(seed=2024, method=self._spsa(), ident="train_seed_spsa")
        assert r1.seed == 2024 and r2.seed == 2024
        assert r1.best_params == r2.best_params
        assert r1.best_fitness == r2.best_fitness
        assert r1.iterations_run == r2.iterations_run
        assert r1.converged == r2.converged
        assert r1.fitness_history == r2.fitness_history

    def test_no_seed_differs_across_spsa_calls(self):
        r1 = self._train(seed=None, method=self._spsa(), ident="train_spsa_none")
        r2 = self._train(seed=None, method=self._spsa(), ident="train_spsa_none")
        assert r1.seed != r2.seed
        assert r1.best_params != r2.best_params

    def test_spsa_field_seed_is_used_and_the_kwarg_wins(self):
        r1 = self._train(seed=None, method=self._spsa(seed=99), ident="spsa_field")
        r2 = self._train(seed=None, method=self._spsa(seed=99), ident="spsa_field")
        assert r1.seed == 99 and r2.seed == 99
        assert r1.best_params == r2.best_params
        r3 = self._train(seed=777, method=self._spsa(seed=1), ident="spsa_field")
        assert r3.seed == 777

    # Rotosolve: the seed draws the initial θ; the steps follow the seeded
    # shots. They call `atan2` and `hypot`, the platform's libm, so, like
    # CMA-ES, no cross-platform golden values.
    @staticmethod
    def _rotosolve(**kwargs):
        import polypus

        return polypus.Rotosolve(sweeps=4, reevaluate_every=2, tolerance=0, **kwargs)

    def test_same_seed_reproduces_rotosolve(self):
        r1 = self._train(seed=2024, method=self._rotosolve(), ident="seed_rotosolve")
        r2 = self._train(seed=2024, method=self._rotosolve(), ident="seed_rotosolve")
        assert r1.seed == 2024 and r2.seed == 2024
        assert r1.best_params == r2.best_params
        assert r1.best_fitness == r2.best_fitness
        assert r1.iterations_run == r2.iterations_run == 4
        assert r1.converged == r2.converged
        assert r1.fitness_history == r2.fitness_history

    def test_no_seed_differs_across_rotosolve_calls(self):
        r1 = self._train(seed=None, method=self._rotosolve(), ident="rotosolve_none")
        r2 = self._train(seed=None, method=self._rotosolve(), ident="rotosolve_none")
        assert r1.seed != r2.seed
        assert r1.best_params != r2.best_params

    def test_rotosolve_field_seed_is_used_and_the_kwarg_wins(self):
        method = self._rotosolve
        r1 = self._train(seed=None, method=method(seed=99), ident="rotosolve_field")
        r2 = self._train(seed=None, method=method(seed=99), ident="rotosolve_field")
        assert r1.seed == 99 and r2.seed == 99
        assert r1.best_params == r2.best_params
        r3 = self._train(seed=777, method=method(seed=1), ident="rotosolve_field")
        assert r3.seed == 777

    # External: the library owns its seed (here the random search's own), and
    # the run's seed fixes the shot sampling only.
    @staticmethod
    def _external(optimizer=None):
        import polypus
        from ask_tell_helpers import RandomSearch

        if optimizer is None:
            optimizer = RandomSearch(1, sizes=(4,), seed=3)
        return polypus.External(optimizer, 24)

    def test_same_seed_reproduces_external(self):
        r1 = self._train(seed=2024, method=self._external(), ident="seed_external")
        r2 = self._train(seed=2024, method=self._external(), ident="seed_external")
        assert r1.seed == 2024 and r2.seed == 2024
        assert r1.best_params == r2.best_params
        assert r1.best_fitness == r2.best_fitness
        assert r1.iterations_run == r2.iterations_run == 6
        assert r1.converged == r2.converged
        assert r1.fitness_history == r2.fitness_history

    def test_the_seed_fixes_only_the_shots_of_external(self):
        from ask_tell_helpers import RandomSearch

        first, second = RandomSearch(1, seed=3), RandomSearch(1, seed=3)
        self._train(seed=1, method=self._external(first), ident="external_shots")
        self._train(seed=2, method=self._external(second), ident="external_shots")
        # The same candidates, measured with other shots.
        assert first.asked == second.asked
        assert [v for _, v in first.told] != [v for _, v in second.told]

    def test_no_seed_draws_one_for_the_shots_of_external(self):
        from ask_tell_helpers import RandomSearch

        first, second = RandomSearch(1, seed=3), RandomSearch(1, seed=3)
        r1 = self._train(seed=None, method=self._external(first), ident="ext_none")
        r2 = self._train(seed=None, method=self._external(second), ident="ext_none")
        assert r1.seed != r2.seed
        assert [v for _, v in first.told] != [v for _, v in second.told]


# ─────────────────────────────────────────────────────────────────────────────
# qml.train — optimizer RNG and Aer sampling are both seeded; mock the backend
# to isolate the optimizer RNG assertions from Aer's own (also-seeded) noise
# ─────────────────────────────────────────────────────────────────────────────


@pytest.mark.integration
@pytest.mark.vqc
class TestQmlTrainSeed:
    @staticmethod
    def _patch_deterministic_backend(monkeypatch):
        import polypus_python

        # Fixed counts regardless of the circuit ⇒ a deterministic oracle, so
        # these assertions isolate the optimizer RNG that qml.train's seed
        # controls, independent of Aer's own (now also seeded, C-7) sampling.
        def fake_run_qcs(infrastructure, **kwargs):
            return [{"1": kwargs["shots"]} for _ in kwargs["qcs"]]

        monkeypatch.setattr(polypus_python, "run_qcs", fake_run_qcs)

    @staticmethod
    def _qml_train(seed, method=None):
        import numpy as np
        import polypus
        from qiskit.circuit.library import real_amplitudes, zz_feature_map

        feature_map = zz_feature_map(feature_dimension=2, reps=1)
        ansatz = real_amplitudes(num_qubits=2, reps=1)
        x_train = np.zeros((2, 2))
        return polypus.qml.train(
            feature_map,
            ansatz,
            x_train,
            method or polypus.DE(generations=3, population_size=6, tolerance=1e-12),
            shots=64,
            n_qpus=1,
            dimensions=len(ansatz.parameters),
            expectation_function=lambda b: sum(int(c) for c in b) / len(b),
            infrastructure="local",
            nodes=1,
            cores_per_qpu=1,
            id="qml_seed",
            seed=seed,
        )

    def test_same_seed_reproduces_outcome(self, monkeypatch):
        self._patch_deterministic_backend(monkeypatch)
        r1 = self._qml_train(123)
        r2 = self._qml_train(123)
        assert r1.seed == 123 and r2.seed == 123
        assert r1.best_params == r2.best_params
        assert r1.best_fitness == r2.best_fitness

    def test_no_seed_differs_across_calls(self, monkeypatch):
        self._patch_deterministic_backend(monkeypatch)
        r1 = self._qml_train(None)
        r2 = self._qml_train(None)
        assert r1.seed != r2.seed
        assert r1.best_params != r2.best_params

    def test_id_is_unique_across_identical_calls(self, monkeypatch):
        # Regression for #75, qml.train side: two runs with byte-identical
        # arguments — including the same id="qml_seed" — must not share an
        # effective id (which names the SLURM family/allocation, temp files and
        # log streams). The supplied string is kept as a prefix; a UUID v4 is
        # appended for uniqueness.
        self._patch_deterministic_backend(monkeypatch)
        r1 = self._qml_train(7)
        r2 = self._qml_train(7)
        assert r1.id.startswith("qml_seed_")
        assert r2.id.startswith("qml_seed_")
        assert r1.id != r2.id

    def test_same_seed_reproduces_cmaes(self, monkeypatch):
        import polypus

        self._patch_deterministic_backend(monkeypatch)

        def method():
            return polypus.CMAES(generations=3, tolerance=1e-12)

        r1 = self._qml_train(123, method())
        r2 = self._qml_train(123, method())
        assert r1.seed == 123 and r2.seed == 123
        assert r1.best_params == r2.best_params
        assert r1.best_fitness == r2.best_fitness
        assert r1.fitness_history == r2.fitness_history
        r3 = self._qml_train(None, method())
        assert r3.seed != 123
        assert r3.best_params != r1.best_params

    def test_same_seed_reproduces_adam(self, monkeypatch):
        import polypus

        self._patch_deterministic_backend(monkeypatch)

        def method():
            return polypus.Adam(max_iters=3, tolerance=1e-12)

        r1 = self._qml_train(123, method())
        r2 = self._qml_train(123, method())
        assert r1.seed == 123 and r2.seed == 123
        assert r1.best_params == r2.best_params
        assert r1.best_fitness == r2.best_fitness
        assert r1.fitness_history == r2.fitness_history
        r3 = self._qml_train(None, method())
        assert r3.seed != 123
        assert r3.best_params != r1.best_params

    def test_same_seed_reproduces_spsa(self, monkeypatch):
        import polypus

        self._patch_deterministic_backend(monkeypatch)

        def method():
            return polypus.SPSA(max_iters=3)

        r1 = self._qml_train(123, method())
        r2 = self._qml_train(123, method())
        assert r1.seed == 123 and r2.seed == 123
        assert r1.best_params == r2.best_params
        assert r1.best_fitness == r2.best_fitness
        assert r1.fitness_history == r2.fitness_history
        r3 = self._qml_train(None, method())
        assert r3.seed != 123
        assert r3.best_params != r1.best_params

    def test_same_seed_reproduces_rotosolve(self, monkeypatch):
        # The ZZ feature map's angles are no concern: only the ansatz is
        # trained, and real_amplitudes is one ry per parameter.
        import polypus

        self._patch_deterministic_backend(monkeypatch)

        def method():
            return polypus.Rotosolve(sweeps=2)

        r1 = self._qml_train(123, method())
        r2 = self._qml_train(123, method())
        assert r1.seed == 123 and r2.seed == 123
        assert r1.best_params == r2.best_params
        assert r1.best_fitness == r2.best_fitness
        assert r1.fitness_history == r2.fitness_history
        r3 = self._qml_train(None, method())
        assert r3.seed != 123
        assert r3.best_params != r1.best_params


# ─────────────────────────────────────────────────────────────────────────────
# Replay in a fresh interpreter — the seed alone must reproduce a run in another
# process, including costs whose count-weighted sums are inexact
# ─────────────────────────────────────────────────────────────────────────────

# One seeded native `train` per (cost kind, optimizer), printed as exact float
# hex. The per-bitstring costs are not dyadic, so a count-weighted sum rounds
# differently depending on the order its terms are added in, and Rust's HashMap
# iteration order changes from one process to the next. QNG's finite-difference
# gradient carries a last-bit difference in any fitness into the parameters.
_REPLAY = """
import json
import polypus

VALUES = {"000": 0.3, "001": 0.9, "010": 0.3, "011": 0.1,
          "100": 0.2, "101": 0.2, "110": 0.7, "111": 0.3}


def cost(bitstring):
    return VALUES[bitstring]


COSTS = {
    "callable": cost,
    "cached": polypus.CachedCost(cost),
    "qubo": polypus.Qubo(3, linear=[(0, 0.1), (1, 0.2), (2, 0.7)],
                         quadratic=[(0, 1, 0.3), (1, 2, 0.1), (0, 2, 0.2)]),
    "ising": polypus.Ising(3, fields=[(0, 0.1), (1, 0.2), (2, 0.7)],
                           couplings=[(0, 1, 0.3), (1, 2, 0.1), (0, 2, 0.2)]),
}
P = polypus.Param
circuit = (polypus.Circuit(3).ry(0, P(0)).ry(1, P(1)).ry(2, P(2))
           .cx(0, 1).cx(1, 2).measure_all())


def methods():
    yield "de", polypus.DE(generations=8, population_size=10, tolerance=1e-12,
                           patience=50)
    yield "qng", polypus.QNG(variance_function=lambda theta, a: 0.5, max_iters=6,
                             bounds=(0.0, 3.141592653589793), learning_rate=0.1)


out = {}
for kind, expectation_function in COSTS.items():
    for name, method in methods():
        r = polypus.train(circuit, method, shots=500, n_qpus=1, dimensions=3,
                          expectation_function=expectation_function,
                          infrastructure="local", nodes=1, cores_per_qpu=1,
                          id="replay", backend="polypus", seed=11)
        out.setdefault(kind, {})[name] = {
            "best_params": [v.hex() for v in r.best_params],
            "best_fitness": r.best_fitness.hex(),
            "fitness_history": [v.hex() for v in r.fitness_history],
        }
print(json.dumps(out))
"""


def _replay_in_fresh_interpreter():
    proc = subprocess.run(
        [sys.executable, "-c", _REPLAY], capture_output=True, text=True, timeout=300
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


@pytest.fixture(scope="module")
def two_replays():
    return _replay_in_fresh_interpreter(), _replay_in_fresh_interpreter()


@pytest.mark.integration
@pytest.mark.vqc
class TestReplayInFreshInterpreter:
    @pytest.mark.parametrize("kind", ["callable", "cached", "qubo", "ising"])
    def test_same_seed_reproduces_outcome(self, two_replays, kind):
        first, second = two_replays
        assert first[kind] == second[kind]

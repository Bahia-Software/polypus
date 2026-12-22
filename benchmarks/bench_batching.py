"""
Benchmark: batched vs per-circuit Aer submission through polypus.train.

The local backend submits each evaluation batch (population) in ONE
AerSimulator.run call (max_parallel_experiments=0 → parallel C++ execution,
GIL released). This script quantifies the gain against the legacy behaviour
(one Aer call per circuit), emulated via monkeypatching.

With ``--backend polypus`` it times the same training on the native backend
instead: only the batched row, since the per-circuit emulation patches Aer.

Each backend also times cases that isolate host-side work (#430): on Aer,
many small calls of the local seam, where building the simulator is a
visible share of a call, and the longest stall of a concurrent Python
thread while the deep narrow ansatz trains, which grows with any span the
backend holds the GIL without yielding it; on the native backend, that deep
narrow ansatz, whose binding and per-wave circuit copies outweigh its
simulation.

Usage:
    python benchmarks/bench_batching.py [--backend {aer,polypus}]
"""

import argparse
import statistics
import time

import polypus
import polypus_python.local as local_mod

POPULATION = 32
GENERATIONS = 10
N_QUBITS = 8
SHOTS = 1024
REPEATS = 3
# The deep narrow ansatz of the native case: few amplitudes, many gates.
DEEP_QUBITS = 4
DEEP_LAYERS = 200
DEEP_POPULATION = 64
# The small seam calls of the Aer case, timed one by one after a warm-up.
SEAM_WARMUP = 200
SEAM_CALLS = 2000
SEAM_QASM = (
    'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[1];\ncreg c[1];\n'
    "h q[0];\nmeasure q -> c;\n"
)


def ansatz():
    qc = polypus.Circuit(N_QUBITS)
    for q in range(N_QUBITS):
        qc.h(q)
    for q in range(N_QUBITS - 1):
        qc.rzz(q, q + 1, polypus.Param(0))
    for q in range(N_QUBITS):
        qc.rx(q, polypus.Param(1))
    qc.measure_all()
    return qc


def deep_ansatz():
    qc = polypus.Circuit(DEEP_QUBITS)
    for _ in range(DEEP_LAYERS):
        for q in range(DEEP_QUBITS):
            qc.ry(q, polypus.Param(0))
        for q in range(DEEP_QUBITS - 1):
            qc.cx(q, q + 1)
        for q in range(DEEP_QUBITS):
            qc.rz(q, polypus.Param(1))
    qc.measure_all()
    return qc


def train_once(run_id, backend, circuit=None, population=POPULATION):
    t0 = time.perf_counter()
    polypus.train(
        ansatz() if circuit is None else circuit,
        polypus.DE(
            generations=GENERATIONS, population_size=population, tolerance=1e-12
        ),
        shots=SHOTS,
        n_qpus=1,
        dimensions=2,
        expectation_function=lambda b: float(b.count("1")),
        infrastructure="local",
        nodes=1,
        cores_per_qpu=1,
        backend=backend,
        id=run_id,
    )
    return time.perf_counter() - t0


class UnbatchedSpy(local_mod.AerSimulator):
    """Emulate the legacy path: one Aer call per circuit."""

    def run(self, circuits, **kwargs):
        if isinstance(circuits, list) and len(circuits) > 1:
            jobs = [super(UnbatchedSpy, self).run([qc], **kwargs) for qc in circuits]
            return _MergedJob(jobs)
        return super().run(circuits, **kwargs)


class _MergedJob:
    def __init__(self, jobs):
        self.jobs = jobs

    def result(self):
        return _MergedResult([j.result() for j in self.jobs])


class _MergedResult:
    def __init__(self, results):
        self.results = results

    def get_counts(self, i):
        return self.results[i].get_counts(0)


def seam_calls_us(noise_model):
    """Microseconds of each of `SEAM_CALLS` local seam calls running a
    one-qubit circuit, after `SEAM_WARMUP` untimed ones, sorted."""
    import polypus_python

    def call():
        polypus_python.run_qcs(
            "local",
            qcs=[SEAM_QASM],
            shots=64,
            sim_method="automatic",
            max_parallel_experiments=1,
            noise_model=noise_model,
            seed=1,
        )

    for _ in range(SEAM_WARMUP):
        call()
    times = []
    for _ in range(SEAM_CALLS):
        t0 = time.perf_counter()
        call()
        times.append((time.perf_counter() - t0) * 1e6)
    return sorted(times)


def stalls_during_training_ms():
    """Train the deep narrow ansatz on Aer while another Python thread ticks
    every millisecond; return the gaps between its ticks, in ms, sorted.

    A gap well above the tick is a span in which that thread could not get
    the GIL: the interpreter hands it over every switch interval (5 ms), but
    native code holding it does not."""
    import threading

    gaps = []
    stop = threading.Event()

    def tick():
        last = time.perf_counter()
        while not stop.is_set():
            time.sleep(0.001)
            now = time.perf_counter()
            gaps.append((now - last) * 1e3)
            last = now

    ticker = threading.Thread(target=tick)
    ticker.start()
    try:
        train_once("bench_stall", "aer", deep_ansatz(), DEEP_POPULATION)
    finally:
        stop.set()
        ticker.join()
    return sorted(gaps)


def report(label, times):
    print(
        f"  {label:34s}: {min(times) * 1e3:9.2f} ms best, "
        f"{statistics.mean(times) * 1e3:9.2f} ms mean, "
        f"{statistics.pstdev(times) * 1e3:7.2f} ms sd"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--backend", choices=("aer", "polypus"), default="aer")
    backend = parser.parse_args().backend
    # The native runs take milliseconds, so they are repeated more.
    repeats = REPEATS if backend == "aer" else 10
    real_sim = local_mod.AerSimulator
    print(
        f"DE {GENERATIONS}x{POPULATION}, {N_QUBITS} qubits, {SHOTS} shots, "
        f"backend={backend}, best of {repeats}:"
    )

    rows = [("batched (current)", real_sim)]
    if backend == "aer":
        rows.append(("per-circuit (legacy)", UnbatchedSpy))
    results = {}
    for label, sim_cls in rows:
        local_mod.AerSimulator = sim_cls
        try:
            times = [
                train_once(f"bench_{label[:7]}_{i}", backend) for i in range(repeats)
            ]
        finally:
            local_mod.AerSimulator = real_sim
        results[label] = min(times)
        report(label, times)

    if backend == "aer":
        speedup = results["per-circuit (legacy)"] / results["batched (current)"]
        print(f"  {'speedup':34s}: {speedup:9.1f}x")
        from qiskit_aer.noise import NoiseModel, depolarizing_error

        noise = NoiseModel()
        noise.add_all_qubit_quantum_error(depolarizing_error(0.01, 1), ["h"])
        # Per call, since the wait for Aer's job thread makes some calls take
        # a multiple of the interpreter's switch interval (5 ms): the 10th
        # percentile is the call itself, the median shows how often that hit.
        for label, model in (
            ("seam call, 1 qubit", None),
            ("seam call, 1 qubit, noisy", noise),
        ):
            times = seam_calls_us(model)
            print(
                f"  {label:34s}: {times[len(times) // 10]:9.1f} us p10, "
                f"{statistics.median(times):9.1f} us median of {SEAM_CALLS}"
            )
        # One warm-up training, then the longest stall of each run and the
        # 99th percentile of all its gaps.
        stalls_during_training_ms()
        runs = [stalls_during_training_ms() for _ in range(5)]
        longest = [gaps[-1] for gaps in runs]
        p99 = [gaps[int(len(gaps) * 0.99)] for gaps in runs]
        label = f"Python thread stall, deep 4q x {DEEP_LAYERS}"
        print(
            f"  {label:34s}: {statistics.median(longest):9.2f} ms longest "
            f"(median of 5, range {min(longest):.2f}-{max(longest):.2f}), "
            f"{statistics.median(p99):7.2f} ms p99"
        )
    else:
        times = [
            train_once(f"bench_deep_{i}", backend, deep_ansatz(), DEEP_POPULATION)
            for i in range(repeats)
        ]
        report(
            f"deep {DEEP_QUBITS}q x {DEEP_LAYERS} layers, pop {DEEP_POPULATION}",
            times,
        )


if __name__ == "__main__":
    main()

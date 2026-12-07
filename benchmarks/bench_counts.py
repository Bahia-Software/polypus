"""
Benchmark: native training generations with a ``polypus.Qubo`` cost (issue #429).

Why it exists: issue #429 says the counts travel ``String``-keyed from the
native sampler to the cost observable, and proposes integer keys inside Rust.
It was found by review, not measured. Its Rust half,
``crates/polypus-evaluation/examples/counts_overhead.rs``, times each phase of
the path apart and estimates what integer keys could save; this script is the
end-to-end "before": what one generation of ``polypus.train`` costs a user, so
that a change can later be measured against it the same way.

Method. For each point — ``n`` qubits (``h`` on every qubit, a chain of
``rzz``, ``rx`` on every qubit, ``measure_all``: ``2n - 1`` parameters) and a
shot count — it runs ``polypus.train(infrastructure="local",
backend="polypus")`` with a dense ``polypus.Qubo`` over the ``n`` measured bits
(weights uniform in ``[-1, 1)``, fixed seed, ``scale=-1``) and DE with
``--population`` candidates for ``--generations`` generations, early stopping
off. A ``callback`` stamps the clock at the end of every generation; the time
of a generation is the gap between two stamps, so the first one (which also
holds the initial population and the run's setup) is reported apart. The
same seeded run is repeated until the point has at least ``--min-gaps``
generations and ``--min-seconds`` of them (a generation of a few qubits takes
well under a millisecond), at most ``--max-runs`` times. Each point reports
the median of the pooled generations and their coefficient of variation. ``--costs callable`` adds, as a reference, the same Qubo as a
Python function of the bitstring (the memoised callback path). One discarded
run warms the process up first.

``--compare A.json B.json`` prints two result files side by side (two runs,
two builds) with each point's ratio, to check that a point reproduces.

Usage:
    RAYON_NUM_THREADS=16 python benchmarks/bench_counts.py --label before \
        --out benchmarks/bench_counts_results
    python benchmarks/bench_counts.py --compare A.json B.json

    # quick smoke test
    python benchmarks/bench_counts.py --label smoke --qubits 4 --shots 100 \
        --generations 3

Needs the extension built in **release** (``maturin build --release``); run it
through SLURM on the cluster (bench_counts.sbatch), never on a login node.
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

SEED = 429


def ansatz(n: int):
    import polypus

    p = polypus.Param
    circuit = polypus.Circuit(n)
    for q in range(n):
        circuit = circuit.h(q)
    for q in range(n - 1):
        circuit = circuit.rzz(q, q + 1, p(q))
    for q in range(n):
        circuit = circuit.rx(q, p(n - 1 + q))
    return circuit.measure_all()


def qubo_terms(n: int):
    """Dense random Qubo over ``n`` variables, with a fixed seed per ``n``."""
    import numpy as np

    rng = np.random.default_rng(SEED + n)
    linear = [(i, float(w)) for i, w in enumerate(rng.uniform(-1.0, 1.0, n))]
    quadratic = [
        (i, j, float(rng.uniform(-1.0, 1.0))) for i in range(n) for j in range(i + 1, n)
    ]
    return linear, quadratic


def cost_function(kind: str, n: int):
    import polypus

    linear, quadratic = qubo_terms(n)
    if kind == "qubo":
        return polypus.Qubo(n, linear=linear, quadratic=quadratic, scale=-1.0)

    def qubo_value(bitstring: str) -> float:
        # Bit i is the i-th character from the right (C-3, little-endian).
        x = [bitstring[-1 - i] == "1" for i in range(n)]
        value = sum(w for i, w in linear if x[i])
        value += sum(w for i, j, w in quadratic if x[i] and x[j])
        return -value

    return qubo_value


def stats(samples: list) -> dict:
    """Median, coefficient of variation, and the interquartile range over the
    median (a spread that a few slow outliers do not dominate)."""
    mean = statistics.fmean(samples)
    median = statistics.median(samples)
    cv = statistics.stdev(samples) / mean if len(samples) > 1 and mean > 0 else 0.0
    iqr = 0.0
    if len(samples) > 1 and median > 0:
        q1, _, q3 = statistics.quantiles(samples, n=4)
        iqr = (q3 - q1) / median
    return {"median_s": median, "cv": cv, "iqr_rel": iqr}


def train_once(n: int, shots: int, kind: str, generations: int, population: int):
    """One seeded run: its end-of-generation stamps, start time and result."""
    import polypus

    stamps = []

    def callback(progress):
        stamps.append(time.perf_counter())

    method = polypus.DE(
        generations=generations,
        population_size=population,
        tolerance=1e-12,
        patience=generations + 1,
        seed=SEED,
    )
    start = time.perf_counter()
    result = polypus.train(
        ansatz(n),
        method,
        shots=shots,
        n_qpus=1,
        dimensions=2 * n - 1,
        expectation_function=cost_function(kind, n),
        infrastructure="local",
        nodes=1,
        cores_per_qpu=1,
        id="bench-counts",
        backend="polypus",
        seed=SEED,
        callback=callback,
    )
    total = time.perf_counter() - start
    if len(stamps) < 2:
        raise SystemExit("--generations must give at least two generations to time")
    return stamps, start, total, result


def measure(
    n: int,
    shots: int,
    kind: str,
    generations: int,
    population: int,
    min_gaps: int,
    min_seconds: float,
    max_runs: int,
) -> dict:
    gaps, firsts, totals = [], [], []
    evaluations = 0
    while len(totals) < max_runs and (len(gaps) < min_gaps or sum(gaps) < min_seconds):
        stamps, start, total, result = train_once(
            n, shots, kind, generations, population
        )
        gaps.extend(b - a for a, b in zip(stamps, stamps[1:]))
        firsts.append(stamps[0] - start)
        totals.append(total)
        evaluations = result.n_evaluations
    return {
        "qubits": n,
        "shots": shots,
        "cost": kind,
        "population": population,
        "generations": generations,
        "runs": len(totals),
        "evaluations": evaluations,
        "first_s": statistics.median(firsts),
        "generation": stats(gaps),
        "generation_samples_s": gaps,
        "total_s": statistics.median(totals),
    }


HEADER = (
    f"{'qubits':>6} {'shots':>7} {'cost':>8} {'gens':>4} {'runs':>4} {'evals':>6} "
    f"{'first_s':>9} {'gen_med_s':>10} {'gen_cv':>7} {'gen_iqr':>7} {'total_s':>9}"
)


def row(point: dict) -> str:
    return (
        f"{point['qubits']:>6} {point['shots']:>7} {point['cost']:>8} "
        f"{point['generations']:>4} {point['runs']:>4} {point['evaluations']:>6} "
        f"{point['first_s']:>9.4f} "
        f"{point['generation']['median_s']:>10.5f} {100 * point['generation']['cv']:>6.1f}% "
        f"{100 * point['generation']['iqr_rel']:>6.1f}% "
        f"{point['total_s']:>9.3f}"
    )


def compare(a_path: str, b_path: str) -> None:
    a = json.loads(Path(a_path).read_text())
    b = json.loads(Path(b_path).read_text())

    def key(point):
        return point["qubits"], point["shots"], point["cost"]

    b_points = {key(p): p for p in b["points"]}
    print(f"# A: {a['label']} ({a['sha']})  B: {b['label']} ({b['sha']})")
    print(
        f"{'qubits':>6} {'shots':>7} {'cost':>8} {'gen_A_s':>10} {'gen_B_s':>10} {'A/B':>6}"
    )
    for p in a["points"]:
        q = b_points.get(key(p))
        if q is None:
            continue
        ta, tb = p["generation"]["median_s"], q["generation"]["median_s"]
        print(
            f"{p['qubits']:>6} {p['shots']:>7} {p['cost']:>8} {ta:>10.5f} {tb:>10.5f} "
            f"{ta / tb:>5.2f}x"
        )


def git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return out.stdout.strip()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--label", help="name of this run (before, after, ...)")
    parser.add_argument("--qubits", type=int, nargs="+", default=[4, 8, 12, 16, 20, 24])
    parser.add_argument(
        "--shots", type=int, nargs="+", default=[100, 1_000, 10_000, 100_000]
    )
    parser.add_argument(
        "--costs", nargs="+", default=["qubo"], choices=["qubo", "callable"]
    )
    parser.add_argument("--generations", type=int, default=8)
    parser.add_argument("--population", type=int, default=32)
    parser.add_argument("--min-gaps", type=int, default=7)
    parser.add_argument("--min-seconds", type=float, default=1.0)
    parser.add_argument("--max-runs", type=int, default=200)
    parser.add_argument("--out", default="benchmarks/bench_counts_results")
    parser.add_argument("--compare", nargs=2, metavar=("A", "B"))
    args = parser.parse_args()

    if args.compare:
        compare(*args.compare)
        return 0
    if not args.label:
        parser.error("--label is required unless --compare is given")

    import polypus

    sha = git_sha()
    print(
        f"# label={args.label} polypus={polypus.__version__} sha={sha} "
        f"RAYON_NUM_THREADS={os.environ.get('RAYON_NUM_THREADS', '')} "
        f"cpus={len(os.sched_getaffinity(0))}"
    )
    print(f"# extension: {polypus.__file__}")
    # One discarded run warms the process up (rayon's thread pool, the
    # extension's first calls), so the first measured point is not inflated.
    train_once(4, 100, args.costs[0], 3, args.population)
    print(HEADER)
    points = []
    for n in args.qubits:
        for shots in args.shots:
            for kind in args.costs:
                point = measure(
                    n,
                    shots,
                    kind,
                    args.generations,
                    args.population,
                    args.min_gaps,
                    args.min_seconds,
                    args.max_runs,
                )
                points.append(point)
                print(row(point), flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    result = {
        "label": args.label,
        "version": polypus.__version__,
        "sha": sha,
        "rayon_num_threads": os.environ.get("RAYON_NUM_THREADS"),
        "cpus": len(os.sched_getaffinity(0)),
        "points": points,
    }
    (out / f"{args.label}.json").write_text(json.dumps(result, indent=2))
    print(f"# wrote {out / (args.label + '.json')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

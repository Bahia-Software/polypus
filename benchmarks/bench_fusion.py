"""
Benchmark: gate fusion (issues #131, #132 and #425) on the native statevector.

Why it exists: fusion is a *performance-only* change — `fusion=False` and
`fusion=True` compute the same state (verified elsewhere), fusion only reduces
how many full-buffer passes a gate sequence costs. docs/ENGINEERING.md §9 asks
that any such claim be backed by a benchmark in this directory, and the fused
machinery in `crates/polypus-sim/src/simulator.rs` is substantial, so the
speedup is also what justifies that complexity. This script measures it.

Method — the fair, confound-free comparison. Both arms come from the *same*
installed build: `polypus.statevector(qc, fusion=False)` is exactly the
pre-fusion gate-by-gate path, `fusion=True` is the fused one. Same binary, same
circuit, same node, one flag flipped — no rebuild between arms (which would drag
in compiler/inlining differences). The speedup reported is `t_unfused /
t_fused`.

A change to the fusion machinery itself (#425: a cost rule for what to
compose, declared gates expanded once and fused) *replaces* the fused path, so
it is compared across builds as well: each build is installed in its own
Python environment and passed as one ``--arm LABEL=PYTHON``, and every point
runs under every arm back to back, rotating which arm goes first from one
point to the next (the method of ``bench_kernels.py``). Each arm still times
both of its own paths, so the comparison of interest is ``t_fused_s`` of one
arm against the other's. The rebuild between arms is a confound (inlining and
code layout move with it): read differences of a few percent as noise.

Each (family, n) point runs in its **own subprocess** so a previous, differently
sized point cannot contaminate the next through allocator arena reuse (the same
isolation `bench_qft_memory.py` uses). Inside a point: a shared untimed warm-up,
then `--reps` timed reps per arm, interleaved (which arm goes first alternates
each rep) so slow drift hits both arms equally; the reported time is the
**median** rep.

Families, each chosen to exercise one fusion mechanism:

  * ``qft`` — the production QFT template (``polypus.circuits.templates.qft``), a
    real-world circuit whose phase columns are runs of diagonal ``cp`` gates: the
    diagonal-run fusion of #131.
  * ``trotter`` — a transverse-field-Ising-style cost layer: one Hadamard layer
    (so amplitudes are non-trivial), then ``--depth`` layers of ``rz`` on every
    qubit and ``rzz`` on a neighbour ring. A deep, purely diagonal stretch —
    #131's target (a QAOA cost layer / Trotterized ZZ·RZ evolution) — where the
    per-gate-pass vs one-fused-pass difference is largest.
  * ``hea`` — a hardware-efficient ansatz: ``--depth`` layers of ``rx``+``ry`` on
    every qubit then a ``cx`` brickwork. The rotations fuse with the ``cx`` they
    share a qubit with into one composed 2-qubit matrix: the connected-component
    fusion of #132.
  * ``declared`` — a gate the program declares, ``g a,b``, whose body is
    ``--depth`` repetitions of ``ry a; cx a,b; rz b`` (dense and diagonal
    mixed), called on every neighbour pair ``(q, q+1)``: before #425 a call
    bypassed fusion (its body went gate by gate); now it is expanded once per
    run. The cost rule composes no group of this body (each ``ry``–``cx``
    group weighs 5, and the diagonal ``rz`` closes it), so this family times
    the single expansion, the exchanged ``cx`` and the cost of the fused scan,
    not composition.
  * ``declared-dense`` — the same with a body of ``--depth`` repetitions of
    ``ry a; cx a,b; h b``: all dense, so the cost rule always composes it.
  * ``toffoli`` — a Hadamard layer, then ``--depth`` ladders of
    ``ccx(q, q+1, q+2)`` over the register: #425's multi-controlled exchange
    kernel, which replaced the 15-gate ``qelib1.inc`` lowering.

Fairness on SLURM (see bench_fusion.sbatch): run the whole sweep inside one
allocation so both arms of every point are on the identical node/CPUs, pin the
thread count (``RAYON_NUM_THREADS``) so the parallel kernels use the same width
in both arms, and prefer ``--exclusive`` so nothing else on the node perturbs
the timings. This script reads no resource knobs itself; it only records
``RAYON_NUM_THREADS`` into the output so a result file is self-describing.

Usage:
    RAYON_NUM_THREADS=16 python benchmarks/bench_fusion.py \
        --qubits 16 18 20 22 --out benchmarks/fusion_results

    # two builds, each installed in its own venv, interleaved point by point:
    RAYON_NUM_THREADS=4 python benchmarks/bench_fusion.py \
        --arm main=/path/venv-main/bin/python \
        --arm patched=/path/venv-branch/bin/python \
        --qubits 8 12 16 20 24 --out /tmp/fusion_4t

    # quick local smoke test:
    python benchmarks/bench_fusion.py --qubits 12 14 --reps 3 --smoke

Needs the extension built in **release** (perf claims are about release):
    CONDA_PREFIX=$CONDA_PREFIX maturin develop --release
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

# Per-family depth defaults, sized so a point finishes in seconds at the top of
# the default qubit range while still stacking enough passes that fusion's saved
# traffic is visible (fusion saves passes in proportion to depth). `qft` has no
# depth knob — its size is fixed by n.
_DEFAULT_DEPTH = {
    "trotter": 16,
    "hea": 8,
    "declared": 4,
    "declared-dense": 10,
    "toffoli": 4,
}

FAMILIES = ("qft", "trotter", "hea", "declared", "declared-dense", "toffoli")

# The body of the declared gate of `declared` / `declared-dense`, repeated
# `depth` times (`{k}` varies the angle from one repetition to the next).
_DECLARED_BODY = {
    "declared": "ry(0.{k}1) a; cx a,b; rz(0.3) b; ",
    "declared-dense": "ry(0.{k}1) a; cx a,b; h b; ",
}


def build_circuit(family: str, n: int, depth: int):
    """Build one benchmark circuit with the public `polypus` API."""
    import polypus
    from polypus.circuits import templates

    if family == "qft":
        # The production template, as end users call it: O(n^2) diagonal `cp`
        # gates in phase-column runs, the #131 diagonal-run target.
        return templates.qft(n, inverse=False, swaps=True)

    if family == "trotter":
        qc = polypus.Circuit(n)
        for q in range(n):
            qc = qc.h(q)
        for layer in range(depth):
            for q in range(n):
                qc = qc.rz(q, 0.1 + 0.01 * layer)
            for q in range(n):
                qc = qc.rzz(q, (q + 1) % n, 0.2 - 0.005 * layer)
        return qc

    if family == "hea":
        qc = polypus.Circuit(n)
        for layer in range(depth):
            for q in range(n):
                qc = qc.rx(q, 0.3 + 0.01 * layer).ry(q, -0.2 + 0.02 * q)
            for q in range(layer % 2, n - 1, 2):
                qc = qc.cx(q, q + 1)
        return qc

    if family in _DECLARED_BODY:
        # Declarations only come in through the importer.
        body = "".join(_DECLARED_BODY[family].format(k=k % 10) for k in range(depth))
        calls = "".join(f"g q[{q}],q[{q + 1}];\n" for q in range(n - 1))
        src = (
            'OPENQASM 2.0;\ninclude "qelib1.inc";\n'
            f"gate g a,b {{ {body}}}\nqreg q[{n}];\n{calls}"
        )
        return polypus.Circuit.from_qasm2(src)

    if family == "toffoli":
        qc = polypus.Circuit(n)
        for q in range(n):
            qc = qc.h(q)
        for _ in range(depth):
            for q in range(n - 2):
                qc = qc.ccx(q, q + 1, q + 2)
        return qc

    raise ValueError(f"unknown family {family!r}")


def run_point(family: str, n: int, depth: int, reps: int) -> dict:
    """Time both arms of one (family, n) point in this process. Interleaves the
    arms so any drift is shared, then reports each arm's median."""
    import polypus

    qc = build_circuit(family, n, depth)
    polypus.statevector(qc, fusion=False)  # shared warm-up, not timed
    polypus.statevector(qc, fusion=True)

    unfused, fused = [], []
    for i in range(reps):
        # Alternate which arm is timed first so a warming CPU never
        # systematically favours one arm.
        order = (False, True) if i % 2 == 0 else (True, False)
        for use_fusion in order:
            t0 = time.perf_counter()
            polypus.statevector(qc, fusion=use_fusion)
            dt = time.perf_counter() - t0
            (fused if use_fusion else unfused).append(dt)

    t_unfused = statistics.median(unfused)
    t_fused = statistics.median(fused)
    return {
        "family": family,
        "n": n,
        "depth": depth,
        "reps": reps,
        "t_unfused_s": t_unfused,
        "t_fused_s": t_fused,
        "speedup": (t_unfused / t_fused) if t_fused > 0 else float("nan"),
    }


def _worker() -> None:
    """Subprocess entry: run one point and print its result as JSON."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--depth", type=int, required=True)
    ap.add_argument("--reps", type=int, required=True)
    args = ap.parse_args(sys.argv[2:])
    print(json.dumps(run_point(args.family, args.n, args.depth, args.reps)))


def _probe() -> None:
    """Subprocess entry: report this interpreter's build."""
    import polypus

    print(
        json.dumps(
            {
                "module": polypus.__file__,
                "version": getattr(polypus, "__version__", "?"),
            }
        )
    )


def _run_json(cmd: list[str]) -> tuple[dict | None, str]:
    """Run a worker subprocess; return its JSON result, or None and stderr."""
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        return None, proc.stderr.strip()
    return json.loads(proc.stdout.strip().splitlines()[-1]), ""


def _parse_arms(specs: list[str]) -> list[tuple[str, str]]:
    """`LABEL=PYTHON` pairs, or this interpreter under the label "current"."""
    if not specs:
        return [("current", sys.executable)]
    arms = []
    for spec in specs:
        name, sep, python = spec.partition("=")
        if not sep or not name or not python:
            raise SystemExit(f"--arm expects LABEL=PYTHON, got {spec!r}")
        arms.append((name, python))
    if len({name for name, _ in arms}) != len(arms):
        raise SystemExit("--arm labels must be distinct")
    return arms


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--arm",
        action="append",
        default=[],
        metavar="LABEL=PYTHON",
        help="a build to time: a label and the Python that has it installed "
        "(repeat for each build; default: this interpreter)",
    )
    ap.add_argument(
        "--qubits",
        type=int,
        nargs="+",
        default=[16, 18, 20, 22],
        help="qubit counts to sweep (default: 16 18 20 22)",
    )
    ap.add_argument(
        "--families",
        nargs="+",
        default=list(FAMILIES),
        choices=FAMILIES,
        help="circuit families to run (default: all)",
    )
    ap.add_argument("--reps", type=int, default=5, help="timed reps per arm (median)")
    ap.add_argument(
        "--depth",
        type=int,
        default=None,
        help="layers of trotter/hea/toffoli, body repetitions of the declared "
        "families (default: per family, see _DEFAULT_DEPTH; ignored by qft)",
    )
    ap.add_argument(
        "--out", type=Path, default=None, help="write CSV + JSON here (prefix)"
    )
    ap.add_argument(
        "--smoke", action="store_true", help="tiny run to check the script works"
    )
    args = ap.parse_args()

    if args.smoke:
        args.reps = min(args.reps, 3)

    arms = _parse_arms(args.arm)
    threads = os.environ.get("RAYON_NUM_THREADS", "<unset: rayon uses all cores>")
    print(f"# gate-fusion benchmark  (RAYON_NUM_THREADS={threads})")
    builds = {}
    for name, python in arms:
        probe, err = _run_json([python, __file__, "--probe"])
        if probe is None:
            print(f"! arm {name} ({python}) cannot import polypus:\n{err}")
            return 1
        builds[name] = probe
        print(f"# arm {name}: {probe['module']} (version {probe['version']})")
    print(
        f"# {'arm':10} {'family':14} {'n':>3} {'depth':>5} {'t_unfused_s':>12} "
        f"{'t_fused_s':>10} {'speedup':>8}"
    )

    rows = []
    failed = 0
    point = 0
    for family in args.families:
        depth = args.depth if args.depth is not None else _DEFAULT_DEPTH.get(family, 1)
        for n in args.qubits:
            # Rotate the arm order point by point, so no arm always runs first
            # (or last) on a warming or cooling node.
            k = point % len(arms)
            point += 1
            for name, python in arms[k:] + arms[:k]:
                # Each point in its own subprocess: a fresh allocator per point,
                # so a bigger earlier point cannot skew a smaller later one.
                cmd = [
                    python,
                    __file__,
                    "--worker",
                    "--family",
                    family,
                    "--n",
                    str(n),
                    "--depth",
                    str(depth),
                    "--reps",
                    str(args.reps),
                ]
                row, err = _run_json(cmd)
                if row is None:
                    failed += 1
                    print(f"! {name} {family} n={n} FAILED:\n{err}", file=sys.stderr)
                    continue
                row["arm"] = name
                rows.append(row)
                print(
                    f"  {name:10} {row['family']:14} {row['n']:>3} {row['depth']:>5} "
                    f"{row['t_unfused_s']:>12.4f} {row['t_fused_s']:>10.4f} "
                    f"{row['speedup']:>7.2f}x"
                )

    if args.out is not None:
        out = args.out
        out.parent.mkdir(parents=True, exist_ok=True)
        json_path = out.with_suffix(".json")
        csv_path = out.with_suffix(".csv")
        json_path.write_text(
            json.dumps(
                {"rayon_num_threads": threads, "arms": builds, "rows": rows},
                indent=2,
            )
        )
        with csv_path.open("w") as f:
            f.write("arm,family,n,depth,reps,t_unfused_s,t_fused_s,speedup\n")
            for r in rows:
                f.write(
                    f"{r['arm']},{r['family']},{r['n']},{r['depth']},{r['reps']},"
                    f"{r['t_unfused_s']:.6f},{r['t_fused_s']:.6f},{r['speedup']:.4f}\n"
                )
        print(f"# wrote {csv_path} and {json_path}")

    # A failed point is skipped so the rest of the sweep still runs and is
    # saved, but the exit code must say the results have holes.
    if failed:
        print(f"! {failed} point(s) FAILED", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        _worker()
    elif len(sys.argv) > 1 and sys.argv[1] == "--probe":
        _probe()
    else:
        raise SystemExit(main())

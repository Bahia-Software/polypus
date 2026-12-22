"""
Benchmark: the dense gate kernels (issues #427 and #425) by target position.

Why it exists: `crates/polypus-sim/src/kernels.rs` has three dense kernels —
`apply_1q` (a full 2×2), `apply_controlled_1q` (a 2×2 on the control-set pairs)
and `apply_2q` (a full 4×4) — and they are the inner loop of every native
simulation. How a kernel walks the buffer depends on *where* its operands sit:
a low target pairs neighbouring amplitudes, a high one pairs the two halves of
the buffer, and a parallel kernel has to find enough independent work in both
cases. A change to how they walk the buffer (or to how they are compiled) is a
*performance-only* change — the state is bit-for-bit the same, which the
kernels' unit tests check — and docs/ENGINEERING.md §9 asks that the claim be
backed by a benchmark in this directory. This script measures it, per kernel
and per operand position. #425 added a fourth family, the multi-controlled
walk — `apply_mcx` (an exchange), `apply_mc_swap` and `apply_mc_1q` (a 2×2 on
the pairs with every control set) — which took over `x`, `cx` and `swap` and
the multi-controlled gates that were lowered to their `qelib1.inc` definitions
before.

Method — a before/after comparison of builds. A kernel or profile change
*replaces* the code, so there is no flag that runs both versions from one
binary (unlike `bench_fusion.py`). Each build is installed in its own Python
environment and passed as one ``--arm LABEL=PYTHON``; the script runs **every
arm on every point, back to back**, rotating which arm goes first from one
point to the next, so slow drift on the node hits all arms alike. Without
``--arm`` it times the installed build once, under ``--label``. The rebuild
between arms is an unavoidable confound (inlining and code layout can move
with it), so read differences of a few percent as noise, not signal.

Every circuit is simulated with ``polypus.statevector(qc, fusion=False)``: with
fusion on, neighbouring gates are composed into one matrix and would not reach
the kernel under test. Fusion off sends every gate to its own kernel.

Families (the gate, and the kernel it reaches since #425; before it, the
one in brackets):

  * ``h``, ``u`` — `apply_1q` (a real and a complex 2×2);
  * ``x`` — `apply_mcx` with no control (`apply_1q`);
  * ``cx`` — `apply_mcx` (`apply_controlled_1q`);
  * ``cu`` — `apply_controlled_1q` (a complex 2×2 with a phase);
  * ``rxx`` — `apply_2q` (a rotation);
  * ``swap`` — `apply_mc_swap` with no control (`apply_2q`);
  * ``ccx``, ``c3x``, ``c4x`` — `apply_mcx` (the `qelib1.inc` lowering);
  * ``cswap`` — `apply_mc_swap` (the lowering);
  * ``c3sqrtx`` — `apply_mc_1q` (the lowering).

The diagonal kernels are not timed here: #427 leaves them as they were (the
fused diagonal run's tile index keeps its checked ``+``, see
`block_diagonal_1q`). ``bench_fusion.py``'s ``qft`` and ``trotter`` families
exercise them.

Positions (the operands every gate of the circuit uses; ``k`` of them):

  * ``low`` — target ``0``; for ``k`` qubits ``(0, …, k - 1)``;
  * ``mid`` — target ``n // 2``; for ``k`` qubits ``(m, …, m + k - 1)`` with
    ``m = min(n // 2, n - k)``;
  * ``high`` — target ``n - 1``; for ``k`` qubits ``(n - k, …, n - 1)``;
  * ``span`` (two or more qubits) — one operand at each end, the others
    evenly spaced between them: ``(0, n - 1)`` for two.

A multi-qubit circuit alternates the operand order gate by gate (``cx(a, b)``
then ``cx(b, a)``; ``ccx(a, b, c)`` then ``ccx(c, b, a)``), so the target sits
at both ends of the operands in every point.

A circuit is ``--depth`` gates on one position, from ``|0…0⟩``: the dense
kernels do the same arithmetic whatever the amplitudes hold, and a preparation
layer would add gates on every other position to each point.

Each (family, position, n, arm) point runs in its **own subprocess** so a
previous, differently sized point cannot contaminate the next through allocator
arena reuse (the isolation `bench_fusion.py` uses). Inside a point: one untimed
warm-up, then ``--reps`` timed reps; the reported time is the **median** rep.

The script reads no resource knobs itself; it records ``RAYON_NUM_THREADS``
and each arm's gate-parallel threshold so a result file is self-describing.
Pin ``RAYON_NUM_THREADS`` (``bench_kernels.sbatch`` does). The threshold is read
through ``polypus.calibrate_parallel_threshold(force=False)``, which calibrates
and writes ``~/.cache/polypus`` when the cache has no entry for this machine
and thread count; all arms then share that entry, so they take the same
sequential/parallel split.

Reported times are **end to end**: one ``polypus.statevector`` call, including
the ``2^n`` allocation and the conversion to NumPy, not just the gates.
``ns_per_gate_amp`` is that median divided by ``depth · 2^n`` — a
size-normalised figure for comparing points and builds, not the kernel's
isolated per-gate cost.

Usage:
    # two builds, each installed in its own venv, interleaved point by point:
    RAYON_NUM_THREADS=16 python benchmarks/bench_kernels.py \
        --arm baseline=/path/venv-main/bin/python \
        --arm patched=/path/venv-branch/bin/python \
        --out /tmp/kernels_16t

    # the installed build only:
    RAYON_NUM_THREADS=16 python benchmarks/bench_kernels.py --label patched

    # quick local smoke test:
    python benchmarks/bench_kernels.py --smoke

Needs the extension built in **release** (perf claims are about release):
    maturin build --release --out dist && pip install dist/polypus_quantum-*.whl
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

# Family -> the kernel its gate reaches with fusion off (since #425).
FAMILIES = {
    "h": "apply_1q",
    "u": "apply_1q",
    "x": "apply_mcx",
    "cx": "apply_mcx",
    "cu": "apply_controlled_1q",
    "rxx": "apply_2q",
    "swap": "apply_mc_swap",
    "ccx": "apply_mcx",
    "c3x": "apply_mcx",
    "c4x": "apply_mcx",
    "cswap": "apply_mc_swap",
    "c3sqrtx": "apply_mc_1q",
}
# Family -> how many qubits its gate acts on.
ARITY = {
    "h": 1,
    "u": 1,
    "x": 1,
    "cx": 2,
    "cu": 2,
    "rxx": 2,
    "swap": 2,
    "ccx": 3,
    "cswap": 3,
    "c3x": 4,
    "c3sqrtx": 4,
    "c4x": 5,
}
POSITIONS = ("low", "mid", "high", "span")


def operands(family: str, position: str, n: int) -> tuple[int, ...]:
    """The operands every gate of a point uses (the first orientation)."""
    k = ARITY[family]
    if k == 1 and position == "span":
        raise ValueError(f"position {position!r} needs two operands")
    if position == "low":
        return tuple(range(k))
    if position == "mid":
        # Shifted down when the operands would run past the top qubit.
        start = min(n // 2, n - k)
        return tuple(range(start, start + k))
    if position == "high":
        return tuple(range(n - k, n))
    # span: one at each end, the rest evenly spaced between them.
    return tuple(round(i * (n - 1) / (k - 1)) for i in range(k))


def build_circuit(family: str, position: str, n: int, depth: int):
    """Build one benchmark circuit with the public `polypus` API."""
    import polypus

    if family not in FAMILIES:
        raise ValueError(f"unknown family {family!r}")

    ops = operands(family, position, n)
    qc = polypus.Circuit(n)
    for k in range(depth):
        if len(ops) == 1:
            (t,) = ops
            if family == "h":
                qc = qc.h(t)
            elif family == "x":
                qc = qc.x(t)
            else:
                qc = qc.u(t, 0.3 + 0.01 * k, -0.7, 1.1)
            continue
        # Alternate the operand order, so the target sits at both ends.
        q = ops if k % 2 == 0 else ops[::-1]
        if family == "cx":
            qc = qc.cx(*q)
        elif family == "cu":
            qc = qc.cu(*q, 0.3 + 0.01 * k, -0.7, 1.1, 0.2)
        elif family == "rxx":
            qc = qc.rxx(*q, 0.3 + 0.01 * k)
        elif family == "swap":
            qc = qc.swap(*q)
        elif family == "ccx":
            qc = qc.ccx(*q)
        elif family == "cswap":
            qc = qc.cswap(*q)
        elif family == "c3x":
            qc = qc.c3x(*q)
        elif family == "c3sqrtx":
            qc = qc.c3sqrtx(*q)
        else:
            qc = qc.c4x(*q)
    return qc


def run_point(family: str, position: str, n: int, depth: int, reps: int) -> dict:
    """Time one (family, position, n) point in this process; report its median."""
    import polypus

    qc = build_circuit(family, position, n, depth)
    polypus.statevector(qc, fusion=False)  # warm-up, not timed

    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        polypus.statevector(qc, fusion=False)
        times.append(time.perf_counter() - t0)

    t = statistics.median(times)
    return {
        "family": family,
        "kernel": FAMILIES[family],
        "position": position,
        "operands": "-".join(str(q) for q in operands(family, position, n)),
        "n": n,
        "depth": depth,
        "reps": reps,
        "t_median_s": t,
        "ns_per_gate_amp": t / (depth * (1 << n)) * 1e9,
    }


def _worker() -> None:
    """Subprocess entry: run one point and print its result as JSON."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True)
    ap.add_argument("--position", required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--depth", type=int, required=True)
    ap.add_argument("--reps", type=int, required=True)
    args = ap.parse_args(sys.argv[2:])
    print(
        json.dumps(run_point(args.family, args.position, args.n, args.depth, args.reps))
    )


def _probe() -> None:
    """Subprocess entry: report this interpreter's build and threshold.

    `calibrate_parallel_threshold` is the only public way to read the
    threshold, and it calibrates (and writes the cache) when there is no valid
    entry; see the module docstring. A measured value that was not cached is
    *not* what the workers resolve, so the flags are reported too."""
    import polypus

    info = polypus.calibrate_parallel_threshold(force=False)
    if info["reused_cache"]:
        source = "from cache"
    elif info["cache_written"]:
        source = "calibrated now"
    else:
        source = "measured but NOT cached: workers use the built-in default"
    print(
        json.dumps(
            {
                "module": polypus.__file__,
                "version": getattr(polypus, "__version__", "?"),
                "threshold": info["threshold"],
                "threshold_source": source,
            }
        )
    )


def _run_json(cmd: list[str]) -> tuple[dict | None, str]:
    """Run a worker subprocess; return its JSON result, or None and stderr."""
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        return None, proc.stderr.strip()
    return json.loads(proc.stdout.strip().splitlines()[-1]), ""


def _parse_arms(specs: list[str], label: str) -> list[tuple[str, str]]:
    """`LABEL=PYTHON` pairs, or this interpreter under `label`."""
    if not specs:
        return [(label or "current", sys.executable)]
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
        "(repeat for each build; default: this interpreter, under --label)",
    )
    ap.add_argument("--label", default="", help="label of the single default arm")
    ap.add_argument(
        "--qubits",
        type=int,
        nargs="+",
        default=[16, 20, 24],
        help="qubit counts to sweep (default: 16 20 24)",
    )
    ap.add_argument(
        "--families",
        nargs="+",
        default=list(FAMILIES),
        choices=list(FAMILIES),
        help="gate families to run (default: all)",
    )
    ap.add_argument(
        "--positions",
        nargs="+",
        default=list(POSITIONS),
        choices=POSITIONS,
        help="operand positions to run (default: all; `span` is two-qubit only)",
    )
    ap.add_argument("--reps", type=int, default=7, help="timed reps (median)")
    ap.add_argument(
        "--depth", type=int, default=32, help="gates per circuit (default: 32)"
    )
    ap.add_argument(
        "--out", type=Path, default=None, help="write CSV + JSON here (prefix)"
    )
    ap.add_argument(
        "--smoke", action="store_true", help="tiny run to check the script works"
    )
    args = ap.parse_args()

    if args.smoke:
        args.qubits = [8, 12]
        args.reps = min(args.reps, 3)
        args.depth = min(args.depth, 4)

    arms = _parse_arms(args.arm, args.label)
    threads = os.environ.get("RAYON_NUM_THREADS", "<unset: rayon uses all cores>")
    print(f"# dense-kernel benchmark  (RAYON_NUM_THREADS={threads})")

    builds = {}
    for name, python in arms:
        probe, err = _run_json([python, __file__, "--probe"])
        if probe is None:
            print(f"! arm {name} ({python}) cannot import polypus:\n{err}")
            return 1
        builds[name] = probe
        print(
            f"# arm {name}: {probe['module']} (version {probe['version']}), "
            f"parallel threshold={probe['threshold']} ({probe['threshold_source']})"
        )
    print(
        f"# {'arm':10} {'family':7} {'position':8} {'ops':>11} {'n':>3} "
        f"{'t_median_s':>11} {'ns/gate/amp':>12}"
    )

    rows = []
    failed = 0
    point = 0
    for family in args.families:
        for position in args.positions:
            if ARITY[family] == 1 and position == "span":
                continue
            for n in args.qubits:
                # Rotate the arm order point by point, so no arm always runs
                # first (or last) on a warming or cooling node.
                k = point % len(arms)
                point += 1
                for name, python in arms[k:] + arms[:k]:
                    # Each point in its own subprocess: a fresh allocator per
                    # point, so an earlier point cannot skew a later one.
                    cmd = [
                        python,
                        __file__,
                        "--worker",
                        "--family",
                        family,
                        "--position",
                        position,
                        "--n",
                        str(n),
                        "--depth",
                        str(args.depth),
                        "--reps",
                        str(args.reps),
                    ]
                    row, err = _run_json(cmd)
                    if row is None:
                        failed += 1
                        print(
                            f"! {name} {family} {position} n={n} FAILED:\n{err}",
                            file=sys.stderr,
                        )
                        continue
                    row["arm"] = name
                    rows.append(row)
                    print(
                        f"  {name:10} {family:7} {position:8} {row['operands']:>11} "
                        f"{n:>3} {row['t_median_s']:>11.5f} "
                        f"{row['ns_per_gate_amp']:>12.3f}"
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
            f.write(
                "arm,family,kernel,position,operands,n,depth,reps,"
                "t_median_s,ns_per_gate_amp\n"
            )
            for r in rows:
                f.write(
                    f"{r['arm']},{r['family']},{r['kernel']},{r['position']},"
                    f"{r['operands']},{r['n']},{r['depth']},{r['reps']},"
                    f"{r['t_median_s']:.6f},{r['ns_per_gate_amp']:.4f}\n"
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

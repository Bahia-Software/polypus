#!/bin/bash
# SLURM batch job for the counts-overhead measurement of issue #429: the Rust
# phase timings (crates/polypus-evaluation/examples/counts_overhead.rs) and the
# end-to-end training generations (benchmarks/bench_counts.py), one after the
# other on the same node and CPUs, into one directory.
#
# The Python half uses the wheel installed for PYTHON, or installs WHEEL into
# it first when WHEEL is set. Build the wheel first (release; from the
# repository root):
#   maturin build --release --out dist
#
# Submit:
#   sbatch benchmarks/bench_counts.sbatch
#   WHEEL=dist/polypus_quantum-...whl PYTHON=venv/bin/python sbatch benchmarks/bench_counts.sbatch
# Override the sweep: QUBITS="4 8 12" SHOTS="100 1000" REPEATS=7 GENERATIONS=8
# Skip a half: SKIP_RUST=1 or SKIP_PYTHON=1
#
# Everything it writes is ignored by git: the job log (slurm-<id>.out) and
# the results directory (benchmarks/bench_counts_<id>/).
#
#SBATCH --job-name=polypus_counts
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=slurm-%j.out
##SBATCH --exclusive

set -euo pipefail

# ---- knobs (override from the environment at submit time) --------------------
QUBITS="${QUBITS:-4 8 12 16 20 24}"
SHOTS="${SHOTS:-100 1000 10000 100000}"
REPEATS="${REPEATS:-7}"
MIN_REP_MS="${MIN_REP_MS:-50}"
GENERATIONS="${GENERATIONS:-8}"
POPULATION="${POPULATION:-32}"
THREADS="${THREADS:-${SLURM_CPUS_PER_TASK:-${SLURM_CPUS_ON_NODE:-$(nproc)}}}"
OUT="${OUT:-benchmarks/bench_counts_${SLURM_JOB_ID:-local}}"
LABEL="${LABEL:-before}"
PYTHON="${PYTHON:-python}"

# ---- environment ------------------------------------------------------------
# The example links libpython, like the crate's tests: put the library
# directory of PYTHON's installation on the loader path (or set LIBPYTHON_DIR),
# and build with that same interpreter (its environment active, or PYO3_PYTHON).
LIBPYTHON_DIR="${LIBPYTHON_DIR:-$("$PYTHON" -c 'import sysconfig; print(sysconfig.get_config_var("LIBDIR"))')}"
export LD_LIBRARY_PATH="$LIBPYTHON_DIR:${LD_LIBRARY_PATH:-}"
# The example's batch pool and the extension's pool: every CPU of the job. The
# example times its phases in a pool of its own, one thread by default.
export RAYON_NUM_THREADS="$THREADS"

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p "$OUT"
echo "# node=$(hostname)  sha=$(git rev-parse HEAD)  RAYON_NUM_THREADS=$RAYON_NUM_THREADS"
echo "# qubits='$QUBITS' shots='$SHOTS' repeats=$REPEATS generations=$GENERATIONS population=$POPULATION out=$OUT"

if [ -z "${SKIP_RUST:-}" ]; then
    comma() { echo "$1" | tr ' ' ','; }
    cargo run --locked --release -p polypus-evaluation --example counts_overhead -- \
        --qubits "$(comma "$QUBITS")" --shots "$(comma "$SHOTS")" \
        --repeats "$REPEATS" --min-rep-ms "$MIN_REP_MS" --population "$POPULATION" \
        --json "$OUT/rust.json" | tee "$OUT/rust.txt"
fi

if [ -z "${SKIP_PYTHON:-}" ]; then
    if [ -n "${WHEEL:-}" ]; then
        "$PYTHON" -m pip install --quiet --force-reinstall --no-deps "$WHEEL"
    fi
    "$PYTHON" benchmarks/bench_counts.py --label "$LABEL" \
        --qubits $QUBITS --shots $SHOTS --generations "$GENERATIONS" \
        --population "$POPULATION" --out "$OUT"
fi
echo "# done -> $OUT"

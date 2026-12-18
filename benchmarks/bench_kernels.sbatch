#!/bin/bash
# SLURM batch job for the dense-kernel benchmark (benchmarks/bench_kernels.py).
#
# Fairness by construction: the whole sweep runs inside ONE allocation, and
# bench_kernels.py runs every arm (build) on every point back to back, so all
# arms execute on the identical node and CPUs, close in time. The rayon thread
# count is pinned so the parallel kernels use the same width in every arm, and
# the task is bound to whole cores.
#
# The arms are builds you have already installed, each in its own Python
# environment (so installing one cannot replace another):
#
#   python -m venv --system-site-packages /path/venv-main
#   /path/venv-main/bin/pip install --no-deps --force-reinstall <main wheel>
#   ... the same for the branch, then:
#
# Submit:   ARMS="main=/path/venv-main/bin/python branch=/path/venv-branch/bin/python" \
#               sbatch benchmarks/bench_kernels.sbatch
# Override: THREADS=1 QUBITS="20 24" REPS=9 ARMS="..." sbatch benchmarks/bench_kernels.sbatch
# Subset:   FAMILIES="x cx swap ccx cswap c3x c3sqrtx c4x" ARMS="..." sbatch benchmarks/bench_kernels.sbatch
# Without ARMS it times the `python` on PATH once, under the label "current".
#
#SBATCH --job-name=polypus_kernels
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=benchmarks/kernels_%j.out
# On a dedicated cluster (e.g. CESGA) prefer whole-node exclusivity for the
# lowest-noise timings — uncomment the next line and raise --cpus-per-task to
# the node's core count. Left off here so the job schedules on a shared node;
# fairness *between the arms* does not depend on it (see the header).
##SBATCH --exclusive

set -euo pipefail

# ---- knobs (override from the environment at submit time) --------------------
ARMS="${ARMS:-}"
QUBITS="${QUBITS:-16 20 24}"
REPS="${REPS:-7}"
DEPTH="${DEPTH:-32}"
FAMILIES="${FAMILIES:-}"  # default: every family bench_kernels.py knows
# Pin the rayon width, so every arm is timed with the same parallelism. Set
# THREADS=1 to time the sequential kernels (keep --cpus-per-task: the other
# cores stay idle instead of hosting someone else's memory traffic).
THREADS="${THREADS:-${SLURM_CPUS_PER_TASK:-${SLURM_CPUS_ON_NODE:-$(nproc)}}}"
OUT="${OUT:-benchmarks/kernels_${SLURM_JOB_ID:-local}}"
CONDA_PREFIX_DIR="${CONDA_PREFIX_DIR:-$HOME/miniconda3}"

# ---- environment ------------------------------------------------------------
export LD_LIBRARY_PATH="$CONDA_PREFIX_DIR/lib:${LD_LIBRARY_PATH:-}"
export RAYON_NUM_THREADS="$THREADS"

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"

echo "# node=$(hostname)  cpus_on_node=${SLURM_CPUS_ON_NODE:-?}  RAYON_NUM_THREADS=$RAYON_NUM_THREADS"
echo "# qubits='$QUBITS'  reps=$REPS  depth=$DEPTH  families='${FAMILIES:-all}'  out=$OUT"

arm_args=()
for arm in $ARMS; do
    arm_args+=(--arm "$arm")
done
family_args=()
if [[ -n "$FAMILIES" ]]; then
    family_args=(--families $FAMILIES)
fi

# ---- run --------------------------------------------------------------------
srun --cpu-bind=cores python benchmarks/bench_kernels.py \
    "${arm_args[@]}" \
    "${family_args[@]}" \
    --qubits $QUBITS \
    --reps "$REPS" \
    --depth "$DEPTH" \
    --out "$OUT"

echo "# done -> ${OUT}.csv / ${OUT}.json"

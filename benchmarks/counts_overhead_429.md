# What String-keyed counts cost on the native training path (issue #429)

Issue #429 says the counts travel `String`-keyed from the native sampler to the
cost observable, and proposes integer keys inside Rust. It came from a code
review, not from a measurement. This report gives the measurement: it is the
data for the choice between an additive integer path (**B**), replacing
`Counts` across the backend trait (**C**, breaking) and leaving the path as it
is (**no-go**). It does not make that choice.

Two programs produced it:

- **R** — `crates/polypus-evaluation/examples/counts_overhead.rs`: times each
  phase of one native training generation apart, per circuit, beside an
  integer-keyed prototype written only inside the example, and both as whole
  generations. Before timing each point it checks that the prototype computes
  what the real path does, and aborts otherwise (the module docs list the
  checks; every one passed at every point below).
- **P** — `benchmarks/bench_counts.py`: times `polypus.train` end to end, the
  "before" a later change will be measured against.

## Setup

| | |
|---|---|
| Code measured | `04d658f` (`main`, polypus 0.9.0) |
| Machine | a shared SLURM compute node, Intel Core i9-13900, the job's 16 CPUs (`-c 16`), Linux 6.8 |
| Toolchain | rustc 1.99.1, release profile; Python 3.13.13; the wheel of `04d658f` built with `maturin build --release`, installed in its own venv (`--system-site-packages`) |
| Threads | R phases: a rayon pool of 1 thread (CPU cost of each phase). R whole generations and P: 16 threads (`RAYON_NUM_THREADS=16`) |
| Circuit | `n` qubits: `h` on every qubit, a chain of `rzz`, `rx` on every qubit, `measure_all` (`2n − 1` angles, fixed seed) |
| Cost | a dense random Qubo over the `n` measured bits, `scale = −1`, fixed seed (R and P draw different weights; both dense) |
| Population | 32 candidates (one circuit each) |
| Sweep | `n ∈ {4, 8, 12, 16, 20, 24}` × shots `∈ {10², 10³, 10⁴, 10⁵}` |
| R repetitions | 5 per phase and per whole generation, each at least 50 ms of repeated calls (calibrated); median |
| P | DE, population 32, 8 generations, early stopping off; seeded runs repeated until at least 7 generations and 1 s were pooled (at most 200 runs); median per generation; two independent jobs (2026-12-04); the `n = 4` rows come from two more jobs on the node in exclusive use (`sbatch --exclusive`, 2026-12-07, same sha and wheel build) |

Commands, from the repository root (one job per line; the sbatch file sets
`LD_LIBRARY_PATH` to the conda environment's `lib`, as the crate's tests
need):

```bash
SKIP_PYTHON=1 REPEATS=5 sbatch benchmarks/bench_counts.sbatch
SKIP_RUST=1 LABEL=run1 PYTHON=<venv>/bin/python sbatch benchmarks/bench_counts.sbatch
SKIP_RUST=1 LABEL=run2 PYTHON=<venv>/bin/python sbatch benchmarks/bench_counts.sbatch
SKIP_RUST=1 QUBITS=4 LABEL=run1 PYTHON=<venv>/bin/python sbatch --exclusive benchmarks/bench_counts.sbatch
SKIP_RUST=1 QUBITS=4 LABEL=run2 PYTHON=<venv>/bin/python sbatch --exclusive benchmarks/bench_counts.sbatch
python benchmarks/bench_counts.py --compare benchmarks/bench_counts_<run1 job>/run1.json benchmarks/bench_counts_<run2 job>/run2.json
```

R alone, outside SLURM's wrapper:
`cargo run --locked --release -p polypus-evaluation --example counts_overhead -- --qubits 4,8,12,16,20,24 --shots 100,1000,10000,100000 --repeats 5 --min-rep-ms 50 --population 32 --json <out>/rust.json`.
The `--compare` line is run once per pair of P jobs. The R sweep took
2586 s; one full P job about 13 min, one `n = 4` job under a minute.

## Per phase, per circuit (R, 1 thread)

Median µs per circuit; in parentheses, the share of the string path
`a + b + c + d + e + f`. "keys" is the mean number of distinct outcomes per
circuit. (c) is `sample_projected`'s projection step, copied into the example
and timed alone; `sample_projected − sample` (the brief's definition) is a
difference of two medians that the sampler's noise swamps when the projection
is small (in this sweep it came out negative at `n = 16` and `n = 24` with 10²
shots), so it is only kept in the JSON as `c_difference`.

| n | shots | keys | (a) evolution | (b) sample | (c) project | (d) keys | (e) validate | (f) Qubo | string path a…f |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 10² | 14 | 1.32 (24.0 %) | 2.53 (46.0 %) | 0.49 (8.9 %) | 0.77 (14.0 %) | 0.04 (0.8 %) | 0.34 (6.2 %) | 5.49 |
| 4 | 10³ | 16 | 1.32 (5.7 %) | 19.72 (86.0 %) | 0.57 (2.5 %) | 0.87 (3.8 %) | 0.05 (0.2 %) | 0.39 (1.7 %) | 22.92 |
| 4 | 10⁴ | 16 | 1.32 (0.7 %) | 192.40 (98.4 %) | 0.58 (0.3 %) | 0.85 (0.4 %) | 0.05 (0.0 %) | 0.41 (0.2 %) | 195.61 |
| 4 | 10⁵ | 16 | 1.32 (0.1 %) | 1,919 (99.8 %) | 0.57 (0.0 %) | 0.85 (0.0 %) | 0.05 (0.0 %) | 0.41 (0.0 %) | 1,923 |
| 8 | 10² | 65 | 11.41 (36.8 %) | 4.61 (14.9 %) | 2.49 (8.0 %) | 3.61 (11.6 %) | 0.32 (1.0 %) | 8.56 (27.6 %) | 31.01 |
| 8 | 10³ | 174 | 11.41 (13.7 %) | 34.80 (41.9 %) | 5.88 (7.1 %) | 9.48 (11.4 %) | 0.82 (1.0 %) | 20.73 (24.9 %) | 83.13 |
| 8 | 10⁴ | 237 | 11.41 (3.3 %) | 282.23 (82.7 %) | 8.95 (2.6 %) | 12.75 (3.7 %) | 1.17 (0.3 %) | 24.72 (7.2 %) | 341.24 |
| 8 | 10⁵ | 253 | 11.41 (0.4 %) | 2,719 (97.9 %) | 9.68 (0.3 %) | 13.59 (0.5 %) | 1.27 (0.0 %) | 23.45 (0.8 %) | 2,778 |
| 12 | 10² | 96 | 212.38 (78.2 %) | 14.60 (5.4 %) | 3.35 (1.2 %) | 5.47 (2.0 %) | 0.59 (0.2 %) | 35.09 (12.9 %) | 271.46 |
| 12 | 10³ | 692 | 212.38 (36.8 %) | 60.71 (10.5 %) | 24.55 (4.3 %) | 39.17 (6.8 %) | 4.39 (0.8 %) | 235.16 (40.8 %) | 576.36 |
| 12 | 10⁴ | 2,268 | 212.38 (12.5 %) | 490.93 (29.0 %) | 85.59 (5.0 %) | 130.79 (7.7 %) | 16.32 (1.0 %) | 758.81 (44.8 %) | 1,695 |
| 12 | 10⁵ | 3,534 | 212.38 (3.6 %) | 4,047 (69.3 %) | 136.73 (2.3 %) | 205.31 (3.5 %) | 25.78 (0.4 %) | 1,214 (20.8 %) | 5,841 |
| 16 | 10² | 99 | 4,317 (94.0 %) | 201.87 (4.4 %) | 3.74 (0.1 %) | 6.00 (0.1 %) | 0.75 (0.0 %) | 62.01 (1.4 %) | 4,592 |
| 16 | 10³ | 947 | 4,317 (82.8 %) | 247.48 (4.7 %) | 41.95 (0.8 %) | 63.26 (1.2 %) | 8.35 (0.2 %) | 534.51 (10.3 %) | 5,213 |
| 16 | 10⁴ | 6,921 | 4,317 (45.4 %) | 757.83 (8.0 %) | 285.05 (3.0 %) | 481.23 (5.1 %) | 67.32 (0.7 %) | 3,592 (37.8 %) | 9,501 |
| 16 | 10⁵ | 25,621 | 4,317 (14.6 %) | 8,846 (29.9 %) | 1,053 (3.6 %) | 2,001 (6.8 %) | 339.59 (1.1 %) | 12,986 (44.0 %) | 29,544 |
| 20 | 10² | 100 | 90,578 (96.4 %) | 3,305 (3.5 %) | 4.01 (0.0 %) | 6.30 (0.0 %) | 0.80 (0.0 %) | 93.50 (0.1 %) | 93,988 |
| 20 | 10³ | 994 | 90,578 (95.4 %) | 3,390 (3.6 %) | 46.32 (0.0 %) | 63.13 (0.1 %) | 9.27 (0.0 %) | 844.61 (0.9 %) | 94,931 |
| 20 | 10⁴ | 9,503 | 90,578 (88.4 %) | 3,939 (3.8 %) | 417.84 (0.4 %) | 649.37 (0.6 %) | 108.48 (0.1 %) | 6,780 (6.6 %) | 102,473 |
| 20 | 10⁵ | 71,000 | 90,578 (59.4 %) | 9,041 (5.9 %) | 3,332 (2.2 %) | 6,404 (4.2 %) | 1,219 (0.8 %) | 42,000 (27.5 %) | 152,574 |
| 24 | 10² | 100 | 1,852,066 (97.2 %) | 52,659 (2.8 %) | 4.31 (0.0 %) | 6.59 (0.0 %) | 0.89 (0.0 %) | 128.25 (0.0 %) | 1,904,864 |
| 24 | 10³ | 1,000 | 1,852,066 (97.1 %) | 53,318 (2.8 %) | 49.26 (0.0 %) | 66.58 (0.0 %) | 10.25 (0.0 %) | 1,197 (0.1 %) | 1,906,707 |
| 24 | 10⁴ | 9,944 | 1,852,066 (96.6 %) | 53,945 (2.8 %) | 462.70 (0.0 %) | 700.27 (0.0 %) | 123.77 (0.0 %) | 10,236 (0.5 %) | 1,917,533 |
| 24 | 10⁵ | 94,982 | 1,852,066 (92.3 %) | 59,593 (3.0 %) | 4,450 (0.2 %) | 7,818 (0.4 %) | 1,613 (0.1 %) | 80,969 (4.0 %) | 2,006,510 |

## The ceiling of an integer path (R, 1 thread)

The string path costs `a + b + c + d + e + f` per circuit; the prototype costs
`a + g + h + i`. The ceiling of the saving is
`(b − g) + (c + d) + e + (f − h − i)`. It splits into two parts that answer
different questions:

- **sampler, `b − g`**: `Statevector::sample` updates a `HashMap` once per
  shot; the prototype counts the same sorted inverse-CDF draws by runs. Its
  keys are already integers on both sides (`usize`), so this part does not
  depend on the type of `Counts`.
- **keys, `c + d + e + f − h − i`**: the projection into a fresh map, the
  `String` keys, their validation and the Qubo reading one byte per variable
  and sorting `&str` keys, against an ascending `Vec<(u64, u64)>` and bit
  tests. This is what B or C would change.

Every phase frees its outputs after the clock stops, so no phase times the
deallocation of the `String`-keyed maps (up to ~95,000 keys per circuit at
`n = 24, 10⁵`), a cost an integer path would not have; the whole generations
below do include it. On that point the per-phase ceiling errs low, which is at
least part of why the 16-thread saving exceeds it at `n = 8, 10²` (66.6 %
against 46.5 %), `n = 8, 10³` and `n = 12, 10²`.

| n | shots | (g) runs | (h) int keys | (i) int Qubo | sampler b − g | keys c+d+e+f−h−i | ceiling µs | ceiling % |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 10² | 0.71 | 0.10 | 0.13 | 1.82 (33.1 %) | 1.41 (25.8 %) | 3.23 | **58.9 %** |
| 4 | 10³ | 5.63 | 0.10 | 0.14 | 14.09 (61.5 %) | 1.65 (7.2 %) | 15.74 | **68.7 %** |
| 4 | 10⁴ | 54.60 | 0.10 | 0.14 | 137.79 (70.4 %) | 1.65 (0.8 %) | 139.45 | **71.3 %** |
| 4 | 10⁵ | 543.82 | 0.10 | 0.14 | 1,376 (71.5 %) | 1.66 (0.1 %) | 1,377 | **71.6 %** |
| 8 | 10² | 2.56 | 0.57 | 2.07 | 2.06 (6.6 %) | 12.35 (39.8 %) | 14.41 | **46.5 %** |
| 8 | 10³ | 11.54 | 1.36 | 5.52 | 23.26 (28.0 %) | 30.04 (36.1 %) | 53.30 | **64.1 %** |
| 8 | 10⁴ | 101.10 | 1.83 | 7.46 | 181.13 (53.1 %) | 38.30 (11.2 %) | 219.43 | **64.3 %** |
| 8 | 10⁵ | 1,006 | 1.94 | 7.99 | 1,713 (61.7 %) | 38.06 (1.4 %) | 1,751 | **63.0 %** |
| 12 | 10² | 12.54 | 1.09 | 6.99 | 2.06 (0.8 %) | 36.41 (13.4 %) | 38.46 | **14.2 %** |
| 12 | 10³ | 41.09 | 7.23 | 50.35 | 19.62 (3.4 %) | 245.70 (42.6 %) | 265.32 | **46.0 %** |
| 12 | 10⁴ | 178.05 | 23.32 | 165.04 | 312.88 (18.5 %) | 803.15 (47.4 %) | 1,116 | **65.8 %** |
| 12 | 10⁵ | 1,612 | 36.43 | 268.16 | 2,435 (41.7 %) | 1,277 (21.9 %) | 3,713 | **63.6 %** |
| 16 | 10² | 185.91 | 1.43 | 12.57 | 15.95 (0.3 %) | 58.50 (1.3 %) | 74.46 | **1.6 %** |
| 16 | 10³ | 219.83 | 12.71 | 119.44 | 27.64 (0.5 %) | 515.92 (9.9 %) | 543.57 | **10.4 %** |
| 16 | 10⁴ | 509.90 | 93.21 | 877.64 | 247.93 (2.6 %) | 3,455 (36.4 %) | 3,702 | **39.0 %** |
| 16 | 10⁵ | 3,819 | 343.89 | 3,234 | 5,028 (17.0 %) | 12,802 (43.3 %) | 17,830 | **60.4 %** |
| 20 | 10² | 3,196 | 1.76 | 19.51 | 109.30 (0.1 %) | 83.34 (0.1 %) | 192.65 | **0.2 %** |
| 20 | 10³ | 3,255 | 16.35 | 194.17 | 134.32 (0.1 %) | 752.81 (0.8 %) | 887.14 | **0.9 %** |
| 20 | 10⁴ | 3,571 | 156.72 | 1,860 | 368.51 (0.4 %) | 5,939 (5.8 %) | 6,307 | **6.2 %** |
| 20 | 10⁵ | 6,764 | 1,177 | 13,904 | 2,276 (1.5 %) | 37,874 (24.8 %) | 40,150 | **26.3 %** |
| 24 | 10² | 50,822 | 2.06 | 28.43 | 1,836 (0.1 %) | 109.55 (0.0 %) | 1,946 | **0.1 %** |
| 24 | 10³ | 51,461 | 19.46 | 285.22 | 1,858 (0.1 %) | 1,019 (0.1 %) | 2,876 | **0.2 %** |
| 24 | 10⁴ | 51,903 | 194.17 | 2,837 | 2,042 (0.1 %) | 8,492 (0.4 %) | 10,534 | **0.5 %** |
| 24 | 10⁵ | 55,085 | 1,876 | 27,174 | 4,508 (0.2 %) | 65,801 (3.3 %) | 70,309 | **3.5 %** |

Where the keys part is large, most of it is `f − i`, the reduction itself: at
`n = 16, 10⁵` it is 9,752 of 12,802 µs; at `n = 20, 10⁵`, 28,096 of 37,874 µs.
The example does not separate, inside `f`, the sort of the `&str` keys from
the per-variable byte reads.

## Whole generations (R, 16 threads) against P

The per-phase ceiling is CPU time on one thread; a training generation runs
the 32 candidates in parallel, where the evolution and the key handling do not
scale alike. So R also times three whole generations in the same 16-thread
pool, each first checked to give the reference fitness bit for bit:

- **real**: `SequentialPlanner::evaluate` on `NativeStatevectorBackend`, what
  `polypus.train` runs;
- **string copy**: the same work without the backend's and the planner's
  plumbing (evolution, `sample_projected` and the copied keying per circuit,
  then `validate_run_results` and `QuboObservable::expectation_batch`);
- **integer**: the prototype (evolution, `g` and `h` per circuit, then `i`).

"saved" is `1 − integer / string copy`. The last column divides the same
difference by P's time per generation (mean of the two runs): the share of a
user's generation the prototype would remove (`n = 4`: the two exclusive
runs, see Reproducibility).

| n | shots | real `evaluate` ms | string copy ms | integer ms | saved (1 − int/str) | P gen run 1 ms | P gen run 2 ms | run1/run2 | (str − int) / P gen (mean) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 10² | 0.075 | 0.061 | 0.024 | 60.7 % | 0.146 | 0.145 | 1.00 | 25.4 % |
| 4 | 10³ | 0.143 | 0.127 | 0.043 | 66.3 % | 0.206 | 0.208 | 0.99 | 40.8 % |
| 4 | 10⁴ | 0.734 | 0.721 | 0.231 | 68.0 % | 0.794 | 0.792 | 1.00 | 61.8 % |
| 4 | 10⁵ | 6.587 | 6.574 | 2.123 | 67.7 % | 6.669 | 6.679 | 1.00 | 66.7 % |
| 8 | 10² | 0.244 | 0.235 | 0.079 | 66.6 % | 0.328 | 0.323 | 1.02 | 48.1 % |
| 8 | 10³ | 0.503 | 0.495 | 0.131 | 73.5 % | 0.587 | 0.589 | 1.00 | 61.9 % |
| 8 | 10⁴ | 1.378 | 1.366 | 0.491 | 64.0 % | 1.467 | 1.468 | 1.00 | 59.6 % |
| 8 | 10⁵ | 9.427 | 9.417 | 4.070 | 56.8 % | 9.633 | 9.704 | 0.99 | 55.3 % |
| 12 | 10² | 1.175 | 1.141 | 0.910 | 20.3 % | 1.276 | 1.268 | 1.01 | 18.2 % |
| 12 | 10³ | 2.656 | 2.674 | 1.489 | 44.3 % | 2.779 | 2.766 | 1.00 | 42.7 % |
| 12 | 10⁴ | 7.869 | 7.794 | 2.328 | 70.1 % | 7.846 | 7.853 | 1.00 | 69.6 % |
| 12 | 10⁵ | 21.754 | 21.744 | 7.991 | 63.2 % | 21.964 | 22.042 | 1.00 | 62.5 % |
| 16 | 10² | 18.423 | 18.219 | 17.973 | 1.3 % | 19.207 | 19.185 | 1.00 | 1.3 % |
| 16 | 10³ | 21.152 | 21.112 | 18.676 | 11.5 % | 22.132 | 22.077 | 1.00 | 11.0 % |
| 16 | 10⁴ | 42.398 | 41.240 | 23.035 | 44.1 % | 42.665 | 42.802 | 1.00 | 42.6 % |
| 16 | 10⁵ | 133.8 | 138.0 | 46.059 | 66.6 % | 136.9 | 145.8 | 0.94 | 65.0 % |
| 20 | 10² | 898.9 | 905.5 | 904.9 | 0.1 % | 917.2 | 905.7 | 1.01 | 0.1 % |
| 20 | 10³ | 921.3 | 919.2 | 907.8 | 1.2 % | 918.3 | 922.3 | 1.00 | 1.2 % |
| 20 | 10⁴ | 964.7 | 967.1 | 922.4 | 4.6 % | 957.5 | 963.8 | 0.99 | 4.7 % |
| 20 | 10⁵ | 1,288.1 | 1,255.0 | 992.8 | 20.9 % | 1,240.5 | 1,244.9 | 1.00 | 21.1 % |
| 24 | 10² | 19,684.7 | 19,739.7 | 19,691.7 | 0.2 % | 19,700.5 | 19,649.4 | 1.00 | 0.2 % |
| 24 | 10³ | 19,726.9 | 19,700.1 | 19,678.4 | 0.1 % | 19,650.2 | 19,430.3 | 1.01 | 0.1 % |
| 24 | 10⁴ | 19,788.1 | 19,655.9 | 19,708.8 | -0.3 % | 19,842.5 | 19,854.7 | 1.00 | -0.3 % |
| 24 | 10⁵ | 20,197.4 | 20,221.0 | 19,830.1 | 1.9 % | 20,310.1 | 20,351.8 | 1.00 | 1.9 % |

Three readings:

- **The plumbing is small.** Real minus string copy is within ±3.5 % of the
  generation except at `n = 4` (up to 19 %, sub-millisecond generations), so the
  saving does not need the planner or the backend reorganised, only the data
  they carry.
- **R's generation is P's generation.** P (run 2) / real is 0.97–1.09 for `n ≥ 12`
  and 1.03–1.33 for `n = 8`: the Python side, DE and the callback add little.
  At `n = 4` it is 1.01–1.93: they add about 0.06–0.09 ms per generation,
  which weighs on sub-millisecond generations.
- **The 16-thread saving follows the 1-thread ceiling**: "saved" and the
  ceiling % differ by less than 10 points at every point but `n = 8, 10²`
  (66.6 % against 46.5 %).

## End to end (P)

Seconds per generation, median of the pooled generations; CV and
interquartile range over the median. The first generation (initial population
and the run's setup) is reported apart.

| n | shots | run 1: gen median s (CV, IQR/median) | run 2 | first gen s (run 2) | total s, 8 gens (run 2) | runs pooled (run 2) |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 10² | 0.00015 (282.2 %, 6.4 %) | 0.00015 (259.2 %, 6.4 %) | 0.0003 | 0.001 | 200 |
| 4 | 10³ | 0.00021 (4.2 %, 3.8 %) | 0.00021 (30.8 %, 5.2 %) | 0.0005 | 0.002 | 200 |
| 4 | 10⁴ | 0.00079 (7.9 %, 1.9 %) | 0.00079 (4.3 %, 1.7 %) | 0.0016 | 0.007 | 179 |
| 4 | 10⁵ | 0.00667 (5.3 %, 2.0 %) | 0.00668 (7.9 %, 2.0 %) | 0.0135 | 0.061 | 21 |
| 8 | 10² | 0.00033 (16.3 %, 16.5 %) | 0.00032 (28.2 %, 3.6 %) | 0.0007 | 0.003 | 200 |
| 8 | 10³ | 0.00059 (3.5 %, 3.4 %) | 0.00059 (13.0 %, 3.5 %) | 0.0013 | 0.005 | 200 |
| 8 | 10⁴ | 0.00147 (7.3 %, 1.7 %) | 0.00147 (4.9 %, 1.4 %) | 0.0030 | 0.013 | 97 |
| 8 | 10⁵ | 0.00963 (5.9 %, 2.8 %) | 0.00970 (8.5 %, 3.3 %) | 0.0196 | 0.088 | 15 |
| 12 | 10² | 0.00128 (6.3 %, 1.7 %) | 0.00127 (4.0 %, 2.4 %) | 0.0027 | 0.012 | 113 |
| 12 | 10³ | 0.00278 (4.9 %, 2.3 %) | 0.00277 (8.0 %, 2.5 %) | 0.0056 | 0.025 | 51 |
| 12 | 10⁴ | 0.00785 (4.3 %, 4.6 %) | 0.00785 (4.6 %, 5.4 %) | 0.0160 | 0.071 | 19 |
| 12 | 10⁵ | 0.02196 (7.0 %, 3.0 %) | 0.02204 (6.1 %, 2.0 %) | 0.0442 | 0.198 | 7 |
| 16 | 10² | 0.01921 (1.4 %, 1.7 %) | 0.01919 (4.7 %, 2.6 %) | 0.0392 | 0.174 | 8 |
| 16 | 10³ | 0.02213 (4.2 %, 1.9 %) | 0.02208 (1.5 %, 1.8 %) | 0.0443 | 0.199 | 7 |
| 16 | 10⁴ | 0.04266 (2.0 %, 2.6 %) | 0.04280 (2.1 %, 3.3 %) | 0.0926 | 0.396 | 4 |
| 16 | 10⁵ | 0.13689 (4.0 %, 5.7 %) | 0.14581 (13.8 %, 29.4 %) | 0.2837 | 1.380 | 1 |
| 20 | 10² | 0.91716 (0.9 %, 2.1 %) | 0.90567 (1.0 %, 1.2 %) | 2.1315 | 8.463 | 1 |
| 20 | 10³ | 0.91829 (1.5 %, 2.9 %) | 0.92231 (0.9 %, 1.5 %) | 1.8063 | 8.250 | 1 |
| 20 | 10⁴ | 0.95746 (0.7 %, 0.9 %) | 0.96383 (1.1 %, 1.8 %) | 1.9113 | 8.670 | 1 |
| 20 | 10⁵ | 1.24051 (6.3 %, 4.5 %) | 1.24493 (10.6 %, 1.9 %) | 2.9301 | 11.979 | 1 |
| 24 | 10² | 19.70046 (2.7 %, 4.0 %) | 19.64939 (1.3 %, 2.9 %) | 41.0831 | 178.187 | 1 |
| 24 | 10³ | 19.65022 (2.4 %, 2.6 %) | 19.43030 (1.1 %, 2.2 %) | 39.0709 | 175.546 | 1 |
| 24 | 10⁴ | 19.84254 (1.2 %, 1.2 %) | 19.85471 (1.9 %, 3.1 %) | 39.7489 | 176.862 | 1 |
| 24 | 10⁵ | 20.31008 (2.4 %, 2.9 %) | 20.35179 (1.7 %, 2.1 %) | 39.7933 | 182.520 | 1 |

**Reproducibility.** The two full P jobs agree within ±10 % at every point
with `n ≥ 8` (ratios 0.94–1.02). At `n = 4` they did not (ratios 1.11, 3.74,
1.54 and 1.59: generations of 0.1–10 ms, measured first, with CV up to 296 %
and IQR up to 181 % in run 1), so `n = 4` was measured again on another date,
same sha, in two jobs with the node in exclusive use (`sbatch --exclusive`):
those two agree within ±10 % (ratios 1.00, 0.99, 1.00 and 1.00), and their
medians are the `n = 4` rows above. At `n = 4, 10²` the CV stays above 250 %
from a few slow generations among 1,400; the IQR is 6.4 %.

## Noise

- R's phases: every CV ≤ 10 % except phase (a) at `n = 4` (23.4 %, a
  1.3 µs phase, below 6 % of any total but `n = 4, 10²`). An earlier full R
  sweep with 7 repetitions (same code but without the two copied generations)
  gave string paths within 3.3 % of these; single phase medians moved up to
  15 %, the largest gaps on sub-microsecond phases ((h) at `n = 4`) and on
  (f) at `n = 8, 10³` (14.6 %).
- R's whole generations: string copy at `n = 20, 10⁴` and `10⁵` has CV 42.9 %
  and 44.3 %, from a few slow repetitions; its medians agree with the real
  generation's (967 vs 965 ms; 1,255 vs 1,288 ms), whose CV is 0.2 % and
  1.6 %. In the earlier sweep the real generation at `n = 8` had CV up to
  65.8 % and medians 21–42 % above this sweep's, while this sweep agrees with P
  at `n = 8` within 3–33 %: the `n = 8` real-generation medians are the least
  stable numbers here.
- The node is shared through SLURM. R and the full P jobs ran without
  `--exclusive`; the `n = 4` P rows, with it.

## Regimes

Counting a point when the share holds both on one thread (ceiling %) and on
16 threads (last column of the whole-generation table):

| saving of the generation | points |
|---|---|
| **> 20 %** | `n = 4`: all shots · `n = 8`: all · `n = 12`: 10³–10⁵ · `n = 16`: 10⁴, 10⁵ · `n = 20`: 10⁵ |
| **5–20 %** | `n = 12`: 10² (14–18 %) · `n = 16`: 10³ (10–11 %) |
| **< 5 %** | `n = 16`: 10² · `n = 20`: 10², 10³, 10⁴ (borderline: 6.2 % on one thread, 4.7 % on 16) · `n = 24`: all |

In this sweep the saving tracks the ratio of shots to the `2ⁿ` amplitudes the
evolution handles: above 20 % from about `shots ≥ 0.1 · 2ⁿ` and below 5 % under
about `0.01 · 2ⁿ`. That is an observation over these 24 points, not a law.

Of the > 20 % points, the sampler part (`b − g`) is most of the ceiling where
shots far outnumber the distinct keys (`n = 4`, all shots; `n = 8` from 10⁴;
`n = 12, 10⁵`): at `n = 4` from 10³ shots it is 61–72 of 69–72 points. The
keys part is most of it at `n = 8, 10²–10³`, `n = 12, 10³–10⁴`,
`n = 16, 10⁴–10⁵` and `n = 20, 10⁵`.

## Recommendation (for the decision, not the decision)

- **Against no-go.** Where training on the native backend is cheap enough to
  iterate — `n ≤ 16` with 10³–10⁵ shots — the measured share of a generation
  that goes to keys and sampling is 11–70 %, and P confirms the generation is
  what R times. From `n = 20` with ≤ 10⁴ shots the evolution takes ≥ 88 % and
  nothing here helps.
- **For B over C, on these data.** The saving measured here needs only three
  things to speak integers: the native backend's sampler and keying, the
  sequential planner's validation, and the Qubo observable. The plumbing
  between them costs at most 3.5 % from `n = 8` up. B delivers exactly that additively (default
  methods that fall back to the string path), so the gain does not require
  C's breaking change across every backend, the subprocess protocol and the
  external template. What C adds — integer counts from Aer, CUNQA and QMIO,
  whose counts arrive as strings from outside anyway — was not measured. B's
  known costs stay: it depends on #438 and the Tracing decorators must forward
  the new methods (C-12(c)).
- **A point for the user about D1.** In the `n ≤ 8`, many-shot regime (and at
  `n = 12, 10⁵`) most of the saving is the sampler's per-shot `HashMap` (`b − g`), whose keys are
  already integers: it can be had inside `polypus-sim` without touching
  `Counts`. D1 set aside that kind of internal fix as a half measure; these
  numbers show how much of the total it is, point by point, so that the
  decision can be confirmed with them in front.
- **The ceiling is optimistic about the prototype, not about the keys.** The
  prototype validates nothing (the real path's `validate_run_results` is
  phase (e), ≤ 1.1 %), returns no strings to Python, traces nothing and keeps
  no memo; a real B or C keeps some of that. On the other hand it leaves out
  the deallocation of the `String`-keyed maps, which the phases free off the
  clock (see the ceiling section); the whole generations include it.
- **Re-measure after the native-path branches land.** #438 rewrites
  `planner.rs` and `native.rs`, and #426, #430, #423 and #432 will touch the
  native backend, the planner or `CostObservable`. These numbers are for
  `04d658f`; P and R are meant to be rerun as the "after".

Not measured here: `ShotDistributingPlanner` merges the replicas' counts twice
in `run_quantum_circuit` (`crates/polypus-backend/src/planner.rs:435`, only to
validate, and `crates/polypus/src/bindings/run.rs:276`). Training uses
`SequentialPlanner`, which does not merge; the double merge belongs to the B/C
change.

The Ising cost is not timed apart: `IsingObservable` expands to a
`QuboObservable` at construction and its `expectation_batch` delegates to it
(`crates/polypus-observable/src/ising.rs`), so the Qubo rows cover it.

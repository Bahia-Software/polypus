//! In-place gate-application kernels.
//!
//! Every kernel rewrites the amplitude buffer in place — no per-gate
//! allocation.
//!
//! A gate on qubit `t` mixes amplitude `i` (bit `t` clear) with `i | 1 << t`.
//! In memory those pairs have a fixed shape: cut the buffer into chunks of
//! `2^(t+1)` amplitudes, and the lower half of each chunk (bit `t` clear) pairs
//! element by element with its upper half (bit `t` set). The dense kernels walk
//! exactly that shape, with `split_at_mut` (and `chunks_exact_mut` on the three
//! lowest bits):
//!
//! ```text
//! chunk = 2^(t+1) amplitudes:  [ lower: bit t = 0 | upper: bit t = 1 ]
//!                                lower[k] pairs with upper[k]
//! ```
//!
//! A two-qubit gate on bits `lo < hi` cuts twice: each half of a `2^(hi+1)`
//! chunk into sub-chunks of `2^(lo+1)`, each split again, which leaves four
//! equal slices — one per value of `(bit hi, bit lo)` — whose `k`-th elements
//! are one group of four. The pairs (or quadruples) are disjoint slices, so
//! every amplitude is visited exactly once and the work is embarrassingly
//! parallel. On the three lowest bits those chunks are a few amplitudes long,
//! so there their length is a compile-time constant, which lets the compiler
//! walk them as fixed-size blocks instead of cutting each one out at run time.
//!
//! Six families:
//! - **dense 1-qubit** ([`apply_1q`]): a full 2×2 matrix;
//! - **diagonal** ([`apply_diagonal_1q`], [`apply_diagonal_2q`]): a per-index
//!   phase, needing no pairing — the cheapest path;
//! - **fused diagonal** ([`apply_diagonal_run`]): a whole run of consecutive
//!   diagonal operators applied by carrying each cache tile through every op,
//!   multiplying each amplitude by the product of every op's per-index phase.
//!   Diagonal operators commute regardless of which qubits they touch, so both
//!   the product and the reordering it allows are sound — the point is to pay one
//!   main-memory traversal of the (memory-bandwidth-bound) buffer instead of one
//!   per gate on a deep diagonal stretch (a QAOA cost layer, a Trotterized
//!   `ZZ`/`RZ` evolution, a QFT phase column). Tiling — rather than a single
//!   loop with the op loop inside it — is what makes that pay off; see
//!   [`DIAGONAL_TILE`];
//! - **controlled 1-qubit** ([`apply_controlled_1q`]): the 2×2 is applied only
//!   to the pairs whose control bit is set: of each group of four on the
//!   control and target bits, only the two control-set slices are walked;
//! - **dense 2-qubit** ([`apply_2q`]): a full 4×4 matrix over groups of four;
//! - **multi-controlled** ([`apply_mcx`], [`apply_mc_swap`], [`apply_mc_1q`]):
//!   one walk that visits only the pairs with every control set and exchanges
//!   them (`X`, `Cx`, `Ccx`, `C3x`, `C4x`; `Swap`, `Cswap`) or applies a 2×2
//!   to them (`C3sqrtx`); see the comment block above `McBits` in the source.
//!
//! When the `parallel` feature is on and `parallel` is `true`, the dense
//! kernels hand those same slices to rayon (`par_chunks_mut`): a low target
//! gives many short chunks, which rayon takes in blocks; a high one gives few
//! long chunks, whose halves are then cut at the same offsets into pieces of
//! their own (see `PAR_TASKS`), so no target leaves the pool idle. Each task
//! owns its slices, so no kernel needs `unsafe`, and every element goes
//! through the same arithmetic on either path — which is what keeps the
//! parallel result bit for bit the sequential one (docs/ENGINEERING.md §4).
//! Their operand and buffer-length preconditions are checked with `assert!`
//! (not `debug_assert!`): a violation would cut chunks that do not line up
//! with the qubits and silently compute a wrong state, so it panics, in
//! release too.
//! The diagonal kernels — the fused one included — use `par_iter_mut` and
//! `par_chunks_mut` the same way: each index's write depends only on that
//! index. The multi-controlled walk cuts its slices with `rayon::join` instead,
//! at the same chunk boundaries its sequential walk uses.

use crate::C64;

/// Apply 2×2 matrix `m` to amplitudes `(a, b)`.
#[inline]
fn combine_1q(m: &[[C64; 2]; 2], a: C64, b: C64) -> (C64, C64) {
    (m[0][0] * a + m[0][1] * b, m[1][0] * a + m[1][1] * b)
}

/// Apply 2×2 matrix `m` to the pair `(a, b)` in place: the per-pair body of
/// [`apply_1q`] and [`apply_controlled_1q`], on every path.
#[inline]
fn apply_2x2(m: &[[C64; 2]; 2], a: &mut C64, b: &mut C64) {
    let (na, nb) = combine_1q(m, *a, *b);
    *a = na;
    *b = nb;
}

/// Apply 4×4 matrix `m` to the group `(a, b, c, d)` in place, given in `m`'s
/// `[00, 01, 10, 11]` basis order: the per-group body of [`apply_2q`], on
/// every path.
#[inline]
fn apply_4x4(m: &[[C64; 4]; 4], a: &mut C64, b: &mut C64, c: &mut C64, d: &mut C64) {
    let v = [*a, *b, *c, *d];
    let row = |r: &[C64; 4]| r[0] * v[0] + r[1] * v[1] + r[2] * v[2] + r[3] * v[3];
    *a = row(&m[0]);
    *b = row(&m[1]);
    *c = row(&m[2]);
    *d = row(&m[3]);
}

/// The chunks of `2 * half` amplitudes of a slice, front to back, each split
/// into its lower and upper half; a remainder shorter than a chunk is never
/// produced (the kernels only walk whole numbers of chunks). It is
/// `chunks_exact_mut` followed by `split_at_mut`, minus the integer division
/// `chunks_exact_mut` (and a `zip` of two of them) runs to size itself: the
/// two-qubit walk starts one of these per `2 * high` chunk, which for two low
/// bits means every few amplitudes. `half` must not be 0.
struct Halves<'a> {
    rest: &'a mut [C64],
    half: usize,
}

impl<'a> Iterator for Halves<'a> {
    type Item = (&'a mut [C64], &'a mut [C64]);

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        // `<< 1`, not `* 2`: the release profile overflow-checks `*`, and this
        // runs once per chunk.
        let chunk_len = self.half << 1;
        if self.rest.len() < chunk_len {
            return None;
        }
        let (chunk, rest) = std::mem::take(&mut self.rest).split_at_mut(chunk_len);
        self.rest = rest;
        Some(chunk.split_at_mut(self.half))
    }
}

/// [`Halves`] over `block`.
#[inline]
fn halves(block: &mut [C64], half: usize) -> Halves<'_> {
    Halves { rest: block, half }
}

/// Call `g(lower[k], upper[k])` for every `k` of two equal slices.
#[inline]
fn zip_pairs<G>(lower: &mut [C64], upper: &mut [C64], g: &G)
where
    G: Fn(&mut C64, &mut C64),
{
    for (a, b) in lower.iter_mut().zip(upper) {
        g(a, b);
    }
}

/// Call `g(s00[k], s01[k], s10[k], s11[k])` for every `k` of four equal slices.
/// By index over slices cut to one length, rather than a `zip` of four: a
/// kernel that reads two of the four (the controlled one) then costs nothing
/// for the other two.
#[inline]
fn zip_quads<G>(s00: &mut [C64], s01: &mut [C64], s10: &mut [C64], s11: &mut [C64], g: &G)
where
    G: Fn(&mut C64, &mut C64, &mut C64, &mut C64),
{
    let len = s00.len();
    let (s01, s10, s11) = (&mut s01[..len], &mut s10[..len], &mut s11[..len]);
    for k in 0..len {
        g(&mut s00[k], &mut s01[k], &mut s10[k], &mut s11[k]);
    }
}

/// [`for_each_pair`] for a half of `HALF` amplitudes known at compile time
/// (`CHUNK` = `2 * HALF`), so that the short halves of the lowest bits are
/// walked as fixed-length blocks rather than cut out one chunk at a time.
#[inline]
fn pairs_of<const HALF: usize, const CHUNK: usize, G>(block: &mut [C64], g: &G)
where
    G: Fn(&mut C64, &mut C64),
{
    const { assert!(CHUNK == 2 * HALF) };
    for chunk in block.chunks_exact_mut(CHUNK) {
        let (lower, upper) = chunk.split_at_mut(HALF);
        zip_pairs(lower, upper, g);
    }
}

/// Call `g(i0, i1)` on every pair of `block` that a gate on bit `t` mixes,
/// with `half = 1 << t`: the halves of each `2 * half` chunk, element by
/// element. `block` is a whole number of chunks (the kernels assert the buffer
/// length; the parallel path cuts at chunk boundaries).
///
/// On the three lowest bits the halves are a few amplitudes long, and cutting
/// each one out at run time costs more than its arithmetic (#427); there the
/// chunk length is a compile-time constant ([`pairs_of`]).
#[inline]
fn for_each_pair<G>(block: &mut [C64], half: usize, g: &G)
where
    G: Fn(&mut C64, &mut C64),
{
    match half {
        1 => pairs_of::<1, 2, G>(block, g),
        2 => pairs_of::<2, 4, G>(block, g),
        4 => pairs_of::<4, 8, G>(block, g),
        _ => {
            for (lower, upper) in halves(block, half) {
                zip_pairs(lower, upper, g);
            }
        }
    }
}

/// Call `g(i00, i01, i10, i11)` on every group of four that a two-qubit update
/// on bits `lo < hi` mixes, where `low = 1 << lo`, `high = 1 << hi` and `iNM`
/// has bit `hi` = `N` and bit `lo` = `M`: the halves of each `2 * high` chunk,
/// each cut into `2 * low` sub-chunks and split again, element by element.
///
/// As in [`for_each_pair`], short chunks on the lowest bits have a
/// compile-time length: with both bits among the three lowest, the whole walk
/// is fixed-length ([`quads_of`]); with only the low one, the `2 * low`
/// sub-chunks are ([`quads_under`]). The pair of lengths is chosen once,
/// here, not per chunk.
#[inline]
fn for_each_quad<G>(block: &mut [C64], low: usize, high: usize, g: &G)
where
    G: Fn(&mut C64, &mut C64, &mut C64, &mut C64),
{
    match (high, low) {
        (2, 1) => quads_of::<2, 4, 1, 2, G>(block, g),
        (4, 1) => quads_of::<4, 8, 1, 2, G>(block, g),
        (4, 2) => quads_of::<4, 8, 2, 4, G>(block, g),
        (8, 1) => quads_of::<8, 16, 1, 2, G>(block, g),
        (8, 2) => quads_of::<8, 16, 2, 4, G>(block, g),
        (8, 4) => quads_of::<8, 16, 4, 8, G>(block, g),
        (_, 1) => quads_under::<1, 2, G>(block, high, g),
        (_, 2) => quads_under::<2, 4, G>(block, high, g),
        (_, 4) => quads_under::<4, 8, G>(block, high, g),
        _ => {
            for (lower, upper) in halves(block, high) {
                for_each_quad_in(lower, upper, low, g);
            }
        }
    }
}

/// [`for_each_quad`] for a low bit of `LOW` amplitudes known at compile time
/// (`SUB` = `2 * LOW`) under a high bit that is not.
#[inline]
fn quads_under<const LOW: usize, const SUB: usize, G>(block: &mut [C64], high: usize, g: &G)
where
    G: Fn(&mut C64, &mut C64, &mut C64, &mut C64),
{
    for (lower, upper) in halves(block, high) {
        quads_in::<LOW, SUB, G>(lower, upper, g);
    }
}

/// [`for_each_quad`] for a high bit of `HIGH` and a low bit of `LOW`
/// amplitudes, both known at compile time (`CHUNK` = `2 * HIGH`, `SUB` =
/// `2 * LOW`).
#[inline]
fn quads_of<const HIGH: usize, const CHUNK: usize, const LOW: usize, const SUB: usize, G>(
    block: &mut [C64],
    g: &G,
) where
    G: Fn(&mut C64, &mut C64, &mut C64, &mut C64),
{
    const { assert!(CHUNK == 2 * HIGH && LOW < HIGH) };
    for chunk in block.chunks_exact_mut(CHUNK) {
        let (lower, upper) = chunk.split_at_mut(HIGH);
        quads_in::<LOW, SUB, G>(lower, upper, g);
    }
}

/// The inner cut of [`for_each_quad`]: `lower` and `upper` are equal slices
/// (bit `hi` clear and set) that are whole numbers of `2 * low` sub-chunks.
#[inline]
fn for_each_quad_in<G>(lower: &mut [C64], upper: &mut [C64], low: usize, g: &G)
where
    G: Fn(&mut C64, &mut C64, &mut C64, &mut C64),
{
    match low {
        1 => quads_in::<1, 2, G>(lower, upper, g),
        2 => quads_in::<2, 4, G>(lower, upper, g),
        4 => quads_in::<4, 8, G>(lower, upper, g),
        _ => {
            for ((s00, s01), (s10, s11)) in halves(lower, low).zip(halves(upper, low)) {
                zip_quads(s00, s01, s10, s11, g);
            }
        }
    }
}

/// [`for_each_quad_in`] for a low bit of `LOW` amplitudes known at compile
/// time (`SUB` = `2 * LOW`).
#[inline]
fn quads_in<const LOW: usize, const SUB: usize, G>(lower: &mut [C64], upper: &mut [C64], g: &G)
where
    G: Fn(&mut C64, &mut C64, &mut C64, &mut C64),
{
    const { assert!(SUB == 2 * LOW) };
    for (l, u) in lower.chunks_exact_mut(SUB).zip(upper.chunks_exact_mut(SUB)) {
        let (s00, s01) = l.split_at_mut(LOW);
        let (s10, s11) = u.split_at_mut(LOW);
        zip_quads(s00, s01, s10, s11, g);
    }
}

/// How many tasks the parallel dense kernels aim to give rayon at least. A
/// target with at least this many chunks parallelizes across chunks alone. A
/// higher one has fewer, longer chunks (a single one for the top qubit), so
/// the halves of each chunk are also cut, at the same offsets, into pieces
/// that make about this many tasks: no target leaves the pool idle. Only the
/// split changes with it, never which amplitudes meet, so it is a scheduling
/// knob, not part of the result. 64 tasks leave rayon room to balance a
/// 16-thread pool by stealing; rayon splits a parallel iterator only as far
/// as its pool needs, so on a smaller pool neighbouring pieces run back to
/// back in one task.
#[cfg(feature = "parallel")]
const PAR_TASKS: usize = 64;

/// The fewest amplitudes a parallel task of the dense kernels covers (4 KiB),
/// so that on a small buffer the per-task overhead stays below the work.
#[cfg(feature = "parallel")]
const PAR_GRAIN: usize = 256;

/// The parallel [`for_each_pair`] over the whole buffer, same pairs and same
/// `g` per pair; see [`PAR_TASKS`].
#[cfg(feature = "parallel")]
fn par_for_each_pair<G>(data: &mut [C64], half: usize, g: &G)
where
    G: Fn(&mut C64, &mut C64) + Sync,
{
    use rayon::prelude::*;
    let len = data.len();
    if len / (2 * half) >= PAR_TASKS {
        // Many chunks: blocks of whole chunks, each walked sequentially.
        data.par_chunks_mut((2 * half).max(PAR_GRAIN))
            .for_each(|block| for_each_pair(block, half, g));
    } else {
        // Few, long chunks: cut both halves of each chunk at the same offsets,
        // so `lower` piece `j` still pairs element by element with `upper`
        // piece `j`. (On a buffer small enough that `piece` exceeds `half`,
        // each half is a single piece.)
        let piece = (len / (2 * PAR_TASKS)).max(PAR_GRAIN / 2);
        data.par_chunks_mut(2 * half).for_each(|chunk| {
            let (lower, upper) = chunk.split_at_mut(half);
            lower
                .par_chunks_mut(piece)
                .zip(upper.par_chunks_mut(piece))
                .for_each(|(a, b)| zip_pairs(a, b, g));
        });
    }
}

/// The parallel [`for_each_quad`] over the whole buffer, same groups and same
/// `g` per group: the cut goes one level deeper the fewer groups each level
/// leaves; see [`PAR_TASKS`].
#[cfg(feature = "parallel")]
fn par_for_each_quad<G>(data: &mut [C64], low: usize, high: usize, g: &G)
where
    G: Fn(&mut C64, &mut C64, &mut C64, &mut C64) + Sync,
{
    use rayon::prelude::*;
    let len = data.len();
    if len / (2 * high) >= PAR_TASKS {
        // Many `2 * high` chunks: blocks of whole chunks.
        data.par_chunks_mut((2 * high).max(PAR_GRAIN))
            .for_each(|block| for_each_quad(block, low, high, g));
    } else if len / (4 * low) >= PAR_TASKS {
        // Few chunks but many `2 * low` sub-chunks: cut both halves of each
        // chunk at the same offsets. `piece` is a multiple of `2 * low` (there
        // are at least `PAR_TASKS` sub-chunk pairs of `4 * low`), so every
        // piece is a whole number of sub-chunks.
        let piece = (len / (2 * PAR_TASKS)).max(PAR_GRAIN / 2);
        data.par_chunks_mut(2 * high).for_each(|chunk| {
            let (lower, upper) = chunk.split_at_mut(high);
            lower
                .par_chunks_mut(piece)
                .zip(upper.par_chunks_mut(piece))
                .for_each(|(a, b)| for_each_quad_in(a, b, low, g));
        });
    } else {
        // Few, long sub-chunks too (both bits high): cut the four slices of
        // each group at the same offsets.
        let piece = (len / (4 * PAR_TASKS)).max(PAR_GRAIN / 4);
        data.par_chunks_mut(2 * high).for_each(|chunk| {
            let (lower, upper) = chunk.split_at_mut(high);
            lower
                .par_chunks_mut(2 * low)
                .zip(upper.par_chunks_mut(2 * low))
                .for_each(|(a, b)| {
                    let (s00, s01) = a.split_at_mut(low);
                    let (s10, s11) = b.split_at_mut(low);
                    s00.par_chunks_mut(piece)
                        .zip(s01.par_chunks_mut(piece))
                        .zip(s10.par_chunks_mut(piece).zip(s11.par_chunks_mut(piece)))
                        .for_each(|((w, x), (y, z))| zip_quads(w, x, y, z, g));
                });
        });
    }
}

/// [`for_each_pair`] over the whole buffer, on rayon when `parallel` (and the
/// feature) is on.
fn walk_pairs<G>(data: &mut [C64], half: usize, g: &G, parallel: bool)
where
    G: Fn(&mut C64, &mut C64) + Sync,
{
    #[cfg(feature = "parallel")]
    if parallel {
        par_for_each_pair(data, half, g);
        return;
    }

    #[cfg(not(feature = "parallel"))]
    let _ = parallel;

    for_each_pair(data, half, g);
}

/// [`for_each_quad`] over the whole buffer, on rayon when `parallel` (and the
/// feature) is on.
fn walk_quads<G>(data: &mut [C64], low: usize, high: usize, g: &G, parallel: bool)
where
    G: Fn(&mut C64, &mut C64, &mut C64, &mut C64) + Sync,
{
    #[cfg(feature = "parallel")]
    if parallel {
        par_for_each_quad(data, low, high, g);
        return;
    }

    #[cfg(not(feature = "parallel"))]
    let _ = parallel;

    for_each_quad(data, low, high, g);
}

/// Dense single-qubit gate on target `t`.
pub(crate) fn apply_1q(data: &mut [C64], n: usize, t: usize, m: &[[C64; 2]; 2], parallel: bool) {
    // Real `assert!`s, not `debug_assert!`s, in release too: with a target
    // outside the register or a buffer that is not `2^n` long, the chunks
    // would not line up with the qubits and the kernel would compute a wrong
    // state without a word. Callers validate first and return a typed error;
    // reaching these is a bug.
    assert!(t < n);
    assert!(data.len() == 1usize << n);
    let g = |a: &mut C64, b: &mut C64| apply_2x2(m, a, b);
    walk_pairs(data, 1usize << t, &g, parallel);
}

/// Diagonal single-qubit gate: multiply each amplitude by `d0` or `d1`
/// depending on bit `t`. No pairing required.
pub(crate) fn apply_diagonal_1q(data: &mut [C64], t: usize, d0: C64, d1: C64, parallel: bool) {
    let bit = 1usize << t;

    #[cfg(feature = "parallel")]
    if parallel {
        use rayon::prelude::*;
        data.par_iter_mut().enumerate().for_each(|(i, amp)| {
            *amp *= if i & bit == 0 { d0 } else { d1 };
        });
        return;
    }

    #[cfg(not(feature = "parallel"))]
    let _ = parallel;

    for (i, amp) in data.iter_mut().enumerate() {
        *amp *= if i & bit == 0 { d0 } else { d1 };
    }
}

/// Diagonal two-qubit gate: multiply each amplitude by `diag[(b_q1 << 1) | b_q0]`.
/// Covers `Cz` and `Rzz`, both symmetric in their operands.
pub(crate) fn apply_diagonal_2q(
    data: &mut [C64],
    q0: usize,
    q1: usize,
    diag: [C64; 4],
    parallel: bool,
) {
    let b0 = 1usize << q0;
    let b1 = 1usize << q1;

    #[cfg(feature = "parallel")]
    if parallel {
        use rayon::prelude::*;
        data.par_iter_mut().enumerate().for_each(|(i, amp)| {
            let k = ((usize::from(i & b1 != 0)) << 1) | usize::from(i & b0 != 0);
            *amp *= diag[k];
        });
        return;
    }

    #[cfg(not(feature = "parallel"))]
    let _ = parallel;

    for (i, amp) in data.iter_mut().enumerate() {
        let k = ((usize::from(i & b1 != 0)) << 1) | usize::from(i & b0 != 0);
        *amp *= diag[k];
    }
}

/// One operator in a fused diagonal run, reduced to the bit masks and phase
/// factors its per-index contribution needs.
///
/// Built from a [`GateInstruction`](polypus_circuit::GateInstruction) by the
/// statevector layer, mirroring the bit extraction in [`apply_diagonal_1q`] /
/// [`apply_diagonal_2q`]; consumed by [`apply_diagonal_run`]. The stored values
/// are bit *masks* (`1 << qubit`), not qubit indices.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum DiagonalOp {
    /// 1-qubit diagonal: multiply by `d0` when qubit bit `bit` is clear, `d1`
    /// when it is set.
    One { bit: usize, d0: C64, d1: C64 },
    /// 2-qubit diagonal: multiply by `diag[(b1_set << 1) | b0_set]`, exactly the
    /// indexing [`apply_diagonal_2q`] uses.
    Two {
        b0: usize,
        b1: usize,
        diag: [C64; 4],
    },
}

/// Amplitudes carried through the whole run together before moving on — the
/// cache-blocking tile that makes fusion pay off.
///
/// A naive fused pass (one loop over the buffer, an op loop *inside* it) loses to
/// the per-gate kernels: its inner op loop branches on a runtime-length,
/// heterogeneous op list, which the compiler cannot vectorize, so it runs at
/// scalar speed and — being compute-bound — never cashes in the memory-traffic it
/// saves. Tiling fixes both. Each tile is multiplied by every op while it stays
/// hot in cache, so the run costs ~one main-memory traversal rather than one per
/// op (the point of fusing), and each op is applied to the tile by a *monomorphic*
/// inner loop ([`block_diagonal_1q`] / [`block_diagonal_2q`], the same body as the
/// single-gate kernels) that vectorizes exactly as they do.
///
/// 4096 amplitudes = 64 KiB sits in L2 on every target. The pass is insensitive
/// to the exact value across 512–32768 (measured), so this is a locality knob,
/// not a hardware-tuned constant.
///
/// The end-to-end speedup fusion buys over the gate-by-gate path is measured by
/// `benchmarks/bench_fusion.py` (the `qft`/`trotter` families exercise these
/// diagonal runs) — `fusion=False` vs `fusion=True` on the same build.
const DIAGONAL_TILE: usize = 4096;

/// Multiply one cache tile by a 1-qubit diagonal op. `start` is the tile's global
/// index, so `start + local` reconstructs each amplitude's basis index for the
/// bit test — the same per-index phase as [`apply_diagonal_1q`].
///
/// The `+` keeps the overflow check the release profile puts on it
/// (`Cargo.toml`) on purpose. Tiles are aligned, so `start | local` would give
/// the same index without the check, but measured on the baseline x86-64
/// target that is slower (#427): with the check gone LLVM vectorizes the loop
/// with a mask select, and `benchmarks/bench_fusion.py`'s fused `trotter` at
/// 22 qubits on one thread took 12 % longer. The checked loop stays scalar
/// with a well-predicted branch.
#[inline]
fn block_diagonal_1q(tile: &mut [C64], start: usize, bit: usize, d0: C64, d1: C64) {
    for (local, amp) in tile.iter_mut().enumerate() {
        *amp *= if (start + local) & bit == 0 { d0 } else { d1 };
    }
}

/// Multiply one cache tile by a 2-qubit diagonal op — the [`apply_diagonal_2q`]
/// body over a tile. `start + local`, checked, as in [`block_diagonal_1q`].
#[inline]
fn block_diagonal_2q(tile: &mut [C64], start: usize, b0: usize, b1: usize, diag: [C64; 4]) {
    for (local, amp) in tile.iter_mut().enumerate() {
        let i = start + local;
        let k = ((usize::from(i & b1 != 0)) << 1) | usize::from(i & b0 != 0);
        *amp *= diag[k];
    }
}

/// Fused diagonal run: apply every op in `ops` to the buffer, multiplying each
/// amplitude by the product of the ops' per-index factors, tiled so the buffer is
/// traversed through main memory roughly once for the whole run instead of once
/// per op — the win over applying each op through
/// [`apply_diagonal_1q`] / [`apply_diagonal_2q`] in turn.
///
/// Ops are first partitioned into monomorphic 1-qubit and 2-qubit slices (`ops`
/// is capped at `MAX_FUSED_DIAGONAL_RUN`, so this is a tiny, one-off split), then
/// each tile is carried through all 1-qubit ops and all 2-qubit ops. Reordering is
/// sound: diagonal operators commute. The result is numerically what applying the
/// ops one at a time gives, to rounding — the same sequence of per-amplitude
/// multiplies, only regrouped.
pub(crate) fn apply_diagonal_run(data: &mut [C64], ops: &[DiagonalOp], parallel: bool) {
    // Sized to how many of each variant `ops` actually holds, not to
    // `ops.len()` for both: a run of all-`Two` gates (every QFT phase column,
    // for instance — it never contains a `One`) used to reserve a same-sized
    // `ones` that stayed empty, and an equally oversized `twos` on top of
    // that. One pass over `ops` (cheap — reading tags, no buffer touch) to
    // count each variant means neither `Vec` reserves a single byte it
    // doesn't use.
    let (ones_count, twos_count) = ops
        .iter()
        .fold((0usize, 0usize), |(ones, twos), op| match op {
            DiagonalOp::One { .. } => (ones + 1, twos),
            DiagonalOp::Two { .. } => (ones, twos + 1),
        });
    let mut ones: Vec<(usize, C64, C64)> = Vec::with_capacity(ones_count);
    let mut twos: Vec<(usize, usize, [C64; 4])> = Vec::with_capacity(twos_count);
    for op in ops {
        match op {
            DiagonalOp::One { bit, d0, d1 } => ones.push((*bit, *d0, *d1)),
            DiagonalOp::Two { b0, b1, diag } => twos.push((*b0, *b1, *diag)),
        }
    }

    // One tile carried through every op: monomorphic inner loops, cache-resident.
    let apply_tile = |start: usize, tile: &mut [C64]| {
        for &(bit, d0, d1) in &ones {
            block_diagonal_1q(tile, start, bit, d0, d1);
        }
        for &(b0, b1, diag) in &twos {
            block_diagonal_2q(tile, start, b0, b1, diag);
        }
    };

    #[cfg(feature = "parallel")]
    if parallel {
        use rayon::prelude::*;
        data.par_chunks_mut(DIAGONAL_TILE)
            .enumerate()
            .for_each(|(t, tile)| apply_tile(t * DIAGONAL_TILE, tile));
        return;
    }

    #[cfg(not(feature = "parallel"))]
    let _ = parallel;

    for (t, tile) in data.chunks_mut(DIAGONAL_TILE).enumerate() {
        apply_tile(t * DIAGONAL_TILE, tile);
    }
}

/// Controlled single-qubit gate: apply `m` to the `(i0, i1)` pair on target `t`
/// for every sub-state whose control bit `c` is set. Only those pairs are
/// visited: of each group of four on bits `(c, t)` (see [`for_each_quad`]),
/// the slice with `c` set and `t` clear pairs with the one with both set — no
/// time is spent on a pair the control would discard, and the other two
/// slices are never read. Used for the controlled 1-qubit gates other than
/// `Cx`, which [`apply_mcx`] exchanges: on low operands this walk is faster
/// for a 2×2 than the multi-controlled one.
pub(crate) fn apply_controlled_1q(
    data: &mut [C64],
    n: usize,
    c: usize,
    t: usize,
    m: &[[C64; 2]; 2],
    parallel: bool,
) {
    // See `apply_1q`.
    assert!(c < n && t < n && c != t);
    assert!(data.len() == 1usize << n);
    let (low, high) = (1usize << c.min(t), 1usize << c.max(t));
    if c > t {
        // `c` is the high bit: `i0` in `s10`, `i1` in `s11`.
        let g = |_: &mut C64, _: &mut C64, i0: &mut C64, i1: &mut C64| apply_2x2(m, i0, i1);
        walk_quads(data, low, high, &g, parallel);
    } else {
        // `c` is the low bit: `i0` in `s01`, `i1` in `s11`.
        let g = |_: &mut C64, i0: &mut C64, _: &mut C64, i1: &mut C64| apply_2x2(m, i0, i1);
        walk_quads(data, low, high, &g, parallel);
    }
}

/// Dense two-qubit gate on `(q0, q1)`: `m` is in the `[00, 01, 10, 11]` basis
/// ordered by `(bit_q1, bit_q0)` — by operand, not by position, so with
/// `q0 > q1` its "01" is the higher bit. Used for `Rxx` and the 4×4 of a
/// fused two-qubit component (`Swap` is exchanged by [`apply_mc_swap`]).
pub(crate) fn apply_2q(
    data: &mut [C64],
    n: usize,
    q0: usize,
    q1: usize,
    m: &[[C64; 4]; 4],
    parallel: bool,
) {
    // See `apply_1q`.
    assert!(q0 < n && q1 < n && q0 != q1 && data.len() == 1usize << n);
    let (low, high) = (1usize << q0.min(q1), 1usize << q0.max(q1));
    // The walk hands each group over by `(bit hi, bit lo)`; `m` wants it by
    // `(bit_q1, bit_q0)`, which is the same order when `q1` is the high bit
    // and swaps "01" and "10" when it is the low one.
    if q0 < q1 {
        let g = |a: &mut C64, b: &mut C64, c: &mut C64, d: &mut C64| apply_4x4(m, a, b, c, d);
        walk_quads(data, low, high, &g, parallel);
    } else {
        let g = |a: &mut C64, b: &mut C64, c: &mut C64, d: &mut C64| apply_4x4(m, a, c, b, d);
        walk_quads(data, low, high, &g, parallel);
    }
}

// ── Multi-controlled updates (#425) ──────────────────────────────────────
//
// `X`, `Cx`, `Ccx`, `C3x` and `C4x` exchange the two amplitudes of every target
// pair whose controls are all set; `Swap` and `Cswap` exchange the `|01⟩` and
// `|10⟩` amplitudes of every operand pair whose control (if any) is set; and
// `C3sqrtx` applies a 2×2 to the target pairs with all three controls set.
// One walk serves all three: it cuts the buffer by each operand's bit, from the
// highest bit down, as the dense kernels do, and descends only into the halves
// the update touches — the half with a control set, both halves of the paired
// bit (which it then walks side by side), and for a swap the half of the lower
// operand that meets the other side. No amplitude outside the touched pairs is
// read, and none is written twice, so it is one pass over the selected pairs
// instead of the 15 to 95 passes of the gates' `qelib1.inc` definitions.
//
// The body is a function of the two amplitudes of a pair, so a permutation
// moves them unchanged and a 2×2 runs the same arithmetic as `apply_1q`: on
// either path, every pair is visited once with the same body, which keeps the
// parallel result bit for bit the sequential one (docs/ENGINEERING.md §4).

/// Most controls a multi-controlled update takes (`C4x`).
const MAX_CONTROLS: usize = 4;

/// What a bit below the paired one does to the side-by-side walk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Low {
    /// A control: both sides are walked in their half with the bit set.
    Control,
    /// The lower operand of a swap: the side with the paired bit clear is
    /// walked in its half with this bit set, the other side in its half with
    /// it clear, so `|01⟩` meets `|10⟩`.
    Cross,
}

/// The operands of one multi-controlled update as bit masks (`1 << qubit`),
/// in the order the walk cuts them: the controls above the paired bit, the
/// paired bit, then the controls and swap operand below it, each list from the
/// highest bit down.
struct McBits {
    above: [usize; MAX_CONTROLS],
    num_above: usize,
    pair: usize,
    below: [(usize, Low); MAX_CONTROLS + 1],
    num_below: usize,
}

impl McBits {
    /// The bits of an update on `pair` (the target, or a swap's higher
    /// operand) controlled by `controls`, with `cross` the lower operand of a
    /// swap. The caller has checked that every qubit is distinct, inside the
    /// register, and that `cross` (if any) is below `pair`.
    fn new(controls: &[usize], pair: usize, cross: Option<usize>) -> Self {
        let mut bits = McBits {
            above: [0; MAX_CONTROLS],
            num_above: 0,
            pair: 1 << pair,
            below: [(0, Low::Control); MAX_CONTROLS + 1],
            num_below: 0,
        };
        for &c in controls {
            if c > pair {
                bits.above[bits.num_above] = 1 << c;
                bits.num_above += 1;
            } else {
                bits.below[bits.num_below] = (1 << c, Low::Control);
                bits.num_below += 1;
            }
        }
        if let Some(x) = cross {
            bits.below[bits.num_below] = (1 << x, Low::Cross);
            bits.num_below += 1;
        }
        bits.above[..bits.num_above].sort_unstable_by_key(|&b| std::cmp::Reverse(b));
        bits.below[..bits.num_below].sort_unstable_by_key(|&(b, _)| std::cmp::Reverse(b));
        bits
    }

    fn above(&self) -> &[usize] {
        &self.above[..self.num_above]
    }

    fn below(&self) -> &[(usize, Low)] {
        &self.below[..self.num_below]
    }
}

/// Amplitudes in the fixed-length block the walk switches to once every bit
/// left is among the three lowest: cutting 1-, 2- or 4-amplitude halves out
/// one at a time costs more than the swap they feed (measured: without it,
/// `X` and `Cx` on low qubits were slower than the matrix kernels they
/// replace).
const MC_BLOCK: usize = 8;

/// The pairs a multi-controlled update touches inside one block of
/// [`MC_BLOCK`] amplitudes whose remaining bits are all below it: `(a[j],
/// b[j])` for `j < len`, as indices into the block (or into the two sides'
/// blocks, side by side). A short table on the stack, built once per walk.
struct Leaf {
    a: [usize; MC_BLOCK],
    b: [usize; MC_BLOCK],
    len: usize,
}

impl Leaf {
    /// The pairs of a block in which the bits of `set` must be set, the bit
    /// `pair` (0 once the walk has split on it) is the one paired, and the bit
    /// `cross` (0 if none) is the lower operand of a swap: index `k` meets
    /// `(k | pair) ^ cross`.
    fn new(set: usize, pair: usize, cross: usize) -> Self {
        let mut leaf = Leaf {
            a: [0; MC_BLOCK],
            b: [0; MC_BLOCK],
            len: 0,
        };
        for k in 0..MC_BLOCK {
            if k & set == set && k & pair == 0 && k & cross == cross {
                leaf.a[leaf.len] = k;
                leaf.b[leaf.len] = (k | pair) ^ cross;
                leaf.len += 1;
            }
        }
        leaf
    }

    /// The table for the bits left in a walk that has not split on the paired
    /// bit yet: `above` controls (all below the block) then the paired bit.
    fn unsplit(above: &[usize], pair: usize, below: &[(usize, Low)]) -> Self {
        let (set, cross) = low_masks(below);
        Leaf::new(set | above.iter().fold(0, |m, &b| m | b), pair, cross)
    }

    /// The table for the bits left once the walk has split on the paired bit.
    fn split(below: &[(usize, Low)]) -> Self {
        let (set, cross) = low_masks(below);
        Leaf::new(set, 0, cross)
    }

    /// The table's pairs within one block.
    #[inline]
    fn apply_one<G>(&self, block: &mut [C64], g: &G)
    where
        G: Fn(C64, C64) -> (C64, C64),
    {
        let Ok(block) = <&mut [C64; MC_BLOCK]>::try_from(block) else {
            return;
        };
        for (&i, &j) in self.a[..self.len].iter().zip(&self.b[..self.len]) {
            let (x, y) = g(block[i % MC_BLOCK], block[j % MC_BLOCK]);
            block[i % MC_BLOCK] = x;
            block[j % MC_BLOCK] = y;
        }
    }

    /// The table's pairs across two blocks walked side by side.
    #[inline]
    fn apply_two<G>(&self, lower: &mut [C64], upper: &mut [C64], g: &G)
    where
        G: Fn(C64, C64) -> (C64, C64),
    {
        let (Ok(lower), Ok(upper)) = (
            <&mut [C64; MC_BLOCK]>::try_from(lower),
            <&mut [C64; MC_BLOCK]>::try_from(upper),
        ) else {
            return;
        };
        for (&i, &j) in self.a[..self.len].iter().zip(&self.b[..self.len]) {
            let (x, y) = g(lower[i % MC_BLOCK], upper[j % MC_BLOCK]);
            lower[i % MC_BLOCK] = x;
            upper[j % MC_BLOCK] = y;
        }
    }
}

/// The masks of the controls and of the swap operand among `below`.
fn low_masks(below: &[(usize, Low)]) -> (usize, usize) {
    below
        .iter()
        .fold((0, 0), |(set, cross), &(b, role)| match role {
            Low::Control => (set | b, cross),
            Low::Cross => (set, cross | b),
        })
}

/// The walk before the split on the paired bit: `s` is a whole number of
/// chunks of the first bit left (the highest of `above`, else `pair`); a
/// control keeps the half with its bit set, the paired bit hands both halves
/// to [`mc_two`].
fn mc_one<G>(s: &mut [C64], above: &[usize], pair: usize, below: &[(usize, Low)], g: &G)
where
    G: Fn(C64, C64) -> (C64, C64),
{
    let half = above.first().copied().unwrap_or(pair);
    if half <= MC_BLOCK / 2 && s.len() >= MC_BLOCK {
        let leaf = Leaf::unsplit(above, pair, below);
        for block in s.chunks_exact_mut(MC_BLOCK) {
            leaf.apply_one(block, g);
        }
        return;
    }
    match above.split_first() {
        Some((_, rest)) => {
            for (_, upper) in halves(s, half) {
                mc_one(upper, rest, pair, below, g);
            }
        }
        None => {
            for (lower, upper) in halves(s, half) {
                mc_two(lower, upper, below, g);
            }
        }
    }
}

/// The walk after the split on the paired bit: `a` (paired bit clear) and `b`
/// (set) are equal slices whose `k`-th elements correspond, each a whole
/// number of chunks of the first bit of `below`; `g` meets each selected
/// element of `a` with its partner in `b`.
fn mc_two<G>(a: &mut [C64], b: &mut [C64], below: &[(usize, Low)], g: &G)
where
    G: Fn(C64, C64) -> (C64, C64),
{
    let Some((&(half, role), rest)) = below.split_first() else {
        for (x, y) in a.iter_mut().zip(b) {
            (*x, *y) = g(*x, *y);
        }
        return;
    };
    if half <= MC_BLOCK / 2 && a.len() >= MC_BLOCK {
        let leaf = Leaf::split(below);
        for (x, y) in a
            .chunks_exact_mut(MC_BLOCK)
            .zip(b.chunks_exact_mut(MC_BLOCK))
        {
            leaf.apply_two(x, y, g);
        }
        return;
    }
    for ((_, a1), (b0, b1)) in halves(a, half).zip(halves(b, half)) {
        match role {
            Low::Control => mc_two(a1, b1, rest, g),
            Low::Cross => mc_two(a1, b0, rest, g),
        }
    }
}

/// The parallel [`mc_one`]: a slice longer than one chunk of its first bit is
/// cut in two at a chunk boundary and both run on rayon, until a piece is at
/// most `grain` amplitudes, which then runs [`mc_one`]. Only the split
/// changes, never which amplitudes meet.
#[cfg(feature = "parallel")]
fn par_mc_one<G>(
    s: &mut [C64],
    above: &[usize],
    pair: usize,
    below: &[(usize, Low)],
    g: &G,
    grain: usize,
) where
    G: Fn(C64, C64) -> (C64, C64) + Sync,
{
    if s.len() <= grain {
        mc_one(s, above, pair, below, g);
        return;
    }
    let half = above.first().copied().unwrap_or(pair);
    if s.len() > 2 * half {
        // Several chunks: halve at a chunk boundary (both lengths are powers
        // of two, so the middle is one).
        let (x, y) = s.split_at_mut(s.len() / 2);
        rayon::join(
            || par_mc_one(x, above, pair, below, g, grain),
            || par_mc_one(y, above, pair, below, g, grain),
        );
        return;
    }
    let (lower, upper) = s.split_at_mut(half);
    match above.split_first() {
        Some((_, rest)) => par_mc_one(upper, rest, pair, below, g, grain),
        None => par_mc_two(lower, upper, below, g, grain),
    }
}

/// The parallel [`mc_two`]: both sides are cut at the same offsets, so piece
/// `j` of `a` still meets piece `j` of `b`.
#[cfg(feature = "parallel")]
fn par_mc_two<G>(a: &mut [C64], b: &mut [C64], below: &[(usize, Low)], g: &G, grain: usize)
where
    G: Fn(C64, C64) -> (C64, C64) + Sync,
{
    if 2 * a.len() <= grain {
        mc_two(a, b, below, g);
        return;
    }
    match below.split_first() {
        // One chunk of the first bit on each side: descend into the halves it
        // selects.
        Some((&(half, role), rest)) if a.len() <= 2 * half => {
            let (_, a1) = a.split_at_mut(half);
            let (b0, b1) = b.split_at_mut(half);
            match role {
                Low::Control => par_mc_two(a1, b1, rest, g, grain),
                Low::Cross => par_mc_two(a1, b0, rest, g, grain),
            }
        }
        // Several chunks, or no bit left: halve both sides at the same offset.
        _ => {
            let mid = a.len() / 2;
            let (a0, a1) = a.split_at_mut(mid);
            let (b0, b1) = b.split_at_mut(mid);
            rayon::join(
                || par_mc_two(a0, b0, below, g, grain),
                || par_mc_two(a1, b1, below, g, grain),
            );
        }
    }
}

/// Run the multi-controlled walk over the whole buffer, on rayon when
/// `parallel` (and the feature) is on.
fn walk_mc<G>(data: &mut [C64], bits: &McBits, g: &G, parallel: bool)
where
    G: Fn(C64, C64) -> (C64, C64) + Sync,
{
    #[cfg(feature = "parallel")]
    if parallel {
        // About `PAR_TASKS` pieces, none under `PAR_GRAIN` amplitudes, like the
        // dense kernels.
        let grain = (data.len() / PAR_TASKS).max(PAR_GRAIN);
        par_mc_one(data, bits.above(), bits.pair, bits.below(), g, grain);
        return;
    }

    #[cfg(not(feature = "parallel"))]
    let _ = parallel;

    mc_one(data, bits.above(), bits.pair, bits.below(), g);
}

/// The preconditions of the multi-controlled kernels, as real `assert!`s (see
/// `apply_1q`): every operand inside the register and distinct, at most
/// [`MAX_CONTROLS`] controls, a `2^n` buffer.
fn assert_mc_operands(data: &[C64], n: usize, controls: &[usize], operands: &[usize]) {
    assert!(controls.len() <= MAX_CONTROLS);
    assert!(data.len() == 1usize << n);
    let mut seen = 0usize;
    for &q in controls.iter().chain(operands) {
        assert!(q < n && seen & (1 << q) == 0);
        seen |= 1 << q;
    }
}

/// Multi-controlled X on target `t`: exchange `i` and `i | 1 << t` for every
/// `i` with bit `t` clear and every bit of `controls` set (0 to 4 controls:
/// `X`, `Cx`, `Ccx`, `C3x`, `C4x`). A permutation: each amplitude moves bit for
/// bit, and only the `2^(n - k)` amplitudes with the `k` controls set are
/// touched.
pub(crate) fn apply_mcx(data: &mut [C64], n: usize, controls: &[usize], t: usize, parallel: bool) {
    assert_mc_operands(data, n, controls, &[t]);
    let bits = McBits::new(controls, t, None);
    walk_mc(data, &bits, &|a, b| (b, a), parallel);
}

/// Multi-controlled swap of `q0` and `q1`: exchange the amplitudes with
/// `(bit q1, bit q0) = (0, 1)` and `(1, 0)` among those with every bit of
/// `controls` set (`Swap`, and `Cswap` with one control). A permutation, like
/// [`apply_mcx`].
pub(crate) fn apply_mc_swap(
    data: &mut [C64],
    n: usize,
    controls: &[usize],
    q0: usize,
    q1: usize,
    parallel: bool,
) {
    assert_mc_operands(data, n, controls, &[q0, q1]);
    let bits = McBits::new(controls, q0.max(q1), Some(q0.min(q1)));
    walk_mc(data, &bits, &|a, b| (b, a), parallel);
}

/// Multi-controlled 2×2: apply `m` to the pair `(i, i | 1 << t)` for every
/// `i` with bit `t` clear and every bit of `controls` set, with the same
/// arithmetic as [`apply_1q`] (`C3sqrtx` is `√X` with three controls). Gates
/// with a single control stay on [`apply_controlled_1q`], which is faster for
/// them on low operands.
pub(crate) fn apply_mc_1q(
    data: &mut [C64],
    n: usize,
    controls: &[usize],
    t: usize,
    m: &[[C64; 2]; 2],
    parallel: bool,
) {
    assert_mc_operands(data, n, controls, &[t]);
    let bits = McBits::new(controls, t, None);
    walk_mc(data, &bits, &|a, b| combine_1q(m, a, b), parallel);
}

// ── Reductions (adjoint differentiation) ─────────────────────────────────
//
// A reduction is a floating-point sum, and addition is not associative: summed
// in whatever order a thread pool happens to split the work, the result would
// change with the thread count. These kernels therefore fix the order: the
// buffer is cut into blocks of `REDUCTION_BLOCK` amplitudes, each block is
// summed sequentially from its first index, and the blocks' partial sums are
// added left to right. Both paths run exactly those additions — the parallel
// one only computes the blocks concurrently — so the result is bit for bit the
// same with or without `parallel` and for any number of threads
// (docs/ENGINEERING.md §4). No `unsafe`: the blocks are disjoint slices.

/// Amplitudes per block of a reduction. Part of the summation order, so
/// changing it changes the last bits of every reduction; it is not a tuning
/// knob. 4096 amplitudes (64 KiB) keeps a block in L2, and leaves the parallel
/// path one partial sum per 4096 amplitudes to collect (4 MiB at 30 qubits,
/// against a 16 GiB statevector).
pub(crate) const REDUCTION_BLOCK: usize = 4096;

/// One block of [`weigh`]: scale each amplitude by its weight and sum
/// `weight · |amplitude|²` over the block, from its first index. `start` is the
/// block's global index, a multiple of [`REDUCTION_BLOCK`] that the block's
/// local index never reaches, so `start | local` is the basis index, without
/// the overflow check the release profile puts on `+`. Unlike the tile loop of
/// [`block_diagonal_1q`], this showed no measurable difference either way
/// (`benchmarks/bench_adjoint.py`, #427). The flag is `false` if any weight is
/// not finite.
#[inline]
fn weigh_block<W: Fn(usize) -> f64>(chunk: &mut [C64], start: usize, weight: &W) -> (f64, bool) {
    let mut sum = 0.0;
    let mut finite = true;
    for (local, amp) in chunk.iter_mut().enumerate() {
        let w = weight(start | local);
        finite &= w.is_finite();
        sum += w * amp.norm_sqr();
        *amp = amp.scale(w);
    }
    (sum, finite)
}

/// Apply the diagonal operator `O|b⟩ = weight(b)|b⟩` in place and return
/// `⟨ψ|O|ψ⟩` of the state the buffer held, plus whether every weight was
/// finite. The sum runs in the fixed block order described above, so it is the
/// same with and without `parallel`.
pub(crate) fn weigh<W: Fn(usize) -> f64 + Sync>(
    data: &mut [C64],
    weight: &W,
    parallel: bool,
) -> (f64, bool) {
    #[cfg(feature = "parallel")]
    if parallel {
        use rayon::prelude::*;
        let partials: Vec<(f64, bool)> = data
            .par_chunks_mut(REDUCTION_BLOCK)
            .enumerate()
            .map(|(k, chunk)| weigh_block(chunk, k * REDUCTION_BLOCK, weight))
            .collect();
        return partials
            .into_iter()
            .fold((0.0, true), |(sum, finite), (s, f)| (sum + s, finite && f));
    }

    #[cfg(not(feature = "parallel"))]
    let _ = parallel;

    data.chunks_mut(REDUCTION_BLOCK)
        .enumerate()
        .fold((0.0, true), |(sum, finite), (k, chunk)| {
            let (s, f) = weigh_block(chunk, k * REDUCTION_BLOCK, weight);
            (sum + s, finite && f)
        })
}

/// One block of [`pauli_inner`], over the basis states `start..end`.
#[inline]
fn pauli_inner_block(
    lambda: &[C64],
    psi: &[C64],
    start: usize,
    end: usize,
    x: usize,
    z: usize,
) -> C64 {
    let mut acc = C64::new(0.0, 0.0);
    for b in start..end {
        let term = lambda[b ^ x].conj() * psi[b];
        if (b & z).count_ones() & 1 == 0 {
            acc += term;
        } else {
            acc -= term;
        }
    }
    acc
}

/// `Σ_b conj(λ[b ⊕ x]) · (−1)^{|b ∧ z|} · ψ[b]`, which is `⟨λ|X^x Z^z|ψ⟩` for
/// the Pauli string with `X` on the bits of `x` and `Z` on the bits of `z`
/// (`Z` acting first). A `Y` on a qubit is `i·X·Z` there, so the caller
/// multiplies by `i` per `Y`. Reads both buffers, allocates no third one, and
/// sums in the fixed block order described above.
pub(crate) fn pauli_inner(lambda: &[C64], psi: &[C64], x: usize, z: usize, parallel: bool) -> C64 {
    // `b ^ x` must stay inside the buffer: true when every bit of the masks is
    // a qubit of a `2^n` buffer. Callers build the masks from validated qubits;
    // reaching this is a bug, and indexing would panic anyway.
    assert!(lambda.len() == psi.len() && psi.len().is_power_of_two() && (x | z) < psi.len());
    let len = psi.len();
    let block = |k: usize| {
        let start = k * REDUCTION_BLOCK;
        pauli_inner_block(lambda, psi, start, (start + REDUCTION_BLOCK).min(len), x, z)
    };
    let blocks = len.div_ceil(REDUCTION_BLOCK);

    #[cfg(feature = "parallel")]
    if parallel {
        use rayon::prelude::*;
        let partials: Vec<C64> = (0..blocks).into_par_iter().map(block).collect();
        return partials
            .into_iter()
            .fold(C64::new(0.0, 0.0), |acc, partial| acc + partial);
    }

    #[cfg(not(feature = "parallel"))]
    let _ = parallel;

    (0..blocks).fold(C64::new(0.0, 0.0), |acc, k| acc + block(k))
}

/// One block of [`generator_inner`], over the basis states `start..end`.
#[inline]
fn generator_inner_block(
    lambda: &[C64],
    psi: &[C64],
    start: usize,
    end: usize,
    bit: usize,
    control: usize,
    g: &[[C64; 2]; 2],
) -> C64 {
    let mut acc = C64::new(0.0, 0.0);
    for b in start..end {
        if b & control != control {
            continue;
        }
        // Row `r` of `G` (the target bit of `b`): `(Gψ)[b] = g[r][r]·ψ[b] +
        // g[r][1−r]·ψ[b ⊕ bit]`. `r` is 0 or 1, so `1 − r` is `r ^ 1`,
        // without the overflow check of a subtraction.
        let r = usize::from(b & bit != 0);
        let g_psi = g[r][r] * psi[b] + g[r][r ^ 1] * psi[b ^ bit];
        acc += lambda[b].conj() * g_psi;
    }
    acc
}

/// `Σ_b conj(λ[b]) · ((Π ⊗ G)ψ)[b]`, which is `⟨λ|(Π ⊗ G)|ψ⟩` for the 2×2
/// matrix `g` on qubit `t` and `Π` the projector onto the basis states whose
/// bits in `control` are all `1` (`control = 0`: no control, `Π = I`). The
/// generator of a controlled gate `Π₀⊗I + Π₁⊗V(α)` is `Π₁ ⊗ (i·∂V·V†)`: not
/// unitary, so not a gate this crate applies, only read here. Reads both
/// buffers, allocates no third one, and sums in the fixed block order described
/// above.
pub(crate) fn generator_inner(
    lambda: &[C64],
    psi: &[C64],
    t: usize,
    control: usize,
    g: &[[C64; 2]; 2],
    parallel: bool,
) -> C64 {
    // `b ^ (1 << t)` must stay inside the buffer, and `control` must not name
    // the target: callers build both from a gate's validated, distinct qubits;
    // reaching this is a bug, and indexing would panic anyway.
    assert!(
        lambda.len() == psi.len()
            && psi.len().is_power_of_two()
            && t < usize::BITS as usize
            && (1usize << t) < psi.len()
            && control < psi.len()
            && control & (1 << t) == 0
    );
    let len = psi.len();
    let bit = 1usize << t;
    let block = |k: usize| {
        let start = k * REDUCTION_BLOCK;
        generator_inner_block(
            lambda,
            psi,
            start,
            (start + REDUCTION_BLOCK).min(len),
            bit,
            control,
            g,
        )
    };
    let blocks = len.div_ceil(REDUCTION_BLOCK);

    #[cfg(feature = "parallel")]
    if parallel {
        use rayon::prelude::*;
        let partials: Vec<C64> = (0..blocks).into_par_iter().map(block).collect();
        return partials
            .into_iter()
            .fold(C64::new(0.0, 0.0), |acc, partial| acc + partial);
    }

    #[cfg(not(feature = "parallel"))]
    let _ = parallel;

    (0..blocks).fold(C64::new(0.0, 0.0), |acc, k| acc + block(k))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gates;
    use crate::simulator::MAX_FUSED_DIAGONAL_RUN;

    /// Distinct, non-zero amplitudes across the whole buffer, so a dropped or
    /// mis-indexed factor shows up as a mismatch rather than hiding in a zero.
    fn sample_data(n: usize) -> Vec<C64> {
        (0..(1usize << n))
            .map(|i| C64::new(i as f64 + 1.0, i as f64 * 0.5 - 1.0))
            .collect()
    }

    fn one(q: usize, factors: (C64, C64)) -> DiagonalOp {
        DiagonalOp::One {
            bit: 1 << q,
            d0: factors.0,
            d1: factors.1,
        }
    }

    fn two(q0: usize, q1: usize, diag: [C64; 4]) -> DiagonalOp {
        DiagonalOp::Two {
            b0: 1 << q0,
            b1: 1 << q1,
            diag,
        }
    }

    /// Apply `ops` one at a time through the per-gate diagonal kernels — the
    /// reference behaviour the fused kernel must reproduce exactly.
    fn apply_sequential(data: &mut [C64], ops: &[DiagonalOp], parallel: bool) {
        for op in ops {
            match op {
                DiagonalOp::One { bit, d0, d1 } => {
                    apply_diagonal_1q(data, bit.trailing_zeros() as usize, *d0, *d1, parallel);
                }
                DiagonalOp::Two { b0, b1, diag } => {
                    apply_diagonal_2q(
                        data,
                        b0.trailing_zeros() as usize,
                        b1.trailing_zeros() as usize,
                        *diag,
                        parallel,
                    );
                }
            }
        }
    }

    /// The fused kernel must equal the sequential per-gate kernels, on both the
    /// sequential and (when compiled in) the parallel path.
    fn assert_fused_matches_sequential(n: usize, ops: &[DiagonalOp]) {
        let mut paths = vec![false];
        if cfg!(feature = "parallel") {
            paths.push(true);
        }
        for parallel in paths {
            let mut sequential = sample_data(n);
            let mut fused = sequential.clone();
            apply_sequential(&mut sequential, ops, parallel);
            apply_diagonal_run(&mut fused, ops, parallel);
            for (i, (a, b)) in sequential.iter().zip(fused.iter()).enumerate() {
                assert!(
                    (a - b).norm() < 1e-12,
                    "amplitude {i} differs (parallel={parallel}): sequential {a} vs fused {b}"
                );
            }
        }
    }

    #[test]
    fn fused_matches_sequential_on_a_same_qubit_run() {
        let ops = [
            one(1, gates::z()),
            one(1, gates::s()),
            one(1, gates::rz(0.7)),
            one(1, gates::t()),
            one(1, gates::tdg()),
        ];
        assert_fused_matches_sequential(4, &ops);
    }

    #[test]
    fn fused_matches_sequential_on_a_disjoint_qubit_run() {
        let ops = [
            one(0, gates::z()),
            one(2, gates::rz(1.1)),
            one(4, gates::s()),
            one(3, gates::sdg()),
        ];
        assert_fused_matches_sequential(5, &ops);
    }

    #[test]
    fn fused_matches_sequential_on_an_overlapping_1q_and_2q_run() {
        let ops = [
            one(1, gates::rz(0.3)),
            two(1, 3, gates::cz_diag()),
            two(1, 3, gates::rzz_diag(0.9)),
            two(0, 1, gates::cp_diag(1.3)),
            one(3, gates::t()),
            two(3, 1, gates::rzz_diag(-0.4)),
        ];
        assert_fused_matches_sequential(5, &ops);
    }

    #[test]
    fn fused_matches_sequential_at_the_cap_length() {
        let n = 6;
        let mut ops = Vec::with_capacity(MAX_FUSED_DIAGONAL_RUN);
        for k in 0..MAX_FUSED_DIAGONAL_RUN {
            let q = k % n;
            let op = match k % 4 {
                0 => one(q, gates::z()),
                1 => one(q, gates::rz(0.1 * k as f64)),
                2 => two(q, (q + 1) % n, gates::cz_diag()),
                _ => two(q, (q + 2) % n, gates::cp_diag(0.05 * k as f64)),
            };
            ops.push(op);
        }
        assert_eq!(ops.len(), MAX_FUSED_DIAGONAL_RUN);
        assert_fused_matches_sequential(n, &ops);
    }

    /// Several tiles, and ops on qubits whose bit comes from the tile's
    /// `start` rather than from the index inside the tile: the tests above fit
    /// in one tile (`start = 0`), so only this one sees a basis index rebuilt
    /// without `start`.
    #[test]
    #[cfg_attr(
        miri,
        ignore = "14 qubits take ~5 minutes under Miri; the fused tile loop runs under Miri in the single-tile fused tests"
    )]
    fn fused_matches_sequential_across_tiles() {
        // Four tiles (14 qubits with today's 4096-amplitude tile), and the two
        // top qubits above the tile's own bits.
        let tile_bits = DIAGONAL_TILE.trailing_zeros() as usize;
        let (qa, qb) = (tile_bits, tile_bits + 1);
        let n = tile_bits + 2;
        let ops = [
            one(qa, gates::rz(0.7)),
            one(qb, gates::t()),
            two(qa, qb, gates::cp_diag(1.3)),
            two(0, qb, gates::rzz_diag(-0.4)),
            one(1, gates::s()),
            two(qb, 5, gates::cz_diag()),
        ];
        assert_fused_matches_sequential(n, &ops);
    }

    /// The pre-#216 `apply_controlled_1q` body — every target pair visited over
    /// `2^(n-1)`, the control filtered inside the loop — kept as the semantic
    /// reference the direct enumeration must reproduce exactly.
    fn controlled_1q_filtered(data: &mut [C64], n: usize, c: usize, t: usize, m: &[[C64; 2]; 2]) {
        let low = (1usize << t) - 1;
        let bit = 1usize << t;
        let cbit = 1usize << c;
        for g in 0..(1usize << (n - 1)) {
            let i0 = (g & low) | ((g & !low) << 1);
            if i0 & cbit == 0 {
                continue;
            }
            let i1 = i0 | bit;
            let (na, nb) = combine_1q(m, data[i0], data[i1]);
            data[i0] = na;
            data[i1] = nb;
        }
    }

    /// For every `(c, t)` pair on `n` qubits: the sequential path equals the
    /// filtered reference, and (when compiled in) the parallel path equals the
    /// sequential one — both bit for bit (docs/ENGINEERING.md §4).
    fn assert_controlled_1q_matches_reference(n: usize, m: &[[C64; 2]; 2]) {
        for c in 0..n {
            for t in (0..n).filter(|&t| t != c) {
                let mut reference = sample_data(n);
                controlled_1q_filtered(&mut reference, n, c, t, m);

                let mut sequential = sample_data(n);
                apply_controlled_1q(&mut sequential, n, c, t, m, false);
                assert!(
                    sequential == reference,
                    "sequential path differs from the filtered reference (n={n}, c={c}, t={t})"
                );

                if cfg!(feature = "parallel") {
                    let mut parallel = sample_data(n);
                    apply_controlled_1q(&mut parallel, n, c, t, m, true);
                    assert!(
                        parallel == sequential,
                        "parallel path differs from the sequential one (n={n}, c={c}, t={t})"
                    );
                }
            }
        }
    }

    #[test]
    fn controlled_1q_matches_filtered_reference_on_two_qubits() {
        // n = 2 is the edge of the direct enumeration: a single sub-state g = 0.
        assert_controlled_1q_matches_reference(2, &gates::x());
        assert_controlled_1q_matches_reference(2, &gates::u(0.7, 1.1, -0.4));
    }

    #[test]
    fn controlled_1q_matches_filtered_reference_on_every_pair() {
        for n in [3, 5, 7] {
            assert_controlled_1q_matches_reference(n, &gates::x());
            assert_controlled_1q_matches_reference(n, &gates::u(0.7, 1.1, -0.4));
        }
    }

    /// For every target `t` on `n` qubits: the sequential path equals a
    /// reference that finds each pair by scanning for bit `t` clear, and (when
    /// compiled in) the parallel path equals the sequential one — both bit for
    /// bit (docs/ENGINEERING.md §4).
    fn assert_1q_matches_reference(n: usize, m: &[[C64; 2]; 2]) {
        for t in 0..n {
            let bit = 1usize << t;
            let mut reference = sample_data(n);
            for i0 in (0..1usize << n).filter(|i| i & bit == 0) {
                let (na, nb) = combine_1q(m, reference[i0], reference[i0 | bit]);
                reference[i0] = na;
                reference[i0 | bit] = nb;
            }

            let mut sequential = sample_data(n);
            apply_1q(&mut sequential, n, t, m, false);
            assert!(
                sequential == reference,
                "sequential path differs from the scanning reference (n={n}, t={t})"
            );

            if cfg!(feature = "parallel") {
                let mut parallel = sample_data(n);
                apply_1q(&mut parallel, n, t, m, true);
                assert!(
                    parallel == sequential,
                    "parallel path differs from the sequential one (n={n}, t={t})"
                );
            }
        }
    }

    #[test]
    fn one_qubit_matches_reference_on_every_target() {
        // n = 1 is the edge of the enumeration: a single sub-state g = 0.
        for n in [1, 3, 5, 7] {
            assert_1q_matches_reference(n, &gates::h());
            assert_1q_matches_reference(n, &gates::u(0.7, 1.1, -0.4));
        }
    }

    // #342: the dense kernels' preconditions are real `assert!`s, so a violation
    // panics — in release too — on the parallel path, before the kernel cuts
    // chunks that would not line up with the qubits and computes a wrong state.
    // (Without `parallel` the flag is ignored and the same asserts run.)

    #[test]
    #[should_panic(expected = "assertion failed")]
    fn controlled_1q_panics_on_repeated_operands() {
        let mut data = sample_data(1);
        apply_controlled_1q(&mut data, 1, 0, 0, &gates::x(), true);
    }

    #[test]
    #[should_panic(expected = "assertion failed")]
    fn two_qubit_panics_on_repeated_operands() {
        let mut data = sample_data(1);
        apply_2q(&mut data, 1, 0, 0, &gates::swap(), true);
    }

    #[test]
    #[should_panic(expected = "assertion failed")]
    fn one_qubit_panics_on_a_buffer_shorter_than_two_to_the_n() {
        let mut data = sample_data(2);
        apply_1q(&mut data, 3, 2, &gates::h(), true);
    }

    /// A 4×4 with sixteen distinct, non-zero entries and no symmetry, so a
    /// slice handed to the wrong basis state (an "01" taken for a "10") shows
    /// up. `swap` and `rxx` are symmetric under that exchange and would hide it.
    fn asymmetric_4x4() -> [[C64; 4]; 4] {
        let mut m = [[C64::new(0.0, 0.0); 4]; 4];
        for (r, row) in m.iter_mut().enumerate() {
            for (c, entry) in row.iter_mut().enumerate() {
                let k = (4 * r + c) as f64;
                *entry = C64::new(0.1 * (k + 1.0), 0.37 - 0.05 * k * k);
            }
        }
        m
    }

    /// `apply_2q` by sweeping the buffer for every group: each index with bits
    /// `q0` and `q1` clear is the group's "00", and the row of `m` is applied
    /// to `[i00, i00|b0, i00|b1, i00|b0|b1]` — the `(bit_q1, bit_q0)` order.
    fn two_qubit_by_sweep(data: &mut [C64], q0: usize, q1: usize, m: &[[C64; 4]; 4]) {
        let (b0, b1) = (1usize << q0, 1usize << q1);
        for i00 in (0..data.len()).filter(|i| i & (b0 | b1) == 0) {
            let idx = [i00, i00 | b0, i00 | b1, i00 | b0 | b1];
            let v = idx.map(|i| data[i]);
            for (row, &i) in m.iter().zip(&idx) {
                data[i] = row[0] * v[0] + row[1] * v[1] + row[2] * v[2] + row[3] * v[3];
            }
        }
    }

    /// For every ordered pair `(q0, q1)` on `n` qubits — `q0 > q1` included,
    /// where the "01" of `m` is the higher bit: the sequential path equals the
    /// sweep, and (when compiled in) the parallel path equals the sequential
    /// one — both bit for bit (docs/ENGINEERING.md §4).
    #[test]
    fn two_qubit_matches_reference_on_every_ordered_pair() {
        let m = asymmetric_4x4();
        for n in [2, 3, 5, 7] {
            for q0 in 0..n {
                for q1 in (0..n).filter(|&q1| q1 != q0) {
                    let mut reference = sample_data(n);
                    two_qubit_by_sweep(&mut reference, q0, q1, &m);

                    let mut sequential = sample_data(n);
                    apply_2q(&mut sequential, n, q0, q1, &m, false);
                    assert_bit_identical(
                        &sequential,
                        &reference,
                        &format!("sequential vs sweep (n={n}, q0={q0}, q1={q1})"),
                    );

                    if cfg!(feature = "parallel") {
                        let mut parallel = sample_data(n);
                        apply_2q(&mut parallel, n, q0, q1, &m, true);
                        assert_bit_identical(
                            &parallel,
                            &sequential,
                            &format!("parallel vs sequential (n={n}, q0={q0}, q1={q1})"),
                        );
                    }
                }
            }
        }
    }

    /// Equal bit for bit, `-0.0` vs `0.0` included (`==` would not tell them
    /// apart).
    fn assert_bit_identical(got: &[C64], want: &[C64], what: &str) {
        assert_eq!(got.len(), want.len(), "{what}: length");
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert!(
                g.re.to_bits() == w.re.to_bits() && g.im.to_bits() == w.im.to_bits(),
                "{what}: amplitude {i} is {g}, expected {w}"
            );
        }
    }

    /// docs/ENGINEERING.md §4 for the three dense kernels: the parallel path
    /// equals the sequential one bit for bit with 1, 2, 3 and 8 threads, for a
    /// low, a middle and the top target, and for pairs with the top qubit in
    /// either operand.
    ///
    /// `n = 10` is the smallest register on which every way the parallel path
    /// cuts the buffer runs with more than one task per level (checked below,
    /// so a change to `PAR_TASKS` or `PAR_GRAIN` cannot silently drop one):
    /// blocks of whole chunks (low targets), halves cut into pieces (the top
    /// target; a high/low pair), and, for a pair of the two top qubits, the
    /// four slices of a group cut into pieces.
    #[cfg(feature = "parallel")]
    #[test]
    fn dense_kernels_are_bit_identical_across_thread_counts() {
        let n = 10;
        let len = 1usize << n;
        let top = n - 1;
        // Blocks of whole chunks: target 0 has `len / 2` chunks, several blocks.
        assert!(len / 2 >= PAR_TASKS && len / PAR_GRAIN > 1);
        // Halves into pieces: the top target has one chunk, its halves more
        // than one piece.
        let piece = (len / (2 * PAR_TASKS)).max(PAR_GRAIN / 2);
        assert!(len / (2 << top) < PAR_TASKS && (1 << top) / piece > 1);
        // The four slices into pieces: `(top - 1, top)` leaves fewer than
        // `PAR_TASKS` groups, each slice more than one piece.
        let piece4 = (len / (4 * PAR_TASKS)).max(PAR_GRAIN / 4);
        assert!(len / (4 << (top - 1)) < PAR_TASKS && (1 << (top - 1)) / piece4 > 1);
        // `(0, top)` cuts halves into pieces of whole sub-chunks.
        assert!(len / 4 >= PAR_TASKS);

        let m1 = gates::u(0.7, 1.1, -0.4);
        let m2 = asymmetric_4x4();
        let targets = [0, n / 2, top];
        let pairs = [
            (0, 1),
            (1, 0),
            (n / 2, n / 2 + 1),
            (0, top),
            (top, 0),
            (top - 1, top),
            (top, top - 1),
        ];

        type Run = Box<dyn Fn(&mut [C64], bool) + Sync>;
        let mut runs: Vec<(String, Run)> = Vec::new();
        for t in targets {
            runs.push((
                format!("apply_1q t={t}"),
                Box::new(move |d, par| apply_1q(d, n, t, &m1, par)),
            ));
        }
        for (a, b) in pairs {
            runs.push((
                format!("apply_controlled_1q c={a} t={b}"),
                Box::new(move |d, par| apply_controlled_1q(d, n, a, b, &m1, par)),
            ));
            runs.push((
                format!("apply_2q q0={a} q1={b}"),
                Box::new(move |d, par| apply_2q(d, n, a, b, &m2, par)),
            ));
        }

        for (what, run) in &runs {
            let mut sequential = sample_data(n);
            run(&mut sequential, false);
            for threads in [1, 2, 3, 8] {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .expect("a small thread pool");
                let mut parallel = sample_data(n);
                pool.install(|| run(&mut parallel, true));
                assert_bit_identical(
                    &parallel,
                    &sequential,
                    &format!("{what}, {threads} threads"),
                );
            }
        }
    }

    // ── Multi-controlled kernels (#425) ──────────────────────────────────

    /// Every subset of `qubits` with at most `max` elements, in a fixed order.
    fn subsets(qubits: &[usize], max: usize) -> Vec<Vec<usize>> {
        (0..1usize << qubits.len())
            .filter(|mask| mask.count_ones() as usize <= max)
            .map(|mask| {
                qubits
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| mask >> i & 1 == 1)
                    .map(|(_, &q)| q)
                    .collect()
            })
            .collect()
    }

    /// The mask of `controls`.
    fn mask_of(controls: &[usize]) -> usize {
        controls.iter().fold(0, |m, &c| m | 1 << c)
    }

    /// Reference for [`apply_mcx`] and [`apply_mc_1q`], one index at a time:
    /// every `i` with bit `t` clear and every control set is paired with
    /// `i | 1 << t`, and `g` is applied to the pair.
    fn mc_pairs_by_index(
        data: &mut [C64],
        controls: &[usize],
        t: usize,
        g: impl Fn(C64, C64) -> (C64, C64),
    ) {
        let (set, bit) = (mask_of(controls), 1usize << t);
        for i in (0..data.len()).filter(|i| i & set == set && i & bit == 0) {
            let (a, b) = g(data[i], data[i | bit]);
            data[i] = a;
            data[i | bit] = b;
        }
    }

    /// Reference for [`apply_mc_swap`], one index at a time: every `i` with
    /// every control set, bit `q0` set and bit `q1` clear is exchanged with
    /// the index that has those two bits the other way round.
    fn mc_swap_by_index(data: &mut [C64], controls: &[usize], q0: usize, q1: usize) {
        let (set, b0, b1) = (mask_of(controls), 1usize << q0, 1usize << q1);
        for i in (0..data.len()).filter(|i| i & set == set && i & b0 != 0 && i & b1 == 0) {
            data.swap(i, i ^ b0 ^ b1);
        }
    }

    /// T1: on every register from 2 to 7 qubits, for every target (or ordered
    /// swap pair) and every set of up to four controls among the other qubits,
    /// the three multi-controlled kernels equal the by-index references bit for
    /// bit: the exchanges move each amplitude unchanged, and the 2×2 runs the
    /// same arithmetic on exactly the selected pairs. Taking a control for the
    /// target, a wrong half or a wrong entry of the fixed block's table shows
    /// up as a mismatch (`sample_data` has no two equal amplitudes).
    #[test]
    fn multi_controlled_kernels_match_the_by_index_references() {
        let m = gates::u(0.7, 1.1, -0.4);
        // Under Miri, the smaller registers only: the bigger ones take minutes
        // there and add no path the fixed block and the cuts do not take below.
        let widest = if cfg!(miri) { 4 } else { 7 };
        for n in 2..=widest {
            for t in 0..n {
                let others: Vec<usize> = (0..n).filter(|&q| q != t).collect();
                for controls in subsets(&others, MAX_CONTROLS) {
                    let what = format!("n={n} controls={controls:?} t={t}");

                    let mut reference = sample_data(n);
                    mc_pairs_by_index(&mut reference, &controls, t, |a, b| (b, a));
                    let mut got = sample_data(n);
                    apply_mcx(&mut got, n, &controls, t, false);
                    assert_bit_identical(&got, &reference, &format!("mcx {what}"));

                    let mut reference = sample_data(n);
                    mc_pairs_by_index(&mut reference, &controls, t, |a, b| combine_1q(&m, a, b));
                    let mut got = sample_data(n);
                    apply_mc_1q(&mut got, n, &controls, t, &m, false);
                    assert_bit_identical(&got, &reference, &format!("mc 2x2 {what}"));
                }
                for q1 in (0..n).filter(|&q| q != t) {
                    let others: Vec<usize> = (0..n).filter(|&q| q != t && q != q1).collect();
                    for controls in subsets(&others, MAX_CONTROLS) {
                        let mut reference = sample_data(n);
                        mc_swap_by_index(&mut reference, &controls, t, q1);
                        let mut got = sample_data(n);
                        apply_mc_swap(&mut got, n, &controls, t, q1, false);
                        assert_bit_identical(
                            &got,
                            &reference,
                            &format!("mc swap n={n} controls={controls:?} q0={t} q1={q1}"),
                        );
                    }
                }
            }
        }
    }

    /// `C3sqrtx` is `√X` with three controls: the 2×2 kernel with `gates::sx()`
    /// leaves the pairs without all three controls set untouched, bit for bit.
    #[test]
    fn multi_controlled_2x2_leaves_the_other_amplitudes_untouched() {
        let n = 5;
        let (controls, t) = ([4, 0, 2], 1);
        let before = sample_data(n);
        let mut got = before.clone();
        apply_mc_1q(&mut got, n, &controls, t, &gates::sx(), false);
        let set = mask_of(&controls);
        for (i, (g, b)) in got.iter().zip(&before).enumerate() {
            if i & set != set {
                assert_eq!(
                    (g.re.to_bits(), g.im.to_bits()),
                    (b.re.to_bits(), b.im.to_bits())
                );
            } else {
                assert_ne!(g, b, "amplitude {i} has every control set");
            }
        }
    }

    #[test]
    #[should_panic(expected = "assertion failed")]
    fn multi_controlled_kernels_panic_on_a_control_that_names_the_target() {
        let mut data = sample_data(3);
        apply_mcx(&mut data, 3, &[0, 2], 2, true);
    }

    #[test]
    #[should_panic(expected = "assertion failed")]
    fn multi_controlled_kernels_panic_on_more_than_four_controls() {
        let mut data = sample_data(6);
        apply_mcx(&mut data, 6, &[0, 1, 2, 3, 4], 5, false);
    }

    /// T2 — docs/ENGINEERING.md §4 for the multi-controlled kernels: the
    /// parallel walk equals the sequential one bit for bit with 1, 2, 3 and 8
    /// threads, for operands low, high and spread over the register, with the
    /// controls above the target, below it, and on both sides.
    ///
    /// `n = 14` (16384 amplitudes against a 256-amplitude grain) makes every
    /// branch of the parallel walk run with more than one task: halving
    /// several chunks before and after the split on the paired bit, descending
    /// into a control's half on either side of it, into a swap's crossed
    /// halves, and halving with no bit left. Under Miri, `n = 10` keeps it to
    /// seconds and still cuts the buffer into several tasks.
    #[cfg(feature = "parallel")]
    #[test]
    fn multi_controlled_kernels_are_bit_identical_across_thread_counts() {
        let n = if cfg!(miri) { 10 } else { 14 };
        let top = n - 1;
        let len = 1usize << n;
        // Several grains: the walk is cut into several tasks.
        let grain = (len / PAR_TASKS).max(PAR_GRAIN);
        assert!(len / grain >= 4);

        let m = gates::u(0.7, 1.1, -0.4);
        let x_cases: Vec<(Vec<usize>, usize)> = vec![
            (vec![], 0),
            (vec![], top),
            (vec![1], 0),
            (vec![0], 1),
            (vec![top], 0),
            (vec![0], top),
            (vec![0, 1], 2),
            (vec![top - 1, top - 2], top),
            (vec![0, top], n / 2),
            (vec![top, top - 1, top - 2], top - 3),
            (vec![0, 1, 2, 3], 4),
            (vec![0, 5, n / 2 + 1, top], 7),
        ];
        let swap_cases: Vec<(Vec<usize>, usize, usize)> = vec![
            (vec![], 0, 1),
            (vec![], top, top - 1),
            (vec![], 0, top),
            (vec![top - 2], top, top - 1),
            (vec![0], 1, 2),
            (vec![top], 0, 1),
            (vec![2], top, 0),
        ];
        let u_cases: Vec<(Vec<usize>, usize)> = vec![
            (vec![0, 1, 2], 3),
            (vec![top, top - 1, top - 2], 0),
            (vec![0, 7, top], 4),
            (vec![0, 1, 2], top),
        ];

        type Run = Box<dyn Fn(&mut [C64], bool) + Sync>;
        let mut runs: Vec<(String, Run)> = Vec::new();
        for (controls, t) in x_cases {
            runs.push((
                format!("apply_mcx controls={controls:?} t={t}"),
                Box::new(move |d, par| apply_mcx(d, n, &controls, t, par)),
            ));
        }
        for (controls, a, b) in swap_cases {
            runs.push((
                format!("apply_mc_swap controls={controls:?} q0={a} q1={b}"),
                Box::new(move |d, par| apply_mc_swap(d, n, &controls, a, b, par)),
            ));
        }
        for (controls, t) in u_cases {
            runs.push((
                format!("apply_mc_1q controls={controls:?} t={t}"),
                Box::new(move |d, par| apply_mc_1q(d, n, &controls, t, &m, par)),
            ));
        }

        for (what, run) in &runs {
            let mut sequential = sample_data(n);
            run(&mut sequential, false);
            assert_ne!(sequential, sample_data(n), "{what} changed nothing");
            for threads in [1, 2, 3, 8] {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .expect("a small thread pool");
                let mut parallel = sample_data(n);
                pool.install(|| run(&mut parallel, true));
                assert_bit_identical(
                    &parallel,
                    &sequential,
                    &format!("{what}, {threads} threads"),
                );
            }
        }
    }

    /// A weight that varies with every bit, so a mis-indexed block shows up.
    fn weight(b: usize) -> f64 {
        0.25 + (b % 7) as f64 - 0.5 * (b.count_ones() as f64)
    }

    /// `n` qubits spanning several reduction blocks (and a partial last one is
    /// impossible: blocks and buffers are both powers of two).
    const MULTI_BLOCK_QUBITS: usize = 14;

    #[test]
    fn weigh_scales_by_the_weight_and_returns_the_expectation() {
        let n = MULTI_BLOCK_QUBITS;
        let original = sample_data(n);
        let mut data = original.clone();
        let (sum, finite) = weigh(&mut data, &weight, false);
        assert!(finite);
        let naive: f64 = original
            .iter()
            .enumerate()
            .map(|(b, a)| weight(b) * a.norm_sqr())
            .sum();
        assert!((sum - naive).abs() <= 1e-12 * naive.abs());
        for (b, (scaled, a)) in data.iter().zip(&original).enumerate() {
            assert_eq!(*scaled, a.scale(weight(b)), "amplitude {b}");
        }
    }

    #[test]
    fn weigh_flags_a_non_finite_weight() {
        let mut data = sample_data(MULTI_BLOCK_QUBITS);
        let (_, finite) = weigh(
            &mut data,
            &|b| if b == 9000 { f64::NAN } else { 1.0 },
            false,
        );
        assert!(!finite);
    }

    /// `⟨λ|P|ψ⟩` for every single- and two-qubit `X`/`Z` mask on a small
    /// register, against the Pauli string applied by hand.
    #[test]
    fn pauli_inner_matches_the_pauli_applied_by_hand() {
        let n = 4;
        let psi = sample_data(n);
        let lambda: Vec<C64> = psi.iter().rev().map(|a| a * C64::new(0.3, -0.7)).collect();
        for x in 0..(1usize << n) {
            for z in [0, 1, 2, 5, 12] {
                // P|b⟩ = (−1)^{|b ∧ z|} |b ⊕ x⟩ (Z first, then X).
                let mut p_psi = vec![C64::new(0.0, 0.0); 1 << n];
                for (b, &a) in psi.iter().enumerate() {
                    let sign = if (b & z).count_ones() % 2 == 0 {
                        1.0
                    } else {
                        -1.0
                    };
                    p_psi[b ^ x] += a * sign;
                }
                let expected: C64 = lambda.iter().zip(&p_psi).map(|(l, p)| l.conj() * p).sum();
                let got = pauli_inner(&lambda, &psi, x, z, false);
                assert!((got - expected).norm() < 1e-9, "x={x} z={z}");
            }
        }
    }

    /// A Hermitian 2×2 with distinct, non-zero entries everywhere, so a dropped
    /// or transposed entry shows up.
    fn hermitian() -> [[C64; 2]; 2] {
        [
            [C64::new(0.3, 0.0), C64::new(-0.4, 0.9)],
            [C64::new(-0.4, -0.9), C64::new(-1.2, 0.0)],
        ]
    }

    /// `(Π ⊗ G)` as a dense `2^n × 2^n` matrix, from its definition: entry
    /// `(b', b)` is `g[b'_t][b_t]` when `b'` and `b` differ at most in bit `t`
    /// and `b` has every bit of `control` set (so does `b'`, as `t` is not one
    /// of them), `0` otherwise.
    fn dense_projected(n: usize, t: usize, control: usize, g: &[[C64; 2]; 2]) -> Vec<Vec<C64>> {
        let dim = 1usize << n;
        let bit = |b: usize| (b >> t) & 1;
        (0..dim)
            .map(|row| {
                (0..dim)
                    .map(|col| {
                        if (row ^ col) & !(1 << t) == 0 && col & control == control {
                            g[bit(row)][bit(col)]
                        } else {
                            C64::new(0.0, 0.0)
                        }
                    })
                    .collect()
            })
            .collect()
    }

    /// `⟨λ|(Π ⊗ G)|ψ⟩` against the dense matrix applied by hand, for every
    /// target, no control, one control and two controls (the kernel takes a
    /// mask; the gates use at most one).
    #[test]
    fn generator_inner_matches_the_dense_projected_generator() {
        let n = 4;
        let psi = sample_data(n);
        let lambda: Vec<C64> = psi.iter().rev().map(|a| a * C64::new(0.3, -0.7)).collect();
        let g = hermitian();
        for t in 0..n {
            let others: Vec<usize> = (0..n).filter(|&q| q != t).collect();
            let controls = [
                0,
                1 << others[0],
                1 << others[2],
                (1 << others[0]) | (1 << others[1]),
            ];
            for control in controls {
                let m = dense_projected(n, t, control, &g);
                let expected: C64 = (0..1usize << n)
                    .map(|row| {
                        let m_psi: C64 = m[row].iter().zip(&psi).map(|(e, a)| e * a).sum();
                        lambda[row].conj() * m_psi
                    })
                    .sum();
                let got = generator_inner(&lambda, &psi, t, control, &g, false);
                assert!(
                    (got - expected).norm() < 1e-9,
                    "t={t} control={control:b}: {got} vs {expected}"
                );
            }
        }
    }

    /// The precondition is a real `assert!`: a control naming the target is a
    /// caller bug, refused before any read.
    #[test]
    #[should_panic(expected = "assertion failed")]
    fn generator_inner_panics_on_a_control_that_names_the_target() {
        let psi = sample_data(2);
        generator_inner(&psi, &psi, 0, 0b01, &hermitian(), false);
    }

    /// docs/ENGINEERING.md §4: the parallel reductions equal the sequential ones
    /// bit for bit, whatever the thread count, because the blocks and the order
    /// in which their sums are combined do not depend on it.
    #[cfg(feature = "parallel")]
    #[test]
    fn reductions_are_bit_identical_across_paths_and_thread_counts() {
        let n = MULTI_BLOCK_QUBITS;
        let psi = sample_data(n);
        let lambda: Vec<C64> = psi.iter().map(|a| a * C64::new(-0.2, 0.9)).collect();
        let masks = [(0b10, 0b10), (0b1_0000_0001, 0), (0, 0b10_0000_0000_0100)];
        // `(target, control)`: a low and a high target (the partner inside and
        // outside the block), with and without a control.
        let local = [(0, 0), (13, 0), (2, 1 << 12), (12, 0b1)];
        let g = hermitian();

        let mut seq_data = psi.clone();
        let seq_weigh = weigh(&mut seq_data, &weight, false);
        let seq_inner: Vec<C64> = masks
            .iter()
            .map(|&(x, z)| pauli_inner(&lambda, &psi, x, z, false))
            .collect();
        let seq_local: Vec<C64> = local
            .iter()
            .map(|&(t, control)| generator_inner(&lambda, &psi, t, control, &g, false))
            .collect();

        for threads in [1, 2, 3, 8] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("a small thread pool");
            pool.install(|| {
                let mut par_data = psi.clone();
                let par_weigh = weigh(&mut par_data, &weight, true);
                assert_eq!(
                    par_weigh.0.to_bits(),
                    seq_weigh.0.to_bits(),
                    "{threads} threads"
                );
                assert_eq!(par_weigh.1, seq_weigh.1);
                assert!(par_data == seq_data, "{threads} threads");
                for (&(x, z), seq) in masks.iter().zip(&seq_inner) {
                    let par = pauli_inner(&lambda, &psi, x, z, true);
                    assert_eq!(par.re.to_bits(), seq.re.to_bits(), "{threads} threads");
                    assert_eq!(par.im.to_bits(), seq.im.to_bits(), "{threads} threads");
                }
                for (&(t, control), seq) in local.iter().zip(&seq_local) {
                    let par = generator_inner(&lambda, &psi, t, control, &g, true);
                    assert_eq!(par.re.to_bits(), seq.re.to_bits(), "{threads} threads");
                    assert_eq!(par.im.to_bits(), seq.im.to_bits(), "{threads} threads");
                }
            });
        }
    }
}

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
//! Five families:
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
//! - **dense 2-qubit** ([`apply_2q`]): a full 4×4 matrix over groups of four.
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
//! index.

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
/// inner loop ([`block_diagonal_1q`] / [`block_diagonal_2q`]). Tiles are aligned
/// and a power of two long, so inside one an op's factor is constant over runs of
/// amplitudes: those loops multiply run by run, with no per-amplitude index or
/// bit test.
///
/// 4096 amplitudes = 64 KiB sits in L2 on every target. The pass is insensitive
/// to the exact value across 512–32768 (measured), so this is a locality knob,
/// not a hardware-tuned constant.
///
/// The end-to-end speedup fusion buys over the gate-by-gate path is measured by
/// `benchmarks/bench_fusion.py` (the `qft`/`trotter` families exercise these
/// diagonal runs) — `fusion=False` vs `fusion=True` on the same build.
const DIAGONAL_TILE: usize = 4096;

/// Multiply every amplitude of `block` by `d`.
#[inline]
fn scale_block(block: &mut [C64], d: C64) {
    for amp in block {
        *amp *= d;
    }
}

/// Multiply one cache tile by a 1-qubit diagonal op: each amplitude by `d0`
/// when bit `bit` of its basis index is clear, `d1` when it is set — the same
/// per-index phase as [`apply_diagonal_1q`], with the same multiply.
///
/// `start` is the tile's global index, a multiple of the tile's length, which is
/// a power of two (see [`apply_diagonal_run`]). So a bit below that length is
/// the bit of the index inside the tile, constant over runs of `bit`
/// amplitudes: the halves of each `2 * bit` chunk, which is the pair walk of the
/// dense kernels ([`for_each_pair`]). A bit at or above it is the same for the
/// whole tile and is read from `start`, once. Either way no amplitude's index
/// is computed: this loop used to rebuild each one from `start` with a `+`
/// that the release profile overflow-checks, and test its bit (#696).
#[inline]
fn block_diagonal_1q(tile: &mut [C64], start: usize, bit: usize, d0: C64, d1: C64) {
    if bit < tile.len() {
        for_each_pair(tile, bit, &|a: &mut C64, b: &mut C64| {
            *a *= d0;
            *b *= d1;
        });
    } else {
        scale_block(tile, if start & bit == 0 { d0 } else { d1 });
    }
}

/// Multiply one cache tile by a 2-qubit diagonal op: each amplitude by
/// `diag[(b1_set << 1) | b0_set]` — the [`apply_diagonal_2q`] factor, with the
/// same multiply — run by run, as in [`block_diagonal_1q`].
///
/// With `low` and `high` the lower and higher of the two bits: both below the
/// tile's length, the factor is constant on each of the four slices of the
/// two-qubit walk ([`for_each_quad`]); only `low` below it, `high` is read from
/// `start` and picks a pair of factors for the pair walk on `low`; neither below
/// it, one factor covers the tile.
#[inline]
fn block_diagonal_2q(tile: &mut [C64], start: usize, b0: usize, b1: usize, diag: [C64; 4]) {
    let (low, high) = (b0.min(b1), b0.max(b1));
    // The factors by `(bit high, bit low)`, the order the walks hand slices
    // over in. `diag` is by `(bit b1, bit b0)`: the same order when `b1` is the
    // high bit, "01" and "10" swapped when it is the low one.
    let d = if b0 < b1 {
        diag
    } else {
        [diag[0], diag[2], diag[1], diag[3]]
    };
    let len = tile.len();
    if high < len {
        let g = |a: &mut C64, b: &mut C64, c: &mut C64, e: &mut C64| {
            *a *= d[0];
            *b *= d[1];
            *c *= d[2];
            *e *= d[3];
        };
        for_each_quad(tile, low, high, &g);
        return;
    }
    let h = usize::from(start & high != 0) << 1;
    if low < len {
        let (d0, d1) = (d[h], d[h | 1]);
        for_each_pair(tile, low, &|a: &mut C64, b: &mut C64| {
            *a *= d0;
            *b *= d1;
        });
    } else {
        scale_block(tile, d[h | usize::from(start & low != 0)]);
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
///
/// `data` is a whole register (`2^n` amplitudes), so every tile is aligned and a
/// power of two long, and each op's masks are single bits, distinct in a `Two`:
/// the run-by-run tile loops rely on both, and a violation would make them skip
/// amplitudes without a word, so it panics, as in the dense kernels.
pub(crate) fn apply_diagonal_run(data: &mut [C64], ops: &[DiagonalOp], parallel: bool) {
    // See `apply_1q`: callers build the ops from validated, distinct qubits;
    // reaching these is a bug.
    assert!(data.len().is_power_of_two());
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
            DiagonalOp::One { bit, d0, d1 } => {
                assert!(bit.is_power_of_two());
                ones.push((*bit, *d0, *d1));
            }
            DiagonalOp::Two { b0, b1, diag } => {
                assert!(b0.is_power_of_two() && b1.is_power_of_two() && b0 != b1);
                twos.push((*b0, *b1, *diag));
            }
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
/// slices are never read. Used for `Cx` and the other controlled 1-qubit
/// gates.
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
/// `q0 > q1` its "01" is the higher bit. Used for `Swap`, `Rxx` and the 4×4
/// of a fused two-qubit component.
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
/// the overflow check the release profile puts on `+`; with or without it, this
/// loop measured the same (`benchmarks/bench_adjoint.py`, #427). The flag is
/// `false` if any weight is not finite.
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

    /// The pre-#696 tile loop of a 1-qubit op — the basis index rebuilt per
    /// amplitude and its bit tested — kept as the reference the run-by-run
    /// [`block_diagonal_1q`] must reproduce bit for bit.
    fn reference_block_diagonal_1q(tile: &mut [C64], start: usize, bit: usize, d0: C64, d1: C64) {
        for (local, amp) in tile.iter_mut().enumerate() {
            *amp *= if (start + local) & bit == 0 { d0 } else { d1 };
        }
    }

    /// The pre-#696 tile loop of a 2-qubit op; see
    /// [`reference_block_diagonal_1q`].
    fn reference_block_diagonal_2q(
        tile: &mut [C64],
        start: usize,
        b0: usize,
        b1: usize,
        diag: [C64; 4],
    ) {
        for (local, amp) in tile.iter_mut().enumerate() {
            let i = start + local;
            let k = ((usize::from(i & b1 != 0)) << 1) | usize::from(i & b0 != 0);
            *amp *= diag[k];
        }
    }

    /// [`apply_diagonal_run`] on the sequential path, with the pre-#696 tile
    /// loops: the same 1-qubit/2-qubit split, the same op order and the same
    /// tiles.
    fn reference_diagonal_run(data: &mut [C64], ops: &[DiagonalOp]) {
        let ones: Vec<_> = ops
            .iter()
            .filter_map(|op| match op {
                DiagonalOp::One { bit, d0, d1 } => Some((*bit, *d0, *d1)),
                DiagonalOp::Two { .. } => None,
            })
            .collect();
        let twos: Vec<_> = ops
            .iter()
            .filter_map(|op| match op {
                DiagonalOp::One { .. } => None,
                DiagonalOp::Two { b0, b1, diag } => Some((*b0, *b1, *diag)),
            })
            .collect();
        for (t, tile) in data.chunks_mut(DIAGONAL_TILE).enumerate() {
            let start = t * DIAGONAL_TILE;
            for &(bit, d0, d1) in &ones {
                reference_block_diagonal_1q(tile, start, bit, d0, d1);
            }
            for &(b0, b1, diag) in &twos {
                reference_block_diagonal_2q(tile, start, b0, b1, diag);
            }
        }
    }

    /// Four distinct unit phases, so a factor taken from the wrong slot — "01"
    /// for "10" above all — changes the result (`cz_diag` and `cp_diag` are
    /// symmetric in those two and would hide it).
    fn asymmetric_diag(seed: f64) -> [C64; 4] {
        [0.3, 1.1, -0.7, 2.3].map(|a| C64::from_polar(1.0, a + seed))
    }

    /// Each op alone, then all of them in one run, through [`apply_diagonal_run`]
    /// on every compiled path, bit for bit against [`reference_diagonal_run`].
    fn assert_run_matches_the_reference(n: usize, ops: &[DiagonalOp]) {
        let mut paths = vec![false];
        if cfg!(feature = "parallel") {
            paths.push(true);
        }
        let cases = ops
            .iter()
            .map(std::slice::from_ref)
            .chain(std::iter::once(ops));
        for case in cases {
            let mut want = sample_data(n);
            reference_diagonal_run(&mut want, case);
            for &parallel in &paths {
                let mut got = sample_data(n);
                apply_diagonal_run(&mut got, case, parallel);
                assert_bit_identical(&got, &want, &format!("{case:?}, parallel={parallel}"));
            }
        }
    }

    /// One tile (the whole 64-amplitude register), every way the run-by-run
    /// loops walk a tile when the op's bits are inside it: a 1-qubit op on
    /// every qubit and a 2-qubit op on every ordered pair of distinct qubits,
    /// so every arm of [`for_each_pair`] and [`for_each_quad`] (the
    /// fixed-length walks, `quads_under` and the general one) is reached, in
    /// both operand orders.
    #[test]
    fn fused_run_matches_the_per_amplitude_tile_loop_in_one_tile() {
        let n = 6;
        let mut ops = Vec::new();
        for q in 0..n {
            ops.push(one(q, gates::rz(0.4 + q as f64)));
        }
        for q0 in 0..n {
            for q1 in (0..n).filter(|&q1| q1 != q0) {
                ops.push(two(q0, q1, asymmetric_diag(0.1 * (n * q0 + q1) as f64)));
            }
        }
        assert_run_matches_the_reference(n, &ops);
    }

    /// Several tiles, with the op's bits above the tile, where the factor comes
    /// from the tile's `start`: a 1-qubit op on each of the two top qubits; a
    /// 2-qubit op with one bit above the tile, that bit in either operand and
    /// the other bit low or high in the tile; and with both bits above it, in
    /// both orders.
    #[test]
    #[cfg_attr(
        miri,
        ignore = "14 qubits take minutes under Miri; the run-by-run tile loops run under Miri in the single-tile test"
    )]
    fn fused_run_matches_the_per_amplitude_tile_loop_across_tiles() {
        let tile_bits = DIAGONAL_TILE.trailing_zeros() as usize;
        let (qa, qb) = (tile_bits, tile_bits + 1);
        let n = tile_bits + 2;
        assert_eq!(1usize << n, 4 * DIAGONAL_TILE);
        let ops = [
            one(qa, gates::rz(0.7)),
            one(qb, gates::rz(-1.9)),
            two(0, qa, asymmetric_diag(0.0)),
            two(qa, 0, asymmetric_diag(0.1)),
            two(5, qb, asymmetric_diag(0.2)),
            two(qb, 5, asymmetric_diag(0.3)),
            two(qa, qb, asymmetric_diag(0.4)),
            two(qb, qa, asymmetric_diag(0.5)),
            one(1, gates::t()),
            two(2, 7, asymmetric_diag(0.6)),
        ];
        assert_run_matches_the_reference(n, &ops);
    }

    /// docs/ENGINEERING.md §4 for the fused run over several tiles: the parallel
    /// path equals the sequential one bit for bit with 1, 2, 3 and 8 threads,
    /// with ops whose factor comes from the tile's `start` and ops inside the
    /// tile, both in one run.
    #[cfg(feature = "parallel")]
    #[test]
    #[cfg_attr(
        miri,
        ignore = "14 qubits take minutes under Miri; the run-by-run tile loops run under Miri in the single-tile test"
    )]
    fn fused_run_is_bit_identical_across_paths_and_thread_counts() {
        let tile_bits = DIAGONAL_TILE.trailing_zeros() as usize;
        let (qa, qb) = (tile_bits, tile_bits + 1);
        let n = tile_bits + 2;
        let ops = [
            one(qa, gates::rz(0.7)),
            one(qb, gates::rz(-1.9)),
            one(0, gates::s()),
            one(4, gates::rz(0.2)),
            two(3, qa, asymmetric_diag(0.0)),
            two(qb, 1, asymmetric_diag(0.1)),
            two(qa, qb, asymmetric_diag(0.2)),
            two(qb, qa, asymmetric_diag(0.3)),
            two(0, 2, asymmetric_diag(0.4)),
            two(9, 6, asymmetric_diag(0.5)),
        ];
        let mut sequential = sample_data(n);
        apply_diagonal_run(&mut sequential, &ops, false);
        for threads in [1, 2, 3, 8] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("a small thread pool");
            let mut parallel = sample_data(n);
            pool.install(|| apply_diagonal_run(&mut parallel, &ops, true));
            assert_bit_identical(
                &parallel,
                &sequential,
                &format!("fused run, {threads} threads"),
            );
        }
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

    #[test]
    #[should_panic(expected = "data.len().is_power_of_two()")]
    fn fused_run_panics_on_a_buffer_that_is_not_a_power_of_two_long() {
        let mut data = sample_data(3);
        apply_diagonal_run(&mut data[..6], &[one(0, gates::z())], true);
    }

    #[test]
    #[should_panic(expected = "bit.is_power_of_two()")]
    fn fused_run_panics_on_a_mask_of_more_than_one_bit() {
        let mut data = sample_data(3);
        let op = DiagonalOp::One {
            bit: 0b11,
            d0: C64::new(1.0, 0.0),
            d1: C64::new(-1.0, 0.0),
        };
        apply_diagonal_run(&mut data, &[op], true);
    }

    #[test]
    #[should_panic(expected = "b0 != b1")]
    fn fused_run_panics_on_repeated_two_qubit_operands() {
        let mut data = sample_data(3);
        apply_diagonal_run(&mut data, &[two(1, 1, gates::cz_diag())], true);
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

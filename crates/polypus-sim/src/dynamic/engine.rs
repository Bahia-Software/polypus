//! The branch engine: a dynamic circuit runs as a depth-first tree of
//! branches, each with a statevector, its classical bits, a shot count and an
//! RNG key (design, "Native simulator: branch splitting").
//!
//! Counts depend only on the seed and the circuit. A node's key is derived
//! from the seed and its split outcomes from the root, every draw comes from
//! a stream keyed by its node, and `p1` is summed in a fixed order. Traversal
//! order, thread count and `max_live` therefore change nothing.

use super::plan::{plan, DynamicPlan, Step};
use crate::measure::collapse_scale;
use crate::simulator::{
    check_clbits, expand_call, expands, poll_cancel, project, CancellationCheck,
};
use crate::statevector::{allocation_failed, Statevector};
use crate::{SimError, StatevectorSimulator, C64};
use polypus_circuit::rng::SplitMix64;
use polypus_circuit::{ConcreteCircuit, GateInstruction};
use std::borrow::Cow;
use std::collections::HashMap;

/// Root key domain: `key(root) = mix(seed ^ DOMAIN_DYNAMIC)`.
const DOMAIN_DYNAMIC: u64 = 0x6479_6E61_6D69_6331;
/// `key(child, bit) = mix(key(parent) ^ mix(SPLIT_TAG + bit))`.
const SPLIT_TAG: u64 = 0x7370_6C69_7454_6167;
/// Split draws: `SplitMix64::new(mix(key(node) ^ DRAW_TAG))`.
const DRAW_TAG: u64 = 0x6472_6177_5F74_6167;
/// Leaf sampling: `SplitMix64::new(mix(key(leaf) ^ LEAF_TAG))`.
const LEAF_TAG: u64 = 0x6C65_6166_5F74_6165;

/// Most instructions a dynamic run keeps expanded from calls of declared
/// gates, `rccx` and `rc3x`, over all its segments: 2^20, about 80 MiB at the
/// 80 bytes of a `GateInstruction` (measured on x86-64 for #425).
///
/// The calls are expanded once, after planning, so that no branch and no
/// recomputation expands them again. Up to this many expanded instructions
/// are stored in the plan; from the call that would exceed it on, the
/// remaining calls stay calls and are expanded again on every visit, as
/// before #425. A segment that holds an `IfBit` is also copied once per visit
/// while it is resolved, so the transient peak is about twice what is stored.
const MAX_STORED_EXPANSION: usize = 1 << 20;

/// `p1` at or below this is exactly 0, at or above `1 - CUTOFF` exactly 1:
/// no split and no renormalisation of rounding noise by `1/sqrt(p)`.
const CUTOFF: f64 = 1.0 / (1u64 << 40) as f64;

/// Statevectors a depth-first run of `shots` shots through `splits`
/// splitting instructions keeps alive at most: `min(splits, floor(log2
/// shots)) + 1`, and 1 when `shots <= 1`. Each pending sibling at least halves
/// the current branch's shots.
///
/// A pending sibling counts as one here though it is stored as half a
/// statevector. The count leaves out a transient of half a statevector:
/// storing a sibling (`extract`) holds the live state and the new half, and
/// restoring one (`expand`) holds the half and the full state it fills. The
/// real peak is therefore about `live_statevectors + 0.5` statevectors, which
/// is why memory is planned with [`statevectors_per_circuit`], one more, and
/// why a caller that caps the engine at `max_live` leaves one statevector of
/// its allowance for that transient.
pub fn live_statevectors(shots: usize, splits: usize) -> usize {
    if shots <= 1 {
        return 1;
    }
    splits.min(shots.ilog2() as usize) + 1
}

/// Statevectors to plan memory for when `circuit` is sampled `shots` times:
/// 1 for a terminal circuit, which is evolved once, and
/// [`live_statevectors`]` + 1` for a dynamic one, the extra one covering the
/// transient half statevector of storing or restoring a pending sibling.
///
/// The factor a memory budget is divided by to size concurrency
/// (`statevectors_per_circuit` in `polypus-backend`'s `mem_budget`). It costs
/// one backward scan of the circuit's instructions.
pub fn statevectors_per_circuit(circuit: &ConcreteCircuit, shots: usize) -> usize {
    if !circuit.is_dynamic() {
        return 1;
    }
    let splits = plan(circuit.gates(), circuit.num_qubits()).splits;
    live_statevectors(shots, splits) + 1
}

fn root_key(seed: u64) -> u64 {
    SplitMix64::mix(seed ^ DOMAIN_DYNAMIC)
}

fn child_key(parent: u64, bit: bool) -> u64 {
    SplitMix64::mix(parent ^ SplitMix64::mix(SPLIT_TAG.wrapping_add(bit as u64)))
}

/// The seed of a split's binomial draw, apart from the keys of its children.
fn draw_key(key: u64) -> u64 {
    SplitMix64::mix(key ^ DRAW_TAG)
}

/// The seed of a leaf's sampling.
fn leaf_key(key: u64) -> u64 {
    SplitMix64::mix(key ^ LEAF_TAG)
}

/// `p1` snapped to exactly 0 or 1 within [`CUTOFF`].
fn snap(p1: f64) -> f64 {
    if p1 <= CUTOFF {
        0.0
    } else if p1 >= 1.0 - CUTOFF {
        1.0
    } else {
        p1
    }
}

fn set_bit(bits: usize, cbit: Option<usize>, value: bool) -> usize {
    match cbit {
        Some(c) => (bits & !(1usize << c)) | ((value as usize) << c),
        None => bits,
    }
}

/// A branch: where it is in the plan and what it knows.
struct Branch {
    /// Index of the next plan step to run.
    step: usize,
    bits: usize,
    key: u64,
    shots: usize,
    /// Outcomes of the random splits from the root, the recomputation path.
    path: Vec<bool>,
}

/// A sibling waiting its turn.
struct Pending {
    branch: Branch,
    /// The amplitudes its outcome leaves non-zero, already renormalised, or
    /// `None` when over `max_live`: then it is recomputed from the root.
    half: Option<Half>,
}

struct Half {
    qubit: usize,
    /// Which value of `qubit` the amplitudes go back to: the outcome, or 0
    /// after a reset.
    slot: bool,
    amps: Vec<C64>,
}

#[cfg(test)]
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub(crate) struct Stats {
    /// Splits with `0 < p1 < 1` (a binomial draw was made).
    pub(crate) splits: usize,
    /// Pending siblings rebuilt from the root.
    pub(crate) recomputed: usize,
    /// Most statevectors alive at once (pending halves count as one).
    pub(crate) peak_live: usize,
}

struct Engine<'a, 'c> {
    sim: &'a StatevectorSimulator,
    circuit: &'a ConcreteCircuit,
    plan: DynamicPlan,
    /// Whether the circuit measures anything. If not, a leaf reports the full
    /// basis state, as a terminal circuit that measures nothing does.
    measures: bool,
    cancellation: CancellationCheck<'c>,
    /// Pending halves allowed at once: `max_live - 1`.
    max_stored: usize,
    stored: usize,
    pending: Vec<Pending>,
    counts: HashMap<usize, u64>,
    #[cfg(test)]
    stats: Stats,
}

/// Sample `shots` shots of the dynamic `circuit` seeded by `seed`, keeping at
/// most `max_live` statevectors alive (at least one). Keys follow the
/// terminal sampler's rules (C-3).
///
/// # Errors
///
/// The structural errors of [`Simulator::run`](crate::Simulator::run), before
/// anything is allocated; any error a gate raises in some branch;
/// [`SimError::Cancelled`] if `cancel` asked to stop. No partial counts are
/// returned.
pub(crate) fn run_dynamic(
    sim: &StatevectorSimulator,
    circuit: &ConcreteCircuit,
    shots: usize,
    seed: u64,
    cancel: Option<&mut dyn FnMut() -> bool>,
    max_live: usize,
) -> Result<HashMap<usize, u64>, SimError> {
    run(
        sim,
        circuit,
        shots,
        seed,
        cancel,
        max_live,
        MAX_STORED_EXPANSION,
    )
    .map(|engine| engine.counts)
}

#[cfg(test)]
pub(crate) fn run_dynamic_with_stats(
    sim: &StatevectorSimulator,
    circuit: &ConcreteCircuit,
    shots: usize,
    seed: u64,
    max_live: usize,
) -> Result<(HashMap<usize, u64>, Stats), SimError> {
    run_dynamic_with_cap(sim, circuit, shots, seed, max_live, MAX_STORED_EXPANSION)
}

/// [`run_dynamic_with_stats`] storing at most `cap` expanded instructions.
#[cfg(test)]
pub(crate) fn run_dynamic_with_cap(
    sim: &StatevectorSimulator,
    circuit: &ConcreteCircuit,
    shots: usize,
    seed: u64,
    max_live: usize,
    cap: usize,
) -> Result<(HashMap<usize, u64>, Stats), SimError> {
    run(sim, circuit, shots, seed, None, max_live, cap).map(|engine| (engine.counts, engine.stats))
}

fn run<'a, 'c>(
    sim: &'a StatevectorSimulator,
    circuit: &'a ConcreteCircuit,
    shots: usize,
    seed: u64,
    cancel: Option<&'c mut dyn FnMut() -> bool>,
    max_live: usize,
    expansion_cap: usize,
) -> Result<Engine<'a, 'c>, SimError> {
    sim.check_structure(circuit)?;
    check_clbits(circuit)?;
    let mut engine = Engine {
        sim,
        circuit,
        plan: plan(circuit.gates(), circuit.num_qubits()),
        measures: polypus_circuit::measures_anything(circuit.gates()),
        cancellation: CancellationCheck::new(cancel, circuit.num_qubits()),
        max_stored: max_live.max(1) - 1,
        stored: 0,
        pending: Vec::new(),
        counts: HashMap::new(),
        #[cfg(test)]
        stats: Stats::default(),
    };
    if shots == 0 {
        return Ok(engine);
    }
    // After planning, never before: the plan reads the qubits each call acts
    // on, and a call names operands its body may not use, which decides
    // whether an earlier measurement splits the branch (and so the seeded
    // counts).
    engine.expand_calls(expansion_cap)?;
    let root = Branch {
        step: 0,
        bits: 0,
        key: root_key(seed),
        shots,
        path: Vec::new(),
    };
    let sv = sim.initial_state(circuit)?;
    engine.descend(root, sv)?;
    while let Some(Pending { branch, half }) = engine.pending.pop() {
        let sv = match half {
            Some(half) => {
                engine.stored -= 1;
                engine.expand(half)?
            }
            None => engine.recompute(&branch.path)?,
        };
        engine.descend(branch, sv)?;
    }
    Ok(engine)
}

impl Engine<'_, '_> {
    /// Expand every call of a declared gate, `rccx` and `rc3x` in the plan's
    /// segments once (see [`expand_call`]), storing at most `cap` expanded
    /// instructions in all; from the call that would exceed it on, the
    /// remaining calls are kept (see [`MAX_STORED_EXPANSION`]). Polls
    /// cancellation once per call. A call that cannot be expanded is kept, so
    /// it fails where it did before, only if a branch reaches it.
    fn expand_calls(&mut self, cap: usize) -> Result<(), SimError> {
        let mut stored = 0usize;
        let mut full = false;
        for step in &mut self.plan.steps {
            let Step::Segment(gates) = step else {
                continue;
            };
            if full || !gates.iter().any(expands) {
                continue;
            }
            let total = gates.len();
            let mut out = Vec::with_capacity(total);
            for (i, gate) in std::mem::take(gates).into_iter().enumerate() {
                if full || !expands(&gate) {
                    out.push(gate);
                    continue;
                }
                poll_cancel(&mut self.cancellation, i, total)?;
                match expand_call(&gate) {
                    Some(parts) if parts.len() <= cap - stored => {
                        stored += parts.len();
                        out.extend(parts);
                    }
                    Some(_) => {
                        full = true;
                        out.push(gate);
                    }
                    None => out.push(gate),
                }
            }
            *gates = out;
        }
        Ok(())
    }

    /// Run `branch` to its leaf, splitting off the larger child at every
    /// random split.
    fn descend(&mut self, mut b: Branch, mut sv: Statevector) -> Result<(), SimError> {
        while b.step < self.plan.steps.len() {
            match self.plan.steps[b.step] {
                Step::Segment(_) => self.segment(b.step, b.bits, &mut sv)?,
                Step::Split { qubit, cbit } => {
                    let p1 = snap(sv.probability_one(qubit));
                    if p1 == 0.0 || p1 == 1.0 {
                        let outcome = p1 == 1.0;
                        settle(&mut sv, qubit, outcome, cbit.is_none())?;
                        b.bits = set_bit(b.bits, cbit, outcome);
                    } else {
                        #[cfg(test)]
                        {
                            self.stats.splits += 1;
                        }
                        let mut rng = SplitMix64::new(draw_key(b.key));
                        let ones = (0..b.shots).filter(|_| rng.next_f64() < p1).count();
                        let zeros = b.shots - ones;
                        // Fewer shots first; ties visit "0" first.
                        let first = ones < zeros;
                        if ones > 0 && zeros > 0 {
                            let other = !first;
                            let half = if self.stored < self.max_stored {
                                self.stored += 1;
                                Some(extract(&sv, qubit, other, cbit.is_none(), p1)?)
                            } else {
                                None
                            };
                            let mut path = b.path.clone();
                            path.push(other);
                            self.pending.push(Pending {
                                branch: Branch {
                                    step: b.step + 1,
                                    bits: set_bit(b.bits, cbit, other),
                                    key: child_key(b.key, other),
                                    shots: if other { ones } else { zeros },
                                    path,
                                },
                                half,
                            });
                        }
                        let outcome = if zeros == 0 {
                            true
                        } else if ones == 0 {
                            false
                        } else {
                            first
                        };
                        collapse_to(&mut sv, qubit, outcome, cbit.is_none(), p1)?;
                        b.bits = set_bit(b.bits, cbit, outcome);
                        b.key = child_key(b.key, outcome);
                        b.shots = if outcome { ones } else { zeros };
                        b.path.push(outcome);
                        #[cfg(test)]
                        {
                            self.stats.peak_live = self.stats.peak_live.max(self.stored + 1);
                        }
                    }
                }
            }
            b.step += 1;
        }
        self.leaf(&b, &sv);
        Ok(())
    }

    /// Evolve the segment at `step` with the bits known, resolving each
    /// `IfBit` to its gate or to nothing.
    fn segment(&mut self, step: usize, bits: usize, sv: &mut Statevector) -> Result<(), SimError> {
        let Step::Segment(gates) = &self.plan.steps[step] else {
            unreachable!("step {step} is a segment");
        };
        // Between segments: the fused loop polls inside them.
        poll_cancel(&mut self.cancellation, 0, gates.len())?;
        let resolved: Cow<'_, [GateInstruction]> = if gates
            .iter()
            .any(|g| matches!(g, GateInstruction::IfBit { .. }))
        {
            Cow::Owned(
                gates
                    .iter()
                    .filter_map(|g| match g {
                        GateInstruction::IfBit { cbit, gate } => {
                            ((bits >> cbit) & 1 == 1).then(|| (**gate).clone())
                        }
                        other => Some(other.clone()),
                    })
                    .collect(),
            )
        } else {
            Cow::Borrowed(gates)
        };
        self.sim.evolve(sv, &resolved, &mut self.cancellation)
    }

    /// Rebuild a pending sibling's state from the root along its outcome
    /// `path`. Random splits take the recorded outcome; nothing is drawn.
    fn recompute(&mut self, path: &[bool]) -> Result<Statevector, SimError> {
        #[cfg(test)]
        {
            self.stats.recomputed += 1;
        }
        let mut sv = self.sim.initial_state(self.circuit)?;
        let mut bits = 0usize;
        let mut taken = 0usize;
        let mut step = 0usize;
        while taken < path.len() {
            match self.plan.steps[step] {
                Step::Segment(_) => self.segment(step, bits, &mut sv)?,
                Step::Split { qubit, cbit } => {
                    let p1 = snap(sv.probability_one(qubit));
                    if p1 == 0.0 || p1 == 1.0 {
                        let outcome = p1 == 1.0;
                        settle(&mut sv, qubit, outcome, cbit.is_none())?;
                        bits = set_bit(bits, cbit, outcome);
                    } else {
                        let outcome = path[taken];
                        taken += 1;
                        collapse_to(&mut sv, qubit, outcome, cbit.is_none(), p1)?;
                        bits = set_bit(bits, cbit, outcome);
                    }
                }
            }
            step += 1;
        }
        Ok(sv)
    }

    /// A full statevector from a stored half.
    fn expand(&self, half: Half) -> Result<Statevector, SimError> {
        let mut sv = self.sim.initial_state(self.circuit)?;
        sv.data[0] = C64::new(0.0, 0.0);
        let mask = 1usize << half.qubit;
        let targets = (0..sv.data.len()).filter(|i| ((i & mask) != 0) == half.slot);
        for (i, amp) in targets.zip(half.amps) {
            sv.data[i] = amp;
        }
        Ok(sv)
    }

    /// Sample the leaf's shots: the bits the branch recorded, then the
    /// deferred measurements in program order. One basis state per shot, so
    /// several deferred measurements of one qubit agree.
    fn leaf(&mut self, b: &Branch, sv: &Statevector) {
        let mut rng = SplitMix64::new(leaf_key(b.key));
        let leaf_counts = if !self.measures {
            sv.sample(b.shots, &mut rng)
        } else if self.plan.deferred.is_empty() {
            HashMap::from([(b.bits, b.shots as u64)])
        } else {
            project(sv.sample(b.shots, &mut rng), &self.plan.deferred, b.bits)
        };
        for (key, n) in leaf_counts {
            *self.counts.entry(key).or_insert(0) += n;
        }
    }
}

/// Probability of `outcome` given `p1`.
fn outcome_probability(p1: f64, outcome: bool) -> f64 {
    if outcome {
        p1
    } else {
        1.0 - p1
    }
}

/// Settle a snapped measurement or reset of `qubit` (`p1` exactly 0 or 1)
/// on `outcome`: the excluded half, at most `2^-20` in amplitude, is set to
/// zero and the kept half is left as it is (scale 1), so the residual cannot
/// interfere later or produce an impossible record. Elementwise, hence the
/// same on every kernel path. A reset then flips a 1 back to 0.
fn settle(sv: &mut Statevector, qubit: usize, outcome: bool, reset: bool) -> Result<(), SimError> {
    sv.collapse(qubit, outcome, 1.0);
    if reset && outcome {
        sv.apply(&GateInstruction::X(qubit))?;
    }
    Ok(())
}

/// Collapse `sv` in place onto `outcome` of `qubit`; a reset then flips a 1
/// back to 0.
fn collapse_to(
    sv: &mut Statevector,
    qubit: usize,
    outcome: bool,
    reset: bool,
    p1: f64,
) -> Result<(), SimError> {
    sv.collapse(qubit, outcome, outcome_probability(p1, outcome));
    if reset && outcome {
        sv.apply(&GateInstruction::X(qubit))?;
    }
    Ok(())
}

/// The amplitudes `collapse_to` would leave non-zero, as the same `f64`s,
/// without touching `sv`.
fn extract(
    sv: &Statevector,
    qubit: usize,
    outcome: bool,
    reset: bool,
    p1: f64,
) -> Result<Half, SimError> {
    let scale = collapse_scale(outcome_probability(p1, outcome));
    let mask = 1usize << qubit;
    let len = sv.data.len() / 2;
    let mut amps = Vec::new();
    amps.try_reserve_exact(len)
        .map_err(|_| allocation_failed(sv.num_qubits(), len))?;
    amps.extend(
        sv.data
            .iter()
            .enumerate()
            .filter(|(i, _)| ((i & mask) != 0) == outcome)
            .map(|(_, a)| a.scale(scale)),
    );
    Ok(Half {
        qubit,
        slot: outcome && !reset,
        amps,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use polypus_circuit::GateParam::Fixed;
    use GateInstruction as G;

    fn m(qubit: usize, cbit: usize) -> G {
        G::Measure { qubit, cbit }
    }
    fn if_bit(cbit: usize, gate: G) -> G {
        G::IfBit {
            cbit,
            gate: Box::new(gate),
        }
    }
    fn ry(qubit: usize, theta: f64) -> G {
        G::Ry {
            qubit,
            theta: Fixed(theta),
        }
    }

    fn busy(n: usize, rounds: usize) -> ConcreteCircuit {
        let mut gates = Vec::new();
        let mut cbit = 0;
        for r in 0..rounds {
            for q in 0..n {
                gates.push(ry(q, 0.3 + 0.17 * (r * n + q) as f64));
            }
            for q in 0..n - 1 {
                gates.push(G::Cx(q, q + 1));
            }
            for q in 0..n {
                gates.push(m(q, cbit));
                gates.push(if_bit(cbit, ry((q + 1) % n, 0.9)));
                cbit += 1;
            }
            gates.push(G::Reset(r % n));
        }
        for q in 0..n {
            gates.push(m(q, cbit + q));
        }
        ConcreteCircuit::try_new(n, gates).unwrap()
    }

    #[test]
    fn live_statevectors_bound() {
        assert_eq!(live_statevectors(0, 5), 1);
        assert_eq!(live_statevectors(1, 5), 1);
        assert_eq!(live_statevectors(2, 5), 2);
        assert_eq!(live_statevectors(1024, 100), 11);
        assert_eq!(live_statevectors(1023, 100), 10);
        assert_eq!(live_statevectors(1024, 3), 4);
        assert_eq!(live_statevectors(1024, 0), 1);
    }

    #[test]
    fn statevectors_per_circuit_is_live_plus_one_for_dynamic_circuits() {
        let terminal =
            ConcreteCircuit::try_new(2, vec![G::H(0), G::Cx(0, 1), G::MeasureAll]).unwrap();
        assert_eq!(statevectors_per_circuit(&terminal, 1024), 1);
        // busy(3, 2): 8 splits.
        let c = busy(3, 2);
        assert_eq!(plan(c.gates(), 3).splits, 8);
        assert_eq!(
            statevectors_per_circuit(&c, 1024),
            live_statevectors(1024, 8) + 1
        );
        assert_eq!(statevectors_per_circuit(&c, 1024), 9 + 1);
        assert_eq!(statevectors_per_circuit(&c, 1), 2);
    }

    /// Distinct inputs give distinct keys: no two branches, seeds, draws or
    /// leaves share a stream. Checked on the 256 smallest inputs, where a `|` or `&`
    /// in place of the `^` would collide.
    #[test]
    fn keys_are_injective() {
        use std::collections::HashSet;
        for derive in [root_key as fn(u64) -> u64, draw_key, leaf_key] {
            let keys: HashSet<u64> = (0..256).map(derive).collect();
            assert_eq!(keys.len(), 256);
        }
        let children: HashSet<u64> = (0..256)
            .flat_map(|k| [child_key(k, false), child_key(k, true)])
            .collect();
        assert_eq!(children.len(), 512);
        // A child's key is neither its parent's nor a draw's.
        for k in 0..256 {
            for bit in [false, true] {
                assert_ne!(child_key(k, bit), k);
                assert_ne!(child_key(k, bit), draw_key(k));
                assert_ne!(child_key(k, bit), leaf_key(k));
            }
        }
    }

    #[test]
    fn set_bit_writes_one_bit() {
        assert_eq!(set_bit(0, Some(2), true), 0b100);
        assert_eq!(set_bit(0b111, Some(1), false), 0b101);
        assert_eq!(set_bit(0b100, Some(2), true), 0b100);
        assert_eq!(set_bit(0b101, None, false), 0b101);
    }

    #[test]
    fn tags_are_distinct_odd_literals() {
        let tags = [DOMAIN_DYNAMIC, SPLIT_TAG, DRAW_TAG, LEAF_TAG];
        for (i, a) in tags.iter().enumerate() {
            assert_eq!(a & 1, 1);
            for b in &tags[i + 1..] {
                assert_ne!(a, b);
            }
        }
    }

    #[test]
    fn counts_independent_of_max_live() {
        let sim = StatevectorSimulator::new();
        let c = busy(4, 3);
        let shots = 3000;
        let splits = plan(c.gates(), c.num_qubits()).splits;
        let bound = live_statevectors(shots, splits);
        let (reference, full) = run_dynamic_with_stats(&sim, &c, shots, 7, bound).unwrap();
        assert_eq!(full.recomputed, 0, "{full:?}");
        assert!(full.peak_live <= bound, "{full:?} over {bound}");
        assert!(full.splits > 20, "{full:?}");
        for max_live in [1, 2] {
            let (counts, stats) = run_dynamic_with_stats(&sim, &c, shots, 7, max_live).unwrap();
            assert_eq!(counts, reference, "max_live {max_live}");
            assert!(stats.recomputed > 0, "max_live {max_live}: {stats:?}");
            assert!(stats.peak_live <= max_live, "{stats:?}");
            assert_eq!(stats.splits, full.splits);
        }
    }

    #[test]
    fn collapsed_qubit_never_splits() {
        let sim = StatevectorSimulator::new();
        // One random split; the re-measure, reset and re-reset of the
        // collapsed q0 (all splitting steps) add none.
        let c = ConcreteCircuit::try_new(
            2,
            vec![
                ry(0, 1.3),
                m(0, 0),
                m(0, 1),
                G::Reset(0),
                G::Reset(0),
                if_bit(1, G::X(1)),
                m(0, 2),
                m(1, 3),
            ],
        )
        .unwrap();
        let p = plan(c.gates(), 2);
        assert_eq!(p.splits, 4);
        let (counts, stats) = run_dynamic_with_stats(&sim, &c, 1000, 3, usize::MAX).unwrap();
        assert_eq!(stats.splits, 1, "{stats:?}");
        assert_eq!(counts.len(), 2, "{counts:?}");
        assert!(
            counts.keys().all(|&k| k == 0b0000 || k == 0b1011),
            "{counts:?}"
        );
    }

    #[test]
    fn probabilities_within_the_cutoff_snap_to_certainty() {
        let sim = StatevectorSimulator::new();
        let splits_at = |p1: f64| {
            let theta = 2.0 * p1.sqrt().asin();
            let c =
                ConcreteCircuit::try_new(1, vec![ry(0, theta), m(0, 0), G::X(0), m(0, 1)]).unwrap();
            let (counts, stats) = run_dynamic_with_stats(&sim, &c, 1000, 1, usize::MAX).unwrap();
            (stats.splits, counts)
        };
        let tiny = 2f64.powi(-42);
        assert_eq!(splits_at(tiny), (0, HashMap::from([(0b10, 1000)])));
        assert_eq!(splits_at(1.0 - tiny), (0, HashMap::from([(0b01, 1000)])));
        assert_eq!(splits_at(2f64.powi(-38)).0, 1);
        assert_eq!(splits_at(1.0 - 2f64.powi(-38)).0, 1);
    }

    #[test]
    fn snap_boundary_is_inclusive() {
        let above = |x: f64| f64::from_bits(x.to_bits() + 1);
        let below = |x: f64| f64::from_bits(x.to_bits() - 1);
        let cutoff = 2f64.powi(-40);
        assert_eq!(CUTOFF, cutoff);
        // Exactly 2^-40 is 0; the next f64 up splits.
        assert_eq!(snap(cutoff).to_bits(), 0f64.to_bits());
        assert_eq!(snap(above(cutoff)), above(cutoff));
        // Exactly 1 - 2^-40 is 1; the next f64 down splits.
        let top = 1.0 - cutoff;
        assert_eq!(snap(top), 1.0);
        assert_eq!(snap(below(top)), below(top));
        assert_eq!(snap(0.0), 0.0);
        assert_eq!(snap(1.0), 1.0);
    }

    #[test]
    fn settle_zeroes_the_excluded_half_without_renormalising() {
        // A residual of about 5e-7 on |1>, below the cutoff in probability.
        let mut sv = Statevector::new(2).unwrap();
        sv.apply(&ry(0, 1e-6)).unwrap();
        sv.apply(&G::H(1)).unwrap();
        let before = sv.data.clone();
        assert!(snap(sv.probability_one(0)) == 0.0);
        settle(&mut sv, 0, false, false).unwrap();
        for (i, (now, was)) in sv.data.iter().zip(&before).enumerate() {
            if i & 1 == 1 {
                assert_eq!((now.re.to_bits(), now.im.to_bits()), (0, 0), "{i}");
            } else {
                assert_eq!(now.re.to_bits(), was.re.to_bits(), "{i}");
                assert_eq!(now.im.to_bits(), was.im.to_bits(), "{i}");
            }
        }
        // A snapped reset of a qubit at 1 keeps the |1> half and moves it to 0.
        let mut sv = Statevector::new(1).unwrap();
        sv.apply(&ry(0, std::f64::consts::PI - 1e-6)).unwrap();
        let kept = sv.data[1];
        settle(&mut sv, 0, true, true).unwrap();
        assert_eq!(sv.data[0], kept);
        assert_eq!(sv.data[1], C64::new(0.0, 0.0));
    }

    #[test]
    fn a_snapped_measurement_leaves_no_residual() {
        // c0 snaps to 0 (p1 = sin²(5e-7) < 2^-40): its residual |1> half is
        // dropped, so c1 can never read 1 where c0 read 0. Splits on q2 before
        // and after it make recomputation replay the snapped step.
        let sim = StatevectorSimulator::new();
        let c = ConcreteCircuit::try_new(
            4,
            vec![
                G::H(2),
                m(2, 2),
                if_bit(2, G::X(3)),
                ry(0, 1e-6),
                m(0, 0),
                if_bit(0, G::X(1)),
                m(0, 1),
                G::H(2),
                m(2, 4),
                if_bit(4, G::X(3)),
                m(3, 3),
            ],
        )
        .unwrap();
        let shots = 4000;
        let (stored, _) = run_dynamic_with_stats(&sim, &c, shots, 21, usize::MAX).unwrap();
        let (recomputed, stats) = run_dynamic_with_stats(&sim, &c, shots, 21, 1).unwrap();
        assert!(stats.recomputed > 0, "{stats:?}");
        assert_eq!(stored, recomputed);
        assert_eq!(stored.values().sum::<u64>(), shots as u64);
        assert!(stored.keys().all(|&k| k & 0b11 == 0), "{stored:?}");
    }

    #[test]
    fn a_reset_child_is_the_same_stored_or_recomputed() {
        // The "1" child of a reset is stored as a half placed back in the 0
        // slot; recomputing applies X. Both give the same counts.
        let sim = StatevectorSimulator::new();
        let c = ConcreteCircuit::try_new(
            2,
            vec![
                // P(1) = sin²(1.1) > 1/2: the "1" child is the pending one.
                ry(0, 2.2),
                G::Cx(0, 1),
                G::Reset(0),
                m(0, 0),
                m(1, 1),
            ],
        )
        .unwrap();
        let (stored, _) = run_dynamic_with_stats(&sim, &c, 2000, 9, usize::MAX).unwrap();
        let (recomputed, stats) = run_dynamic_with_stats(&sim, &c, 2000, 9, 1).unwrap();
        assert!(stats.recomputed > 0);
        assert_eq!(stored, recomputed);
        assert!(
            stored.keys().all(|&k| k & 1 == 0),
            "reset q0 reads 0: {stored:?}"
        );
        assert_eq!(stored.len(), 2, "{stored:?}");
    }

    /// Calls of `gate g(t) a,b { ry(t) a; cx a,b; rz(t/3) b; }`, one per
    /// `(t, a, b)`, on a 3-qubit register.
    fn calls(ops: &[(f64, usize, usize)]) -> Vec<G> {
        let mut src = String::from(
            "OPENQASM 2.0;\ninclude \"qelib1.inc\";\n\
             gate g(t) a,b { ry(t) a; cx a,b; rz(t/3) b; }\nqreg q[3];\n",
        );
        for (t, a, b) in ops {
            src.push_str(&format!("g({t:?}) q[{a}],q[{b}];\n"));
        }
        polypus_circuit::ParameterizedCircuit::from_qasm2(&src)
            .and_then(|c| c.assign_parameters(&[]))
            .unwrap()
            .gates()
            .to_vec()
    }

    /// Five calls in three segments, two of them under an `IfBit`, between
    /// two splitting measurements.
    fn calls_circuit() -> ConcreteCircuit {
        let mut c = calls(&[
            (0.3, 0, 1),
            (0.5, 1, 2),
            (0.7, 2, 0),
            (0.9, 0, 1),
            (1.3, 1, 2),
        ])
        .into_iter();
        let mut call = || c.next().unwrap();
        let gates = vec![
            call(),
            G::H(2),
            m(0, 0),
            if_bit(0, call()),
            call(),
            m(1, 1),
            call(),
            if_bit(1, call()),
            m(0, 2),
            m(1, 3),
            m(2, 4),
        ];
        ConcreteCircuit::try_new(3, gates).unwrap()
    }

    /// T8: in a dynamic run every call is expanded once, however many
    /// branches visit its segment and however many times a pending branch is
    /// recomputed from the root.
    #[test]
    fn a_dynamic_run_expands_each_call_once() {
        use crate::simulator::counters;
        let sim = StatevectorSimulator::new();
        let c = calls_circuit();
        counters::reset();
        let (_, stats) = run_dynamic_with_stats(&sim, &c, 3000, 11, 1).unwrap();
        assert!(stats.splits >= 2, "{stats:?}");
        assert!(stats.recomputed > 0, "{stats:?}");
        assert_eq!(counters::read().expansions, 5);
    }

    /// T10: with a cap on what is stored, the calls past it stay calls and
    /// are expanded again on each visit; the counts are bit for bit those of
    /// a run that stores every expansion (3 qubits: no fusion, so a call
    /// expanded in `apply` takes the same steps as its expansion in the plan).
    #[test]
    fn calls_past_the_expansion_cap_stay_calls_with_the_same_counts() {
        use crate::simulator::counters;
        let sim = StatevectorSimulator::new();
        let c = calls_circuit();
        for max_live in [1, usize::MAX] {
            counters::reset();
            let (stored, _) =
                run_dynamic_with_cap(&sim, &c, 3000, 11, max_live, MAX_STORED_EXPANSION).unwrap();
            assert_eq!(counters::read().expansions, 5);
            // Room for the first call's three instructions, not the second's.
            counters::reset();
            let (capped, _) = run_dynamic_with_cap(&sim, &c, 3000, 11, max_live, 4).unwrap();
            let expansions = counters::read().expansions;
            assert!(expansions > 5, "max_live {max_live}: {expansions}");
            assert_eq!(capped, stored, "max_live {max_live}");
        }
    }
}

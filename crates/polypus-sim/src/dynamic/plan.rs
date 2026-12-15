//! Deferral analysis and segment plan for a dynamic circuit.
//!
//! One backward scan decides which measurements must split a branch and which
//! can wait until the leaf (design, "Native simulator: branch splitting",
//! rule 5). A forward pass then cuts the instruction list into segments
//! separated by the splits.

use polypus_circuit::GateInstruction;

/// One step of a [`DynamicPlan`].
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Step {
    /// Instructions evolved with no split. May hold `IfBit`s, resolved per
    /// branch. Deferred measurements and barriers are not in here.
    Segment(Vec<GateInstruction>),
    /// A measurement into `cbit`, or a reset (`cbit == None`), that splits
    /// the branch.
    Split { qubit: usize, cbit: Option<usize> },
}

/// The steps of a dynamic circuit plus the measurements left to the leaves.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct DynamicPlan {
    pub(crate) steps: Vec<Step>,
    /// Deferred measurements `(qubit, cbit)` in program order, applied at the
    /// leaf after the bits the branch recorded.
    pub(crate) deferred: Vec<(usize, usize)>,
    /// Number of [`Step::Split`] steps.
    pub(crate) splits: usize,
}

/// Plan `gates` on `num_qubits` qubits. `MeasureAll` is expanded into
/// `Measure q -> q` for every qubit first (dynamic path only).
pub(crate) fn plan(gates: &[GateInstruction], num_qubits: usize) -> DynamicPlan {
    let mut expanded: Vec<GateInstruction> = Vec::with_capacity(gates.len());
    for gate in gates {
        if matches!(gate, GateInstruction::MeasureAll) {
            expanded
                .extend((0..num_qubits).map(|q| GateInstruction::Measure { qubit: q, cbit: q }));
        } else {
            expanded.push(gate.clone());
        }
    }

    // Backward scan. `touched[q]`: a later unitary, reset or IfBit inner gate
    // acts on q. `read[c]`: a later IfBit reads c. `split_write[c]`: a later
    // write to c splits. A qubit out of range (a circuit built without
    // validation) is skipped, so that sizing memory with
    // `statevectors_per_circuit` does not panic and the simulator's structural
    // check reports it.
    let mut touched = vec![false; num_qubits];
    let touch = |touched: &mut [bool], q: usize| {
        if let Some(t) = touched.get_mut(q) {
            *t = true;
        }
    };
    let mut read: Vec<bool> = Vec::new();
    let mut split_write: Vec<bool> = Vec::new();
    let grow = |v: &mut Vec<bool>, i: usize| {
        if v.len() <= i {
            v.resize(i + 1, false);
        }
    };
    let mut is_split = vec![false; expanded.len()];
    for (i, gate) in expanded.iter().enumerate().rev() {
        match gate {
            GateInstruction::Measure { qubit, cbit } => {
                grow(&mut read, *cbit);
                grow(&mut split_write, *cbit);
                let later_touch = touched.get(*qubit).copied().unwrap_or(false);
                if later_touch || read[*cbit] || split_write[*cbit] {
                    is_split[i] = true;
                    split_write[*cbit] = true;
                }
            }
            GateInstruction::Reset(q) => {
                touch(&mut touched, *q);
                is_split[i] = true;
            }
            GateInstruction::IfBit { cbit, .. } => {
                grow(&mut read, *cbit);
                read[*cbit] = true;
                for q in gate.unitary_qubits() {
                    touch(&mut touched, q);
                }
            }
            GateInstruction::Barrier(_) => {}
            other => {
                for q in other.unitary_qubits() {
                    touch(&mut touched, q);
                }
            }
        }
    }

    let mut steps = Vec::new();
    let mut deferred = Vec::new();
    let mut splits = 0;
    let mut segment: Vec<GateInstruction> = Vec::new();
    for (gate, split) in expanded.into_iter().zip(is_split) {
        match gate {
            GateInstruction::Measure { qubit, cbit } if split => {
                flush(&mut steps, &mut segment);
                steps.push(Step::Split {
                    qubit,
                    cbit: Some(cbit),
                });
                splits += 1;
            }
            GateInstruction::Measure { qubit, cbit } => deferred.push((qubit, cbit)),
            GateInstruction::Reset(qubit) => {
                flush(&mut steps, &mut segment);
                steps.push(Step::Split { qubit, cbit: None });
                splits += 1;
            }
            // A barrier has no effect on the state; it is no fusion boundary
            // worth keeping across a split-free segment.
            GateInstruction::Barrier(_) => {}
            other => segment.push(other),
        }
    }
    flush(&mut steps, &mut segment);
    DynamicPlan {
        steps,
        deferred,
        splits,
    }
}

fn flush(steps: &mut Vec<Step>, segment: &mut Vec<GateInstruction>) {
    if !segment.is_empty() {
        steps.push(Step::Segment(std::mem::take(segment)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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
    fn split(qubit: usize, cbit: Option<usize>) -> Step {
        Step::Split { qubit, cbit }
    }

    #[test]
    fn reset_after_measure_splits() {
        let p = plan(&[G::H(0), m(0, 0), G::Reset(0), G::H(1), m(1, 1)], 2);
        assert_eq!(
            p.steps,
            vec![
                Step::Segment(vec![G::H(0)]),
                split(0, Some(0)),
                split(0, None),
                Step::Segment(vec![G::H(1)]),
            ]
        );
        assert_eq!(p.deferred, vec![(1, 1)]);
        assert_eq!(p.splits, 2);
    }

    #[test]
    fn overwritten_bit_not_deferred_when_later_write_splits() {
        let gates = [
            G::H(0),
            m(0, 0),
            G::X(1),
            m(1, 0),
            if_bit(0, G::X(2)),
            m(2, 1),
        ];
        let p = plan(&gates, 3);
        assert_eq!(
            p.steps,
            vec![
                Step::Segment(vec![G::H(0)]),
                split(0, Some(0)),
                Step::Segment(vec![G::X(1)]),
                split(1, Some(0)),
                Step::Segment(vec![if_bit(0, G::X(2))]),
            ]
        );
        assert_eq!(p.deferred, vec![(2, 1)]);
        assert_eq!(p.splits, 2);
    }

    #[test]
    fn mid_measure_all_expanded() {
        // The IfBit's inner gate acts on q1 after q1's measurement, so both
        // measurements split and nothing is deferred.
        let p = plan(&[G::H(0), G::MeasureAll, if_bit(0, G::X(1))], 2);
        assert_eq!(
            p.steps,
            vec![
                Step::Segment(vec![G::H(0)]),
                split(0, Some(0)),
                split(1, Some(1)),
                Step::Segment(vec![if_bit(0, G::X(1))]),
            ]
        );
        assert!(p.deferred.is_empty());
        assert_eq!(p.splits, 2);
    }

    #[test]
    fn mid_measure_all_defers_untouched_qubit() {
        let gates = [G::H(0), G::MeasureAll, if_bit(0, G::X(2)), m(2, 3)];
        let p = plan(&gates, 3);
        assert_eq!(
            p.steps,
            vec![
                Step::Segment(vec![G::H(0)]),
                split(0, Some(0)),
                split(2, Some(2)),
                Step::Segment(vec![if_bit(0, G::X(2))]),
            ]
        );
        assert_eq!(p.deferred, vec![(1, 1), (2, 3)]);
        assert_eq!(p.splits, 2);
    }

    #[test]
    fn terminal_tail_all_deferred() {
        let gates = [G::H(0), m(0, 0), if_bit(0, G::X(1)), m(1, 1), m(1, 2)];
        let p = plan(&gates, 2);
        assert_eq!(
            p.steps,
            vec![
                Step::Segment(vec![G::H(0)]),
                split(0, Some(0)),
                Step::Segment(vec![if_bit(0, G::X(1))]),
            ]
        );
        assert_eq!(p.deferred, vec![(1, 1), (1, 2)]);
    }

    #[test]
    fn later_splitting_write_to_same_bit_forces_split() {
        // Clause 3 alone: nothing reads c0 and q0 is untouched after its
        // measurement; only the later splitting write to c0 forces the split.
        let p = plan(&[G::H(0), m(0, 0), G::H(1), m(1, 0), G::X(1)], 2);
        assert_eq!(
            p.steps,
            vec![
                Step::Segment(vec![G::H(0)]),
                split(0, Some(0)),
                Step::Segment(vec![G::H(1)]),
                split(1, Some(0)),
                Step::Segment(vec![G::X(1)]),
            ]
        );
        assert!(p.deferred.is_empty());
        assert_eq!(p.splits, 2);
    }

    #[test]
    fn later_plain_unitary_on_measured_qubit_forces_split() {
        // Clause 1, plain unitary: c0 is never read.
        let p = plan(&[G::H(0), m(0, 0), G::X(0), m(0, 1)], 1);
        assert_eq!(
            p.steps,
            vec![
                Step::Segment(vec![G::H(0)]),
                split(0, Some(0)),
                Step::Segment(vec![G::X(0)]),
            ]
        );
        assert_eq!(p.deferred, vec![(0, 1)]);
        assert_eq!(p.splits, 1);
    }
}

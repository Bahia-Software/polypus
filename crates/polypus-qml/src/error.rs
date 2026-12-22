//! Error types for the QML layer.
//!
//! Two enums, split by *when* they can be raised, following the design doc
//! (§10) and the repo style (`PhysicsError`/`OptimizerError`: one flat enum
//! each, hand-written `Display` and `std::error::Error`, no `thiserror`, named
//! fields):
//!
//! - [`ValidationError`] — construction/compilation failures, all detectable
//!   *without* runtime (execution) data: bad datasets, and — added in phase 2
//!   — the model-level invariants checked by `compile` (no qubits, empty model,
//!   no trainable parameters, not enough qubits for an encoder).
//! - [`QmlError`] — runtime failures raised while emitting or binding a
//!   circuit template. It wraps [`CircuitError`] (with a `From` impl so `?`
//!   propagates transparently from every `try_push`/`assign_parameters` call)
//!   and adds the feature-count check `template_for` performs before dispatch,
//!   plus — added in phase 3 — the counts-format checks the expectation
//!   estimator performs, and the per-layer `emit` failures (the amplitude
//!   encoder's zero-norm sample, the basis encoder's non-binary feature).
//!
//! Neither enum derives `Eq`: [`ValidationError::InvalidTestFraction`] carries
//! an `f64` (as do [`ValidationError::LabelDomain`], which carries a [`Loss`],
//! and the [`Decision`]-bearing variants), and so does
//! [`QmlError::NonBinaryFeature`], which reports the offending feature value.
//! `QmlError` did derive `Eq` while every payload of its was `Eq`; that variant
//! traded it for the ability to name the value it rejected, which is what makes
//! its message actionable. `PartialEq` — the one the tests and the `assert_eq!`
//! call sites actually use — is unchanged on both.

use std::fmt;

use polypus_circuit::CircuitError;

use crate::layers::Pairing;
use crate::loss::Loss;
use crate::observables::Pauli;
use crate::readout::Decision;

/// Errors raised while constructing or validating QML data.
///
/// Every variant is a precondition violation detectable without runtime
/// (execution) data. Returning these instead of panicking is what lets a
/// future FFI seam map a bad input to a typed Python error rather than
/// unwinding across the boundary.
#[derive(Debug, Clone, PartialEq)]
pub enum ValidationError {
    /// A dataset was constructed with no samples.
    EmptyDataset,
    /// A dataset's samples have no features (the first row has width 0, so
    /// every row does). A model would then encode nothing and predict a
    /// constant whatever the input, so zero-width samples are rejected while
    /// fewer features than qubits stay accepted (issue #513).
    NoFeatures,
    /// A row's width differs from the first row's width (features must form a
    /// rectangular matrix). Reports the first offending row.
    RaggedRows {
        /// Index of the first row whose width differs.
        sample: usize,
        /// The expected width (the first row's width).
        expected: usize,
        /// The offending row's width.
        got: usize,
    },
    /// The number of labels does not match the number of rows.
    LabelCountMismatch {
        /// Number of feature rows provided.
        rows: usize,
        /// Number of labels provided.
        labels: usize,
    },
    /// A feature value is not finite (`NaN` or infinite). Mirrors C-2's
    /// `NonFiniteParam` policy: no `NaN` ever enters the system.
    NonFiniteFeature {
        /// Index of the sample holding the offending value.
        sample: usize,
        /// Index of the offending feature within that sample.
        index: usize,
    },
    /// A label value is not finite (`NaN` or infinite).
    NonFiniteLabel {
        /// Index of the sample holding the offending label.
        sample: usize,
    },
    /// A `test_fraction` outside the open interval `(0.0, 1.0)` was requested.
    /// The endpoints `0.0` and `1.0` are rejected too: either would leave one
    /// of the two partitions empty, which cannot train or evaluate.
    InvalidTestFraction {
        /// The rejected fraction.
        fraction: f64,
    },
    /// A feature-range slice supplied to
    /// [`Dataset::scale_features_with`](crate::Dataset::scale_features_with)
    /// has a length different from the dataset's feature count.
    FeatureCountMismatch {
        /// The dataset's feature count (the required length).
        expected: usize,
        /// The length of the supplied slice.
        got: usize,
    },
    /// The training dataset's feature count does not match the number of
    /// features the compiled model expects per sample. Raised by
    /// [`QmlProblem::new`](crate::QmlProblem::new)'s first cross-check — the
    /// most common construction error a caller can hit (a dataset with the
    /// wrong number of columns). Distinct from
    /// [`FeatureCountMismatch`](Self::FeatureCountMismatch), which is about a
    /// feature-*range* slice, not a dataset↔model mismatch.
    ModelDatasetFeatureMismatch {
        /// The feature count the model expects per sample.
        expected: usize,
        /// The training dataset's feature count.
        got: usize,
    },
    /// A model was compiled with zero qubits. A circuit needs at least one
    /// qubit to carry any gate.
    NoQubits,
    /// A model was compiled with no layers. There is nothing to emit.
    EmptyModel,
    /// A model compiled to zero trainable parameters (e.g. only encoders, no
    /// ansatz). Training a model with `dimensions == 0` is meaningless, so it
    /// is rejected at compile time rather than discovered as an optimizer that
    /// "converges" trivially.
    NoTrainableParams,
    /// A layer would emit more gates than the model may hold: its own count,
    /// or the model's after it, does not fit in a `usize`, or passes
    /// [`MAX_MODEL_GATES`](crate::MAX_MODEL_GATES). Raised by the layer's
    /// `plan`, before any gate of it exists, which then counts neither gates
    /// nor parameters.
    ModelTooLarge {
        /// The layer (0-based, in the model) that takes the model too far.
        layer: usize,
        /// Which limit it passes.
        reason: SizeLimit,
    },
    /// A model was compiled over more than
    /// [`MAX_MODEL_QUBITS`](crate::MAX_MODEL_QUBITS) qubits. Raised before any
    /// layer is planned, so nothing proportional to the qubit count is
    /// allocated.
    TooManyQubits {
        /// The qubit count asked for.
        num_qubits: usize,
        /// The limit, [`MAX_MODEL_QUBITS`](crate::MAX_MODEL_QUBITS).
        max_qubits: usize,
    },
    /// An encoder has more features to load than there are active qubits at
    /// its position in the model. Raised by the angle, basis and IQP encoders,
    /// which load one feature per qubit, when their feature count exceeds the
    /// number of active qubits.
    NotEnoughQubits {
        /// The number of active qubits the encoder requires (its feature
        /// count).
        needed: usize,
        /// The number of active qubits available at this position.
        active: usize,
    },
    /// A model was compiled without a readout. Training and inference both need
    /// observables to read out, so a model with no [`Readout`](crate::Readout)
    /// is rejected at compile time. Attach one with
    /// [`QuantumModel::readout`](crate::QuantumModel::readout).
    MissingReadout,
    /// A readout observable references a logical qubit position that does not
    /// exist among the model's final active qubits (e.g. a `PauliString` on
    /// position 3 of a 2-qubit readout).
    ObservableQubitOutOfRange {
        /// The offending logical position.
        position: usize,
        /// The number of active qubits available to the readout.
        num_active: usize,
    },
    /// A pooling layer needs at least two active qubits to form a pair, but
    /// fewer are available at its position in the model. Raised by
    /// [`PoolLayer`](crate::PoolLayer)'s `plan`.
    PoolNeedsTwoQubits {
        /// The number of active qubits available at this position.
        active: usize,
    },
    /// A convolution layer's [`Pairing`](crate::Pairing) selects no pair of
    /// the active qubits available at its position in the model, so no gate
    /// would read the parameters it reserves:
    /// [`OddPairs`](crate::Pairing::OddPairs) needs at least three active
    /// qubits, [`EvenPairs`](crate::Pairing::EvenPairs) and
    /// [`Alternating`](crate::Pairing::Alternating) at least two. Raised by
    /// [`ConvLayer`](crate::ConvLayer)'s `plan`, which then reserves nothing.
    ConvNeedsQubits {
        /// The layer's pairing.
        pairing: Pairing,
        /// The fewest active qubits on which `pairing` selects a pair.
        needed: usize,
        /// The number of active qubits available at this position.
        active: usize,
    },
    /// A [`StronglyEntanglingAnsatz`](crate::StronglyEntanglingAnsatz) was
    /// given explicit `ranges` whose count is not its number of layers: there
    /// must be exactly one range per layer. Raised by its `plan`.
    StronglyEntanglingRangesLength {
        /// The number of layers (`reps`).
        reps: usize,
        /// The number of ranges given.
        got: usize,
    },
    /// A [`StronglyEntanglingAnsatz`](crate::StronglyEntanglingAnsatz) range
    /// lies outside `1..=n-1` for the `n` active qubits at its position (a
    /// range of `0` or `n` would entangle a qubit with itself). Raised by its
    /// `plan`, and only for `n ≥ 2`: one active qubit gets no entanglers.
    StronglyEntanglingRangeOutOfBounds {
        /// The layer (0-based) the range belongs to.
        layer: usize,
        /// The offending range.
        range: usize,
        /// The number of active qubits at this position.
        active: usize,
    },
    /// An [`AmplitudeEncoder`](crate::AmplitudeEncoder) was placed anywhere but
    /// first in the model. It prepares a state from `|0…0⟩` rather than
    /// transforming an existing one, so it cannot compose on top of earlier
    /// layers (design doc §6.2).
    AmplitudeEncoderNotFirst,
    /// An encoder was asked to encode more features than its active qubits can
    /// address. Raised by [`AmplitudeEncoder`](crate::AmplitudeEncoder)'s
    /// `plan`, which can hold at most `2^k` amplitudes on `k` qubits.
    TooManyFeatures {
        /// The largest feature count the active qubits can encode (`2^k`).
        max: usize,
        /// The feature count requested.
        got: usize,
    },
    /// A [`PauliString`](crate::PauliString) was constructed with two factors
    /// on the same qubit position. Positions must be unique.
    DuplicatePauliPosition {
        /// The position referenced more than once.
        position: usize,
    },
    /// A single readout observable mixes measurement bases on the same qubit:
    /// two of its terms require different Paulis on the same logical position
    /// (e.g. `0.5·Z₀ + 0.5·X₀`), so no single basis change can measure them
    /// together. Reports the qubit and the two conflicting bases (design doc
    /// §7.2).
    ObservableHasIncompatibleBases {
        /// The logical position asked for in two different bases.
        position: usize,
        /// The basis the first term to touch this position requires.
        first: Pauli,
        /// The conflicting basis a later term requires on the same position.
        second: Pauli,
    },
    /// The readout's observables cannot all be measured under a single basis
    /// change: they partition into more than one basis group (e.g. one class in
    /// `Z` and another in `X` on the *same* qubit). Measuring them would need
    /// one circuit per group, and multi-circuit base grouping is not
    /// implemented yet (design doc §7.2) — so this is rejected rather than
    /// returning a silently mismeasured result. A single-group readout (any
    /// all-`Z` readout, or one whose classes share a compatible non-`Z` basis)
    /// is accepted and measured with one circuit.
    ReadoutNeedsMultipleBasisGroups {
        /// The number of distinct measurement bases the readout would require.
        groups: usize,
    },
    /// An [`Observable`](crate::Observable) was constructed with a non-finite
    /// coefficient (`NaN` or infinite). Reports the first offending term.
    NonFiniteCoefficient {
        /// Index of the offending term within the observable.
        term_index: usize,
    },
    /// A label falls outside the domain the chosen [`Loss`] requires
    /// (`BinaryCrossEntropy` needs `{0, 1}`, `Hinge` needs `{-1, +1}`). Reports
    /// the first offending sample.
    LabelDomain {
        /// The loss whose domain was violated.
        loss: Loss,
        /// A human-readable description of the expected domain.
        expected: &'static str,
        /// Index of the first sample whose label is out of domain.
        found_sample: usize,
    },
    /// A [`Decision`] is incompatible with the number of observables in the
    /// readout: `Argmax` needs at least two, the binary/regression decisions
    /// (`Sign`, `Threshold`, `Raw`) need at least one. Raised by
    /// [`Readout::new`](crate::Readout::new).
    DecisionObservableMismatch {
        /// The decision that could not be satisfied.
        decision: Decision,
        /// The number of observables supplied.
        num_observables: usize,
    },
    /// A [`Decision`] and a [`Loss`] were paired incompatibly. The pairing is
    /// bidirectional (design doc §17): [`Decision::Argmax`] is the multiclass
    /// decision and must pair with the multiclass
    /// [`Loss::CategoricalCrossEntropy`], while every scalar loss
    /// (`SquaredError`/`BinaryCrossEntropy`/`Hinge`) reads `⟨O₀⟩` alone and must
    /// pair with a scalar decision. Either mismatch — a scalar loss under
    /// `Argmax`, or `CategoricalCrossEntropy` under a non-`Argmax` decision —
    /// raises this. Raised by [`QmlProblem::new`](crate::QmlProblem::new).
    DecisionNotSupportedByLoss {
        /// The decision that could not be paired with `loss`.
        decision: Decision,
        /// The loss that could not be paired with `decision`.
        loss: Loss,
    },
    /// A categorical label is a valid non-negative integer (already checked by
    /// `Loss::validate_label`) but names a class `≥ num_classes`. Raised by
    /// [`QmlProblem::new`](crate::QmlProblem::new), which knows the number of
    /// observables (`= num_classes`) that `Loss::validate_label` does not.
    LabelClassOutOfRange {
        /// Index of the offending sample.
        sample: usize,
        /// The out-of-range class label.
        label: f64,
        /// The number of classes (readout observables) available.
        num_classes: usize,
    },
    /// A subset index handed to
    /// [`QmlProblem::subset`](crate::QmlProblem::subset) names a circuit that
    /// does not exist: `index >= num_circuits`. Reported for the first offending
    /// index, deterministically — the same convention as
    /// [`RaggedRows`](Self::RaggedRows). `subset` is `pub` and takes an arbitrary
    /// caller-supplied index slice, so an out-of-range index is rejected as a
    /// typed error rather than left to panic on the internal template indexing.
    SubsetIndexOutOfRange {
        /// The first out-of-range index supplied.
        index: usize,
        /// The number of circuits available (`num_circuits`); valid indices are
        /// `0..num_circuits`.
        num_circuits: usize,
    },
    /// Precompiling a training template failed while constructing a
    /// [`QmlProblem`](crate::QmlProblem). Wraps the underlying [`QmlError`] so
    /// the `?` inside `QmlProblem::new` can convert a template failure into a
    /// construction error. In practice unreachable — the dataset and model are
    /// already validated — but typed rather than assumed away with `expect`.
    Template(QmlError),
    /// A [`TrainedModel`](crate::TrainedModel) was given a parameter vector of
    /// the wrong length for its model.
    ParamCountMismatch {
        /// The model's number of trainable parameters.
        expected: usize,
        /// The number of parameters supplied.
        got: usize,
    },
    /// A [`TrainedModel`](crate::TrainedModel) parameter is `NaN` or infinite.
    /// Reported for the first such parameter.
    NonFiniteParam {
        /// Index of the offending parameter.
        index: usize,
        /// The offending value.
        value: f64,
    },
    /// A [`FeatureMap`](crate::FeatureMap) was given a layer that reserves
    /// trainable parameters (an ansatz, a convolution, a pooling): a quantum
    /// kernel's feature map is made of encoders only, every angle fixed by the
    /// sample.
    TrainableLayerInFeatureMap {
        /// The layer (0-based, in the feature map).
        layer: usize,
    },
}

/// Why [`ValidationError::ModelTooLarge`] refused a layer.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SizeLimit {
    /// The gate count (the layer's own, or the model's after it) does not fit
    /// in a `usize`.
    Overflow,
    /// The model's gate count after this layer, `gates`, exceeds `max_gates`.
    Budget {
        /// The model's gate count with this layer's gates added.
        gates: usize,
        /// The limit, [`MAX_MODEL_GATES`](crate::MAX_MODEL_GATES).
        max_gates: usize,
    },
}

impl fmt::Display for ValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ValidationError::EmptyDataset => {
                write!(f, "dataset is empty: at least one sample is required")
            }
            ValidationError::NoFeatures => write!(
                f,
                "samples have no features: every sample needs at least one feature"
            ),
            ValidationError::RaggedRows {
                sample,
                expected,
                got,
            } => write!(
                f,
                "ragged feature rows: sample {sample} has width {got}, expected {expected} (the first row's width)"
            ),
            ValidationError::LabelCountMismatch { rows, labels } => write!(
                f,
                "label count mismatch: {rows} feature row(s) but {labels} label(s)"
            ),
            ValidationError::NonFiniteFeature { sample, index } => write!(
                f,
                "rows[{sample}][{index}] is not a finite number; every feature must be a finite \
                 number"
            ),
            ValidationError::NonFiniteLabel { sample } => write!(
                f,
                "labels[{sample}] is not a finite number; every label must be a finite number"
            ),
            ValidationError::InvalidTestFraction { fraction } => write!(
                f,
                "test_fraction must lie in the open interval (0.0, 1.0), got {fraction}"
            ),
            ValidationError::FeatureCountMismatch { expected, got } => write!(
                f,
                "feature-range count mismatch: dataset has {expected} feature(s), got {got} range(s)"
            ),
            ValidationError::ModelDatasetFeatureMismatch { expected, got } => write!(
                f,
                "feature count mismatch: model expects {expected} feature(s) per sample, got {got}"
            ),
            ValidationError::NoQubits => {
                write!(f, "model has no qubits: at least one qubit is required")
            }
            ValidationError::EmptyModel => {
                write!(f, "model has no layers: at least one layer is required")
            }
            ValidationError::NoTrainableParams => write!(
                f,
                "model has no trainable parameters: add at least one ansatz layer"
            ),
            ValidationError::ModelTooLarge {
                layer,
                reason: SizeLimit::Overflow,
            } => write!(
                f,
                "layer {layer} needs more gates than fit in a usize (reduce reps, qubits or features)"
            ),
            ValidationError::ModelTooLarge {
                layer,
                reason: SizeLimit::Budget { gates, max_gates },
            } => write!(
                f,
                "layer {layer} takes the model to {gates} gates, past the limit of {max_gates} (reduce reps, qubits or features)"
            ),
            ValidationError::TooManyQubits {
                num_qubits,
                max_qubits,
            } => write!(
                f,
                "model has {num_qubits} qubits, past the limit of {max_qubits}"
            ),
            ValidationError::NotEnoughQubits { needed, active } => write!(
                f,
                "layer needs {needed} active qubit(s) but only {active} are available"
            ),
            ValidationError::MissingReadout => write!(
                f,
                "model has no readout: attach one with QuantumModel::readout before compiling"
            ),
            ValidationError::ObservableQubitOutOfRange {
                position,
                num_active,
            } => write!(
                f,
                "readout observable references logical qubit {position}, but only {num_active} qubit(s) are active"
            ),
            ValidationError::PoolNeedsTwoQubits { active } => write!(
                f,
                "pooling layer needs at least 2 active qubit(s) but only {active} are available"
            ),
            ValidationError::ConvNeedsQubits {
                pairing,
                needed,
                active,
            } => write!(
                f,
                "convolution layer with pairing \"{}\" needs at least {needed} active qubit(s) but only {active} are available",
                pairing.python_name()
            ),
            ValidationError::StronglyEntanglingRangesLength { reps, got } => write!(
                f,
                "strongly entangling ranges has {got} value(s), but reps is {reps}: give one range per layer"
            ),
            ValidationError::StronglyEntanglingRangeOutOfBounds {
                layer,
                range,
                active,
            } => write!(
                f,
                "strongly entangling range {range} of layer {layer} is out of bounds: with {active} active qubit(s) every range must lie in 1..={}",
                active.saturating_sub(1)
            ),
            ValidationError::AmplitudeEncoderNotFirst => write!(
                f,
                "amplitude encoder must be the first layer: it prepares a state from |0…0⟩, not a composable transformation"
            ),
            ValidationError::TooManyFeatures { max, got } => write!(
                f,
                "too many features for amplitude encoding: {got} feature(s) exceed the {max} amplitude(s) the active qubits can hold"
            ),
            ValidationError::DuplicatePauliPosition { position } => write!(
                f,
                "Pauli string has more than one factor on position {position}"
            ),
            ValidationError::ObservableHasIncompatibleBases {
                position,
                first,
                second,
            } => write!(
                f,
                "observable mixes measurement bases on qubit {position}: one term requires {first:?} and another requires {second:?}; every observable must resolve to a single Pauli per qubit"
            ),
            ValidationError::ReadoutNeedsMultipleBasisGroups { groups } => write!(
                f,
                "readout needs {groups} distinct measurement bases (e.g. Z on one class and X on another for the same qubit): multi-circuit base grouping is not implemented yet (design doc §7.2), so this is rejected rather than silently mismeasured"
            ),
            ValidationError::NonFiniteCoefficient { term_index } => write!(
                f,
                "non-finite coefficient in observable term {term_index}"
            ),
            ValidationError::LabelDomain {
                loss,
                expected,
                found_sample,
            } => write!(
                f,
                "label domain violation for {loss:?}: sample {found_sample} is outside the expected domain {expected}"
            ),
            ValidationError::DecisionObservableMismatch {
                decision,
                num_observables,
            } => write!(
                f,
                "decision {decision:?} is incompatible with {num_observables} observable(s)"
            ),
            ValidationError::DecisionNotSupportedByLoss { decision, loss } => write!(
                f,
                "decision {decision:?} cannot be paired with loss {loss:?}: Argmax requires CategoricalCrossEntropy and every scalar loss requires a non-Argmax decision"
            ),
            ValidationError::LabelClassOutOfRange {
                sample,
                label,
                num_classes,
            } => write!(
                f,
                "label class out of range: sample {sample} names class {label} but only {num_classes} class(es) are available"
            ),
            ValidationError::SubsetIndexOutOfRange {
                index,
                num_circuits,
            } => write!(
                f,
                "subset index {index} is out of range: only {num_circuits} circuit(s) are available"
            ),
            ValidationError::Template(e) => write!(f, "template compilation failed: {e}"),
            ValidationError::ParamCountMismatch { expected, got } => write!(
                f,
                "params has {got} values, but the model has {expected} trainable parameters"
            ),
            ValidationError::NonFiniteParam { index, value } => write!(
                f,
                "params[{index}] is {value}; every parameter must be a finite number"
            ),
            ValidationError::TrainableLayerInFeatureMap { layer } => write!(
                f,
                "layer {layer} of the feature map has trainable parameters; a quantum kernel's \
                 feature map takes encoders only"
            ),
        }
    }
}

impl std::error::Error for ValidationError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            ValidationError::Template(e) => Some(e),
            _ => None,
        }
    }
}

impl From<QmlError> for ValidationError {
    fn from(e: QmlError) -> Self {
        ValidationError::Template(e)
    }
}

/// Errors raised while emitting or binding a circuit template at runtime.
///
/// Distinct from [`ValidationError`]: those are precondition violations caught
/// during construction/compilation, whereas these arise while turning a
/// compiled model plus a sample `x` into a [`ParameterizedCircuit`] or a
/// [`ConcreteCircuit`]. Every `try_push` and `assign_parameters` call inside an
/// `emit`/`template_for`/`bind` propagates its [`CircuitError`] here via `?`
/// and the [`From`] impl below, so an internal bookkeeping bug surfaces as a
/// typed error rather than a `panic!` crossing the FFI boundary.
///
/// [`ParameterizedCircuit`]: polypus_circuit::ParameterizedCircuit
/// [`ConcreteCircuit`]: polypus_circuit::ConcreteCircuit
#[derive(Debug, Clone, PartialEq)]
pub enum QmlError {
    /// A circuit operation failed (out-of-range qubit, non-finite angle, wrong
    /// number of bound parameters, …). Wraps the underlying [`CircuitError`].
    Circuit(CircuitError),
    /// A sample passed to
    /// [`template_for`](crate::CompiledModel::template_for) or
    /// [`bind`](crate::CompiledModel::bind) has a feature count different from
    /// the one the model was compiled for.
    FeatureCountMismatch {
        /// The feature count the model was compiled with.
        expected: usize,
        /// The length of the supplied sample.
        got: usize,
    },
    /// A counts map handed to the expectation estimator has keys whose width
    /// does not match, or a Pauli string references a position wider than the
    /// keys carry (see `expectation_from_counts`).
    CountsWidthMismatch {
        /// The expected bitstring width.
        expected: usize,
        /// The width actually found (an offending key's width, or the key
        /// width against which an out-of-range position was checked).
        got: usize,
    },
    /// A sample handed to the [`AmplitudeEncoder`](crate::AmplitudeEncoder) has
    /// zero L2 norm (every feature is zero), so there is no normalized state to
    /// prepare. Never "fixed" silently — a zero sample is a data error the
    /// caller must resolve (design doc §6.2).
    ///
    /// This is a unit variant: `emit` sees only the sample it is handed, not
    /// its index in the dataset, so it cannot report a `sample` position
    /// without widening the `LayerOps::emit` signature for this
    /// single case.
    ZeroNormSample,
    /// A feature handed to the [`BasisEncoder`](crate::BasisEncoder) is neither
    /// `0.0` nor `1.0`, so it names no computational basis state. Never rounded
    /// or thresholded silently — a non-binary feature is a data error the caller
    /// must resolve (design doc §6.7).
    ///
    /// Unlike [`ZeroNormSample`](Self::ZeroNormSample) — which is about the
    /// whole sample's norm and so has no position to report — this variant does
    /// carry one: `emit` walks the features one at a time, so it knows exactly
    /// which failed. The index is within the sample, not within the dataset
    /// (`emit` never sees the sample's own position).
    NonBinaryFeature {
        /// Index of the offending feature within the sample.
        feature: usize,
        /// The rejected value.
        got: f64,
    },
    /// The counts map handed to the expectation estimator is empty (or records
    /// zero total shots): there is nothing to estimate an expectation from.
    EmptyCounts,
    /// A slice of counts maps handed to
    /// [`fitness_from_counts`](crate::QmlProblem::fitness_from_counts) has a
    /// length different from the number of training circuits.
    ///
    /// Also a circuit's reading of the wrong width for the exact readers that
    /// take expectations instead of maps (issue #645), such as
    /// [`fitness_from_expectations`](crate::QmlProblem::fitness_from_expectations):
    /// `expected` is then the width (or, for one too short, the entries it
    /// must have at least) and `got` the reading's. The message still speaks
    /// of counts maps.
    CountsLengthMismatch {
        /// The number of circuits (and hence counts maps) expected.
        expected: usize,
        /// The number of counts maps supplied.
        got: usize,
    },
    /// One per-sample entry of the base class expectations handed to the
    /// categorical gradient helper carries a number of class expectations
    /// different from the readout's observable count. The public
    /// [`gradient_from_counts`](crate::QmlProblem::gradient_from_counts)
    /// computes those expectations itself, so this only guards the helper.
    ///
    /// Distinct from [`CountsLengthMismatch`](Self::CountsLengthMismatch),
    /// which is about the *outer* length — how many samples the slice holds.
    /// This one is about the *inner* width of a single sample's
    /// class-expectation vector, which the categorical chain rule zips against
    /// the per-class shifted expectations: a wrong width there would silently
    /// truncate (or over-extend) the sum instead of failing, yielding a
    /// plausible but wrong gradient.
    ///
    /// Reported for the first offending sample, deterministically — the same
    /// convention as [`ValidationError::RaggedRows`].
    ClassCountMismatch {
        /// Index of the first offending sample.
        sample: usize,
        /// The number of classes expected (the readout's observable count).
        expected: usize,
        /// The length of the offending sample's expectation vector.
        got: usize,
    },
    /// `Loss::evaluate` or
    /// `Loss::gradient` was reached with
    /// `Loss::CategoricalCrossEntropy`, which has no scalar form: it scores a
    /// whole per-class expectation vector, not a single `⟨O₀⟩`, and is served
    /// instead by the free `categorical_cross_entropy`/
    /// `categorical_cross_entropy_gradient` functions. `QmlProblem` always
    /// routes the categorical loss to those *before* reaching the scalar
    /// methods (see `fitness_from_counts`/`gradient_from_counts`), so this should
    /// never actually surface — it is typed rather than assumed away with
    /// `unreachable!`, so an internal dispatch bug becomes a typed error
    /// instead of a panic crossing the FFI boundary.
    CategoricalLossHasNoScalarForm,
    /// The model has no exact gradient of the kind asked for. Either no exact
    /// gradient differentiates it — an instruction whose angles no gradient
    /// takes (the call of a declared gate), an expression angle, a gate other
    /// than a Pauli rotation that reads the sample, or an instruction of a kind
    /// the gradient does not know — or only adjoint differentiation (exact
    /// mode) does, and the parameter shift (the gradient with shots, and exact
    /// mode's fallback when two statevectors do not fit the memory budget) was
    /// asked for: the controlled rotations, the phase gates and the `u` family
    /// have no two-term shift rule. Raised by the gradient methods of
    /// [`QmlProblem`](crate::QmlProblem) (and
    /// [`num_gradient_circuits`](crate::QmlProblem::num_gradient_circuits), so a
    /// caller can check up front) and of the
    /// [`ExpectationJacobian`](crate::ExpectationJacobian); gradient-free
    /// training is unaffected.
    NoExactGradient {
        /// Which instruction (position and gate), and why.
        reason: String,
    },
    /// The Jacobian with respect to the inputs was asked of a model with an
    /// encoder whose angles have no derivative in the sample: amplitude
    /// encoding (a normalized, non-linear state preparation) or basis encoding
    /// (binary features that select gates). Raised by
    /// [`CompiledModel::jacobian`](crate::CompiledModel::jacobian) for
    /// [`JacobianWrt::Inputs`](crate::JacobianWrt::Inputs) and
    /// [`Both`](crate::JacobianWrt::Both); the Jacobian with respect to the
    /// parameters takes any model.
    NoInputGradient {
        /// The encoder: `"amplitude"` or `"basis"`.
        encoder: &'static str,
    },
    /// A [`FidelityKernel`](crate::FidelityKernel) over `rows × columns`
    /// samples has more entries (or pairs) than fit in memory's address space,
    /// or its matrix could not be allocated: a typed error, never an overflow
    /// or a panic.
    KernelTooLarge {
        /// The samples of `x1`.
        rows: usize,
        /// The samples of `x2` (`rows` again for a symmetric kernel).
        columns: usize,
    },
    /// [`FidelityKernel::from_states`](crate::FidelityKernel::from_states) was
    /// given rows and columns encoded by feature maps of different widths,
    /// whose states have no inner product.
    StateWidthMismatch {
        /// The rows' qubits.
        rows: usize,
        /// The columns' qubits.
        columns: usize,
    },
}

impl fmt::Display for QmlError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            QmlError::Circuit(e) => write!(f, "circuit error: {e}"),
            QmlError::FeatureCountMismatch { expected, got } => write!(
                f,
                "feature count mismatch: model expects {expected} feature(s) per sample, got {got}"
            ),
            QmlError::CountsWidthMismatch { expected, got } => write!(
                f,
                "counts width mismatch: expected bitstrings of width {expected}, got {got}"
            ),
            QmlError::ZeroNormSample => write!(
                f,
                "amplitude encoding requires a non-zero sample: the L2 norm is zero, so there is no state to prepare"
            ),
            QmlError::NonBinaryFeature { feature, got } => write!(
                f,
                "basis encoding requires every feature to be exactly 0.0 or 1.0: feature {feature} is {got}"
            ),
            QmlError::EmptyCounts => {
                write!(
                    f,
                    "counts map is empty: nothing to estimate an expectation from"
                )
            }
            QmlError::CountsLengthMismatch { expected, got } => write!(
                f,
                "counts length mismatch: expected {expected} counts map(s), got {got}"
            ),
            QmlError::ClassCountMismatch {
                sample,
                expected,
                got,
            } => write!(
                f,
                "class count mismatch: sample {sample} carries {got} class expectation(s), expected {expected} (one per readout observable)"
            ),
            QmlError::CategoricalLossHasNoScalarForm => write!(
                f,
                "internal error: CategoricalCrossEntropy has no scalar evaluate/gradient form; \
                 QmlProblem should always route it through the categorical path instead"
            ),
            QmlError::NoExactGradient { reason } => {
                write!(f, "no exact gradient for this model: {reason}")
            }
            QmlError::NoInputGradient { encoder } => write!(
                f,
                "no Jacobian with respect to the inputs for this model: its {encoder} encoder \
                 has no derivative in the sample; differentiate with respect to the parameters \
                 only, or encode with angle or IQP encoders"
            ),
            QmlError::KernelTooLarge { rows, columns } => write!(
                f,
                "a {rows} x {columns} kernel matrix is too large to compute: its entries do not \
                 fit in memory"
            ),
            QmlError::StateWidthMismatch { rows, columns } => write!(
                f,
                "the rows are {rows}-qubit states and the columns {columns}-qubit ones; a kernel \
                 pairs states of one width"
            ),
        }
    }
}

impl std::error::Error for QmlError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            QmlError::Circuit(e) => Some(e),
            _ => None,
        }
    }
}

impl From<CircuitError> for QmlError {
    fn from(e: CircuitError) -> Self {
        QmlError::Circuit(e)
    }
}

/// The first instruction of a model that only adjoint differentiation (exact
/// mode) differentiates, kept so that each way of asking the parameter shift
/// for its gradient says why it cannot, in one wording.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct AdjointOnlyGate {
    /// Its position in the template.
    pub(crate) position: usize,
    /// Its `Debug` rendering, which names the gate.
    pub(crate) gate: String,
}

impl AdjointOnlyGate {
    /// The parameter shift was asked for: the gradient with shots, or the
    /// shifted circuits themselves.
    pub(crate) fn shift_error(&self) -> QmlError {
        let AdjointOnlyGate { position, gate } = self;
        QmlError::NoExactGradient {
            reason: format!(
                "instruction {position} ({gate}) is a gate the parameter shift has no rule for, \
                 so this model has neither a gradient with shots nor shifted circuits; only the \
                 exact gradient (exact=True in Model.fit and qml.jacobian, by adjoint \
                 differentiation) differentiates it. Train it in exact mode, or with a \
                 gradient-free optimizer"
            ),
        }
    }

    /// Exact mode was asked for, but the adjoint's two statevectors of
    /// `num_qubits` qubits do not fit the memory budget, and the parameter
    /// shift it otherwise falls back to cannot stand in for it.
    pub(crate) fn memory_error(&self, num_qubits: usize) -> QmlError {
        let AdjointOnlyGate { position, gate } = self;
        let qubits = if num_qubits == 1 { "qubit" } else { "qubits" };
        QmlError::NoExactGradient {
            reason: format!(
                "the exact gradient of this model needs adjoint differentiation, which holds \
                 two statevectors of {num_qubits} {qubits} at once, and the memory budget holds \
                 only one; exact mode falls back to the parameter shift then, which has no rule \
                 for instruction {position} ({gate}). Use fewer qubits, raise the memory \
                 budget, or train with a gradient-free optimizer"
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn display_includes_offending_values() {
        let err = ValidationError::RaggedRows {
            sample: 2,
            expected: 3,
            got: 4,
        };
        let s = err.to_string();
        assert!(s.contains('2'));
        assert!(s.contains('3'));
        assert!(s.contains('4'));
    }

    #[test]
    fn invalid_test_fraction_displays_fraction() {
        let err = ValidationError::InvalidTestFraction { fraction: 1.5 };
        assert!(err.to_string().contains("1.5"));
    }

    #[test]
    fn error_trait_is_implemented() {
        fn assert_error<E: std::error::Error>(_: &E) {}
        assert_error(&ValidationError::EmptyDataset);
        assert_error(&QmlError::FeatureCountMismatch {
            expected: 2,
            got: 1,
        });
    }

    #[test]
    fn no_features_names_the_missing_feature() {
        let s = ValidationError::NoFeatures.to_string();
        assert!(s.contains("no features"), "{s}");
        assert!(s.contains("at least one feature"), "{s}");
    }

    #[test]
    fn new_validation_variants_display_their_values() {
        assert!(ValidationError::NoQubits.to_string().contains("qubit"));
        assert!(ValidationError::EmptyModel.to_string().contains("layer"));
        assert!(ValidationError::NoTrainableParams
            .to_string()
            .contains("trainable"));
        let s = ValidationError::NotEnoughQubits {
            needed: 4,
            active: 3,
        }
        .to_string();
        assert!(s.contains('4'));
        assert!(s.contains('3'));
    }

    #[test]
    fn trained_model_variants_display_their_values() {
        let s = ValidationError::ParamCountMismatch {
            expected: 4,
            got: 3,
        }
        .to_string();
        assert!(s.contains("params has 3 values"), "{s}");
        assert!(s.contains("4 trainable parameters"), "{s}");
        let s = ValidationError::NonFiniteParam {
            index: 2,
            value: f64::NAN,
        }
        .to_string();
        assert!(s.contains("params[2] is NaN"), "{s}");
    }

    #[test]
    fn non_finite_data_name_the_value_as_an_argument_of_from_rows() {
        // Named as `NonFiniteParam` names `params[i]`, through the arguments of
        // `Dataset::from_rows(rows, labels)`; the variants hold no value, so
        // the message gives none (#695).
        assert_eq!(
            ValidationError::NonFiniteFeature {
                sample: 1,
                index: 0
            }
            .to_string(),
            "rows[1][0] is not a finite number; every feature must be a finite number"
        );
        assert_eq!(
            ValidationError::NonFiniteLabel { sample: 1 }.to_string(),
            "labels[1] is not a finite number; every label must be a finite number"
        );
    }

    #[test]
    fn qml_error_feature_count_mismatch_displays_values() {
        let s = QmlError::FeatureCountMismatch {
            expected: 5,
            got: 2,
        }
        .to_string();
        assert!(s.contains('5'));
        assert!(s.contains('2'));
    }

    #[test]
    fn phase3_validation_variants_display_their_values() {
        assert!(ValidationError::MissingReadout
            .to_string()
            .contains("readout"));
        let s = ValidationError::ObservableQubitOutOfRange {
            position: 3,
            num_active: 2,
        }
        .to_string();
        assert!(s.contains('3') && s.contains('2'));
        assert!(ValidationError::DuplicatePauliPosition { position: 5 }
            .to_string()
            .contains('5'));
        let s = ValidationError::ObservableHasIncompatibleBases {
            position: 1,
            first: Pauli::Z,
            second: Pauli::X,
        }
        .to_string();
        assert!(s.contains('1') && s.contains('Z') && s.contains('X'));
        let s = ValidationError::ReadoutNeedsMultipleBasisGroups { groups: 2 }.to_string();
        assert!(s.contains('2'));
        assert!(ValidationError::NonFiniteCoefficient { term_index: 4 }
            .to_string()
            .contains('4'));
        let s = ValidationError::LabelDomain {
            loss: Loss::Hinge,
            expected: "{-1.0, 1.0}",
            found_sample: 2,
        }
        .to_string();
        assert!(s.contains("Hinge") && s.contains('2'));
        assert!(ValidationError::DecisionNotSupportedByLoss {
            decision: Decision::Argmax,
            loss: Loss::Hinge,
        }
        .to_string()
        .contains("Argmax"));
    }

    #[test]
    fn categorical_validation_variants_display_their_values() {
        // DecisionNotSupportedByLoss now carries both the decision and the loss.
        let s = ValidationError::DecisionNotSupportedByLoss {
            decision: Decision::Argmax,
            loss: Loss::SquaredError,
        }
        .to_string();
        assert!(s.contains("Argmax") && s.contains("SquaredError"));
        // LabelClassOutOfRange reports the sample, the label and the class count.
        let s = ValidationError::LabelClassOutOfRange {
            sample: 4,
            label: 3.0,
            num_classes: 3,
        }
        .to_string();
        assert!(s.contains('4') && s.contains('3'));
    }

    #[test]
    fn size_limits_display_their_values_and_differ() {
        let overflow = ValidationError::ModelTooLarge {
            layer: 3,
            reason: SizeLimit::Overflow,
        }
        .to_string();
        assert!(
            overflow.contains("layer 3") && overflow.contains("usize"),
            "{overflow}"
        );
        let budget = ValidationError::ModelTooLarge {
            layer: 2,
            reason: SizeLimit::Budget {
                gates: 4_000_007,
                max_gates: 4_000_000,
            },
        }
        .to_string();
        assert!(
            budget.contains("layer 2")
                && budget.contains("4000007")
                && budget.contains("4000000")
                && !budget.contains("usize"),
            "{budget}"
        );
        // The hint fits an encoder too, which has no `reps`.
        for message in [&overflow, &budget] {
            assert!(message.contains("features"), "{message}");
        }
        let qubits = ValidationError::TooManyQubits {
            num_qubits: 1_000_001,
            max_qubits: 1_000_000,
        }
        .to_string();
        assert!(
            qubits.contains("1000001") && qubits.contains("1000000") && qubits.contains("qubits"),
            "{qubits}"
        );
        assert!(!qubits.contains("gates"), "{qubits}");
    }

    #[test]
    fn pool_needs_two_qubits_displays_its_value() {
        assert!(ValidationError::PoolNeedsTwoQubits { active: 1 }
            .to_string()
            .contains('1'));
    }

    #[test]
    fn conv_needs_qubits_names_the_layer_and_the_pairing() {
        let s = ValidationError::ConvNeedsQubits {
            pairing: Pairing::OddPairs,
            needed: 3,
            active: 2,
        }
        .to_string();
        assert!(s.contains("convolution"), "{s}");
        assert!(s.contains("\"odd_pairs\""), "{s}");
        assert!(s.contains("at least 3 active"), "{s}");
        assert!(s.contains("only 2 are"), "{s}");
        // The Python spelling, never the Rust variant name.
        for (pairing, name) in [
            (Pairing::EvenPairs, "\"even_pairs\""),
            (Pairing::Alternating, "\"alternating\""),
        ] {
            let s = ValidationError::ConvNeedsQubits {
                pairing,
                needed: 2,
                active: 1,
            }
            .to_string();
            assert!(s.contains("convolution") && s.contains(name), "{s}");
        }
    }

    #[test]
    fn strongly_entangling_variants_display_their_values() {
        let s = ValidationError::StronglyEntanglingRangesLength { reps: 3, got: 2 }.to_string();
        assert!(s.contains("reps is 3") && s.contains("2 value(s)"), "{s}");
        let s = ValidationError::StronglyEntanglingRangeOutOfBounds {
            layer: 1,
            range: 4,
            active: 4,
        }
        .to_string();
        assert!(
            s.contains("range 4")
                && s.contains("layer 1")
                && s.contains("4 active")
                && s.contains("1..=3"),
            "{s}"
        );
    }

    #[test]
    fn phase6_variants_display_their_values() {
        assert!(ValidationError::AmplitudeEncoderNotFirst
            .to_string()
            .contains("first"));
        let s = ValidationError::TooManyFeatures { max: 4, got: 5 }.to_string();
        assert!(s.contains('4') && s.contains('5'));
        assert!(QmlError::ZeroNormSample.to_string().contains("norm"));
    }

    #[test]
    fn qml_counts_variants_display_their_values() {
        let s = QmlError::CountsWidthMismatch {
            expected: 3,
            got: 4,
        }
        .to_string();
        assert!(s.contains('3') && s.contains('4'));
        assert!(QmlError::EmptyCounts.to_string().contains("empty"));
        let s = QmlError::CountsLengthMismatch {
            expected: 8,
            got: 7,
        }
        .to_string();
        assert!(s.contains('8') && s.contains('7'));
        assert!(QmlError::CategoricalLossHasNoScalarForm
            .to_string()
            .contains("scalar"));
        let s = QmlError::NoExactGradient {
            reason: "instruction 3 (Crx) takes an angle".to_string(),
        }
        .to_string();
        assert!(s.contains("no exact gradient") && s.contains("instruction 3 (Crx)"));
    }

    #[test]
    fn class_count_mismatch_displays_sample_and_widths() {
        // All three halves must be in the message: the sample says *which*
        // expectation vector to fix, the widths say what was wrong with it.
        let s = QmlError::ClassCountMismatch {
            sample: 1,
            expected: 3,
            got: 2,
        }
        .to_string();
        assert!(s.contains('1'), "missing the sample index: {s}");
        assert!(s.contains('3'), "missing the expected class count: {s}");
        assert!(s.contains('2'), "missing the offending width: {s}");
        // Its wording must not read as the *outer* (per-sample) mismatch that
        // `CountsLengthMismatch` reports — the two are distinct failures.
        assert!(
            s != QmlError::CountsLengthMismatch {
                expected: 3,
                got: 2,
            }
            .to_string()
        );
    }

    #[test]
    fn model_dataset_feature_mismatch_displays_values_and_differs_from_feature_range() {
        // Both counts must be in the message: what the model expects, and what
        // the dataset actually provides.
        let s = ValidationError::ModelDatasetFeatureMismatch {
            expected: 2,
            got: 3,
        }
        .to_string();
        assert!(s.contains('2'), "missing the expected feature count: {s}");
        assert!(s.contains('3'), "missing the dataset feature count: {s}");
        // It must read as the dataset↔model mismatch, not the feature-*range*
        // mismatch `FeatureCountMismatch` reports for the same numbers — the two
        // are distinct failures with distinct wording.
        assert!(
            s != ValidationError::FeatureCountMismatch {
                expected: 2,
                got: 3,
            }
            .to_string(),
            "message must differ from FeatureCountMismatch: {s}"
        );
    }

    #[test]
    fn non_binary_feature_displays_its_index_and_value() {
        // Both halves must be in the message: the index says *which* feature to
        // fix, the value says what was wrong with it.
        let s = QmlError::NonBinaryFeature {
            feature: 2,
            got: 0.5,
        }
        .to_string();
        assert!(s.contains('2'), "missing the feature index: {s}");
        assert!(s.contains("0.5"), "missing the offending value: {s}");
        // A value outside [0, 1] is reported the same way, not special-cased.
        let s = QmlError::NonBinaryFeature {
            feature: 0,
            got: -1.5,
        }
        .to_string();
        assert!(s.contains("-1.5"), "missing the offending value: {s}");
    }

    #[test]
    fn qml_error_converts_into_validation_error_via_from() {
        // The `?` inside `QmlProblem::new` relies on this From to turn a
        // template failure into a construction error.
        let inner = QmlError::EmptyCounts;
        let err: ValidationError = inner.clone().into();
        assert_eq!(err, ValidationError::Template(inner.clone()));
        assert!(err.to_string().contains(&inner.to_string()));
        assert!(std::error::Error::source(&err).is_some());
    }

    #[test]
    fn qml_error_wraps_circuit_error_via_from() {
        let inner = CircuitError::QubitOutOfRange {
            qubit: 3,
            num_qubits: 2,
        };
        let err: QmlError = inner.clone().into();
        assert_eq!(err, QmlError::Circuit(inner.clone()));
        // Display forwards the inner message; `source` exposes the cause.
        assert!(err.to_string().contains(&inner.to_string()));
        assert!(std::error::Error::source(&err).is_some());
    }

    /// #561: what reaches the end user through `Model.fit` and `qml.jacobian`
    /// names the instruction (position and gate) and points at what does
    /// differentiate it (exact mode), or, when exact mode itself cannot, says
    /// why (the memory of two statevectors).
    #[test]
    fn adjoint_only_messages_name_the_gate_and_the_way_out() {
        let gate = AdjointOnlyGate {
            position: 7,
            gate: "Cp { q0: 0, q1: 1, theta: Param(2) }".to_string(),
        };
        let shift = gate.shift_error().to_string();
        for needle in [
            "no exact gradient",
            "instruction 7",
            "Cp {",
            "shots",
            "exact=True",
        ] {
            assert!(shift.contains(needle), "{needle:?} missing: {shift}");
        }
        let memory = gate.memory_error(26).to_string();
        for needle in [
            "no exact gradient",
            "instruction 7",
            "Cp {",
            "exact",
            "two statevectors of 26 qubits",
            "memory budget",
        ] {
            assert!(memory.contains(needle), "{needle:?} missing: {memory}");
        }
        // One qubit is singular.
        let one = gate.memory_error(1).to_string();
        assert!(one.contains("two statevectors of 1 qubit at once"), "{one}");
        // The shift's text holds for a fixed-angle gate too: it speaks of the
        // model, not of differentiating a trainable angle of the gate.
        assert!(
            shift.contains("is a gate the parameter shift has no rule for"),
            "{shift}"
        );
        // The text says "two": the adjoint's statevector count, which this
        // crate cannot name (`polypus-sim` is not a dependency of it).
        assert_eq!(polypus_sim::ADJOINT_STATEVECTORS, 2);
    }
}

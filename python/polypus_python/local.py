import threading
from collections import OrderedDict
from functools import lru_cache

from qiskit import ClassicalRegister, QuantumCircuit
from qiskit.circuit import CONTROL_FLOW_OP_NAMES
from qiskit.circuit.equivalence_library import SessionEquivalenceLibrary
from qiskit.result import marginal_distribution
from qiskit.transpiler import PassManager
from qiskit.transpiler.exceptions import TranspilerError
from qiskit.transpiler.passes import BasisTranslator, HighLevelSynthesis
from qiskit_aer import AerSimulator

from .infrastructure import Infraestructure


def _raise_if_out_of_memory(result, max_memory_mb):
    """Raise ``polypus.InsufficientMemoryError`` if Aer refused an experiment for
    lack of memory (issue #215).

    Aer validates each experiment against ``max_memory_mb`` (the Polypus memory
    budget, when the Rust side knows one) for the method it actually picked, and
    reports a refusal as an unsuccessful experiment whose ``status`` reads
    "Insufficient memory to run circuit ...". Surfacing it as the typed Polypus
    class keeps it catchable as ``polypus.PolypusError`` (contract C-1), instead
    of the generic ``QiskitError`` that ``get_counts`` would raise. Any other
    failure is left to ``get_counts``, unchanged.
    """
    for index, experiment in enumerate(result.results):
        status = str(getattr(experiment, "status", ""))
        if not experiment.success and "insufficient memory" in status.lower():
            # Imported here, not at module level: `polypus` (the extension)
            # imports this package at runtime, so a top-level import would be
            # circular.
            from polypus import InsufficientMemoryError

            if max_memory_mb is not None:
                where = (
                    f"the limit is the Polypus memory budget ({max_memory_mb} MiB, "
                    "POLYPUS_MEM_BUDGET when set, else the detected RAM / cgroup "
                    "memory limit minus a safety reserve), passed to Aer as "
                    "max_memory_mb"
                )
                hint = (
                    "Use fewer qubits or a less memory-hungry sim_method, or, if "
                    "more memory really is available, set POLYPUS_MEM_BUDGET "
                    "(e.g. POLYPUS_MEM_BUDGET=64G) to override the budget."
                )
            else:
                where = "the limit is Aer's default (the host's memory)"
                hint = "Use fewer qubits or a less memory-hungry sim_method."
            raise InsufficientMemoryError(
                f"not enough memory for circuit {index} on Aer: {status.strip()} "
                f"({where}). Refused before starting rather than be killed by the "
                f"out-of-memory killer. {hint}"
            )


def _has_measurement(qc):
    """Whether ``qc`` contains a ``measure`` anywhere, control-flow bodies
    included. Scanned from the end: measurements are terminal in the common
    case, so a measured circuit is usually recognised after a few steps."""
    for instruction in reversed(qc.data):
        operation = instruction.operation
        if operation.name == "measure":
            return True
        if any(_has_measurement(block) for block in getattr(operation, "blocks", ())):
            return True
    return False


@lru_cache(maxsize=1)
def _aer_basis():
    """The instruction names the default ``AerSimulator()``'s target supports.
    Built on first use, not at import: the extension imports this package at
    runtime. The *default* simulator, whatever ``sim_method`` or
    ``noise_model`` a run asks for. Either one narrows the simulator's target,
    not what Aer runs: a ``noise_model`` cuts it to ``cx``, ``id``, ``rz``,
    ``sx`` and the gates the model names (98 to 40 names for an error on
    ``cx`` alone), yet Aer still runs every gate of the default basis under
    it, noiseless unless the model names it, as it does for a circuit it
    receives unlowered. Lowering into that narrower basis would rewrite gates
    Aer runs as they are (``h`` into ``rz`` and ``sx``, moving where the noise
    falls); what a ``sim_method`` cannot hold stays Aer's own refusal."""
    return frozenset(AerSimulator().target.operation_names)


def _outside_basis(qc, supported):
    """Whether ``qc`` holds an instruction whose name is not in ``supported``, at
    any depth (control-flow bodies included). ``barrier`` is a directive every
    backend accepts. Judged on the names Qiskit parsed the circuit into
    (``rc3x`` is ``rcccx``, ``c3x`` and ``c4x`` are ``mcx``), not on Polypus's.
    Shared by the Aer path and the CUNQA one (``cunqa.py``).

    The names come from ``count_ops``, which Qiskit computes without building a
    ``CircuitInstruction`` per instruction; ``qc.data`` is walked only for the
    control-flow operations Qiskit declares (``CONTROL_FLOW_OP_NAMES``), to look
    into their bodies. One that is not in ``supported`` (for Aer, today ``box``)
    is outside the basis already by its name, before any body is looked at."""
    names = qc.count_ops()
    if any(name != "barrier" and name not in supported for name in names):
        return True
    if CONTROL_FLOW_OP_NAMES.isdisjoint(names):
        return False
    return any(
        _outside_basis(block, supported)
        for instruction in qc.data
        if instruction.operation.name in CONTROL_FLOW_OP_NAMES
        for block in instruction.operation.blocks
    )


def _lower_to_aer_basis(qc):
    """``qc`` when every instruction is in Aer's basis, else an equivalent copy
    rewritten into it.

    Aer does not unroll what is outside its basis (``ch``, ``rccx``, ``rcccx``,
    ``c3sx``, ``u0``, a ``gate`` declared in the OpenQASM source): it raises
    ``AerError: unknown instruction``. The circuit is lowered here, third
    lowering boundary of contract C-2, and never earlier, so the exported QASM
    stays the program the user wrote. A circuit already in the basis is handed
    over as it is, neither copied nor rewritten, so its counts do not move.
    """
    supported = _aer_basis()
    if not _outside_basis(qc, supported):
        return qc
    return _rewrite_into_aer_basis(qc, supported)


# Qiskit's ``SessionEquivalenceLibrary`` is one object for the whole process,
# and both lowering passes use it. Qiskit 2.0's ``BasisTranslator`` holds a
# mutable borrow of it for its whole run and calls back into Python meanwhile,
# so another thread's ``HighLevelSynthesis`` borrowing it panics with
# "Already mutably borrowed" (issue #468). Every Polypus use of the library
# (here and in ``cunqa.py``) takes this lock. The passes hold the GIL for
# nearly their whole run, so lowerings already ran one after another.
_SESSION_EQUIVALENCE_LOCK = threading.Lock()


def _rewrite_into_aer_basis(qc, supported):
    """Synthesis and basis translation into ``supported``, nothing else: the
    translation stage of ``transpile(qc, AerSimulator(), optimization_level=0)``,
    which gives the same circuit, without its layout stage. That stage was a
    fixed cost on every lowered call, larger than the rewriting itself, and it
    caps the width at the target's qubit count (derived from the host memory),
    so it rejected wide circuits Aer runs, Clifford ones on the stabilizer
    method among them. The names are Aer's own, not only Qiskit's standard
    gates: ``mcx`` (Qiskit's ``c3x``/``c4x``) stays ``mcx``. A fresh pass
    manager per call, run under ``_SESSION_EQUIVALENCE_LOCK``: the pass managers
    share the session equivalence library. Returns a new circuit: the caller's
    is never modified.

    A control-flow operation outside ``supported`` (today ``box``), at any
    depth, cannot be rewritten: it is refused first, with the
    ``TranspilerError`` ``transpile`` raises for one at the top level. The
    basis translator's own error for it lists the circuit's operations and the
    whole basis in an order that changes from call to call (issue #307)."""
    unsupported = _control_flow_outside(qc, supported)
    if unsupported is not None:
        raise TranspilerError(
            f"The control-flow construct '{unsupported}' is not supported by the "
            "backend."
        )
    names = sorted(supported)
    passes = PassManager(
        [
            HighLevelSynthesis(
                equivalence_library=SessionEquivalenceLibrary, basis_gates=names
            ),
            BasisTranslator(SessionEquivalenceLibrary, names),
        ]
    )
    with _SESSION_EQUIVALENCE_LOCK:
        return passes.run(qc)


def _control_flow_outside(qc, supported):
    """The name of the first control-flow operation of ``qc`` that is not in
    ``supported``, looking into the bodies of those that are, or ``None``.
    ``count_ops`` order, deterministic for a given circuit."""
    names = qc.count_ops()
    for name in names:
        if name in CONTROL_FLOW_OP_NAMES and name not in supported:
            return name
    if CONTROL_FLOW_OP_NAMES.isdisjoint(names):
        return None
    for instruction in qc.data:
        if instruction.operation.name not in CONTROL_FLOW_OP_NAMES:
            continue
        for block in instruction.operation.blocks:
            found = _control_flow_outside(block, supported)
            if found is not None:
                return found
    return None


def _has_control_flow(qc):
    return not CONTROL_FLOW_OP_NAMES.isdisjoint(qc.count_ops())


def _failed_to_load(result):
    return not result.success and "Failed to load circuits" in str(result.status)


def _placeholder():
    """A one-qubit stand-in that keeps the other experiments at their index."""
    qc = QuantumCircuit(1, 1)
    qc.measure(0, 0)
    return qc


def _counts_by_index(run, qcs):
    """The raw counts of each circuit, run as one Aer batch.

    Aer 0.17 truncates the qubits no measured qubit depends on but keeps an
    ``if_else`` acting on one, and then fails to load the whole batch
    (``_Map_base::at``). Such a batch is run again in two passes: its terminal
    circuits truncated and its control-flow circuits untruncated, each pass
    with a stand-in at the other circuits' places. Aer seeds an experiment from
    the run seed and its index only, so every circuit keeps the seed it had,
    and every batch Aer could load gives the counts it always did."""
    result = run(qcs)
    flow = [_has_control_flow(qc) for qc in qcs]
    if not (_failed_to_load(result) and any(flow)):
        return [result.get_counts(i) for i in range(len(qcs))]
    counts = [None] * len(qcs)
    for is_flow, options in ((False, {}), (True, {"enable_truncation": False})):
        if is_flow not in flow:
            continue
        batch = [qc if f == is_flow else _placeholder() for qc, f in zip(qcs, flow)]
        result = run(batch, **options)
        for i, f in enumerate(flow):
            if f == is_flow:
                counts[i] = result.get_counts(i)
    return counts


class _LoweredQasmCache:
    """The lowered circuits of the last OpenQASM programs that needed lowering,
    keyed by their text. Least recently used first out, bounded both in entries
    and in total instructions; a circuit larger than the instruction bound is
    not kept. Thread-safe: a lock guards every access, never the lowering
    itself, so two threads missing the same text at once both lower it (to the
    same circuit) and the second store overwrites the first."""

    def __init__(self, max_entries=64, max_instructions=200_000):
        self._max_entries = max_entries
        self._max_instructions = max_instructions
        self._entries = OrderedDict()
        self._instructions = 0
        self._lock = threading.Lock()

    def __len__(self):
        with self._lock:
            return len(self._entries)

    def get(self, text):
        with self._lock:
            lowered = self._entries.get(text)
            if lowered is not None:
                self._entries.move_to_end(text)
            return lowered

    def put(self, text, lowered):
        size = len(lowered.data)
        if size > self._max_instructions:
            return
        with self._lock:
            previous = self._entries.pop(text, None)
            if previous is not None:
                self._instructions -= len(previous.data)
            self._entries[text] = lowered
            self._instructions += size
            while (
                len(self._entries) > self._max_entries
                or self._instructions > self._max_instructions
            ):
                _, evicted = self._entries.popitem(last=False)
                self._instructions -= len(evicted.data)

    def clear(self):
        with self._lock:
            self._entries.clear()
            self._instructions = 0


_LOWERED_QASM = _LoweredQasmCache()


def _for_aer(qc):
    """The circuit Aer runs for ``qc``: a ``QuantumCircuit`` or an OpenQASM 2.0
    string, lowered into Aer's basis when it needs it (``_lower_to_aer_basis``).

    Circuits built with the native Rust layer (``polypus.Circuit``) cross the
    FFI boundary as QASM text and are parsed here, at the last possible moment,
    because AerSimulator needs ``QuantumCircuit`` instances. Parsing builds the
    instructions anew, the definitions of declared gates included, and
    unrolling those definitions is most of the lowering's cost (it roughly
    doubles per qubit in MQT Bench's Grover files). So a text that needed
    lowering keeps its lowered circuit in ``_LOWERED_QASM``: running the same
    program again, or on several QPUs, neither parses nor lowers it again. The
    parse is deterministic, so the circuit kept is the one lowering the text
    afresh gives. It is shared between calls and never modified: only Aer reads
    it, and ``_with_full_readout`` copies before adding its register. A text
    already in the basis is not kept, so a loop of changing angles does not
    evict the programs that need lowering. A ``QuantumCircuit`` is mutable and
    is lowered on each call; Qiskit keeps the definitions it built on the
    caller's instructions, so lowering it again costs much less."""
    if not isinstance(qc, str):
        return _lower_to_aer_basis(qc)
    lowered = _LOWERED_QASM.get(qc)
    if lowered is not None:
        return lowered
    parsed = QuantumCircuit.from_qasm_str(qc)
    lowered = _lower_to_aer_basis(parsed)
    if lowered is not parsed:
        _LOWERED_QASM.put(qc, lowered)
    return lowered


class _SimulatorCache:
    """The ``AerSimulator`` each ``Local.run_qcs`` runs on, kept between calls
    (#430) for the last ``max_entries`` keys, least recently used dropped.

    Its key is what a simulator fixes when it is built: the class, read from
    this module at the call (a test that replaces ``AerSimulator`` gets its
    own), the method, the noise model and that model's ``basis_gates``. Aer
    keeps a reference to the noise model and reads its errors on every run,
    but computes its basis gates from the model's at construction, so a model
    whose basis gates changed since gets a new simulator. The model is compared
    by identity and kept alive by its entry, so its ``id`` cannot be reused by
    another while the entry lives. The per-call options
    (``max_parallel_experiments``, ``max_memory_mb``, the seed) are passed to
    ``run``, which applies them to that run only, so a cached simulator never
    carries one call's options into the next. Aer's ``run`` keeps no state of
    its own on the simulator, so two threads may run on one.

    A noise model whose basis gates cannot be read, or hold something that
    cannot be hashed, fails building the key with the error Aer raises when
    built with it, which reads them the same way. Thread-safe: a lock
    guards every access, never the construction, so two threads missing the
    same key at once both build a simulator and the second store wins."""

    def __init__(self, max_entries=4):
        self._max_entries = max_entries
        self._entries = OrderedDict()
        self._lock = threading.Lock()

    def __len__(self):
        with self._lock:
            return len(self._entries)

    def get(self, simulator_class, method, noise_model):
        """A simulator of ``simulator_class`` for ``method`` and
        ``noise_model``, built only when none is kept for them."""
        basis = () if noise_model is None else tuple(noise_model.basis_gates)
        key = (simulator_class, method, id(noise_model), basis)
        # Hashed before the lookup: from Python 3.14 a dict reports an
        # unhashable key as "cannot use 'tuple' as a dict key (unhashable
        # type: ...)", while `hash` raises "unhashable type: ...", as Aer does.
        hash(key)
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None:
                self._entries.move_to_end(key)
                return entry[1]
        simulator = simulator_class(method=method, noise_model=noise_model)
        with self._lock:
            # The model rides along so its `id` stays its own.
            self._entries[key] = (noise_model, simulator)
            self._entries.move_to_end(key)
            while len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)
        return simulator

    def clear(self):
        with self._lock:
            self._entries.clear()


_SIMULATORS = _SimulatorCache()


def _with_full_readout(qc):
    """Return the circuit Aer should run for ``qc`` and the classical bits to
    read its counts from (``None``: every bit, as Qiskit reports them).

    Contract C-3: a circuit with **no measurement instruction** is read out on
    the full quantum register, like the native backend does, whatever classical
    registers it declares. Aer returns no counts at all for such a circuit, so
    a copy measures every qubit into a register of its own, and only that
    register's bits make up the key: ``num_qubits`` wide, qubit 0 rightmost.
    ``measure_all`` is not used because it adds its register next to the
    declared ones, widening the key to ``num_qubits + num_clbits``. The
    caller's circuit is never modified.
    """
    if _has_measurement(qc):
        return qc, None
    taken = {creg.name for creg in qc.cregs}
    name = "meas"
    suffix = 0
    while name in taken:
        suffix += 1
        name = f"meas{suffix}"
    readout = ClassicalRegister(qc.num_qubits, name)
    measured = qc.copy()
    measured.add_register(readout)
    measured.measure(measured.qubits, readout)
    return measured, [measured.find_bit(bit).index for bit in readout]


def _c3_counts(raw, readout):
    """The contract C-3 counts of a run of the circuit ``_with_full_readout``
    returned, from its ``raw`` counts and ``readout`` bits.

    Qiskit and CUNQA separate the bits of each ``ClassicalRegister`` with a
    space when a circuit declares several; C-3 wants one flat bitstring. The
    characters are already in clbit order, so dropping the spaces is enough. A
    full read-out keeps only the bits of the register it added."""
    flat = {key.replace(" ", ""): n for key, n in raw.items()}
    if readout is None:
        return flat
    return dict(marginal_distribution(flat, readout))


class Local(Infraestructure):
    """Local AerSimulator backend.

    Note on parallelism: a single Python-level Aer call holds the GIL for its
    whole duration, so dispatching circuits one-by-one (or via Python threads)
    runs them sequentially.  Instead, all circuits are submitted in a *single*
    ``AerSimulator.run`` call, with the ``max_parallel_experiments`` the caller
    sends (0, all available threads, when it sends none): Aer's C++ engine then
    executes the experiments in parallel across CPU cores while releasing the
    GIL.  This is the only real parallelism available for local simulation;
    true QPU parallelism across processes is provided by the CUNQA distributed
    infrastructure. The simulator is reused across calls with the same method
    and noise model (``_SimulatorCache``).
    """

    def get_qpus(self, **kwargs) -> object:
        pass

    def run_qcs(self, **args) -> object:
        # Lowering comes first: the read-out register is added to the lowered
        # circuit, whose qubits and classical bits keep their order.
        prepared = [_with_full_readout(_for_aer(qc)) for qc in args["qcs"]]
        qcs = [qc for qc, _ in prepared]
        shots = args["shots"]
        sim_method = args.get("sim_method", "automatic")
        noise_model = args.get("noise_model", None)
        seed = args.get("seed", None)
        # How many experiments Aer may run in parallel. Aer's default of 0
        # ("auto") spawns one process per experiment and OOMs at high qubit
        # counts, so the caller (the Rust local backend) supplies a value sized to
        # a statevector memory budget; 0 is kept only as the fallback for a direct
        # caller that does not, preserving that path's historical behaviour. Aer
        # seeds each experiment deterministically, so this bound never changes the
        # counts — only peak memory and speed.
        max_parallel_experiments = args.get("max_parallel_experiments", 0)
        # Per-experiment memory limit (MiB) for Aer's own validation (issue #215),
        # sent by the Rust local backend only when it knows a real memory budget.
        # Passed through only when present: a direct caller without it keeps Aer's
        # default (the host's memory), and 0 would mean "no limit" to Aer.
        max_memory_mb = args.get("max_memory_mb", None)
        # Both limits are options of this run, not of the simulator, which
        # `_SIMULATORS` reuses across calls.
        run_options = {"max_parallel_experiments": max_parallel_experiments}
        if max_memory_mb is not None:
            run_options["max_memory_mb"] = max_memory_mb

        # Submit every circuit in one Aer call so the C++ engine can run the
        # experiments in parallel across cores (GIL released) instead of looping
        # one circuit at a time under the GIL. The class is read from this
        # module at each call, so a test that replaces it is honoured.
        sim = _SIMULATORS.get(AerSimulator, sim_method, noise_model)

        def run(batch, **options):
            options = {**run_options, **options}
            if seed is None:
                result = sim.run(batch, shots=shots, **options).result()
            else:
                # Aer's `seed_simulator` takes a signed 64-bit int (it rejects
                # values >= 2**63 with a confusing low-level TypeError). The
                # run's base seed is already below 2**63: Rust draws it there
                # and rejects a larger explicit one on Aer (contract C-7, #393).
                # The mask is for the seeds Rust derives for later calls of a
                # run (`stream_seed`), which span the full u64 range.
                result = sim.run(
                    batch,
                    shots=shots,
                    seed_simulator=seed & 0x7FFFFFFFFFFFFFFF,
                    **options,
                ).result()
            _raise_if_out_of_memory(result, max_memory_mb)
            return result

        counts = _counts_by_index(run, qcs)
        return [_c3_counts(raw, readout) for raw, (_, readout) in zip(counts, prepared)]

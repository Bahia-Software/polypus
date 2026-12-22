import copy
import inspect
import os
import sys
import threading
from functools import lru_cache

from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import get_standard_gate_name_mapping

# CUNQA is an optional, site-installed dependency (not on PyPI, so the root
# pyproject.toml declares no `cunqa` extra). Supported range: cunqa>=2.4,<4. The
# seal sends `qraise(cores_per_qpu=...)`, the name CUNQA introduced in 2.4.0 (2.3.0
# called it `cores` and has no `**kwargs`, so it rejects the new name); the
# signatures at 2.3.0, 2.4.0, 3.0.0 and 3.1.0 are pinned by
# tests/python/test_cunqa_contract.py. Prefer a normal import -- already installed or on
# PYTHONPATH. As an explicit escape hatch for a non-packaged site
# install, honour POLYPUS_CUNQA_PATH (a documented, deployment-specific location)
# instead of the previous unconditional `sys.path.append(os.getenv("HOME"))`,
# which was non-portable and appended `None` to sys.path when HOME was unset.
_cunqa_path = os.getenv("POLYPUS_CUNQA_PATH")
if _cunqa_path and _cunqa_path not in sys.path:
    sys.path.append(_cunqa_path)

from cunqa.qjob import gather  # noqa: E402  (must follow the path setup above)
from cunqa.qpu import get_QPUs, qdrop, qraise, run  # noqa: E402

try:
    # The instruction names CUNQA's QuantumCircuit converter accepts (CUNQA 3.x).
    from cunqa.circuit.ir import SUPPORTED_QISKIT_OPERATIONS  # noqa: E402
except ImportError:
    SUPPORTED_QISKIT_OPERATIONS = None

try:
    # The converter CUNQA's `run` applies to every circuit before sending it.
    from cunqa.circuit.ir import to_ir  # noqa: E402
except ImportError:
    to_ir = None

from . import cunqa_families  # noqa: E402
from .infrastructure import Infraestructure  # noqa: E402
from .local import (  # noqa: E402
    _SESSION_EQUIVALENCE_LOCK,
    _c3_counts,
    _outside_basis,
    _with_full_readout,
)


@lru_cache(maxsize=1)
def _queues_jobs():
    """Whether a vQPU takes a job while it runs another. CUNQA 3.0's vQPU
    server has one I/O thread that owns its ZeroMQ socket and queues jobs;
    2.4's shares the socket between its listening and computing threads
    without a lock, which is safe only with one job in flight. 3.0 also
    changed `qdrop(families=[])` to `qdrop(*families)`, which tells the two
    apart. Every 3.x is taken to queue jobs as 3.0.0 does; a `qdrop` whose
    signature cannot be read is taken for 2.4's, the safe case."""
    try:
        families = inspect.signature(qdrop).parameters.get("families")
    except (TypeError, ValueError):
        return False
    return families is not None and families.kind is inspect.Parameter.VAR_POSITIONAL


@lru_cache(maxsize=1)
def _cunqa_basis():
    """The instruction names CUNQA converts, and the gates among them that
    ``qiskit.transpile`` can target (its ``basis_gates`` takes standard gates
    only; ``unitary``, ``ccy``, ``if_else`` and CUNQA's own instructions are
    accepted as they are but are no lowering target)."""
    supported = frozenset(SUPPORTED_QISKIT_OPERATIONS)
    return supported, sorted(supported & set(get_standard_gate_name_mapping()))


def _lower_to_cunqa_basis(qc):
    """``qc`` when CUNQA converts every instruction in it, else an equivalent
    copy rewritten into the gates it converts.

    CUNQA's converter rejects what is not in ``SUPPORTED_QISKIT_OPERATIONS``
    (``ch``, ``u0``, ``rccx``, ``rcccx``, ``c3sx``, ``mcx`` -- Qiskit's name for
    ``c3x`` and ``c4x`` -- and a ``gate`` declared in the OpenQASM source) and,
    like Aer, does not unroll it. The circuit is lowered here, a lowering
    boundary of contract C-2 as in ``local.py``: rewrite only
    (``optimization_level=0``: no reordering or merging), only when needed (a circuit CUNQA
    converts is handed over as it is), never touching the exported QASM. With a
    CUNQA that does not publish the list, the circuit is forwarded unchanged.
    ``transpile`` uses Qiskit's session equivalence library, so it runs under
    the lock ``local.py`` takes for it (issue #468)."""
    if SUPPORTED_QISKIT_OPERATIONS is None:
        return qc
    supported, basis_gates = _cunqa_basis()
    if not _outside_basis(qc, supported):
        return qc
    with _SESSION_EQUIVALENCE_LOCK:
        return transpile(qc, basis_gates=basis_gates, optimization_level=0)


# Why the CUNQA path refuses a dynamic circuit (contract C-4, ADR 0011): the
# text of `CUNQA_REJECTS_DYNAMIC` in crates/polypus-infrastructure/src/cunqa.rs,
# which the entry points raise before `qraise`. This seal refuses one again for
# a circuit that reaches it without them (the circuits of a QML model).
_REJECTS_DYNAMIC = (
    'infrastructure="cunqa" does not run dynamic circuits (a mid-circuit '
    "measurement, a reset or a classically controlled gate) yet: CUNQA's dynamic "
    "executor drops conditions and resets without an error; see "
    "docs/adr/0011-dynamic-circuits.md"
)

# Qiskit's classical control flow; each makes a dynamic circuit.
_CONTROL_FLOW = ("if_else", "while_loop", "for_loop", "switch_case")


def _is_dynamic(qc):
    """Whether the Qiskit circuit ``qc`` is dynamic, as
    ``polypus_circuit::is_dynamic`` and ``dynamic_features`` in
    ``crates/polypus/src/bindings/compatibility.rs`` classify it: a ``reset``,
    classical control flow, a legacy ``c_if`` condition, or a gate on a qubit
    after its measurement (a ``barrier`` and a second ``measure`` are not)."""
    measured = set()
    for instruction in qc.data:
        operation = instruction.operation
        name = operation.name
        if name in _CONTROL_FLOW or name == "reset":
            return True
        if getattr(operation, "condition", None) is not None:
            return True
        qubits = {qc.find_bit(q).index for q in instruction.qubits}
        if name == "measure":
            measured |= qubits
        elif name != "barrier" and qubits & measured:
            return True
    return False


def _reject_dynamic(qc):
    if _is_dynamic(qc):
        # Imported here, not at module level: `polypus` (the extension)
        # imports this package at runtime, so a top-level import would be
        # circular.
        from polypus import CunqaError

        raise CunqaError(_REJECTS_DYNAMIC)


def _prepare(qc):
    """The circuit ``run_qcs`` sends for ``qc`` and the classical bits to read
    its counts from (``_with_full_readout``).

    Native polypus circuits arrive as OpenQASM 2.0 strings; CUNQA QPUs
    currently consume QuantumCircuit objects, so parse here, then lower what
    CUNQA's converter does not take.

    Contract C-3 reads a circuit without measurements out on the full quantum
    register. CUNQA's vQPUs return no counts for one (CUNQA 3.0.0 fails the job
    with "key 'counts' not found", #253), so the read-out is added here as on
    the local Aer path, after lowering.

    A dynamic circuit raises ``polypus.CunqaError`` (``_reject_dynamic``)."""
    if isinstance(qc, str):
        qc = QuantumCircuit.from_qasm_str(qc)
    _reject_dynamic(qc)
    return _with_full_readout(_lower_to_cunqa_basis(qc))


def _convert(qc):
    """Prepare ``qc`` as ``run_qcs`` does and convert it with CUNQA's own
    converter, as CUNQA's ``run`` does before sending it, raising what a run
    would raise. Nothing is sent and no QPU is needed
    (``polypus.backend_compatibility``). With a CUNQA that does not publish its
    converter, only the preparation is checked."""
    prepared, _ = _prepare(qc)
    if to_ir is not None:
        # CUNQA's converter adds registers to the body of an `if_else`, and
        # `prepared` may be the caller's circuit.
        to_ir(copy.deepcopy(prepared))


# The QPU handles of each live family, looked up once instead of once per wave
# (#437). Keyed by the family name, which `qraise` returns and both `run_qcs`
# (`family_id`) and `drop_qpus` (`family`) receive. Dropped on `qdrop` and when
# a wave fails, so a family raised again under the same name, or one whose
# handles went bad, is looked up afresh.
_QPUS = {}
# Reentrant: the SIGTERM handler (`cunqa_families`) forgets a family's handles
# on the main thread, which may be inside `_qpus_for` when the signal lands.
_QPUS_LOCK = threading.RLock()


def _qpus_for(family_id):
    with _QPUS_LOCK:
        qpus = _QPUS.get(family_id)
        if qpus is None:
            qpus = _QPUS[family_id] = get_QPUs(co_located=True, family=family_id)
        return qpus


def _forget(family_id):
    with _QPUS_LOCK:
        _QPUS.pop(family_id, None)


def _release(family):
    """The family's release on SIGTERM (`cunqa_families`)."""
    _forget(family)
    qdrop(family)


class Cunqa(Infraestructure):
    def get_qpus(self, **kwargs) -> object:
        n = kwargs["n"]
        t = kwargs["t"]
        n_nodes = kwargs["n_nodes"]
        family_name = kwargs["family_name"]
        # Cores per QPU is forwarded by the Rust CunqaBackend (`raise_qpus` sets
        # kwargs["cores_per_qpu"]) and goes to qraise under the same name, as
        # CUNQA >= 2.4 spells it (2.3.0's `cores` is unsupported). qraise has no
        # **kwargs, so a name it does not know raises TypeError.
        cores_per_qpu = kwargs.get("cores_per_qpu")

        qraise_kwargs = {
            "quantum_comm": False,
            "co_located": True,
            "n_nodes": n_nodes,
            "family": family_name,
        }
        if cores_per_qpu is not None:
            qraise_kwargs["cores_per_qpu"] = cores_per_qpu
        # The vQPU backend spec is deployment-specific: read it from
        # POLYPUS_CUNQA_BACKEND (a path to a CUNQA backend JSON) rather than a
        # hardcoded absolute path. Unset -> let CUNQA choose its own default.
        backend = os.getenv("POLYPUS_CUNQA_BACKEND")
        if backend:
            qraise_kwargs["backend"] = backend

        # Families left by processes of this host that died without releasing
        # them, and the release of this one on SIGTERM (#437), tracked from
        # before `qraise`, which waits for SLURM to start the job.
        cunqa_families.reap(qdrop)
        cunqa_families.register(
            family_name, lambda: _release(family_name), pending=True
        )
        try:
            family = qraise(n, t, **qraise_kwargs)
        except BaseException:
            cunqa_families.abandon(family_name, qdrop)
            raise
        cunqa_families.raised(family_name, family, lambda: _release(family))
        return family

    def drop_qpus(self, **kwargs) -> object:
        # Contract C-1: the Rust side (`drop_qpus` in
        # crates/polypus/src/infrastructure/cunqa.rs) passes the `family`
        # handle returned by `get_qpus`/`qraise`, not a SLURM job id. CUNQA's
        # `qdrop(*families)` accepts family names only (it explicitly does NOT
        # take a job id), so `family` is what must be forwarded here.
        family = kwargs["family"]
        _forget(family)
        # Not dropped twice when the SIGTERM handler released it already.
        cunqa_families.drop(family, qdrop)
        return None

    def run_qcs(self, **args) -> object:

        family_id = args["family_id"]
        prepared = [_prepare(qc) for qc in args["qcs"]]
        qcs = [qc for qc, _ in prepared]
        shots = args["shots"]

        # One seed per circuit, the one its QPU runs with, or absent when the
        # run is unseeded. The Rust side derives them (contract C-7, #635):
        # every call of a run has its own seed, and QPU `k` of a call runs
        # with the call's seed on QPU 0 and a SplitMix64 stream of it on the
        # others, already masked to the 63 bits Aer takes; this side forwards
        # them as they are.
        seeds = args.get("seeds", None)
        if seeds is not None and len(seeds) != len(qcs):
            raise ValueError(
                f"run_qcs got {len(seeds)} seed(s) for {len(qcs)} circuit(s) "
                "(contract C-1)"
            )

        # Where these circuits start among the family's QPUs: circuit `i` runs on
        # QPU `(qpu_offset + i) % len(qpus)`. The Rust side sends one call per
        # batch size when the shots split unevenly across the QPUs, and this
        # keeps every replica on its own QPU, with its QPU's seed (#370). A wave
        # of more circuits than QPUs (`circuits_per_qpu`, #437) queues the extra
        # ones behind the first on each QPU: a vQPU runs its jobs one at a time,
        # in the order it got them, and `gather` reads them in that order.
        qpu_offset = args.get("qpu_offset", 0)

        # Simulation method for the vQPUs' Aer backend. The Rust side always
        # sends it (`CunqaBackend::run_circuits` sets kwargs["sim_method"]),
        # and CUNQA consumes it as the per-job `run_config["method"]`, whose
        # own default is "automatic" (cunqa/qjob.py). Until this was forwarded
        # the caller's choice was silently DROPPED: every CUNQA run simulated
        # with "automatic" no matter what `polypus.train(sim_method=...)`
        # asked for, while the result metadata recorded the requested value.
        # Absent/empty keeps CUNQA's own default rather than guessing one.
        sim_method = args.get("sim_method") or None

        if cunqa_families.released(family_id):
            raise RuntimeError(
                f"CUNQA family {family_id!r} was released on SIGTERM; "
                "nothing more runs on it"
            )
        qpus = _qpus_for(family_id)

        # Asynchronously run the quantum circuits on the QPUs
        try:
            # Inside the `try`, so that an empty lookup is not kept.
            if not qpus:
                raise RuntimeError(f"CUNQA family {family_id!r} has no QPUs")
            # Where the vQPUs cannot queue jobs, one job per QPU is in flight:
            # the circuits are gathered len(qpus) at a time. Each keeps its QPU
            # and seed, so the counts are the same.
            step = len(qcs) if _queues_jobs() else len(qpus)

            # Shared per-job run configuration. `method` lands in CUNQA's
            # `run_config` verbatim (QJob merges **run_parameters over its
            # defaults), so the string must be one Aer understands, e.g.
            # "statevector" or "matrix_product_state".
            run_kwargs = {"shots": shots, "transpile": False}
            if sim_method is not None:
                run_kwargs["method"] = sim_method

            results = []
            for first in range(0, max(len(qcs), 1), max(step, 1)):
                qjobs = []
                for i in range(first, min(first + step, len(qcs))):
                    qc = qcs[i]
                    k = (qpu_offset + i) % len(qpus)
                    if seeds is not None:
                        # `seed` (not `seed_simulator`) is the kwarg CUNQA's own
                        # docs name (reference/api/run_configuration.html). Each
                        # QPU gets its own deterministic seed, so the QPUs do not
                        # reproduce each other's counts (contract C-7).
                        #
                        # Pinned against a fake CUNQA (tests/python/
                        # test_cunqa_run_flow.py). The opt-in
                        # tests/python/test_cunqa_real.py passed on CUNQA 3.0.0
                        # with the derived seeds of #635, which give QPUs k >= 1
                        # seeds near 2**63.
                        qjob = run(qc, qpus[k], seed=seeds[i], **run_kwargs)
                    else:
                        qjob = run(qc, qpus[k], **run_kwargs)
                    qjobs.append(qjob)

                results.extend(gather(qjobs))
            # CUNQA splits the key per classical register with spaces (and,
            # in 3.0.0, at the wrong positions: cut from the left in
            # declaration order, so `creg a[2]; creg b[3];` gives "00 010"
            # for "00010"); `_c3_counts` flattens it (#304).
            return [
                _c3_counts(result.counts, readout)
                for result, (_, readout) in zip(results, prepared)
            ]
        except BaseException:
            # Also on an interrupt: replies may be left unread on the handles.
            _forget(family_id)
            raise

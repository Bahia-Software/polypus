"""
The order in which ``polypus.qml.vjp`` refuses its arguments from the
``cotangent`` on (issue #615; contract C-11, every check before a backend
exists).

The Rust test ``native_qml_primitives_check_in_a_fixed_order`` pins the checks
before the ``cotangent``. It stops there because ``vjp`` reads the cotangent
through ``numpy.asarray``, and the Rust tests run on an interpreter with no
package installed. This test pins the rest: the ``cotangent``, the ``seed``'s
range, the ``seed`` on QMIO, the ``backend`` string and the ``seed`` against
Aer, then the backend.

The backend is the ``"subprocess"`` bridge with an empty ``command``, which
fails as soon as it is built. While it is selected, a check that ran after the
backend would raise that ``BackendError`` instead of its own message.
"""

import sys

import polypus
import pytest
from polypus import qml

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="the subprocess bridge is not built on Windows"
)

# The model of the Rust order tests: one qubit, two parameters, one observable.
MODEL = qml.Model(
    qml.Encoder(1).angle_encoder("ry"),
    qml.Ansatz(1).real_amplitudes(1),
    qml.Readout([[("z", 0)]]),
)
X = [[0.1], [0.2]]
PARAMS = [0.5] * MODEL.num_params

# The backend that fails when it is built.
UNBUILDABLE = dict(infrastructure="subprocess", options={"command": []})
BUILT = "the 'subprocess' backend's 'command' option is empty"

AER_SEED_RANGE = (
    "seed 9223372036854775808 is out of range for Qiskit Aer "
    '(backend="aer" or target=polypus.Aer()): Aer takes a seed from 0 to '
    "9223372036854775807 (below 2**63); only the native backend and registered "
    "backends take any 64-bit seed"
)

# Each check: the message the call is refused with, then the keyword arguments
# merged in so the next call fails at the next check.
CHECKS = [
    (
        "cotangent must have shape (rows, observables) = (2, 1), got (1, 1)",
        dict(cotangent=[[1.0], [1.0]]),
    ),
    (
        "seed must be at most 18446744073709551615, got 18446744073709551616",
        dict(seed=1, infrastructure="qmio", options=None),
    ),
    (
        "seed is not supported for the 'qmio' infrastructure (real quantum hardware)",
        dict(seed=2**63, infrastructure="local"),
    ),
    (
        'unknown local backend \'nope\'; expected "aer" or "polypus"',
        dict(backend="aer"),
    ),
    (AER_SEED_RANGE, dict(seed=3, backend=None, **UNBUILDABLE)),
]


def test_vjp_checks_the_cotangent_seed_and_backend_in_order_before_the_backend():
    kwargs = dict(cotangent=[[1.0]], seed=2**64, backend="nope", **UNBUILDABLE)
    got = []
    for _, fix in CHECKS:
        try:
            qml.vjp(MODEL, X, PARAMS, **kwargs)
        except Exception as error:
            got.append((type(error).__name__, str(error)))
        else:
            got.append(("no error", ""))
        kwargs.update(fix)
    assert got == [("ConfigurationError", message) for message, _ in CHECKS]
    with pytest.raises(polypus.BackendError) as error:
        qml.vjp(MODEL, X, PARAMS, **kwargs)
    assert str(error.value) == BUILT

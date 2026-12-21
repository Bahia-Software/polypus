"""The CUNQA families this process raised, released when it is told to stop
(issue #437).

SLURM sends SIGTERM before it kills a job (time limit, ``scancel``). Without a
handler the process dies at once and its families keep their QPUs until their
own walltime. While at least one family is alive, a SIGTERM handler is
installed in front of the disposition it found:

* the default one: the families are dropped, then the process terminates by
  the signal, as it would have;
* a Python handler: it is called first. If it raises (``sys.exit``, an
  exception that stops the run), the families are dropped before the
  exception goes on; if it returns, the process carries on and keeps them (a
  handler that only asks the program to stop at its next checkpoint).

A second SIGTERM while the families are being dropped is ignored. A disposition
that cannot be chained is left as it is: ``SIG_IGN``, a handler installed from
C, or any handler on a thread other than the main one (``signal.signal`` only
works there). A forked child forgets its parent's families: they are not its
own to drop.

Each live family also has a record, ``<family>.json`` (``family``, ``pid``,
``host``, ``pidns``, ``jobid``), in a private per-user directory:
``$XDG_RUNTIME_DIR/polypus-families`` or, without it,
``<tempdir>/polypus-families-<uid>``. A family is tracked from just before its
``qraise``, which waits for SLURM to start the job; while it waits, ``qdrop``
cannot find the family by name, so an interrupted ``qraise`` leaves the record
behind. So does a process killed without a chance to release (``SIGKILL``, a
node failure). The next CUNQA run on the same host, in the same PID
namespace, drops the families of records whose process is gone (`reap`).
``pidns`` is the inode of ``/proc/self/ns/pid`` (``null`` without ``/proc``):
a pid means nothing outside its namespace, and two jobs of a user can share a
node and the registry, each in a private one (Apptainer's ``--pid``).
``jobid`` (``SLURM_JOB_ID``) is for a person reading the record; `reap` does
not use it, which would take a call to ``squeue``.
"""

import json
import logging
import os
import signal
import socket
import stat
import tempfile
import threading
from pathlib import Path

_LOGGER = logging.getLogger(__name__)

# Contract C-9's charset: family names are run ids, used as file names here.
_NAME_CHARS = frozenset(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789._-"
)

# Reentrant: the handler runs on the main thread between bytecodes, possibly
# while that thread is inside one of the functions below.
_LOCK = threading.RLock()
_LIVE = {}  # family -> its release operation
_PENDING = set()  # live families whose qraise has not returned
_RELEASED = set()  # families the handler dropped
_RECORDS = {}  # family -> path of its record
_previous = None  # the disposition the handler replaced, while installed
_installed = False
_releasing = False  # the handler is dropping the families (main thread only)


def registry_dir():
    """The directory of the records, created if needed, or ``None`` (with a
    warning) when it cannot be used safely: it must be a real directory owned
    by this user and closed to everyone else, or another user could plant a
    record that makes `reap` drop a live family."""
    runtime = os.environ.get("XDG_RUNTIME_DIR")
    if runtime and os.path.isdir(runtime):
        path = Path(runtime) / "polypus-families"
    else:
        path = Path(tempfile.gettempdir()) / f"polypus-families-{os.getuid()}"
    try:
        path.mkdir(mode=0o700, exist_ok=True)
        info = os.lstat(path)
    except OSError as error:
        _LOGGER.warning("CUNQA family registry %s is unavailable: %s", path, error)
        return None
    if (
        not stat.S_ISDIR(info.st_mode)
        or info.st_uid != os.getuid()
        or info.st_mode & 0o077
    ):
        _LOGGER.warning(
            "not using the CUNQA family registry %s: it must be a directory "
            "owned by this user with mode 0700",
            path,
        )
        return None
    return path


def register(family, release, *, pending=False):
    """Track ``family`` until `drop`: install the handler with the first live
    family, and write its record. ``release()`` drops it. ``pending``: its
    ``qraise`` has not returned yet (see `raised` and `abandon`)."""
    with _LOCK:
        _LIVE[family] = release
        if pending:
            _PENDING.add(family)
        _RELEASED.discard(family)
        _install()
    _write_record(family)


def raised(family, handle, release):
    """``qraise`` of the pending ``family`` returned ``handle``, the name the
    family is dropped by from now on."""
    if handle == family:
        with _LOCK:
            _PENDING.discard(family)
            _LIVE[family] = release
        return
    register(handle, release)
    with _LOCK:
        _LIVE.pop(family, None)
        _PENDING.discard(family)
    _remove_record(family)


def abandon(family, qdrop):
    """``qraise`` of the pending ``family`` raised. Its job may be queued,
    where ``qdrop(family)`` does not reach it: the drop is tried, and the
    record is kept for `reap` once this process is gone."""
    with _LOCK:
        tried = family in _RELEASED
    if not tried:
        try:
            qdrop(family)
        except Exception as error:  # noqa: BLE001 - the qraise error goes on
            # INFO: the error may as well be one that never queued a job (bad
            # arguments, a submission SLURM refused), with nothing to drop.
            _LOGGER.info(
                "could not drop CUNQA family %s (it may never have been queued): %s",
                family,
                error,
            )
    with _LOCK:
        _LIVE.pop(family, None)
        _PENDING.discard(family)
        _RELEASED.discard(family)
        _RECORDS.pop(family, None)
        if not _LIVE:
            _uninstall()


def live():
    """The families this process raised and has not dropped, in order."""
    with _LOCK:
        return list(_LIVE)


def released(family):
    """Whether the SIGTERM handler dropped ``family``: the previous handler
    raised, and the exception may have been caught before it ended the run."""
    with _LOCK:
        return family in _RELEASED


def drop(family, qdrop):
    """Release ``family`` with ``qdrop(family)``, unless the handler already
    did, and remove its record; the handler goes with the last live family. A
    ``qdrop`` that raises leaves the family live, for the handler to retry, and
    its record, for `reap`."""
    with _LOCK:
        already = family in _RELEASED
    if not already:
        qdrop(family)
    with _LOCK:
        _LIVE.pop(family, None)
        _PENDING.discard(family)
        _RELEASED.discard(family)
        if not _LIVE:
            _uninstall()
    _remove_record(family)


def forget_all():
    """Forget every family without dropping it or removing its record, and put
    back the disposition the handler replaced. Run in a forked child, whose
    parent's families are not its own (``multiprocessing`` workers get
    SIGTERM from ``Pool.terminate``)."""
    global _LOCK, _previous, _installed, _releasing
    _LOCK = threading.RLock()
    _LIVE.clear()
    _PENDING.clear()
    _RELEASED.clear()
    _RECORDS.clear()
    _releasing = False
    if not _installed:
        return
    try:
        if signal.getsignal(signal.SIGTERM) is _on_sigterm:
            signal.signal(signal.SIGTERM, _previous)
    except ValueError:
        # Ours stays and, with no live family, only passes the signal on.
        return
    _previous, _installed = None, False


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=forget_all)


def reap(qdrop):
    """Drop the families recorded by processes of this host and PID namespace
    that are gone, and remove their records. A record of another host or PID
    namespace, of a live process or of this one is left alone. A failed
    ``qdrop`` is logged and the record removed all the same, so it is not
    retried forever. Returns the families dropped."""
    directory = registry_dir()
    if directory is None:
        return []
    host, pidns, me = socket.gethostname(), _pid_namespace(), os.getpid()
    reaped = []
    try:
        paths = sorted(directory.glob("*.json"))
    except OSError:
        return []
    for path in paths:
        try:
            record = json.loads(path.read_text())
            family, pid = record["family"], record["pid"]
            if (
                record["host"] != host
                or record.get("pidns") != pidns
                or path.stem != family
            ):
                continue
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if not isinstance(pid, int) or pid == me or _alive(pid):
            continue
        with _LOCK:
            if family in _LIVE:
                continue
        try:
            qdrop(family)
        except Exception as error:  # noqa: BLE001 - the run must not fail on it
            # The record does not say whether the job was ever queued: its
            # qraise may have failed before SLURM took it (see `abandon`).
            _LOGGER.warning(
                "could not drop CUNQA family %s left by process %d (%s); if its "
                "job was queued and still runs, it holds its QPUs until its walltime",
                family,
                pid,
                error,
            )
        else:
            _LOGGER.warning(
                "dropped CUNQA family %s left by process %d, which is gone",
                family,
                pid,
            )
        try:
            path.unlink()
        except FileNotFoundError:
            pass
        except OSError as error:
            _LOGGER.warning("could not remove %s: %s", path, error)
        reaped.append(family)
    return reaped


def _pid_namespace():
    """The inode of this process's PID namespace, or ``None`` without
    ``/proc``."""
    try:
        return os.stat("/proc/self/ns/pid").st_ino
    except OSError:
        return None


def _alive(pid):
    # 0 and negative pids name process groups: never taken for dead; nor is
    # a pid too large for the OS, which a corrupt record could hold.
    if pid <= 0:
        return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except (OSError, OverflowError):
        # EPERM: it exists but is not ours (the pid was reused).
        return True
    return True


def _write_record(family):
    if not isinstance(family, str) or not family or not set(family) <= _NAME_CHARS:
        _LOGGER.warning(
            "CUNQA family %r is not recorded for the reaper: its name is not a "
            "valid file name",
            family,
        )
        return
    directory = registry_dir()
    if directory is None:
        return
    record = {
        "family": family,
        "pid": os.getpid(),
        "host": socket.gethostname(),
        "pidns": _pid_namespace(),
        "jobid": os.environ.get("SLURM_JOB_ID"),
    }
    path = directory / f"{family}.json"
    partial = directory / f".{family}.{os.getpid()}.tmp"
    # Known before it exists, so a release interrupting the write removes it.
    with _LOCK:
        _RECORDS[family] = path
    try:
        partial.write_text(json.dumps(record))
        os.replace(partial, path)
    except OSError as error:
        _LOGGER.warning("could not record CUNQA family %s: %s", family, error)
        with _LOCK:
            _RECORDS.pop(family, None)


def _remove_record(family):
    with _LOCK:
        path = _RECORDS.pop(family, None)
    if path is None:
        return
    try:
        path.unlink()
    except FileNotFoundError:
        pass
    except OSError as error:
        _LOGGER.warning("could not remove %s: %s", path, error)


def _install():
    """Install the handler over the current disposition if it can be chained.
    Called under the lock."""
    global _previous, _installed
    if _installed:
        return
    current = signal.getsignal(signal.SIGTERM)
    if current is None or current == signal.SIG_IGN:
        return
    # Set first: the handler may run as soon as it is installed.
    _previous, _installed = current, True
    try:
        signal.signal(signal.SIGTERM, _on_sigterm)
    except ValueError:
        _previous, _installed = None, False
        _LOGGER.warning(
            "CUNQA families raised outside the main thread are not released on "
            "SIGTERM; once this process has exited, the next CUNQA run on this "
            "host drops them"
        )


def _uninstall():
    """Put the replaced disposition back, unless another handler was installed
    after ours (it stays). Off the main thread ours stays installed and, with
    no live family, only passes the signal on. Called under the lock."""
    global _previous, _installed
    if not _installed:
        return
    if signal.getsignal(signal.SIGTERM) is not _on_sigterm:
        _previous, _installed = None, False
        return
    try:
        signal.signal(signal.SIGTERM, _previous)
    except ValueError:
        return
    _previous, _installed = None, False


def _on_sigterm(signum, frame):
    if _releasing:
        return
    previous = _previous
    if callable(previous):
        try:
            previous(signum, frame)
        except BaseException:
            _release_all()
            raise
        return
    _release_all()
    if previous == signal.SIG_DFL:
        signal.signal(signum, signal.SIG_DFL)
        signal.raise_signal(signum)


def _release_all():
    """Drop every live family, the handler staying in place meanwhile. A family
    whose release fails stays live, with its record; a pending one keeps its
    record (see `abandon`)."""
    global _releasing
    _releasing = True
    try:
        with _LOCK:
            live = list(_LIVE.items())
        for family, release in live:
            try:
                release()
            except Exception as error:  # noqa: BLE001 - release the others
                _LOGGER.error(
                    "could not release CUNQA family %s on SIGTERM: %s", family, error
                )
                continue
            with _LOCK:
                _LIVE.pop(family, None)
                _RELEASED.add(family)
                pending = family in _PENDING
                _PENDING.discard(family)
                if pending:
                    _RECORDS.pop(family, None)
            if not pending:
                _remove_record(family)
        with _LOCK:
            if not _LIVE:
                _uninstall()
    finally:
        _releasing = False

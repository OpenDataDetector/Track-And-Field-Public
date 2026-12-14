"""Subprocess plumbing for the pilot recipe: every in-repo call runs a module with -m, never a script path."""
import atexit
import fcntl
import importlib.util
import os
import socket
import subprocess
import sys
from pathlib import Path

from . import paths

PACKAGE = __package__


def module(name):
    """Full module name of a pilot module given its group-relative name, e.g. 'train.fresh'."""
    return f"{PACKAGE}.{name}"


def source(name):
    """Source file of a pilot module without importing it (for code hashes)."""
    return Path(importlib.util.find_spec(module(name)).origin)


def python(name, *args):
    return [sys.executable, "-m", module(name), *map(str, args)]


def pilot_python(name, *args, scripts=None):
    """Run through scripts/pilot_python.sh (this checkout on PYTHONPATH) from paths.SCRIPTS, or from `scripts` for
    a frozen snapshot's copy."""
    return ["bash", str(Path(scripts or paths.SCRIPTS) / "pilot_python.sh"), "-m", module(name), *map(str, args)]


def eval_python(name, *args):
    """Run in the torch-free evaluation environment with both workspace src directories importable."""
    return ["env", f"PYTHONPATH={paths.SRC_PYTHONPATH}", str(paths.EVAL_PYTHON), "-m", module(name), *map(str, args)]


def detach(command, log, mode="a"):
    """Start a controller in its own session, stdout and stderr appended to `log`; returns the Popen."""
    with Path(log).open(mode) as stream:
        return subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                start_new_session=True)


def process_matches(pid, name, expected_argument=None):
    """True when process `pid` runs pilot module `name` via -m (and, if given, carries `expected_argument`)."""
    try:
        command = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    except FileNotFoundError:
        return False
    token = module(name).encode()
    runs_module = any(command[i] == b"-m" and command[i + 1] == token for i in range(len(command) - 1))
    return runs_module and (expected_argument is None or expected_argument.encode() in command)


def exclusive_lock(path):
    """Non-blocking exclusive flock on `path`; keep the returned handle alive for the lock's lifetime.

    CFS on compute nodes has no flock (errno 524); there an exclusive marker file `<path>.owner` is created
    instead (FileExistsError if another run holds it) and removed at exit.
    """
    lock = Path(path).open("a")  # noqa: SIM115  (the handle must outlive this call to hold the lock)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as error:
        if error.errno != 524:
            raise
        marker = Path(str(path) + ".owner")
        descriptor = os.open(marker, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(descriptor, f"{socket.gethostname()} {os.getpid()}\n".encode())
        os.close(descriptor)
        atexit.register(marker.unlink, missing_ok=True)
    return lock

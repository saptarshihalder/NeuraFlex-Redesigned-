"""Run model-written Python with time, memory, file and process limits.

This is a *speed bump*, not a security boundary: it stops runaway loops, memory bombs
and accidental file writes, but code still runs as your user with network access.
Run the council inside a container or VM when members are untrusted.
"""
from __future__ import annotations

import hashlib
import os
import signal
import subprocess
import sys
import tempfile
import threading
from dataclasses import dataclass

_PRELUDE = """\
import sys as _s
try:
    import resource as _r
    _r.setrlimit(_r.RLIMIT_AS, ({mem}, {mem}))
    _r.setrlimit(_r.RLIMIT_CPU, ({cpu}, {cpu}))
    _r.setrlimit(_r.RLIMIT_FSIZE, (1 << 20, 1 << 20))
except Exception:
    pass
_s.setrecursionlimit(10000)
del _s
"""


@dataclass
class RunResult:
    ok: bool
    stdout: str
    stderr: str
    timeout: bool = False
    returncode: int = 0


_CACHE: dict[str, RunResult] = {}
_LOCK = threading.Lock()


def run_python(code: str, timeout: float = 5.0, mem_mb: int = 1024, stdin: str = "",
               cache: bool = True) -> RunResult:
    """Execute `code` in a fresh isolated interpreter. Identical programs are cached,
    because council members often write the same check."""
    key = hashlib.sha256(f"{timeout}|{mem_mb}|{stdin}|{code}".encode()).hexdigest()
    if cache:
        with _LOCK:
            hit = _CACHE.get(key)
        if hit is not None:
            return hit
    prelude = _PRELUDE.format(mem=mem_mb * 1024 * 1024, cpu=max(1, int(timeout) + 1))
    with tempfile.TemporaryDirectory(prefix="citadel_") as d:
        path = os.path.join(d, "main.py")
        with open(path, "w") as f:
            f.write(prelude + "\n" + code + "\n")
        env = {"PATH": "/usr/bin:/bin", "HOME": d, "PYTHONHASHSEED": "0", "PYTHONDONTWRITEBYTECODE": "1"}
        p = subprocess.Popen([sys.executable, "-I", path], cwd=d, env=env, stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                             start_new_session=os.name == "posix")
        try:
            out, err = p.communicate(stdin, timeout=timeout)
            res = RunResult(p.returncode == 0, out[-20000:], err[-5000:], False, p.returncode)
        except subprocess.TimeoutExpired:
            try:
                if os.name == "posix":
                    os.killpg(p.pid, signal.SIGKILL)
                else:
                    p.kill()
            except ProcessLookupError:
                pass
            out, err = p.communicate()
            res = RunResult(False, (out or "")[-20000:], "timeout", True, -9)
    if cache:
        with _LOCK:
            if len(_CACHE) > 50_000:
                _CACHE.clear()
            _CACHE[key] = res
    return res


def last_line(stdout: str) -> str | None:
    lines = [ln.strip() for ln in stdout.strip().splitlines() if ln.strip()]
    return lines[-1] if lines else None

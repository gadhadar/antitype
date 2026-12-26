"""Flag behaviour a meeting session should never need.

Uses a Python audit hook: starting an unexpected program is blocked, and looking up an
unexpected internet host is reported. It is a tripwire, not a sandbox: native libraries such
as the LiveKit engine do not pass through Python's audit events.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from datetime import datetime
import ipaddress
import os
from pathlib import Path
import shutil
import sys
import threading

_PROGRAM_EVENTS = {"subprocess.Popen", "os.system", "os.exec", "os.posix_spawn", "pty.spawn"}
# Read-only system queries made by Python's own libraries, plus what the launcher needs.
_PROGRAMS = {"/usr/bin/security", "/usr/bin/open", "/usr/bin/uname", "/usr/sbin/sysctl", "/usr/bin/pgrep"}


class Guard:
    def __init__(self, hosts: Iterable[str], report: Callable[[str], None], log_path: Path) -> None:
        self._hosts = {h.lower() for h in hosts if h}
        self._programs = _PROGRAMS | {os.path.realpath(sys.executable), sys.executable}
        self._report = report
        self._log_path = log_path
        self._seen: set[str] = set()
        self._busy = threading.local()

    def install(self) -> None:
        sys.addaudithook(self._hook)

    def host_allowed(self, host: str) -> bool:
        host = host.lower().rstrip(".")
        if host in ("", "localhost") or any(host == h or host.endswith("." + h) for h in self._hosts):
            return True
        try:
            ipaddress.ip_address(host.split("%")[0])
            return True  # the name was already checked when it was looked up
        except ValueError:
            return False

    def _hook(self, event: str, args: tuple) -> None:
        if event in _PROGRAM_EVENTS:
            program = args[0] if args else ""
            if isinstance(program, (list, tuple)):
                program = program[0] if program else ""
            program = os.fsdecode(program) if isinstance(program, (bytes, os.PathLike)) else str(program)
            if "/" not in program:
                program = shutil.which(program) or program
            if event in ("os.system", "pty.spawn") or program not in self._programs:
                self._flag(f"Blocked an unexpected program: {program[:120]}")
                raise PermissionError(f"Antitype guard blocked {program[:120]!r}")
        elif event == "socket.getaddrinfo":
            host = args[0] if args else ""
            host = host.decode("ascii", "replace") if isinstance(host, bytes) else str(host or "")
            if not self.host_allowed(host):
                self._flag(f"Unexpected internet connection: {host[:120]}")

    def _flag(self, message: str) -> None:
        if message in self._seen or getattr(self._busy, "on", False):
            return
        self._seen.add(message)
        self._busy.on = True
        try:
            self._report(message)
            self._log_path.parent.mkdir(parents=True, exist_ok=True)
            with self._log_path.open("a", encoding="utf-8") as fh:
                fh.write(f"{datetime.now():%Y-%m-%d %H:%M:%S} {message}\n")
        finally:
            self._busy.on = False

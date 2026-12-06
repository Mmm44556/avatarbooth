"""Generation server watchdog (T-81): ``avb-server --supervise``.

Runs ``avb-server`` as a child process and restarts it when it

- exits (crash, CUDA error that killed the process, OOM killer), or
- stops answering health checks for ``hang_s`` (hung driver, deadlock): it is killed first.

Restarts back off (0.5 s doubling to 10 s) while the child keeps dying right after
start; a child that stayed up for 60 s resets the backoff. The booth needs no changes:
its RemoteGenerator reconnects, and the state machine goes MAINTENANCE -> IDLE once the
health check passes again.

The bind address must have a fixed port (no ``:*``), so the restarted server is found
at the same endpoint.
"""

from __future__ import annotations

import contextlib
import queue
import subprocess
import threading
import time
from collections.abc import Callable
from typing import Any

STABLE_S = 60.0


class Supervisor:
    def __init__(
        self,
        cmd: list[str],
        endpoint: str,
        *,
        check_s: float = 1.0,
        health_timeout_ms: int = 1000,
        hang_s: float = 15.0,
        startup_s: float = 600.0,  # first TensorRT engine build can take minutes
        backoff_s: tuple[float, float] = (0.5, 10.0),
        env: dict[str, str] | None = None,
        log: Callable[[str], None] = print,
    ) -> None:
        if endpoint.endswith(":*"):
            raise ValueError("--supervise needs a fixed port in --bind (e.g. tcp://0.0.0.0:5555)")
        self.cmd, self.endpoint = cmd, endpoint
        self.check_s, self.health_timeout_ms = check_s, health_timeout_ms
        self.hang_s, self.startup_s = hang_s, startup_s
        self.backoff_min, self.backoff_max = backoff_s
        self.env, self.log = env, log
        self.proc: subprocess.Popen[str] | None = None
        self.restarts = 0
        self.events: list[tuple[float, str]] = []  # (monotonic time, what happened)
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._thread: threading.Thread | None = None

    # ------------------------------------------------------------------ control

    def start(self) -> None:
        self._thread = threading.Thread(target=self.run, name="avb-supervisor", daemon=True)
        self._thread.start()

    def wait_ready(self, timeout: float | None = None) -> bool:
        return self._ready.wait(timeout)

    def request_stop(self) -> None:
        """Signal-handler safe: ``run`` returns soon and stops the child."""
        self._stop.set()

    def stop(self) -> None:
        self._stop.set()
        self._kill(graceful=True)
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(10)

    def _event(self, what: str) -> None:
        self.events.append((time.monotonic(), what))
        self.log(f"avb-server supervisor: {what}")

    # --------------------------------------------------------------------- loop

    def run(self) -> None:
        backoff = self.backoff_min
        while not self._stop.is_set():
            started = time.monotonic()
            reason = self._watch() if self._spawn() else "start failed"
            if self._stop.is_set():
                break
            self._kill(graceful=False)
            self._ready.clear()
            self.restarts += 1
            backoff = self.backoff_min if time.monotonic() - started > STABLE_S else backoff
            self._event(f"{reason}; restart #{self.restarts} in {backoff:.1f} s")
            if self._stop.wait(backoff):
                break
            backoff = min(backoff * 2, self.backoff_max)
        self._kill(graceful=True)

    def _spawn(self) -> bool:
        self.proc = subprocess.Popen(
            self.cmd,
            stdout=subprocess.PIPE,
            stderr=None,  # child errors go to our stderr (operator log)
            text=True,
            env=self.env,
        )
        lines: queue.Queue[str | None] = queue.Queue()

        def drain(stream: Any) -> None:  # keeps reading so the pipe never fills up
            for line in stream:
                lines.put(line)
            lines.put(None)

        threading.Thread(target=drain, args=(self.proc.stdout,), daemon=True).start()
        deadline = time.monotonic() + self.startup_s
        while not self._stop.is_set() and time.monotonic() < deadline:
            try:
                line = lines.get(timeout=0.2)
            except queue.Empty:
                continue
            if line is None:
                return False  # exited during startup
            if line.startswith("READY"):
                self._ready.set()
                self._event(f"server ready (pid {self.proc.pid})")
                return True
        return False

    def _watch(self) -> str:
        from avb.gen.remote import RemoteGenerator

        probe = RemoteGenerator(self.endpoint, timeout_ms=self.health_timeout_ms)
        last_ok = time.monotonic()
        try:
            while not self._stop.wait(self.check_s):
                assert self.proc is not None
                code = self.proc.poll()
                if code is not None:
                    return f"server exited with code {code}"
                h = probe.health()
                if "remote" in h:  # the server answered (even if its generator is unwell)
                    last_ok = time.monotonic()
                elif time.monotonic() - last_ok > self.hang_s:
                    return f"server unresponsive for {self.hang_s:.0f} s ({h.get('error')})"
        finally:
            probe.close()
        return "stopping"

    def _kill(self, graceful: bool) -> None:
        p = self.proc
        if p is None or p.poll() is not None:
            return
        with contextlib.suppress(Exception):
            if graceful:
                p.terminate()
                try:
                    p.wait(5)
                    return
                except subprocess.TimeoutExpired:
                    pass
            p.kill()
            p.wait(5)

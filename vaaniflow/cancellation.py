"""
Cooperative cancellation token with OS process-tree subprocess termination.
"""

from __future__ import annotations

import asyncio
import os
import signal
import subprocess
import sys
from asyncio.subprocess import Process

import structlog

from vaaniflow.exceptions import VaaniFlowError

log = structlog.get_logger(__name__)


class JobCancelledError(VaaniFlowError):
    """Raised when a dubbing job is cooperatively cancelled."""


async def terminate_subprocess_tree(proc: Process, grace_seconds: float = 0.5) -> None:
    """Terminate an asyncio subprocess and its child process tree cross-platform."""
    if proc.returncode is not None:
        return

    pid = proc.pid
    if pid is None:
        return

    try:
        if sys.platform == "win32":
            try:
                killer = await asyncio.create_subprocess_exec(
                    "taskkill",
                    "/F",
                    "/T",
                    "/PID",
                    str(pid),
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.DEVNULL,
                )
                await asyncio.wait_for(killer.wait(), timeout=5.0)
            except Exception:
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
        else:
            try:
                os.killpg(os.getpgid(pid), signal.SIGTERM)
            except ProcessLookupError:
                return
            except Exception:
                try:
                    proc.terminate()
                except ProcessLookupError:
                    return

            try:
                await asyncio.wait_for(proc.wait(), timeout=grace_seconds)
                return
            except asyncio.TimeoutError:
                pass

            try:
                os.killpg(os.getpgid(pid), signal.SIGKILL)
            except ProcessLookupError:
                return
            except Exception:
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass

        try:
            await asyncio.wait_for(proc.wait(), timeout=3.0)
        except Exception:
            pass
    except Exception as e:
        log.warning("subprocess_terminate_failed", pid=pid, error=str(e))


class CancellationToken:
    """
    Cooperative cancellation token backed by asyncio.Event.
    Tracks active child subprocesses so cancellation kills ffmpeg/ffprobe immediately.
    """

    def __init__(self) -> None:
        self._event = asyncio.Event()
        self._reason: str = "Cancelled by user"
        self._processes: set[Process] = set()

    @property
    def is_cancelled(self) -> bool:
        return self._event.is_set()

    @property
    def reason(self) -> str:
        return self._reason

    def cancel(self, reason: str = "Cancelled by user") -> None:
        """Signal cancellation and schedule termination of any registered subprocesses."""
        if not self._event.is_set():
            self._reason = reason
            self._event.set()
            log.info("cancellation_token_triggered", reason=reason, active_procs=len(self._processes))
        for proc in list(self._processes):
            if proc.returncode is None:
                try:
                    if sys.platform == "win32":
                        # Best-effort immediate synchronous kill on Windows; async tree kill runs too
                        subprocess.Popen(
                            ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                        )
                    else:
                        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass

    async def cancel_and_wait_processes(self, reason: str = "Cancelled by user") -> None:
        """Signal cancellation and await termination of all registered child processes."""
        self.cancel(reason)
        procs = list(self._processes)
        if procs:
            await asyncio.gather(
                *(terminate_subprocess_tree(proc) for proc in procs),
                return_exceptions=True,
            )

    def raise_if_cancelled(self) -> None:
        """Raise JobCancelledError immediately if cancellation has been requested."""
        if self._event.is_set():
            raise JobCancelledError(self._reason)

    async def wait_cancelled(self) -> None:
        """Await until cancellation is requested."""
        await self._event.wait()

    def register_process(self, proc: Process) -> None:
        """Register an active subprocess for immediate termination on cancel."""
        self._processes.add(proc)
        if self._event.is_set() and proc.returncode is None:
            try:
                proc.kill()
            except Exception:
                pass

    def unregister_process(self, proc: Process) -> None:
        """Unregister a subprocess once it finishes."""
        self._processes.discard(proc)

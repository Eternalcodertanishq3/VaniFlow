"""
Cooperative cancellation token with OS process-tree subprocess termination.
"""

from __future__ import annotations

import asyncio
import os
import signal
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
    Distinguishes explicit user cancellation (`user_requested=True`) from non-user
    interruptions such as graceful worker shutdown or lease loss (`user_requested=False`).
    """

    def __init__(self) -> None:
        self._event = asyncio.Event()
        self._reason: str = "Cancelled by user"
        self._user_requested: bool = False
        self._processes: set[Process] = set()
        self._terminating_pids: set[int] = set()
        self._kill_tasks: set[asyncio.Task[None]] = set()

    @property
    def is_cancelled(self) -> bool:
        return self._event.is_set()

    @property
    def is_user_cancelled(self) -> bool:
        return self._event.is_set() and self._user_requested

    @property
    def reason(self) -> str:
        return self._reason

    def _schedule_tree_kill(self, proc: Process) -> None:
        if proc.returncode is not None or proc.pid is None:
            return
        if proc.pid in self._terminating_pids:
            return
        self._terminating_pids.add(proc.pid)
        try:
            loop = asyncio.get_running_loop()
            task = loop.create_task(terminate_subprocess_tree(proc))
            self._kill_tasks.add(task)
            task.add_done_callback(self._kill_tasks.discard)
        except RuntimeError:
            # No running loop — best-effort immediate kill without leaking Popen handles
            try:
                if sys.platform != "win32":
                    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                else:
                    proc.kill()
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

    def cancel(self, reason: str = "Cancelled by user", *, user_requested: bool = True) -> None:
        """Signal cancellation and schedule termination of any registered subprocesses."""
        if not self._event.is_set():
            self._reason = reason
            self._user_requested = user_requested
            self._event.set()
            log.info(
                "cancellation_token_triggered",
                reason=reason,
                user_requested=user_requested,
                active_procs=len(self._processes),
            )
        elif user_requested and not self._user_requested:
            # Real user cancellation always takes precedence over shutdown/lease-loss
            self._user_requested = True
            self._reason = reason
            log.info("cancellation_token_upgraded_to_user", reason=reason)
        for proc in list(self._processes):
            self._schedule_tree_kill(proc)

    async def cancel_and_wait_processes(
        self, reason: str = "Cancelled by user", *, user_requested: bool = True
    ) -> None:
        """Signal cancellation and await termination of all registered child processes."""
        self.cancel(reason, user_requested=user_requested)
        if self._kill_tasks:
            await asyncio.gather(*list(self._kill_tasks), return_exceptions=True)
        procs = [p for p in self._processes if p.returncode is None]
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
            self._schedule_tree_kill(proc)

    def unregister_process(self, proc: Process) -> None:
        """Unregister a subprocess once it finishes."""
        self._processes.discard(proc)
        if proc.pid is not None:
            self._terminating_pids.discard(proc.pid)

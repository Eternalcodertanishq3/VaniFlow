"""
Async subprocess execution with OS process-group isolation and CancellationToken support.
"""

from __future__ import annotations

import asyncio
import subprocess
import sys
from pathlib import Path

from vaaniflow.cancellation import (
    CancellationToken,
    JobCancelledError,
    terminate_subprocess_tree,
)


def _popen_group_kwargs() -> dict[str, object]:
    """Return cross-platform kwargs placing child subprocess in its own process group."""
    if sys.platform == "win32":
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    return {"start_new_session": True}


async def run_subprocess_cancellable(
    cmd: list[str],
    *,
    cwd: Path | str | None = None,
    timeout: float = 120.0,  # noqa: ASYNC109
    cancellation_token: CancellationToken | None = None,
    input_bytes: bytes | None = None,
) -> tuple[int, bytes, bytes]:
    """
    Run a subprocess asynchronously with cooperative cancellation and timeout handling.

    Returns:
        Tuple of (returncode, stdout_bytes, stderr_bytes).

    Raises:
        JobCancelledError: If cancellation_token fires before process completes.
        asyncio.TimeoutError: If the process exceeds timeout seconds.
    """
    if cancellation_token is not None:
        cancellation_token.raise_if_cancelled()

    proc = await asyncio.create_subprocess_exec(
        *cmd,
        cwd=str(cwd) if cwd is not None else None,
        stdin=asyncio.subprocess.PIPE if input_bytes is not None else asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        **_popen_group_kwargs(),  # type: ignore[arg-type]
    )

    if cancellation_token is not None:
        cancellation_token.register_process(proc)

    comm_task = asyncio.create_task(proc.communicate(input=input_bytes))
    cancel_task: asyncio.Task[None] | None = (
        asyncio.create_task(cancellation_token.wait_cancelled()) if cancellation_token is not None else None
    )

    try:
        if cancel_task is not None:
            done, _pending = await asyncio.wait(
                {comm_task, cancel_task},
                timeout=timeout,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if not done:
                comm_task.cancel()
                cancel_task.cancel()
                await terminate_subprocess_tree(proc)
                raise asyncio.TimeoutError(f"Subprocess timed out after {timeout}s")

            if cancel_task in done and comm_task not in done:
                comm_task.cancel()
                assert cancellation_token is not None
                await cancellation_token.cancel_and_wait_processes(
                    cancellation_token.reason,
                    user_requested=cancellation_token.is_user_cancelled,
                )
                raise JobCancelledError(cancellation_token.reason)

            cancel_task.cancel()
            stdout, stderr = await comm_task
        else:
            stdout, stderr = await asyncio.wait_for(comm_task, timeout=timeout)

        return (proc.returncode if proc.returncode is not None else -1, stdout, stderr)
    except asyncio.TimeoutError:
        await terminate_subprocess_tree(proc)
        raise
    except asyncio.CancelledError:
        comm_task.cancel()
        if cancel_task is not None:
            cancel_task.cancel()
        await terminate_subprocess_tree(proc)
        raise
    finally:
        if cancel_task is not None and not cancel_task.done():
            cancel_task.cancel()
            try:
                await cancel_task
            except asyncio.CancelledError:
                pass
        if not comm_task.done():
            comm_task.cancel()
            try:
                await comm_task
            except (asyncio.CancelledError, Exception):
                pass
        if cancellation_token is not None:
            cancellation_token.unregister_process(proc)

"""
Sequential StageModelLeaseManager for bounded-VRAM GPU execution and Tier 1 CPU reuse.
"""

from __future__ import annotations

import asyncio
import gc
import inspect
import time
from collections import OrderedDict
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, AsyncIterator, Callable

import structlog

from vaaniflow.exceptions import AudioProcessingError

log = structlog.get_logger(__name__)


class VRAMBudgetExceededError(AudioProcessingError, RuntimeError):
    """Raised when a model cannot fit inside the configured VRAM budget."""


def _default_empty_cache() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


@dataclass
class LoadedStageHandle:
    """Tracks a currently resident stage model and its active lease refcount."""

    model_id: str
    required_vram_gb: float
    model: Any
    unloader: Callable[[Any], Any] | None
    acquired_at: float
    active_leases: int = 0


class StageModelLeaseManager:
    """
    Coordinates sequential stage model residency under a strict VRAM ceiling.

    When `gpu_backend == "cpu"` or `max_vram_gb <= 0.0`, VRAM eviction checks are
    bypassed while still providing single-load reuse and explicit `release_all()`.
    """

    def __init__(
        self,
        max_vram_gb: float = 6.0,
        gpu_backend: str = "cuda",
        memory_probe: Callable[[], float] | None = None,
        empty_cache_fn: Callable[[], None] | None = None,
    ) -> None:
        self.max_vram_gb = float(max_vram_gb)
        self.gpu_backend = gpu_backend.strip().lower()
        self._memory_probe = memory_probe
        self._empty_cache_fn = empty_cache_fn or _default_empty_cache
        self._lock = asyncio.Lock()
        self._resident: OrderedDict[str, LoadedStageHandle] = OrderedDict()
        self._eviction_history: list[str] = []

    @property
    def _is_cpu_bypass(self) -> bool:
        return self.gpu_backend == "cpu" or self.max_vram_gb <= 0.0

    @property
    def used_vram_gb(self) -> float:
        tracked = sum(h.required_vram_gb for h in self._resident.values())
        if self._memory_probe is not None:
            try:
                probed = float(self._memory_probe())
                return max(tracked, probed)
            except Exception:
                return tracked
        return tracked

    @property
    def resident_model_ids(self) -> list[str]:
        return list(self._resident.keys())

    @property
    def eviction_history(self) -> list[str]:
        return list(self._eviction_history)

    async def _invoke_unloader(self, handle: LoadedStageHandle) -> None:
        unloader = handle.unloader
        model = handle.model
        handle.model = None
        if unloader is not None:
            if inspect.iscoroutinefunction(unloader):
                await unloader(model)
            else:
                res = await asyncio.to_thread(unloader, model)
                if inspect.isawaitable(res):
                    await res
        del model
        gc.collect()
        self._empty_cache_fn()

    async def _invoke_loader(self, loader_fn: Callable[[], Any]) -> Any:
        if inspect.iscoroutinefunction(loader_fn):
            return await loader_fn()
        res = await asyncio.to_thread(loader_fn)
        if inspect.isawaitable(res):
            return await res
        return res

    @asynccontextmanager
    async def acquire(
        self,
        model_id: str,
        required_vram_gb: float,
        loader_fn: Callable[[], Any],
        unloader_fn: Callable[[Any], Any] | None = None,
    ) -> AsyncIterator[Any]:
        """Acquire a lease on `model_id`, evicting idle LRU models first if needed."""
        effective_required = 0.0 if self._is_cpu_bypass else max(0.0, float(required_vram_gb))

        async with self._lock:
            existing = self._resident.get(model_id)
            if existing is not None:
                self._resident.move_to_end(model_id)
                existing.active_leases += 1
                handle = existing
            else:
                if not self._is_cpu_bypass:
                    if effective_required > self.max_vram_gb:
                        raise VRAMBudgetExceededError(
                            f"Model {model_id!r} requires {effective_required:.2f} GB VRAM, "
                            f"which exceeds max budget {self.max_vram_gb:.2f} GB"
                        )

                    while self.used_vram_gb + effective_required > self.max_vram_gb:
                        evict_candidate: LoadedStageHandle | None = None
                        for candidate in self._resident.values():
                            if candidate.active_leases == 0:
                                evict_candidate = candidate
                                break
                        if evict_candidate is None:
                            raise VRAMBudgetExceededError(
                                f"Cannot fit {model_id!r} ({effective_required:.2f} GB): "
                                f"{self.used_vram_gb:.2f}/{self.max_vram_gb:.2f} GB in use by active leases"
                            )
                        self._resident.pop(evict_candidate.model_id, None)
                        self._eviction_history.append(evict_candidate.model_id)
                        log.info(
                            "evicting_idle_stage_model",
                            evicted_model=evict_candidate.model_id,
                            incoming_model=model_id,
                            freed_vram_gb=evict_candidate.required_vram_gb,
                        )
                        await self._invoke_unloader(evict_candidate)

                loaded_model = await self._invoke_loader(loader_fn)
                handle = LoadedStageHandle(
                    model_id=model_id,
                    required_vram_gb=effective_required,
                    model=loaded_model,
                    unloader=unloader_fn,
                    acquired_at=time.monotonic(),
                    active_leases=1,
                )
                self._resident[model_id] = handle

        try:
            yield handle.model
        finally:
            async with self._lock:
                handle.active_leases = max(0, handle.active_leases - 1)

    async def release_all(self) -> list[str]:
        """Evict all idle (active_leases == 0) resident models and return evicted IDs."""
        evicted: list[str] = []
        async with self._lock:
            idle_ids = [
                mid for mid, handle in self._resident.items() if handle.active_leases == 0
            ]
            for mid in idle_ids:
                handle = self._resident.pop(mid)
                self._eviction_history.append(mid)
                evicted.append(mid)
                await self._invoke_unloader(handle)
        return evicted

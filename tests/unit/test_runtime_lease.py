"""
Unit tests for Phase 4 M1: 3-tier HardwareProfiler and StageModelLeaseManager.
"""

from __future__ import annotations

import asyncio

import pytest

from vaaniflow.exceptions import AudioProcessingError, ConfigurationError
from vaaniflow.runtime.hardware_profile import HardwareProfiler, HardwareTier
from vaaniflow.runtime.vram_lease import StageModelLeaseManager, VRAMBudgetExceededError


def test_hardware_profiler_auto_tiers_and_env_override(monkeypatch):
    monkeypatch.delenv("VAANIFLOW_HARDWARE_TIER", raising=False)

    t1 = HardwareProfiler.detect(gpu_backend_override="cpu", vram_gb_override=0.0)
    assert t1.tier == HardwareTier.TIER1
    assert t1.whisper_model_size == "small"
    assert t1.whisper_compute_type == "int8"
    assert t1.indictrans2_variant == "200m"
    assert t1.effective_vram_budget_gb == 0.0

    t2 = HardwareProfiler.detect(gpu_backend_override="cuda", vram_gb_override=6.0)
    assert t2.tier == HardwareTier.TIER2
    assert t2.whisper_model_size == "large-v3-turbo"
    assert t2.whisper_compute_type == "int8"
    assert t2.indictrans2_variant == "1b"
    assert t2.effective_vram_budget_gb == 6.0

    t3 = HardwareProfiler.detect(gpu_backend_override="cuda", vram_gb_override=16.0)
    assert t3.tier == HardwareTier.TIER3
    assert t3.whisper_model_size == "large-v3-turbo"
    assert t3.whisper_compute_type == "float16"
    assert t3.indictrans2_variant == "1b"
    assert t3.effective_vram_budget_gb == 16.0

    monkeypatch.setenv("VAANIFLOW_HARDWARE_TIER", "tier2")
    forced = HardwareProfiler.detect(gpu_backend_override="cpu", vram_gb_override=0.0)
    assert forced.tier == HardwareTier.TIER2
    assert forced.effective_vram_budget_gb == 6.0

    with pytest.raises(ConfigurationError):
        HardwareProfiler.detect(override_tier="tier99")


@pytest.mark.asyncio
async def test_lease_manager_sequential_eviction_under_6gb_budget():
    events: list[str] = []
    cache_clears = 0
    simulated_vram = {"gb": 0.0}

    def empty_cache() -> None:
        nonlocal cache_clears
        cache_clears += 1

    mgr = StageModelLeaseManager(
        max_vram_gb=6.0,
        gpu_backend="cuda",
        memory_probe=lambda: simulated_vram["gb"],
        empty_cache_fn=empty_cache,
    )

    def make_loader(name: str, vram_gb: float):
        def _load():
            events.append(f"load:{name}")
            simulated_vram["gb"] += vram_gb
            return {"model": name}

        return _load

    def make_unloader(name: str, vram_gb: float):
        def _unload(_model):
            events.append(f"unload:{name}")
            simulated_vram["gb"] = max(0.0, simulated_vram["gb"] - vram_gb)

        return _unload

    async with mgr.acquire(
        "whisper-turbo", 3.2, make_loader("whisper-turbo", 3.2), make_unloader("whisper-turbo", 3.2)
    ) as m1:
        assert m1 == {"model": "whisper-turbo"}
        assert mgr.resident_model_ids == ["whisper-turbo"]

    async with mgr.acquire(
        "indictrans2-1b", 3.5, make_loader("indictrans2-1b", 3.5), make_unloader("indictrans2-1b", 3.5)
    ) as m2:
        assert m2 == {"model": "indictrans2-1b"}
        assert mgr.resident_model_ids == ["indictrans2-1b"]

    # Unload of previous stage MUST happen before next stage loader
    assert events == ["load:whisper-turbo", "unload:whisper-turbo", "load:indictrans2-1b"]
    assert mgr.eviction_history == ["whisper-turbo"]
    assert cache_clears >= 1

    evicted = await mgr.release_all()
    assert evicted == ["indictrans2-1b"]
    assert mgr.resident_model_ids == []
    assert mgr.used_vram_gb == 0.0


@pytest.mark.asyncio
async def test_lease_manager_never_evicts_active_lease_and_rejects_oversize():
    mgr = StageModelLeaseManager(max_vram_gb=6.0, gpu_backend="cuda")

    with pytest.raises((VRAMBudgetExceededError, AudioProcessingError, RuntimeError)):
        async with mgr.acquire("huge-model", 7.5, lambda: "huge"):
            pass

    async with mgr.acquire("stage-a", 4.0, lambda: "a"):
        assert mgr.resident_model_ids == ["stage-a"]
        with pytest.raises(VRAMBudgetExceededError):
            async with mgr.acquire("stage-b", 3.0, lambda: "b"):
                pass
        # stage-a remained resident and untouched
        assert mgr.resident_model_ids == ["stage-a"]


@pytest.mark.asyncio
async def test_lease_manager_reuses_resident_and_handles_concurrent_load():
    load_count = 0

    async def slow_async_loader():
        nonlocal load_count
        await asyncio.sleep(0.02)
        load_count += 1
        return {"shared": True}

    mgr = StageModelLeaseManager(max_vram_gb=6.0, gpu_backend="cuda")

    async def worker():
        async with mgr.acquire("shared-model", 2.0, slow_async_loader) as m:
            await asyncio.sleep(0.01)
            return m

    r1, r2 = await asyncio.gather(worker(), worker())
    assert r1 == {"shared": True}
    assert r2 == {"shared": True}
    assert load_count == 1


@pytest.mark.asyncio
async def test_lease_manager_cpu_bypass_ignores_vram_budget():
    unloaded: list[str] = []
    mgr = StageModelLeaseManager(max_vram_gb=0.0, gpu_backend="cpu")

    async with mgr.acquire("m1", 12.0, lambda: "m1", lambda _: unloaded.append("m1")) as m1:
        async with mgr.acquire("m2", 12.0, lambda: "m2", lambda _: unloaded.append("m2")) as m2:
            assert (m1, m2) == ("m1", "m2")
            assert mgr.used_vram_gb == 0.0
            assert mgr.resident_model_ids == ["m1", "m2"]

    assert unloaded == []
    evicted = await mgr.release_all()
    assert evicted == ["m1", "m2"]
    assert unloaded == ["m1", "m2"]

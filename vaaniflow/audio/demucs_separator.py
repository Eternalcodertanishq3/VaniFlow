"""
Neural ambient separation using Demucs (Meta/Facebook Research).

Upgrades the spectral subtraction approach with state-of-the-art
neural source separation. Demucs separates audio into 4 stems:
vocals, drums, bass, other — allowing us to isolate background
music with far higher quality than frequency-domain heuristics.

Model: htdemucs (hybrid transformer, best quality/speed trade-off)
  - 4-stem separation: vocals, drums, bass, other
  - Ambient = drums + bass + other (everything except vocals)
  - ~80MB model, CPU-friendly (~10s for 1 minute of audio)

Architecture:
  Primary: Demucs neural source separation (loaded from verified local manifest
           safetensors / weights_only=.th without runtime torch.hub downloads offline)
  Fallback: scipy spectral subtraction (always available)
"""

from __future__ import annotations

import asyncio
import fractions
import importlib.util
import io
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import structlog

from vaaniflow.audio.ambient_separator import (
    AmbientAudioPreserver as SpectralSeparator,
)
from vaaniflow.audio.ambient_separator import (
    SeparationResult,
    _decode_audio_to_float32,
)
from vaaniflow.config import settings
from vaaniflow.exceptions import AudioProcessingError, ConfigurationError
from vaaniflow.models_manager import ModelManager

log = structlog.get_logger(__name__)

_DEFAULT_HTDEMUCS_SOURCES = ["drums", "bass", "other", "vocals"]


class DemucsAmbientPreserver:
    """
    Neural source separation with spectral subtraction fallback.

    Uses Meta's Demucs model for high-quality vocal/instrumental
    separation. Falls back to scipy spectral subtraction if Demucs
    or its dependencies (torch, torchaudio) are not installed.

    Drop-in replacement for AmbientAudioPreserver:
        preserver = DemucsAmbientPreserver(enabled=True)
        result = await preserver.separate(raw_audio_bytes)
        remixed = await preserver.remix(dubbed_bytes, result.ambient_bytes)
    """

    MODEL_ID = "htdemucs"
    CHUNK_SECONDS = 30.0
    OVERLAP_SECONDS = 2.0

    def __init__(
        self,
        enabled: bool = True,
        ambient_gain_db: float = -6.0,
        fallback_to_spectral: bool = True,
        model_manager: ModelManager | None = None,
        offline_mode: bool | None = None,
    ):
        self.enabled = enabled
        self.ambient_gain_db = ambient_gain_db
        self.fallback_to_spectral = fallback_to_spectral
        self._model_manager = model_manager
        self._offline_mode = offline_mode
        self._spectral_fallback = SpectralSeparator(
            enabled=enabled, ambient_gain_db=ambient_gain_db
        )
        self._demucs_available = self._check_demucs()
        self._separator: Any = None
        self._load_lock = asyncio.Lock()

    def _check_demucs(self) -> bool:
        """Check if demucs, torch, and torchaudio are installed."""
        has_demucs = importlib.util.find_spec("demucs") is not None
        has_torch = importlib.util.find_spec("torch") is not None
        has_torchaudio = importlib.util.find_spec("torchaudio") is not None
        if not (has_demucs and has_torch and has_torchaudio):
            log.info(
                "demucs_not_available",
                message="Install demucs, torch, and torchaudio for neural source separation",
                fallback="spectral_subtraction",
            )
        return has_demucs and has_torch and has_torchaudio

    def _resolve_offline(self) -> bool:
        return (
            bool(settings.offline_mode)
            if self._offline_mode is None
            else bool(self._offline_mode)
        )

    @staticmethod
    def _build_htdemucs_from_dir(model_dir: Path) -> Any:
        """Instantiate HTDemucs from local safetensors or weights_only .th without torch.hub."""
        import torch
        from demucs.htdemucs import HTDemucs

        st_path = model_dir / "htdemucs.safetensors"
        cfg_path = model_dir / "htdemucs_config.json"

        if st_path.is_file():
            from safetensors.torch import load_file

            args: list[Any] = []
            kwargs: dict[str, Any] = {"sources": list(_DEFAULT_HTDEMUCS_SOURCES)}
            if cfg_path.is_file():
                meta = json.loads(cfg_path.read_text(encoding="utf-8"))
                args = list(meta.get("args", []))
                kwargs = dict(meta.get("kwargs", kwargs))
            model = HTDemucs(*args, **kwargs) if args else HTDemucs(**kwargs)
            state_dict = load_file(str(st_path), device="cpu")
            model.load_state_dict(state_dict)
            model.eval()
            return model

        th_candidates = [model_dir / "955717e8-8726e21a.th", *sorted(model_dir.glob("*.th"))]
        for th_path in th_candidates:
            if not th_path.is_file():
                continue
            with torch.serialization.safe_globals([fractions.Fraction, HTDemucs]):
                pkg = torch.load(str(th_path), map_location="cpu", weights_only=True)
            if isinstance(pkg, dict) and "state" in pkg:
                args = list(pkg.get("args", ()))
                kwargs = dict(pkg.get("kwargs", {"sources": list(_DEFAULT_HTDEMUCS_SOURCES)}))
                model = HTDemucs(*args, **kwargs) if args else HTDemucs(**kwargs)
                model.load_state_dict(pkg["state"])
                model.eval()
                return model
            if isinstance(pkg, dict):
                model = HTDemucs(sources=list(_DEFAULT_HTDEMUCS_SOURCES))
                model.load_state_dict(pkg)
                model.eval()
                return model

        raise FileNotFoundError(f"No htdemucs weights found in {model_dir}")

    def _load_separator_sync(self) -> Any:
        """Load htdemucs from verified local manifest path, or online hub only when allowed."""
        if self._separator is not None:
            return self._separator

        is_offline = self._resolve_offline()
        manager = self._model_manager or ModelManager(
            manifest_path=settings.model_manifest_path,
            models_dir=settings.models_dir,
            offline_mode=is_offline,
        )

        local_dir: Path | None = None
        candidate = manager.models_dir / self.MODEL_ID
        try:
            local_dir = manager.resolve_verified_path(self.MODEL_ID, offline_mode=is_offline)
        except ConfigurationError as err:
            err_msg = str(err).lower()
            has_th_artifact = candidate.is_dir() and any(candidate.glob("*.th"))
            is_checksum_failure = (
                "sha-256" in err_msg
                or "checksum" in err_msg
                or "mismatch" in err_msg
                or "verification" in err_msg
                or has_th_artifact
            )
            if is_checksum_failure:
                raise
            if is_offline:
                raise AudioProcessingError(
                    "htdemucs weights are not available locally while OFFLINE_MODE=true; "
                    "run 'vaaniflow models pull --model htdemucs'"
                ) from err
            if (candidate / "htdemucs.safetensors").is_file():
                local_dir = candidate
            else:
                log.debug(
                    "htdemucs_manifest_not_ready",
                    offline_mode=is_offline,
                    reason=str(err),
                )
        except Exception as err:
            if is_offline:
                raise AudioProcessingError(
                    "htdemucs weights are not available locally while OFFLINE_MODE=true; "
                    "run 'vaaniflow models pull --model htdemucs'"
                ) from err
            log.debug(
                "htdemucs_manifest_not_ready",
                offline_mode=is_offline,
                reason=str(err),
            )

        if local_dir is not None and (
            (local_dir / "htdemucs.safetensors").is_file()
            or any(local_dir.glob("*.th"))
        ):
            model = self._build_htdemucs_from_dir(local_dir)
            self._separator = model
            log.info("htdemucs_loaded_local", model_dir=str(local_dir))
            return self._separator

        if is_offline:
            raise AudioProcessingError(
                "htdemucs weights are not available locally while OFFLINE_MODE=true; "
                "run 'vaaniflow models pull --model htdemucs'"
            )

        from demucs.pretrained import get_model

        model = get_model(self.MODEL_ID)
        model.eval()
        self._separator = model
        return self._separator

    async def _ensure_separator(self) -> Any:
        if self._separator is not None:
            return self._separator
        async with self._load_lock:
            if self._separator is None:
                return await asyncio.to_thread(self._load_separator_sync)
            return self._separator

    async def remix_files(
        self,
        dubbed_path: Path,
        ambient_path: Path,
        output_path: Path,
        *,
        cancellation_token: Any = None,
    ) -> Path:
        """Delegate streaming sidechain-ducked remix to AmbientAudioPreserver."""
        return await self._spectral_fallback.remix_files(
            dubbed_path,
            ambient_path,
            output_path,
            cancellation_token=cancellation_token,
        )

    async def separate_file(
        self,
        input_path: Path,
        vocals_path: Path,
        ambient_path: Path,
        *,
        chunk_seconds: float | None = None,
        cancellation_token: Any = None,
    ) -> tuple[Path, Path, float, bool]:
        """
        Chunk-wise disk-backed stem separation for long-form (30-120 min) media.
        Splits input into 3-5 minute WAV chunks on disk, separates each chunk
        independently (capping RAM/VRAM), and concatenates stems via FFmpeg concat.
        """
        import os
        import shutil
        import tempfile
        import wave

        from vaaniflow.audio.stitcher import (
            _escape_concat_path,
            _read_wav_duration_sec,
            _write_silence_wav,
            compute_ffmpeg_timeout,
        )
        from vaaniflow.storage.artifact_store import make_atomic_temp_path
        from vaaniflow.utils.subprocess_utils import run_subprocess_cancellable

        def _read_wav_sample_rate(p: Path) -> int:
            try:
                with wave.open(str(p), "rb") as wf:
                    sr = wf.getframerate()
                    return sr if sr > 0 else 44100
            except Exception:
                return 44100

        if not input_path.exists():
            raise AudioProcessingError(f"Input audio file not found: {input_path}")

        vocals_path.parent.mkdir(parents=True, exist_ok=True)
        ambient_path.parent.mkdir(parents=True, exist_ok=True)

        if not self.enabled:
            if input_path.resolve() != vocals_path.resolve():
                await asyncio.to_thread(shutil.copyfile, input_path, vocals_path)
            ambient_path.write_bytes(b"")
            return vocals_path, ambient_path, -96.0, False

        ffmpeg_path = shutil.which("ffmpeg")
        dur_s = await asyncio.to_thread(_read_wav_duration_sec, input_path)
        chunk_sec = float(
            chunk_seconds
            if chunk_seconds is not None
            else getattr(settings, "demucs_chunk_seconds", 240.0)
        )

        # Short audio or missing ffmpeg: run standard path directly
        if not ffmpeg_path or dur_s is None or dur_s <= chunk_sec:
            raw = await asyncio.to_thread(input_path.read_bytes)
            res = await self.separate(raw)
            await asyncio.to_thread(vocals_path.write_bytes, res.vocals_bytes)
            await asyncio.to_thread(ambient_path.write_bytes, res.ambient_bytes)
            return vocals_path, ambient_path, res.ambient_level_db, res.has_significant_ambient

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            chunk_pattern = td_path / "chunk_%04d.wav"
            split_cmd = [
                ffmpeg_path,
                "-nostdin",
                "-y",
                "-v",
                "error",
                "-protocol_whitelist",
                "file,pipe",
                "-i",
                str(input_path),
                "-f",
                "segment",
                "-segment_time",
                f"{chunk_sec:.2f}",
                "-c",
                "copy",
                str(chunk_pattern),
            ]
            rc, _out, err = await run_subprocess_cancellable(
                split_cmd,
                timeout=compute_ffmpeg_timeout(dur_s * 1000.0),
                cancellation_token=cancellation_token,
            )
            chunks = sorted(td_path.glob("chunk_*.wav"))
            if rc != 0 or not chunks:
                raise AudioProcessingError(
                    f"Failed to chunk audio for separation: {err.decode(errors='replace')[:300]}"
                )

            vox_chunks: list[Path] = []
            amb_entries: list[tuple[Path | None, float]] = []
            any_ambient = False
            ambient_dbs: list[float] = []
            any_sig = False
            for idx, ch in enumerate(chunks):
                if cancellation_token is not None:
                    cancellation_token.raise_if_cancelled()
                ch_dur_s = await asyncio.to_thread(_read_wav_duration_sec, ch)
                raw_ch = await asyncio.to_thread(ch.read_bytes)
                res_ch = await self.separate(raw_ch)
                vp = td_path / f"vox_{idx:04d}.wav"
                await asyncio.to_thread(vp.write_bytes, res_ch.vocals_bytes)
                vox_chunks.append(vp)
                vox_dur_s = await asyncio.to_thread(_read_wav_duration_sec, vp)
                slot_dur_s = ch_dur_s if ch_dur_s is not None else (vox_dur_s or 0.0)
                if res_ch.ambient_bytes:
                    ap = td_path / f"amb_{idx:04d}.wav"
                    await asyncio.to_thread(ap.write_bytes, res_ch.ambient_bytes)
                    amb_entries.append((ap, slot_dur_s))
                    any_ambient = True
                else:
                    amb_entries.append((None, slot_dur_s))
                ambient_dbs.append(res_ch.ambient_level_db)
                if res_ch.has_significant_ambient:
                    any_sig = True

            async def _concat_wavs(paths: list[Path], out: Path) -> None:
                lst = td_path / f"{out.stem}_concat.txt"
                lst.write_text(
                    "\n".join(f"file '{_escape_concat_path(p)}'" for p in paths) + "\n",
                    encoding="utf-8",
                )
                tmp_out = make_atomic_temp_path(out)
                cmd = [
                    ffmpeg_path,
                    "-nostdin",
                    "-y",
                    "-v",
                    "error",
                    "-f",
                    "concat",
                    "-safe",
                    "0",
                    "-protocol_whitelist",
                    "file,pipe",
                    "-i",
                    str(lst),
                    "-ac",
                    "1",
                    "-ar",
                    "44100",
                    "-c:a",
                    "pcm_s16le",
                    "-f",
                    "wav",
                    str(tmp_out),
                ]
                try:
                    rc_c, _o, e_c = await run_subprocess_cancellable(
                        cmd,
                        timeout=compute_ffmpeg_timeout(dur_s * 1000.0),
                        cancellation_token=cancellation_token,
                    )
                    if rc_c != 0:
                        raise AudioProcessingError(
                            f"Failed to concat separated stems: {e_c.decode(errors='replace')[:300]}"
                        )
                    await asyncio.to_thread(os.replace, tmp_out, out)
                except BaseException:
                    tmp_out.unlink(missing_ok=True)
                    raise

            await _concat_wavs(vox_chunks, vocals_path)
            if any_ambient:
                first_amb = next((ap_opt for ap_opt, _ in amb_entries if ap_opt is not None), None)
                amb_sr = (
                    await asyncio.to_thread(_read_wav_sample_rate, first_amb)
                    if first_amb is not None
                    else 44100
                )
                amb_chunks: list[Path] = []
                for idx, (ap_opt, slot_dur_s) in enumerate(amb_entries):
                    if ap_opt is not None:
                        amb_chunks.append(ap_opt)
                    elif slot_dur_s > 0.0:
                        sil_ap = td_path / f"amb_sil_{idx:04d}.wav"
                        await asyncio.to_thread(
                            _write_silence_wav, sil_ap, slot_dur_s * 1000.0, amb_sr
                        )
                        amb_chunks.append(sil_ap)
                await _concat_wavs(amb_chunks, ambient_path)
            else:
                ambient_path.write_bytes(b"")

            avg_db = float(sum(ambient_dbs) / len(ambient_dbs)) if ambient_dbs else -96.0
            log.info(
                "demucs_chunked_separation_completed",
                chunks=len(chunks),
                duration_s=round(dur_s, 1),
                avg_ambient_db=round(avg_db, 1),
            )
            return vocals_path, ambient_path, avg_db, any_sig

    async def separate(self, audio_bytes: bytes) -> SeparationResult:
        """
        Separate vocals from ambient/background audio.

        Primary: Demucs 4-stem neural separation
        Fallback: scipy spectral subtraction

        Returns SeparationResult with vocals_bytes, ambient_bytes,
        ambient_level_db, and has_significant_ambient flag.
        """
        if not self.enabled or not audio_bytes:
            return SeparationResult(
                vocals_bytes=audio_bytes,
                ambient_bytes=b"",
                ambient_level_db=-96.0,
                has_significant_ambient=False,
            )

        if not self._demucs_available:
            if self.fallback_to_spectral:
                return await self._spectral_fallback.separate(audio_bytes)
            return SeparationResult(
                vocals_bytes=audio_bytes,
                ambient_bytes=b"",
                ambient_level_db=-96.0,
                has_significant_ambient=False,
            )

        try:
            await self._ensure_separator()
            return await asyncio.to_thread(self._separate_demucs_sync, audio_bytes)
        except Exception as e:
            log.warning("demucs_separation_failed", error=str(e), fallback="spectral")
            if self.fallback_to_spectral:
                return await self._spectral_fallback.separate(audio_bytes)
            raise AudioProcessingError(f"Demucs separation failed: {e}") from e

    def _apply_model_chunked(
        self,
        model: Any,
        waveform: Any,
        sample_rate: int = 44100,
    ) -> Any:
        """Apply Demucs model using 30s overlapping chunks with linear crossfade."""
        import torch
        from demucs.apply import apply_model

        total_samples = int(waveform.shape[-1])
        chunk_samples = max(1024, int(self.CHUNK_SECONDS * sample_rate))
        overlap_samples = max(0, min(chunk_samples // 4, int(self.OVERLAP_SECONDS * sample_rate)))

        if total_samples <= chunk_samples:
            with torch.no_grad():
                return apply_model(model, waveform.unsqueeze(0), device="cpu").squeeze(0)

        step = max(1, chunk_samples - overlap_samples)
        num_sources = len(getattr(model, "sources", _DEFAULT_HTDEMUCS_SOURCES))
        accum = torch.zeros((num_sources, waveform.shape[0], total_samples), dtype=waveform.dtype)
        weight_sum = torch.zeros((1, 1, total_samples), dtype=waveform.dtype)

        pos = 0
        while pos < total_samples:
            end = min(total_samples, pos + chunk_samples)
            chunk = waveform[:, pos:end]
            with torch.no_grad():
                est = apply_model(model, chunk.unsqueeze(0), device="cpu").squeeze(0)

            clen = end - pos
            weights = torch.ones((1, 1, clen), dtype=waveform.dtype)
            if pos > 0 and overlap_samples > 0:
                fade_in = min(overlap_samples, clen)
                weights[:, :, :fade_in] = torch.linspace(0.0, 1.0, fade_in, dtype=waveform.dtype)
            if end < total_samples and overlap_samples > 0:
                fade_out = min(overlap_samples, clen)
                weights[:, :, -fade_out:] *= torch.linspace(
                    1.0, 0.0, fade_out, dtype=waveform.dtype
                )

            accum[:, :, pos:end] += est * weights
            weight_sum[:, :, pos:end] += weights
            if end >= total_samples:
                break
            pos += step

        return accum / torch.clamp(weight_sum, min=1e-8)

    def _separate_demucs_sync(self, audio_bytes: bytes) -> SeparationResult:
        """Synchronous Demucs separation. Runs in thread pool."""
        import torch

        audio_stereo: np.ndarray | None = None
        sr = 44100

        if importlib.util.find_spec("soundfile") is not None:
            try:
                import soundfile as sf
                from scipy.signal import resample_poly

                data, file_sr = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=True)
                if data.size > 0 and file_sr > 0:
                    if data.shape[1] == 1:
                        stereo = np.repeat(data, 2, axis=1).T
                    else:
                        stereo = data[:, :2].T
                    if int(file_sr) != 44100:
                        g = math.gcd(int(file_sr), 44100)
                        stereo = resample_poly(
                            stereo, 44100 // g, int(file_sr) // g, axis=-1
                        ).astype(np.float32)
                    audio_stereo = stereo
            except Exception:
                audio_stereo = None

        if audio_stereo is None:
            audio_stereo, sr = _decode_audio_to_float32(
                audio_bytes, target_sr=44100, target_channels=2
            )

        # waveform shape: (channels, samples)
        waveform = torch.from_numpy(np.ascontiguousarray(audio_stereo))

        # Load Demucs model (cached after first load)
        model = self._separator if self._separator is not None else self._load_separator_sync()

        # Apply model (chunked for > 30s) — returns tensor of shape (sources, channels, samples)
        # Sources order: drums, bass, other, vocals
        sources = self._apply_model_chunked(model, waveform, sample_rate=sr)

        # Source indices for htdemucs: drums=0, bass=1, other=2, vocals=3
        vocals = sources[3]  # (channels, samples)
        ambient = sources[0] + sources[1] + sources[2]  # drums + bass + other

        # Convert to bytes
        vocals_bytes = self._tensor_to_wav_bytes(vocals, sr)
        ambient_bytes = self._tensor_to_wav_bytes(ambient, sr)

        # Compute ambient level in dB
        ambient_np = ambient.detach().cpu().numpy()
        ambient_rms = float(np.sqrt(np.mean(ambient_np**2)))
        ambient_db = float(20 * np.log10(max(ambient_rms, 1e-10)))
        has_significant = ambient_db > -40.0

        log.info(
            "demucs_separation_complete",
            ambient_level_db=round(ambient_db, 1),
            has_significant_ambient=has_significant,
            model=self.MODEL_ID,
        )

        return SeparationResult(
            vocals_bytes=vocals_bytes,
            ambient_bytes=ambient_bytes,
            ambient_level_db=ambient_db,
            has_significant_ambient=has_significant,
        )

    @staticmethod
    def _tensor_to_wav_bytes(tensor: Any, sample_rate: int) -> bytes:
        """Convert a torch tensor (channels, samples) to WAV bytes."""
        buf = io.BytesIO()
        try:
            import torchaudio

            torchaudio.save(buf, tensor, sample_rate, format="wav")
            return buf.getvalue()
        except Exception:
            buf = io.BytesIO()

        arr = tensor.detach().cpu().numpy()
        if arr.ndim == 2:
            arr = arr.T  # (samples, channels)
        arr = np.clip(arr, -1.0, 1.0)

        if importlib.util.find_spec("soundfile") is not None:
            import soundfile as sf

            sf.write(buf, arr, sample_rate, format="WAV", subtype="PCM_16")
            return buf.getvalue()

        from scipy.io import wavfile

        pcm = (arr * 32767.0).astype(np.int16)
        wavfile.write(buf, sample_rate, pcm)
        return buf.getvalue()

    async def remix(self, dubbed_audio_bytes: bytes, ambient_bytes: bytes) -> bytes:
        """
        Layer dubbed speech with original ambient audio.

        Delegates to the spectral fallback's numpy/scipy-based mixer,
        which works identically regardless of how the ambient
        was originally separated.
        """
        if not ambient_bytes or not self.enabled:
            return dubbed_audio_bytes

        # Remix logic is the same regardless of separation method
        return await self._spectral_fallback.remix(dubbed_audio_bytes, ambient_bytes)

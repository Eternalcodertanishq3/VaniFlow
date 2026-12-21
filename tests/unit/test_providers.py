"""
Unit tests for providers.
Tests language support, response parsing, and error mapping.
"""
from unittest.mock import AsyncMock, MagicMock, create_autospec, patch

import pytest

from vaaniflow.config import settings
from vaaniflow.exceptions import AuthenticationError, TTSError
from vaaniflow.providers.transcription.assembly_provider import AssemblyAIProvider
from vaaniflow.providers.transcription.whisper_provider import WhisperProvider
from vaaniflow.providers.translation.google_provider import GoogleTranslationProvider
from vaaniflow.providers.translation.sarvam_provider import SarvamTranslationProvider
from vaaniflow.providers.tts.base import TTSSynthesisRequest
from vaaniflow.providers.tts.elevenlabs_provider import ElevenLabsProvider
from vaaniflow.providers.tts.gtts_provider import GTTSProvider
from vaaniflow.providers.tts.sarvam_provider import SarvamTTSProvider


class TestGTTSProvider:
    """Tests for the gTTS fallback provider."""

    def test_supports_indic_languages_and_excludes_odia(self):
        provider = GTTSProvider()
        for lang in ["en", "hi", "bn", "te", "mr", "ta", "gu", "kn", "ml", "pa"]:
            assert provider.supports_language(lang), f"gTTS should support {lang}"
        assert provider.supports_language("or") is False

    def test_does_not_support_unknown_languages(self):
        provider = GTTSProvider()
        assert not provider.supports_language("xx")
        assert not provider.supports_language("zh")

    def test_provider_name(self):
        provider = GTTSProvider()
        assert provider.provider_name == "gtts"

    @pytest.mark.asyncio
    async def test_synthesize_blocked_by_strict_privacy_mode(self, monkeypatch):
        """Default STRICT_PRIVACY_MODE=True blocks gTTS before any executor/network call."""
        monkeypatch.setattr(settings, "strict_privacy_mode", True)
        monkeypatch.setattr(settings, "allow_unauthenticated_consumer_fallback", False)
        provider = GTTSProvider()
        req = TTSSynthesisRequest(text="Hello", language="en")

        with patch.object(provider, "_synthesize_sync") as mock_sync:
            with pytest.raises(TTSError, match="STRICT_PRIVACY_MODE"):
                await provider.synthesize(req)
        mock_sync.assert_not_called()

    @pytest.mark.asyncio
    async def test_synthesize_blocked_without_explicit_consumer_opt_in(self, monkeypatch):
        """Even with strict_privacy_mode=False, allow_unauthenticated_consumer_fallback=False blocks gTTS."""
        monkeypatch.setattr(settings, "strict_privacy_mode", False)
        monkeypatch.setattr(settings, "allow_unauthenticated_consumer_fallback", False)
        provider = GTTSProvider()
        req = TTSSynthesisRequest(text="Hello", language="en")

        with patch.object(provider, "_synthesize_sync") as mock_sync:
            with pytest.raises(TTSError, match="STRICT_PRIVACY_MODE"):
                await provider.synthesize(req)
        mock_sync.assert_not_called()


class TestElevenLabsProvider:
    """Tests for the ElevenLabs provider."""

    def test_supports_verified_multilingual_v2_languages(self):
        provider = ElevenLabsProvider()
        for lang in ["en", "hi", "ta"]:
            assert provider.supports_language(lang), f"ElevenLabs should support {lang}"
        for unsupported in ["bn", "te", "mr", "gu", "kn", "ml", "pa", "or"]:
            assert provider.supports_language(unsupported) is False

    def test_provider_name(self):
        provider = ElevenLabsProvider()
        assert provider.provider_name == "elevenlabs"

    @pytest.mark.asyncio
    async def test_stability_passed_to_voice_settings(self):
        """Test TTSSynthesisRequest.stability is forwarded in ElevenLabs voice_settings."""
        provider = ElevenLabsProvider()
        mock_resp = MagicMock()
        mock_resp.status = 200
        mock_resp.read = AsyncMock(return_value=b"RIFF" + b"\x00" * 100)
        mock_resp.raise_for_status = MagicMock()

        mock_cm = MagicMock()
        mock_cm.__aenter__ = AsyncMock(return_value=mock_resp)
        mock_cm.__aexit__ = AsyncMock(return_value=None)

        mock_session = MagicMock()
        mock_session.post.return_value = mock_cm
        provider._get_session = AsyncMock(return_value=mock_session)

        req = TTSSynthesisRequest(text="Hello", language="hi", stability=0.4)
        await provider.synthesize(req)

        _, kwargs = mock_session.post.call_args
        assert kwargs["json"]["voice_settings"]["stability"] == 0.4

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "bad_voice_id",
        ["../etc", "voice/1", "voice?key=1", "voice with space", "a" * 65],
    )
    async def test_invalid_voice_id_rejected_before_http_call(self, bad_voice_id):
        """Invalid voice_id fails regex validation before formatting URL or opening HTTP session."""
        provider = ElevenLabsProvider()
        provider._get_session = AsyncMock()
        req = TTSSynthesisRequest(text="Hello", language="en", voice_id=bad_voice_id)

        with pytest.raises(TTSError, match="Invalid voice_id format"):
            await provider.synthesize(req)
        provider._get_session.assert_not_called()


class TestSarvamTTSProvider:
    """Tests for the Sarvam TTS provider."""

    def test_supports_all_indian_languages(self):
        provider = SarvamTTSProvider()
        for lang in ["hi", "bn", "te", "mr", "ta", "gu", "kn", "ml", "pa", "or", "en"]:
            assert provider.supports_language(lang), f"Sarvam TTS should support {lang}"

    def test_provider_name(self):
        provider = SarvamTTSProvider()
        assert provider.provider_name == "sarvam"

    @pytest.mark.asyncio
    async def test_bulbul_v3_and_legacy_v2_payload_contracts(self, monkeypatch):
        """bulbul:v3 sends text/language_code/temperature without pitch/loudness; v2 keeps clamped loudness."""
        import base64

        provider = SarvamTTSProvider()
        mock_resp = MagicMock()
        mock_resp.status = 200
        dummy_b64 = base64.b64encode(b"\x00" * 44100).decode()
        mock_resp.json = AsyncMock(return_value={"audios": [dummy_b64]})
        mock_resp.raise_for_status = MagicMock()

        mock_cm = MagicMock()
        mock_cm.__aenter__ = AsyncMock(return_value=mock_resp)
        mock_cm.__aexit__ = AsyncMock(return_value=None)

        mock_session = MagicMock()
        mock_session.post.return_value = mock_cm
        provider._get_session = AsyncMock(return_value=mock_session)

        monkeypatch.setattr(settings, "sarvam_tts_model", "bulbul:v3")
        req = TTSSynthesisRequest(text="Hello", language="hi", loudness=2.2)
        res = await provider.synthesize(req)
        _, kwargs = mock_session.post.call_args
        assert kwargs["json"]["text"] == "Hello"
        assert kwargs["json"]["language_code"] == "hi-IN"
        assert "loudness" not in kwargs["json"]
        assert "pitch" not in kwargs["json"]
        assert "temperature" in kwargs["json"]
        # Check duration math: 44100 bytes @ 22050Hz 16-bit mono = 1000.0 ms
        assert res.duration_ms == 1000.0

        monkeypatch.setattr(settings, "sarvam_tts_model", "bulbul:v2")
        await provider.synthesize(req)
        _, v2_kwargs = mock_session.post.call_args
        assert v2_kwargs["json"]["loudness"] == 2.2


class TestGoogleTranslationProvider:
    """Tests for the Google Translation provider."""

    def test_supports_all_languages(self):
        provider = GoogleTranslationProvider()
        for lang in ["en", "hi", "bn", "te", "mr", "ta", "gu", "kn", "ml", "pa", "or"]:
            assert provider.supports_language(lang), f"Google should support {lang}"

    def test_provider_name(self):
        provider = GoogleTranslationProvider()
        assert provider.provider_name == "google"

    @pytest.mark.asyncio
    async def test_autospec_accepts_speaker_gender_and_translation_mode(self):
        """create_autospec(GoogleTranslationProvider) accepts speaker_gender and translation_mode."""
        spec_provider = create_autospec(GoogleTranslationProvider, instance=True, spec_set=True)
        spec_provider.translate.return_value = "नमस्ते"
        spec_provider.translate_batch.return_value = ["नमस्ते"]

        single = await spec_provider.translate(
            "Hello",
            "en",
            "hi",
            speaker_gender="Female",
            translation_mode="informal",
        )
        batch = await spec_provider.translate_batch(
            ["Hello"],
            "en",
            "hi",
            speaker_gender="Female",
            translation_mode="informal",
        )
        assert single == "नमस्ते"
        assert batch == ["नमस्ते"]

    @pytest.mark.asyncio
    async def test_unmocked_translate_and_batch_accept_gender_and_mode(self):
        """Unmocked GoogleTranslationProvider accepts speaker_gender and translation_mode."""
        provider = GoogleTranslationProvider()
        provider.api_key = "test-key"

        mock_resp = MagicMock()
        mock_resp.status = 200
        mock_resp.json = AsyncMock(
            return_value={"data": {"translations": [{"translatedText": "नमस्ते"}]}}
        )
        mock_resp.raise_for_status = MagicMock()

        mock_cm = MagicMock()
        mock_cm.__aenter__ = AsyncMock(return_value=mock_resp)
        mock_cm.__aexit__ = AsyncMock(return_value=None)

        mock_session = MagicMock()
        mock_session.post.return_value = mock_cm
        provider._get_session = AsyncMock(return_value=mock_session)

        single = await provider.translate(
            "Hello",
            "en",
            "hi",
            speaker_gender="Female",
            translation_mode="informal",
        )
        single_call_args, single_call_kwargs = mock_session.post.call_args
        assert single_call_kwargs["headers"]["X-Goog-Api-Key"] == "test-key"
        assert "key" not in single_call_kwargs.get("params", {})
        assert "key=" not in single_call_args[0]

        batch = await provider.translate_batch(
            ["Hello"],
            "en",
            "hi",
            speaker_gender="Female",
            translation_mode="informal",
        )
        batch_call_args, batch_call_kwargs = mock_session.post.call_args
        assert batch_call_kwargs["headers"]["X-Goog-Api-Key"] == "test-key"
        assert "key" not in batch_call_kwargs.get("params", {})
        assert "key=" not in batch_call_args[0]
        assert single == "नमस्ते"
        assert batch == ["नमस्ते"]

    @pytest.mark.asyncio
    async def test_missing_api_key_blocked_by_strict_privacy_mode(self, monkeypatch):
        """Default STRICT_PRIVACY_MODE=True blocks consumer gtx endpoint across all Google entrypoints."""
        monkeypatch.setattr(settings, "strict_privacy_mode", True)
        monkeypatch.setattr(settings, "allow_unauthenticated_consumer_fallback", False)
        provider = GoogleTranslationProvider()
        provider.api_key = ""
        provider._get_session = AsyncMock()

        with pytest.raises(AuthenticationError, match="STRICT_PRIVACY_MODE"):
            await provider.translate("Hello", "en", "hi")
        with pytest.raises(AuthenticationError, match="STRICT_PRIVACY_MODE"):
            await provider.translate_batch(["Hello"], "en", "hi")
        with pytest.raises(AuthenticationError, match="STRICT_PRIVACY_MODE"):
            await provider._translate_free_gtx("Hello", "en", "hi")

        provider._get_session.assert_not_called()

    @pytest.mark.asyncio
    async def test_missing_api_key_blocked_without_consumer_opt_in(self, monkeypatch):
        """allow_unauthenticated_consumer_fallback=False blocks gtx even when strict_privacy_mode=False."""
        monkeypatch.setattr(settings, "strict_privacy_mode", False)
        monkeypatch.setattr(settings, "allow_unauthenticated_consumer_fallback", False)
        provider = GoogleTranslationProvider()
        provider.api_key = ""
        provider._get_session = AsyncMock()

        with pytest.raises(AuthenticationError, match="STRICT_PRIVACY_MODE"):
            await provider.translate("Hello", "en", "hi")
        provider._get_session.assert_not_called()


class TestSarvamTranslationProvider:
    """Tests for the Sarvam Translation provider."""

    def test_supports_all_languages(self):
        provider = SarvamTranslationProvider()
        for lang in ["en", "hi", "bn", "te", "mr", "ta", "gu", "kn", "ml", "pa", "or"]:
            assert provider.supports_language(lang), f"Sarvam should support {lang}"

    def test_provider_name(self):
        provider = SarvamTranslationProvider()
        assert provider.provider_name == "sarvam"

    @pytest.mark.asyncio
    async def test_gender_and_mode_passed_to_payload(self):
        """Test custom speaker_gender and translation_mode pass to payload."""
        provider = SarvamTranslationProvider()
        mock_resp = MagicMock()
        mock_resp.status = 200
        mock_resp.json = AsyncMock(return_value={"translated_text": "नमस्ते"})
        mock_resp.raise_for_status = MagicMock()

        mock_cm = MagicMock()
        mock_cm.__aenter__ = AsyncMock(return_value=mock_resp)
        mock_cm.__aexit__ = AsyncMock(return_value=None)

        mock_session = MagicMock()
        mock_session.post.return_value = mock_cm
        provider._get_session = AsyncMock(return_value=mock_session)

        result = await provider.translate(
            "Hello", "en", "hi", speaker_gender="Female", translation_mode="informal"
        )
        assert result == "नमस्ते"

        args, kwargs = mock_session.post.call_args
        assert kwargs["json"]["speaker_gender"] == "Female"
        assert kwargs["json"]["mode"] == "informal"


class TestWhisperProvider:
    """Tests for the Whisper transcription provider."""

    def test_supports_supported_languages_and_excludes_odia(self):
        provider = WhisperProvider()
        for lang in ["en", "hi", "bn", "te", "mr", "ta", "gu", "kn", "ml", "pa"]:
            assert provider.supports_language(lang), f"Whisper should support {lang}"
        assert provider.supports_language("or") is False

    def test_provider_name(self):
        provider = WhisperProvider()
        assert provider.provider_name == "whisper"


class TestAssemblyAIProvider:
    """Tests for the AssemblyAI transcription provider."""

    def test_supports_languages(self):
        provider = AssemblyAIProvider()
        for lang in ["en", "hi", "bn", "te", "ta", "mr", "gu", "kn", "ml", "pa"]:
            assert provider.supports_language(lang), f"AssemblyAI should support {lang}"

    def test_provider_name(self):
        provider = AssemblyAIProvider()
        assert provider.provider_name == "assemblyai"


class TestTTSSynthesisRequest:
    """Tests for TTSSynthesisRequest dataclass."""

    def test_default_values(self):
        req = TTSSynthesisRequest(text="Hello", language="en")
        assert req.text == "Hello"
        assert req.language == "en"
        assert req.voice_id is None
        assert req.speaking_rate == 1.0
        assert req.pitch == 0.0
        assert req.stability == 0.5

    def test_custom_values(self):
        req = TTSSynthesisRequest(
            text="Test",
            language="hi",
            voice_id="custom_voice",
            speaking_rate=1.2,
            pitch=0.5,
            stability=0.4,
        )
        assert req.voice_id == "custom_voice"
        assert req.speaking_rate == 1.2
        assert req.pitch == 0.5
        assert req.stability == 0.4

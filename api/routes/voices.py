"""
Voices API endpoint — list available voices for TTS providers.
"""

from typing import Optional

from fastapi import APIRouter, Depends, Query

from api.dependencies import get_current_principal
from api.middleware.auth_middleware import AuthPrincipal
from vaaniflow.models import TTSProvider
from vaaniflow.providers.tts.sarvam_provider import (
    SARVAM_DEPRECATED_VOICE_ALIASES,
    SARVAM_V3_SPEAKERS,
)

router = APIRouter()

VOICES_CATALOG = {
    TTSProvider.SARVAM: [
        {**voice, "model": "bulbul:v3"}
        for voice in SARVAM_V3_SPEAKERS
    ],
    TTSProvider.ELEVENLABS: [
        {
            "id": "pNInz6obpgDQGcFmaJgB",
            "name": "Adam",
            "gender": "Male",
            "description": "Male - Deep & Versatile",
        },
        {
            "id": "ErXwobaYiN019PkySvjV",
            "name": "Antoni",
            "gender": "Male",
            "description": "Male - Well-rounded",
        },
        {
            "id": "VR6AewLTigWG4xTvoXx4",
            "name": "Arnold",
            "gender": "Male",
            "description": "Male - Crisp & Resonant",
        },
        {
            "id": "21m00Tcm4TlvDq8ikWAM",
            "name": "Rachel",
            "gender": "Female",
            "description": "Female - Calm & Professional",
        },
        {
            "id": "EXAVITQu4vr4xnSDxMaL",
            "name": "Bella",
            "gender": "Female",
            "description": "Female - Expressive",
        },
        {
            "id": "AZnzlk1XvdvUeBnXmlld",
            "name": "Domi",
            "gender": "Female",
            "description": "Female - Strong & Clear",
        },
    ],
    TTSProvider.GTTS: [
        {
            "id": "default",
            "name": "Google Default (Female)",
            "gender": "Female",
            "description": "Google Standard Web Voice",
        },
    ],
    TTSProvider.INDIC_PARLER: [
        {
            "id": "indic_parler_hi_rohit",
            "name": "Rohit (Indic-Parler Hindi)",
            "gender": "Male",
            "description": "Local Apache-2.0 - Clear Hindi Male (Supports all 11 languages)",
            "license": "Apache-2.0",
        },
        {
            "id": "indic_parler_hi_divya",
            "name": "Divya (Indic-Parler Hindi)",
            "gender": "Female",
            "description": "Local Apache-2.0 - Natural Hindi Female (Supports all 11 languages)",
            "license": "Apache-2.0",
        },
        {
            "id": "indic_parler_en_thoma",
            "name": "Thoma (Indic-Parler English)",
            "gender": "Male",
            "description": "Local Apache-2.0 - Indian English Male",
            "license": "Apache-2.0",
        },
        {
            "id": "indic_parler_en_mary",
            "name": "Mary (Indic-Parler English)",
            "gender": "Female",
            "description": "Local Apache-2.0 - Indian English Female",
            "license": "Apache-2.0",
        },
        {
            "id": "indic_parler_bn_aditi",
            "name": "Aditi (Indic-Parler Bengali)",
            "gender": "Female",
            "description": "Local Apache-2.0 - Bengali Female",
            "license": "Apache-2.0",
        },
        {
            "id": "indic_parler_ta_jaya",
            "name": "Jaya (Indic-Parler Tamil)",
            "gender": "Male",
            "description": "Local Apache-2.0 - Tamil Male",
            "license": "Apache-2.0",
        },
        {
            "id": "indic_parler_or_manas",
            "name": "Manas (Indic-Parler Odia)",
            "gender": "Male",
            "description": "Local Apache-2.0 - Odia Male",
            "license": "Apache-2.0",
        },
        {
            "id": "indic_parler_pa_gurpreet",
            "name": "Gurpreet (Indic-Parler Punjabi)",
            "gender": "Male",
            "description": "Local Apache-2.0 - Punjabi Male",
            "license": "Apache-2.0",
        },
    ],
    TTSProvider.KOKORO: [
        {
            "id": "af_heart",
            "name": "Heart (Kokoro US English)",
            "gender": "Female",
            "description": "Local Apache-2.0 ONNX - Warm US English Female (Fast CPU)",
            "license": "Apache-2.0",
        },
        {
            "id": "af_bella",
            "name": "Bella (Kokoro US English)",
            "gender": "Female",
            "description": "Local Apache-2.0 ONNX - Expressive US English Female (Fast CPU)",
            "license": "Apache-2.0",
        },
        {
            "id": "am_adam",
            "name": "Adam (Kokoro US English)",
            "gender": "Male",
            "description": "Local Apache-2.0 ONNX - Clear US English Male (Fast CPU)",
            "license": "Apache-2.0",
        },
        {
            "id": "bf_emma",
            "name": "Emma (Kokoro UK English)",
            "gender": "Female",
            "description": "Local Apache-2.0 ONNX - British English Female (Fast CPU)",
            "license": "Apache-2.0",
        },
        {
            "id": "bm_george",
            "name": "George (Kokoro UK English)",
            "gender": "Male",
            "description": "Local Apache-2.0 ONNX - British English Male (Fast CPU)",
            "license": "Apache-2.0",
        },
        {
            "id": "hf_alpha",
            "name": "Alpha (Kokoro Hindi)",
            "gender": "Female",
            "description": "Local Apache-2.0 ONNX - Hindi Female (Fast CPU)",
            "license": "Apache-2.0",
        },
        {
            "id": "hf_beta",
            "name": "Beta (Kokoro Hindi)",
            "gender": "Female",
            "description": "Local Apache-2.0 ONNX - Hindi Female (Fast CPU)",
            "license": "Apache-2.0",
        },
        {
            "id": "hm_omega",
            "name": "Omega (Kokoro Hindi)",
            "gender": "Male",
            "description": "Local Apache-2.0 ONNX - Hindi Male (Fast CPU)",
            "license": "Apache-2.0",
        },
        {
            "id": "hm_psi",
            "name": "Psi (Kokoro Hindi)",
            "gender": "Male",
            "description": "Local Apache-2.0 ONNX - Hindi Male (Fast CPU)",
            "license": "Apache-2.0",
        },
    ],
    TTSProvider.PIPER: [
        {
            "id": "en_US-bryce-medium",
            "name": "Bryce (Piper US English)",
            "gender": "Male",
            "description": "Local MIT/CC0-1.0 ONNX - US English Male (Fast CPU)",
            "license": "CC0-1.0",
        },
        {
            "id": "en_GB-cori-medium",
            "name": "Cori (Piper UK English)",
            "gender": "Female",
            "description": "Local MIT/CC-BY-4.0 ONNX - British English Female (Fast CPU)",
            "license": "CC-BY-4.0",
        },
        {
            "id": "en_GB-alba-medium",
            "name": "Alba (Piper UK English)",
            "gender": "Female",
            "description": "Local MIT/CC-BY-4.0 ONNX - British English Female (Fast CPU)",
            "license": "CC-BY-4.0",
        },
        {
            "id": "en_GB-aru-medium",
            "name": "Aru (Piper UK English)",
            "gender": "Female",
            "description": "Local MIT/CC-BY-4.0 ONNX - British English Female (Fast CPU)",
            "license": "CC-BY-4.0",
        },
    ],
    TTSProvider.INDIC_F5: [
        {
            "id": "indicf5_clone",
            "name": "IndicF5 Zero-Shot Clone (10 Indic)",
            "gender": "Adaptive",
            "description": "Local MIT - 24kHz zero-shot cloning (requires clone_consent_attested=true & GPU)",
            "license": "MIT",
        },
    ],
    TTSProvider.CHATTERBOX: [
        {
            "id": "chatterbox_clone",
            "name": "Chatterbox Zero-Shot Clone (EN/HI)",
            "gender": "Adaptive",
            "description": "Local MIT - 24kHz EN/HI zero-shot cloning + PerTh watermark (requires consent & GPU)",
            "license": "MIT",
        },
    ],
}

LEGACY_VOICE_ALIASES = {
    TTSProvider.SARVAM.value: dict(SARVAM_DEPRECATED_VOICE_ALIASES),
}


@router.get("/")
async def list_voices(
    provider: Optional[TTSProvider] = Query(default=None),
    gender: Optional[str] = Query(default=None),
    principal: AuthPrincipal = Depends(get_current_principal),
):
    """
    List available voices per provider.
    Supports filtering by provider and speaker gender.
    """
    if provider:
        voices = VOICES_CATALOG.get(provider, [])
    else:
        result = {}
        for prov, prov_voices in VOICES_CATALOG.items():
            if gender:
                result[prov.value] = [
                    v for v in prov_voices if v["gender"].lower() == gender.lower()
                ]
            else:
                result[prov.value] = prov_voices
        return {"voices": result, "deprecated_aliases": LEGACY_VOICE_ALIASES}

    if gender:
        voices = [v for v in voices if v["gender"].lower() == gender.lower()]

    resp: dict[str, object] = {
        "provider": provider.value,
        "count": len(voices),
        "voices": voices,
    }
    if provider.value in LEGACY_VOICE_ALIASES:
        resp["deprecated_aliases"] = LEGACY_VOICE_ALIASES[provider.value]
    return resp

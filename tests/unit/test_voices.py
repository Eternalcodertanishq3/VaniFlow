"""
Unit tests for voices catalog API endpoint.
"""

from fastapi.testclient import TestClient

from api.main import app


def test_voices_requires_auth(monkeypatch):
    """Unauthenticated GET /voices/ must fail closed with 401."""
    from vaaniflow.config import settings

    monkeypatch.setattr(settings, "api_key", "")
    monkeypatch.setattr(settings, "api_keys", "")
    unauth_client = TestClient(app, base_url="http://localhost")
    response = unauth_client.get("/voices/")
    assert response.status_code == 401


def test_list_all_voices(api_client):
    """Test GET /voices/ returns voices grouped by provider."""
    response = api_client.get("/voices/")
    assert response.status_code == 200
    data = response.json()
    assert "voices" in data
    assert "sarvam" in data["voices"]
    assert "elevenlabs" in data["voices"]
    assert "gtts" in data["voices"]
    assert "indic_parler" in data["voices"]
    assert "kokoro" in data["voices"]
    assert "piper" in data["voices"]


def test_local_offline_voices_commercial_safe(api_client):
    """Local offline voice entries exist and contain zero NC/non-commercial licenses."""
    for provider in ("indic_parler", "kokoro", "piper"):
        resp = api_client.get(f"/voices/?provider={provider}")
        assert resp.status_code == 200
        data = resp.json()
        assert data["provider"] == provider
        assert data["count"] > 0
        for voice in data["voices"]:
            lic = voice.get("license", "")
            assert "nc" not in lic.lower(), f"NC license found in {provider} voice {voice}"
            assert "pratham" not in voice["id"] and "priyamvada" not in voice["id"]


def test_filter_voices_by_provider(api_client):
    """Test GET /voices/?provider=sarvam returns official bulbul:v3 roster & legacy aliases."""
    from vaaniflow.providers.tts.sarvam_provider import SARVAM_V3_SPEAKERS

    expected_ids = {s["id"] for s in SARVAM_V3_SPEAKERS}
    response = api_client.get("/voices/?provider=sarvam")
    assert response.status_code == 200
    data = response.json()
    assert data["provider"] == "sarvam"
    assert data["count"] == 37
    assert {v["id"] for v in data["voices"]} == expected_ids
    assert "deprecated_aliases" in data
    assert data["deprecated_aliases"]["arvind"] == "aditya"
    assert data["deprecated_aliases"]["meera"] == "simran"


def test_filter_voices_by_provider_and_gender(api_client):
    """Test GET /voices/?provider=sarvam&gender=Male returns only male voices."""
    response = api_client.get("/voices/?provider=sarvam&gender=Male")
    assert response.status_code == 200
    data = response.json()
    assert data["provider"] == "sarvam"
    for voice in data["voices"]:
        assert voice["gender"].lower() == "male"

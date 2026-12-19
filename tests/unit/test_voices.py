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


def test_filter_voices_by_provider(api_client):
    """Test GET /voices/?provider=sarvam filters correctly."""
    response = api_client.get("/voices/?provider=sarvam")
    assert response.status_code == 200
    data = response.json()
    assert data["provider"] == "sarvam"
    assert data["count"] > 0
    for voice in data["voices"]:
        assert voice["id"] in {"arvind", "amartya", "ratan", "meera", "kavya", "anvita"}


def test_filter_voices_by_provider_and_gender(api_client):
    """Test GET /voices/?provider=sarvam&gender=Male returns only male voices."""
    response = api_client.get("/voices/?provider=sarvam&gender=Male")
    assert response.status_code == 200
    data = response.json()
    assert data["provider"] == "sarvam"
    for voice in data["voices"]:
        assert voice["gender"].lower() == "male"

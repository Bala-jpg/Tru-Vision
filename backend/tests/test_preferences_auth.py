from fastapi.testclient import TestClient

from app.api import rest_preferences
from app.config import settings
from app.main import app


def test_preferences_use_mock_defaults_only_in_debug(monkeypatch) -> None:
    monkeypatch.setattr(rest_preferences.auth_service, "_client", None)
    monkeypatch.setattr(settings, "DEBUG", True)

    with TestClient(app) as client:
        response = client.get("/api/v1/preferences")

    assert response.status_code == 200
    assert response.json()["captions_enabled"] is True


def test_preferences_require_configured_auth_outside_debug(monkeypatch) -> None:
    monkeypatch.setattr(rest_preferences.auth_service, "_client", None)
    monkeypatch.setattr(settings, "DEBUG", False)

    with TestClient(app) as client:
        response = client.get("/api/v1/preferences")

    assert response.status_code == 503

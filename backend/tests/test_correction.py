from fastapi.testclient import TestClient

from app.core.phrase_cache import cache_phrase, lookup_phrase
from app.main import app


def test_static_correction_cache_matches_project_example() -> None:
    with TestClient(app) as client:
        response = client.post("/api/v1/correct", json={"text": "tomorrow meeting me join"})

    assert response.status_code == 200
    assert response.json()["corrected"] == "I will join the meeting tomorrow."


def test_model_corrections_are_cached_in_memory() -> None:
    cache_phrase("  participants finish early ", "The participants finish early.")

    assert lookup_phrase("PARTICIPANTS FINISH EARLY") == "The participants finish early."

"""Tests for the FastAPI endpoints."""

from __future__ import annotations

from fastapi.testclient import TestClient

from src.api.main import app

client = TestClient(app)


def test_health_no_models() -> None:
    """Health check should work even without loaded models."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] in ("ok", "degraded")


def test_recommend_no_models() -> None:
    """Recommend should return 503 when models are not loaded."""
    response = client.post(
        "/recommend",
        json={"user_ratings": [{"anime_id": 1, "score": 8}], "top_k": 5},
    )
    assert response.status_code == 503


def test_recommend_user_no_models() -> None:
    response = client.get("/recommend/1?top_k=5")
    assert response.status_code == 503


def test_docs_available() -> None:
    response = client.get("/docs")
    assert response.status_code == 200

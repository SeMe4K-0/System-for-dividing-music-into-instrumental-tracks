"""Тесты API — health/валидация работают без Demucs; полный /separate помечен маркером."""
from __future__ import annotations

import io

import pytest
import soundfile as sf
import numpy as np


@pytest.fixture
def client():
    from fastapi.testclient import TestClient
    from src.api import app
    return TestClient(app)


def test_health_returns_status(client):
    r = client.get("/health")
    assert r.status_code == 200
    j = r.json()
    assert j["status"] == "ok"
    assert "device" in j and "model" in j


def test_separate_rejects_unsupported_extension(client):
    r = client.post("/separate", files={"file": ("x.flac", b"\x00" * 100, "audio/flac")})
    assert r.status_code == 400
    assert "Unsupported" in r.json()["detail"]


def test_separate_rejects_too_large(client, monkeypatch):
    from src.config import settings
    monkeypatch.setattr(settings, "max_upload_mb", 1)
    big = b"\x00" * (2 * 1024 * 1024)
    r = client.post("/separate", files={"file": ("big.wav", big, "audio/wav")})
    assert r.status_code == 413


def test_separate_rejects_unknown_model(client, synthetic_wav):
    with synthetic_wav.open("rb") as f:
        r = client.post(
            "/separate",
            files={"file": (synthetic_wav.name, f, "audio/wav")},
            params={"model": "bogus"},
        )
    assert r.status_code == 400


@pytest.mark.demucs
def test_separate_sync_returns_zip(client, synthetic_wav):
    pytest.importorskip("demucs.apply")
    with synthetic_wav.open("rb") as f:
        r = client.post("/separate", files={"file": (synthetic_wav.name, f, "audio/wav")})
    assert r.status_code == 200, r.text
    assert r.headers["content-type"] == "application/zip"
    assert r.headers.get("X-Cache-Hit") in ("true", "false")
    assert len(r.content) > 1000


def test_unknown_job_id_returns_404(client):
    r = client.get("/jobs/does-not-exist")
    assert r.status_code == 404

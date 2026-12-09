import os
os.environ["DATABASE_URL"] = "sqlite:///./test.db"
os.environ["PRELOAD_MODEL"] = "0"

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app import stt, main
from app.db import Base, engine

client = TestClient(app)


@pytest.fixture(autouse=True)
def clean():
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)


def test_crud_flow():
    r = client.post("/api/transcriptions", json={"title": "t1", "text": "नमस्ते hello", "language": "hi", "duration_sec": 2.5})
    assert r.status_code == 201
    tid = r.json()["id"]

    assert client.get(f"/api/transcriptions/{tid}").json()["text"] == "नमस्ते hello"
    assert client.get("/api/transcriptions").json()["total"] == 1
    assert client.get("/api/transcriptions?q=hello").json()["total"] == 1
    assert client.get("/api/transcriptions?q=zzz").json()["total"] == 0

    r = client.put(f"/api/transcriptions/{tid}", json={"text": "updated"})
    assert r.json()["text"] == "updated" and r.json()["title"] == "t1"

    assert client.delete(f"/api/transcriptions/{tid}").status_code == 204
    assert client.get(f"/api/transcriptions/{tid}").status_code == 404


def test_validation():
    assert client.post("/api/transcriptions", json={"text": ""}).status_code == 422
    assert client.put("/api/transcriptions/999", json={"text": "x"}).status_code == 404


def test_websocket_streaming(monkeypatch):
    monkeypatch.setattr(stt, "transcribe", lambda audio, lang="hinglish": ("hello दुनिया", "hi"))
    t = np.arange(16000 * 2) / 16000
    tone = (np.sin(2 * np.pi * 220 * t) * 0.3 * 32767).astype(np.int16)
    silence = np.zeros(16000, dtype=np.int16)
    with client.websocket_connect("/ws/transcribe?lang=hinglish") as ws:
        for i in range(0, len(tone), 3200):
            ws.send_bytes(tone[i:i + 3200].tobytes())
        for i in range(0, len(silence), 3200):
            ws.send_bytes(silence[i:i + 3200].tobytes())
        got = []
        ws.send_text('{"type":"flush"}')
        while True:
            m = ws.receive_json()
            got.append(m["type"])
            if m["type"] == "flushed":
                break
    assert "partial" in got or "final" in got
    assert "final" in got

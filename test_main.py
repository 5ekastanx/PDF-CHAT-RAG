from fastapi.testclient import TestClient

import main
from rag import split_text

api = TestClient(main.app)


def test_ask(monkeypatch):
    fake = {"answer": "Тест", "sources": []}
    monkeypatch.setattr(main, "ask", lambda question: fake)

    r = api.post("/ask", json={"question": "Привет"})

    assert r.status_code == 200
    assert r.json() == fake


def test_upload_rejects_txt():
    r = api.post("/pdf-file", files={"file": ("notes.txt", b"hello")})
    assert r.status_code == 400


def test_split_text():
    chunks = split_text("а" * 900)
    assert len(chunks) == 3
"""API tests against a real Postgres with pgvector. Calls to OpenAI are replaced."""
import os
from types import SimpleNamespace

import pytest

os.environ["API_KEY"] = "test-key"
os.environ["OPENAI_API_KEY"] = "not-a-real-key"
os.environ["LLM_PROVIDER"] = "openai"
os.environ["DATABASE_URL"] = os.environ.get(
    "TEST_DATABASE_URL", "postgresql://localhost/ai_product_builder_test"
)

import api  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

AUTH = {"X-API-Key": "test-key"}


def embed(texts):
    """A tiny stand-in for the embedding model: one axis per topic word."""
    def vector(text):
        values = [0.0] * 1536
        for axis, word in enumerate(("tiger", "ocean", "train")):
            values[axis] = 1.0 if word in text.lower() else 0.01
        return values

    texts = [texts] if isinstance(texts, str) else texts
    return SimpleNamespace(data=[SimpleNamespace(embedding=vector(t)) for t in texts])


@pytest.fixture
def client(monkeypatch):
    api.Base.metadata.drop_all(api.engine)
    api.Base.metadata.create_all(api.engine)
    monkeypatch.setattr(api, "resilient_embed", embed)
    return TestClient(api.app, headers=AUTH)


@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "wrong"}])
def test_every_route_needs_the_key(headers):
    anonymous = TestClient(api.app, headers=headers)
    for route in api.app.routes:
        if getattr(route, "dependencies", None) is None or route.path.startswith("/openapi"):
            continue
        method = next(iter(route.methods))
        response = anonymous.request(method, route.path.replace("{name}", "x"), json={})
        assert response.status_code == 401, route.path


def test_contact_lifecycle(client):
    contact = {"name": "Asha", "age": 30, "email": "asha@example.com"}
    assert client.post("/contacts", json=contact).status_code == 201
    assert client.post("/contacts", json=contact).status_code == 409
    assert client.put("/contacts/Asha", json={**contact, "age": 31}).json()["age"] == 31
    assert client.delete("/contacts/Asha").status_code == 200
    assert client.get("/contacts/Asha").status_code == 404


def test_search_returns_the_closest_text_first(client):
    for text in ("The ocean is deep.", "A tiger sleeps all day.", "The train is late."):
        assert client.post("/documents", json={"text": text}).status_code == 201
    hits = client.get("/search", params={"q": "tiger habits", "k": 2}).json()
    assert len(hits) == 2
    assert "tiger" in hits[0]["text"]
    assert hits[0]["similarity"] > hits[1]["similarity"]


def test_ask_drops_citations_the_model_made_up(client, monkeypatch):
    client.post("/documents", json={"text": "A tiger sleeps all day."})
    real = client.get("/search", params={"q": "tiger"}).json()[0]["chunk_id"]

    def parse(**kwargs):
        assert f"[{real}] A tiger sleeps all day." in kwargs["messages"][1]["content"]
        answer = api.AskResponse(answer="It sleeps.", sources=[real, 9999])
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(parsed=answer))])

    monkeypatch.setattr(api, "resilient_parse", parse)
    response = client.post("/ask", json={"question": "What does a tiger do?"}).json()
    assert response == {"answer": "It sleeps.", "sources": [real]}


def test_ask_without_documents_is_a_clear_error(client):
    assert client.post("/ask", json={"question": "Anything?"}).status_code == 400


def test_chunks_overlap_and_cover_the_whole_text():
    text = "".join(chr(97 + i % 26) for i in range(1200))
    chunks = api.chunk_text(text, size=500, overlap=50)
    assert all(a[-50:] == b[:50] for a, b in zip(chunks, chunks[1:]))
    assert chunks[0] + "".join(c[50:] for c in chunks[1:]) == text
    assert api.chunk_text("short") == ["short"]

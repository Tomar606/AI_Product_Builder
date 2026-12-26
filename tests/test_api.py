"""API tests against a real Postgres with pgvector. Calls to OpenAI are replaced."""
import os
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage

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


def test_renaming_onto_an_existing_contact_is_a_conflict(client):
    client.post("/contacts", json={"name": "Asha", "age": 30, "email": "a@example.com"})
    client.post("/contacts", json={"name": "Ravi", "age": 25, "email": "r@example.com"})
    response = client.put("/contacts/Ravi", json={"name": "Asha", "age": 25, "email": "r@example.com"})
    assert response.status_code == 409
    assert client.get("/contacts/Ravi").json()["email"] == "r@example.com"


@pytest.mark.parametrize("k", [0, -1, 1000])
def test_out_of_range_k_is_rejected(client, k):
    client.post("/documents", json={"text": "A tiger sleeps all day."})
    assert client.get("/search", params={"q": "tiger", "k": k}).status_code == 422
    assert client.post("/ask", json={"question": "tiger?", "k": k}).status_code == 422


def test_empty_document_is_rejected(client):
    assert client.post("/documents", json={"text": ""}).status_code == 422


class ScriptedModel:
    """Stands in for the tool-calling model. Plays the scripted replies in order,
    then keeps asking for another tool call, like a model that never finishes."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0

    def invoke(self, messages):
        self.calls += 1
        if self.replies:
            return self.replies.pop(0)
        return AIMessage(content="", tool_calls=[
            {"name": "list_contacts_tool", "args": {}, "id": f"loop{self.calls}"}
        ])


def test_graph_agent_matches_each_result_to_its_own_tool_call(client, monkeypatch):
    client.post("/contacts", json={"name": "Asha", "age": 30, "email": "a@example.com"})
    model = ScriptedModel([
        AIMessage(content="", tool_calls=[
            {"name": "find_contact_tool", "args": {"name": "Asha"}, "id": "call_1"},
            {"name": "find_contact_tool", "args": {"name": "Nobody"}, "id": "call_2"},
        ]),
        AIMessage(content="Found Asha; Nobody is not saved."),
    ])
    monkeypatch.setattr(api, "llm_with_tools", model)

    body = client.post("/agent/graph", json={"query": "Find Asha and Nobody"}).json()
    assert body["answer"] == "Found Asha; Nobody is not saved."
    assert [s["args"]["name"] for s in body["steps"]] == ["Asha", "Nobody"]
    assert body["steps"][0]["result"]["email"] == "a@example.com"
    assert body["steps"][1]["result"] == {"error": "No contact named 'Nobody'"}


def test_graph_agent_stops_at_max_steps(client, monkeypatch):
    model = ScriptedModel([])
    monkeypatch.setattr(api, "llm_with_tools", model)

    response = client.post("/agent/graph", json={"query": "loop", "max_steps": 3})
    assert response.status_code == 200
    body = response.json()
    assert model.calls == 3
    assert len(body["steps"]) == 3
    assert body["answer"] == api.AGENT_STOPPED


def test_both_agents_share_the_same_step_cap(client):
    assert client.post("/agent", json={"query": "x", "max_steps": 0}).status_code == 422
    assert client.post("/agent/graph", json={"query": "x", "max_steps": 0}).status_code == 422

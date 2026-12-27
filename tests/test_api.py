"""API tests with the DB, retriever and agent stubbed out (no network, no Postgres)."""
import pytest
from fastapi.testclient import TestClient

import api.main as m


class FakeConn:
    def execute(self, *_a):
        class R:
            def fetchall(self):
                return [("3M_2018_10K", "3M", 2018, "10k", 900)]
        return R()


class FakeAgent:
    def run(self, q):
        return {"question": q, "answer": "$1,577 million", "citations": [{"doc_name": "3M_2018_10K", "page": 60, "id": 1}],
                "steps": [{"step": "analyze"}], "calc": None, "retrieved": [], "input_tokens": 100, "output_tokens": 10}


@pytest.fixture
def client(monkeypatch):
    m.app.router.lifespan_context = _noop_lifespan
    m.state.update(conn=FakeConn(), agent=FakeAgent(), retriever=None, spec="test")
    with TestClient(m.app) as c:
        yield c


from contextlib import asynccontextmanager  # noqa: E402


@asynccontextmanager
async def _noop_lifespan(app):
    yield


def test_ask_agent(client):
    r = client.post("/ask", json={"question": "What was 3M's FY2018 capex?"})
    assert r.status_code == 200 and r.json()["answer"] == "$1,577 million"
    assert "finsight_answers_total" in client.get("/metrics").text


def test_ask_validation(client):
    assert client.post("/ask", json={"question": "hi"}).status_code == 422
    assert client.post("/ask", json={"question": "valid question?", "mode": "magic"}).status_code == 422


def test_filings_and_health(client):
    assert client.get("/filings").json()[0]["company"] == "3M"
    assert client.get("/health").json()["status"] == "ok"


def test_page_path_traversal_blocked(client):
    assert client.get("/page/..%2Fsecret/1").status_code == 404

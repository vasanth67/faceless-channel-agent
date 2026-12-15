"""Web dashboard API: generate plan -> approve a subset -> calendar, all through HTTP."""

import time

import pytest
from fastapi.testclient import TestClient

from agent import niche, planning_graph, store, trends
from agent.planning_graph import TopicIdea
from agent.web import server


def fake_planner(niche_name, posts, signals, feedback, recent, count):
    return [TopicIdea(title=f"<b>web</b> {niche_name} {i}", hook="h", angle="a", format="short",
                      keywords=["k"], trend_evidence="t") for i in range(1, 8)]


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(planning_graph, "llm_planner", fake_planner)
    monkeypatch.setattr(trends, "collect_signals", lambda: [{"source": "test", "title": "x"}])
    monkeypatch.setattr(niche, "score_niches", lambda: [])  # no Reddit in tests
    niche.set_mode("auto")
    monkeypatch.setattr(server, "JOB", None)
    c = TestClient(server.app)
    if store.latest_pending():  # start each test with no plan waiting for approval
        c.post("/api/approve", json={"action": "reject"})
        wait_job(c)
    return c


def wait_job(c):
    for _ in range(200):
        job = c.get("/api/state").json()["job"]
        if job["status"] != "running":
            return job
        time.sleep(0.05)
    raise AssertionError("job did not finish")


def test_plan_then_approve_subset(client):
    assert client.get("/").status_code == 200
    assert client.post("/api/plan").status_code == 200
    assert wait_job(client)["status"] == "done"

    s = client.get("/api/state").json()
    assert s["pending"]["proposal"]["mode"] == "auto"
    assert "no Reddit data" in s["pending"]["proposal"]["niche_reasoning"]
    assert len(s["pending"]["proposal"]["topics"]) == 7

    r = client.post("/api/approve", json={"thread_id": s["pending"]["thread_id"], "action": "approve", "keep": [2, 5]})
    assert r.status_code == 200
    assert wait_job(client)["status"] == "done"

    s = client.get("/api/state").json()
    assert s["pending"] is None
    titles = [t["title"] for t in s["topics"] if t["week_id"] != "DEMO"]
    assert sorted(t.rsplit(" ", 1)[1] for t in titles[:2]) == ["2", "5"]
    assert any("app.web" in line["src"] or "web" in line["src"] for line in s["logs"])


def test_validation_and_busy(client):
    assert client.post("/api/approve", json={"action": "approve"}).status_code in (404, 200)
    assert client.post("/api/demo", json={"format": "square"}).status_code == 400
    assert client.get("/media/999999/youtube").status_code == 404

    server.JOB = {"status": "running", "label": "something long", "kind": "demo", "started": time.time()}
    r = client.post("/api/plan")
    assert r.status_code == 409 and "something long" in r.json()["detail"]
    server.JOB = None


def test_revise_needs_feedback(client):
    client.post("/api/plan")
    wait_job(client)
    r = client.post("/api/approve", json={"action": "revise", "feedback": "  "})
    assert r.status_code == 400


def test_niche_mode_endpoints(client):
    r = client.post("/api/niche-mode", json={"mode": "manual", "manual_niche": "productivity"})
    assert r.json() == {"mode": "manual", "manual_niche": "Productivity hacks"}
    s = client.get("/api/state").json()
    assert s["niche"]["mode"] == "manual" and "Science facts" in s["niche"]["options"]
    assert client.post("/api/niche-mode", json={"mode": "manual", "manual_niche": "cooking"}).status_code == 400

    client.post("/api/plan")
    wait_job(client)
    p = client.get("/api/state").json()["pending"]
    assert p["proposal"]["niche"] == "Productivity hacks" and p["proposal"]["mode"] == "manual"

    r = client.post("/api/approve", json={"thread_id": p["thread_id"], "action": "revise", "niche": "Science"})
    assert r.status_code == 200
    wait_job(client)
    assert client.get("/api/state").json()["pending"]["proposal"]["niche"] == "Science facts"
    client.post("/api/approve", json={"thread_id": p["thread_id"], "action": "reject"})
    wait_job(client)
    niche.set_mode("auto")


def test_score_endpoint_needs_reddit(client, monkeypatch):
    monkeypatch.setattr(trends, "reddit_connected", lambda: False)
    r = client.post("/api/niche-scores")
    assert r.status_code == 400 and "REDDIT_CLIENT_ID" in r.json()["detail"]

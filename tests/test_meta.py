"""Instagram + Facebook Reels publishers against a fake Graph API (no network)."""

import json
from urllib.parse import parse_qs

import httpx
import pytest

from agent.config import settings
from agent.publish import facebook, instagram, meta

META = {"title": "Why octopuses have three hearts", "description": "Ocean biology in 50 seconds.",
        "tags": ["octopus", "ocean life", "science!"], "is_short": True}


class FakeGraph:
    def __init__(self):
        self.calls = []
        self.polls = 0

    def __call__(self, req: httpx.Request) -> httpx.Response:
        host, path = req.url.host, req.url.path
        form = {k: v[0] for k, v in parse_qs(req.content.decode(errors="ignore")).items()} \
            if req.method == "POST" and host == "graph.facebook.com" else {}
        params = dict(req.url.params)
        self.calls.append((req.method, host, path, form or params))

        if host == "rupload.facebook.com":
            assert req.headers["Authorization"] == "OAuth PAGE_TOKEN"
            assert req.headers["offset"] == "0"
            assert int(req.headers["file_size"]) == len(req.content) == 4
            return httpx.Response(200, json={"success": True})

        assert req.headers["Authorization"] == "Bearer PAGE_TOKEN"
        # Instagram
        if path == "/v27.0/IG1/media":
            assert form["media_type"] == "REELS" and form["upload_type"] == "resumable"
            return httpx.Response(200, json={"id": "C1", "uri": "https://rupload.facebook.com/ig-api-upload/v27.0/C1"})
        if path == "/v27.0/C1":
            self.polls += 1
            return httpx.Response(200, json={"status_code": "IN_PROGRESS" if self.polls < 2 else "FINISHED"})
        if path == "/v27.0/IG1/media_publish":
            assert form["creation_id"] == "C1"
            return httpx.Response(200, json={"id": "M1"})
        if path == "/v27.0/M1":
            return httpx.Response(200, json={"permalink": "https://www.instagram.com/reel/abc/"})
        # Facebook
        if path == "/v27.0/PAGE1/video_reels" and form["upload_phase"] == "start":
            return httpx.Response(200, json={"video_id": "V1", "upload_url": "https://rupload.facebook.com/video-upload/V1"})
        if path == "/v27.0/PAGE1/video_reels" and form["upload_phase"] == "finish":
            assert form["video_id"] == "V1" and form["video_state"] == "PUBLISHED"
            return httpx.Response(200, json={"success": True})
        if path == "/v27.0/V1":
            self.polls += 1
            phase = {"status": "completed", "publish_status": "published"} if self.polls >= 2 \
                else {"status": "in_progress"}
            return httpx.Response(200, json={"status": {"video_status": "ready", "publishing_phase": phase}})
        return httpx.Response(400, json={"error": {"message": f"unexpected {req.method} {path}", "code": 100}})


@pytest.fixture
def fake(monkeypatch, tmp_path):
    g = FakeGraph()
    monkeypatch.setattr(meta, "client", lambda: httpx.Client(transport=httpx.MockTransport(g)))
    monkeypatch.setattr(meta, "POLL_SECONDS", 0)
    (settings.data_dir / "meta.json").write_text(json.dumps(
        {"page_id": "PAGE1", "page_token": "PAGE_TOKEN", "ig_user_id": "IG1", "ig_username": "me"}))
    video = tmp_path / "v.mp4"
    video.write_bytes(b"MP4!")
    return g, str(video)


def test_instagram_reel(fake):
    g, video = fake
    media_id, url = instagram.publish(video, META)
    assert (media_id, url) == ("M1", "https://www.instagram.com/reel/abc/")
    steps = [(m, h, p) for m, h, p, _ in g.calls]
    assert steps[0] == ("POST", "graph.facebook.com", "/v27.0/IG1/media")
    assert steps[1] == ("POST", "rupload.facebook.com", "/ig-api-upload/v27.0/C1")
    assert ("POST", "graph.facebook.com", "/v27.0/IG1/media_publish") in steps
    assert g.polls == 2  # waited for FINISHED before publishing
    caption = g.calls[0][3]["caption"]
    assert caption.startswith(META["title"]) and "#oceanlife" in caption and "#science" in caption


def test_facebook_reel(fake):
    g, video = fake
    video_id, url = facebook.publish(video, META)
    assert (video_id, url) == ("V1", "https://www.facebook.com/reel/V1")
    steps = [(m, h, p) for m, h, p, _ in g.calls]
    assert steps[1] == ("POST", "rupload.facebook.com", "/video-upload/v27.0/V1")
    finish = g.calls[2][3]
    assert finish["is_ai_generated"] == "true" and finish["title"] == META["title"]
    assert g.polls == 2


def test_graph_error_is_readable(fake, monkeypatch):
    _, video = fake
    monkeypatch.setattr(meta, "client", lambda: httpx.Client(transport=httpx.MockTransport(
        lambda r: httpx.Response(400, json={"error": {"message": "Invalid OAuth access token", "code": 190}}))))
    with pytest.raises(meta.MetaError, match="Invalid OAuth access token.*code 190"):
        facebook.publish(video, META)


def test_instagram_processing_error(fake, monkeypatch):
    g, video = fake
    orig = g.__call__

    def handler(req):
        if req.url.path == "/v27.0/C1":
            return httpx.Response(200, json={"status_code": "ERROR"})
        return orig(req)

    monkeypatch.setattr(meta, "client", lambda: httpx.Client(transport=httpx.MockTransport(handler)))
    with pytest.raises(meta.MetaError, match="ERROR"):
        instagram.publish(video, META)


def test_setup_stores_page_token(monkeypatch):
    monkeypatch.setenv("META_APP_ID", "APP")
    monkeypatch.setenv("META_APP_SECRET", "SECRET")

    def handler(req):
        p = dict(req.url.params)
        if req.url.path == "/v27.0/oauth/access_token":
            assert p["grant_type"] == "fb_exchange_token" and p["fb_exchange_token"] == "SHORT"
            return httpx.Response(200, json={"access_token": "LONG_USER"})
        if req.url.path == "/v27.0/me/accounts":
            assert req.headers["Authorization"] == "Bearer LONG_USER"
            return httpx.Response(200, json={"data": [{
                "id": "PAGE1", "name": "Ocean Facts", "access_token": "PAGE_TOKEN",
                "instagram_business_account": {"id": "IG1", "username": "oceanfacts"}}]})
        return httpx.Response(404, json={"error": {"message": "nope"}})

    monkeypatch.setattr(meta, "client", lambda: httpx.Client(transport=httpx.MockTransport(handler)))
    cfg = meta.setup("SHORT")
    assert cfg == {"page_id": "PAGE1", "page_name": "Ocean Facts", "page_token": "PAGE_TOKEN",
                   "ig_user_id": "IG1", "ig_username": "oceanfacts"}
    saved = settings.data_dir / "meta.json"
    assert json.loads(saved.read_text())["page_token"] == "PAGE_TOKEN"
    assert oct(saved.stat().st_mode & 0o777) == "0o600"

"""Backgrounds that match the scene, and the voice fallback. Offline: fake search results,
real FFmpeg on tiny frames."""

from pathlib import Path

from PIL import Image

from agent.media import tts, visuals


def cand(i, title, tags=()):
    return {"id": f"openverse:{i}", "title": title, "tags": list(tags), "url": f"https://x/{i}.jpg",
            "width": 1024, "height": 683, "author": "a", "licence": "CC BY 2.0", "page": f"https://x/{i}"}


def test_rank_prefers_topic_and_skips_unsafe_or_unrelated():
    results = [
        cand(1, "Octopus stinkhorn", ["fungi", "forest"]),
        cand(2, "Octopus stamp 1998", ["octopus", "ocean"]),
        cand(3, "Ocean Reef club", ["golf", "family", "people"]),
        cand(4, "Giant Pacific Octopus", ["octopus", "aquarium", "sea"]),
    ]
    ranked = [c["id"] for c in visuals.rank(results, "octopus", ["ocean", "sea", "Why octopuses have three hearts"])]
    assert ranked == ["openverse:4"]  # only the real octopus: fungus (off-topic), stamp, people photo dropped
    # cases seen in a live run: never people (even when asked), news / war, archive photos, or no real match
    live = [
        cand(5, "We will not give up and will fight for every meter", ["speech"]),
        cand(6, "Bedouin Home, Palestine ca. 1911", []),
        cand(7, "Early 1900s bicycle and its proud owner", []),
        cand(8, "surpris le chat", ["cat"]),
        cand(9, "Woman browsing smartphone", ["woman", "phone"]),
    ]
    assert visuals.rank(live, "person giving speech", []) == []
    assert visuals.rank(live, "digital assistant", []) == []
    assert visuals.rank(live, "smartphone", []) == []


def test_fetch_photo_skips_dead_links_and_used(tmp_path, monkeypatch):
    calls = []

    def fake_get(url, **kw):
        calls.append(url)
        if url.endswith("/1.jpg"):
            raise RuntimeError("403 Forbidden")

        class R:
            content = b"jpeg-bytes"
        return R()

    monkeypatch.setattr(visuals, "_get", fake_get)
    search = lambda q: [cand(1, "sea"), cand(2, "sea"), cand(3, "sea")]  # noqa: E731
    used = {"openverse:2"}
    path, c = visuals.fetch_photo("sea", tmp_path, used, search=search)
    assert c["id"] == "openverse:3" and path.read_bytes() == b"jpeg-bytes"
    assert "openverse:3" in used and calls == ["https://x/1.jpg", "https://x/3.jpg"]
    assert visuals.credit_line(c) == '"sea" by a (CC BY 2.0) https://x/3'


def test_ken_burns_layouts(tmp_path):
    from agent.media.ffmpeg import probe

    wide, tall = tmp_path / "wide.jpg", tmp_path / "tall.jpg"
    Image.new("RGB", (640, 400), "teal").save(wide)
    Image.new("RGB", (400, 700), "navy").save(tall)
    for img in (wide, tall):  # wide -> sharp over blurred fill, tall -> full-frame pan/zoom
        out = visuals.ken_burns(img, tmp_path / f"{img.stem}.mp4", 180, 320, 1.0, seed=1)
        v = next(s for s in probe(out)["streams"] if s["codec_type"] == "video")
        assert (v["width"], v["height"]) == (180, 320) and int(v["nb_frames"]) == 30


def test_voice_falls_back_to_macos_when_kokoro_missing(tmp_path, monkeypatch):
    monkeypatch.setenv("TTS_PROVIDER", "kokoro")
    monkeypatch.setattr(tts, "kokoro_ready", lambda: False)
    monkeypatch.setattr(tts.sys, "platform", "darwin")
    used = []
    monkeypatch.setattr(tts, "_say", lambda text, out: used.append("say") or out)
    monkeypatch.setattr(tts, "_kokoro", lambda text, out: used.append("kokoro") or out)
    tts.synthesize("hello", tmp_path / "v.wav")
    monkeypatch.setattr(tts, "kokoro_ready", lambda: True)
    tts.synthesize("hello", tmp_path / "v.wav")
    assert used == ["say", "kokoro"]


def test_live_run_leftovers():
    """Found in the last live run: a military photo, a 1572 map, the same photo twice, 'world_map'."""
    from agent.production_graph import short_query

    assert short_query("world_map") == "world map"
    old_map = cand(1, "Theatrum Orbis Terrarum, by Abraham Ortelius, World, 1572.jpg", ["world"])
    squadron = cand(2, "169th Communications Squadron server room maintenance", ["server"])
    assert visuals.rank([old_map], "world map", []) == []
    assert visuals.rank([squadron], "server room", []) == []
    assert visuals.rank([cand(3, "Photo from 1990s office", ["office"])], "office", []) != []  # recent is fine

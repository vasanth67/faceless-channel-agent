"""Offline demo: renders a real video with the macOS voice, placeholder (or Pexels)
visuals and a fixed script, so the pipeline can be shown without an LLM or API keys."""

from __future__ import annotations

import os
from contextlib import contextmanager
from datetime import date

from agent import store

DEMO_TOPIC = {
    "title": "Why octopuses have three hearts",
    "hook": "Octopuses have three hearts, and one of them stops when they swim.",
    "angle": "Biology explained simply",
    "keywords": ["octopus", "ocean"],
}

DEMO_SCRIPT = {
    "title": "Why octopuses have three hearts",
    "description": "A quick look at the strange circulatory system of the octopus.",
    "tags": ["octopus", "ocean", "science", "animals"],
    "scenes": [
        {"narration": "Octopuses have three hearts, and one of them stops when they swim.", "footage_query": "octopus"},
        {"narration": "Two small hearts pump blood through the gills to pick up oxygen.", "footage_query": "ocean reef"},
        {"narration": "The third heart sends that blood around the rest of the body.", "footage_query": "deep sea"},
        {"narration": "Their blood is blue, because it uses copper instead of iron.", "footage_query": "blue water"},
        {"narration": "Follow for more strange facts about the ocean.", "footage_query": "ocean waves"},
    ],
}


@contextmanager
def _env(**overrides: str):
    old = {k: os.environ.get(k) for k in overrides}
    os.environ.update(overrides)
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def run_demo(fmt: str = "short") -> dict:
    from agent.production_graph import VideoScript, produce

    ids = store.save_week("DEMO", "science facts", [{
        **DEMO_TOPIC, "publish_on": date.today().isoformat(), "format": fmt}])
    script = VideoScript(**DEMO_SCRIPT)
    # macOS voice + tiny Whisper model: no servers, quick first run (75 MB model download)
    from agent.media import tts

    # natural Kokoro voice once it's set up, otherwise the built-in macOS voice
    with _env(TTS_PROVIDER="kokoro" if tts.kokoro_ready() else "say", WHISPER_MODEL="tiny.en"):
        state = produce(store.get_topic(ids[0]), publish=False, script_writer=lambda topic: script)
    return {"topic_id": ids[0], "outputs": state["outputs"]}

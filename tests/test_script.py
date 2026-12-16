"""Script writer: works with topics as stored (regression: duplicate 'keywords' crash),
expands scripts that are too short, and keeps stock-footage searches short."""

from agent import llm
from agent.production_graph import llm_script_writer, short_query

TOPIC = {"id": 7, "week_id": "2026-W52", "publish_on": "2026-12-21", "niche": "Science facts",
         "title": "Why octopuses have three hearts", "hook": "h", "angle": "a", "format": "short",
         "keywords": ["octopus", "ocean"], "status": "approved", "outputs": {}, "error": None,
         "trend_evidence": "evergreen"}


def test_script_writer_enforces_scene_and_sentence_counts(monkeypatch):
    prompts, schemas = [], []

    class Fake:
        def __init__(self, schema):
            schemas.append(schema)

        def invoke(self, prompt):
            prompts.append(prompt)
            scene = {"sentences": ["Octopuses have three hearts.", "Two of them pump blood to the gills.", "The third one stops when they swim."],
                     "footage_query": "Footage of an octopus in the ocean"}
            return schemas[-1](title="t", description="d", tags=["x"], scenes=[scene] * 6)

    monkeypatch.setattr(llm, "structured", Fake)
    s = llm_script_writer(TOPIC)
    assert "Keywords: octopus, ocean" in prompts[0] and "exactly 6 scenes" in prompts[0]
    js = schemas[0].model_json_schema()
    scenes = js["properties"]["scenes"]
    assert scenes["minItems"] == scenes["maxItems"] == 6  # Ollama enforces this while generating
    sent = js["$defs"]["GenScene"]["properties"]["sentences"]
    assert sent["minItems"] == sent["maxItems"] == 3
    assert len(s.scenes) == 6 and s.scenes[0].narration.endswith("The third one stops when they swim.")
    assert s.scenes[0].footage_query == "octopus"


def test_short_query():
    assert short_query("Storm clouds over the city") == "Storm clouds"
    assert short_query("Images of drought-stricken farmland") == "drought-stricken farmland"
    assert short_query("Frost-covered trees, snow-covered roads") == "Frost-covered trees"
    assert short_query("ocean waves") == "ocean waves"


def test_caption_words_rejoin_hyphenated_pieces(monkeypatch):
    """Whisper splits 'self-driving' into ' self' + '-driving'; captions must show SELF-DRIVING."""
    from types import SimpleNamespace as NS

    from agent.media import captions

    words = [NS(word=" Self", start=0.0, end=0.3), NS(word="-driving", start=0.3, end=0.7),
             NS(word=" cars", start=0.7, end=1.0), NS(word=" it", start=1.0, end=1.1),
             NS(word="'s", start=1.1, end=1.2), NS(word=" 90", start=1.2, end=1.4), NS(word="%", start=1.4, end=1.5)]

    class FakeModel:
        def transcribe(self, *a, **k):
            return [NS(words=words)], None

    monkeypatch.setattr(captions, "_whisper", lambda name: FakeModel())
    got = captions.transcribe_words("x.wav")
    assert [w["text"] for w in got] == ["Self-driving", "cars", "it's", "90%"]
    assert got[0]["start"] == 0.0 and got[0]["end"] == 0.7


def test_whisper_hint_is_names_only():
    """The full script as Whisper's prompt made it skip the first 16 s of a live video."""
    from agent.media.captions import name_hint

    script = "Generate images that fool the eye. Midjourney makes landscapes. DALL-E draws faces. Made in Tokyo."
    assert name_hint(script) == "DALL-E, Tokyo"

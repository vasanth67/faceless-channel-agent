"""Daily production graph for one approved topic.

write_script -> voiceover -> captions -> visuals -> master -> platforms -> publish

Checkpointed per topic, so if a step fails (e.g. the TTS server was down) the next
run resumes from that step instead of starting over.
"""

from __future__ import annotations

import logging
import sqlite3
from functools import lru_cache
from pathlib import Path
from typing import Callable, TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field, create_model

from agent import store
from agent.config import load_platforms, settings
from agent.media import captions, render, tts, visuals
from agent.media.ffmpeg import duration

log = logging.getLogger(__name__)


class Scene(BaseModel):
    narration: str = Field(description="What the voiceover says during this scene")
    footage_query: str = Field(description="2-3 word stock photo search for what the viewer sees")


class VideoScript(BaseModel):
    title: str = Field(description="Final title, under 70 characters")
    description: str = Field(description="2-3 sentence description with keywords; no hashtags")
    tags: list[str] = Field(description="5-10 tags")
    scenes: list[Scene]


SCRIPT_PROMPT = """Write a {length} faceless video script with exactly {n_scenes} scenes.

Topic: {title}
Opening hook (first sentence of scene 1, may polish): {hook}
Angle: {angle}
Niche: {niche}
Keywords: {keywords}

Requirements:
- Each scene has {n_sentences} full spoken sentences of 8-14 words that explain, give a concrete
  example, or reveal a surprising fact. No filler, no stage directions, no emojis, no "in this video".
- Concrete facts only; do not invent statistics. Say "reportedly" if unsure.
- The last scene ends with a short call to follow for more.
- footage_query: a 2-3 word photo search for something VISIBLE that this scene talks about:
  an object, machine, place, animal or natural scene. It must differ from the other scenes.
  NEVER people, faces, hands, public figures, brands, logos, text, screenshots or charts.
"""

FORMAT_SPEC = {
    "short": {"length": "45-55 second vertical", "words": "110-140", "n_scenes": 6, "n_sentences": 3},
    "long": {"length": "6-8 minute horizontal", "words": "850-1100", "n_scenes": 24, "n_sentences": 4},
}

ScriptWriter = Callable[[dict], VideoScript]


@lru_cache(maxsize=4)
def _generation_schema(n_scenes: int, n_sentences: int):
    """Small local models ignore 'write 130 words' and stop at ~40. Ollama enforces the JSON schema
    while generating, so fixed list lengths make a too-short script impossible."""
    gen_scene = create_model(
        "GenScene",
        sentences=(list[str], Field(min_length=n_sentences, max_length=n_sentences,
                                    description=f"{n_sentences} full spoken sentences, 8-14 words each")),
        footage_query=(str, Field(description="2-3 word photo search for something visible in this scene, no people")),
    )
    return create_model(
        "GenScript",
        title=(str, Field(description="Final title, under 70 characters")),
        description=(str, Field(description="2-3 sentence description with keywords; no hashtags")),
        tags=(list[str], Field(description="5-10 tags")),
        scenes=(list[gen_scene], Field(min_length=n_scenes, max_length=n_scenes)),
    )


def llm_script_writer(topic: dict) -> VideoScript:
    from agent.llm import structured

    spec = FORMAT_SPEC[topic["format"]]
    fields = {**topic, **spec, "keywords": ", ".join(topic.get("keywords") or [])}
    gen = structured(_generation_schema(spec["n_scenes"], spec["n_sentences"])).invoke(SCRIPT_PROMPT.format(**fields))
    script = VideoScript(title=gen.title, description=gen.description, tags=gen.tags, scenes=[
        Scene(narration=" ".join(x.strip() for x in sc.sentences if x.strip()), footage_query=short_query(sc.footage_query))
        for sc in gen.scenes])
    log.info("script: %d scenes, %d words", len(script.scenes), sum(len(x.narration.split()) for x in script.scenes))
    return script


_FILLER = {"visuals", "visual", "images", "image", "footage", "video", "videos", "clip", "clips", "shot",
           "shots", "scene", "screen", "showing", "shows", "close-up", "closeup", "a", "an", "the"}
_BREAK = {"of", "with", "and", "in", "on", "over", "under", "at", "for", "to", "from", "by", "during",
          "after", "before", "into", "near", "while", "as"}


def short_query(q: str) -> str:
    """Stock sites match a short noun phrase best. Keep the first one:
    'Footage of storm clouds over the city' -> 'storm clouds'."""
    words: list[str] = []
    for w in q.replace("_", " ").replace(",", " , ").split():
        lw = w.lower()
        if lw == "," or lw in _BREAK:
            if words:
                break
            continue
        if lw not in _FILLER:
            words.append(w)
    return " ".join(words[:3]) or q


class ProdState(TypedDict, total=False):
    topic: dict
    script: dict
    voice: str
    words: list[dict]
    scene_clips: list[str]
    master: str
    outputs: dict          # platform -> path
    published: dict        # platform -> url
    publish: bool
    credits: list[dict]    # photo attributions (Wikimedia Commons), added to the description


def build_production_graph(checkpointer, script_writer: ScriptWriter | None = None):
    script_writer = script_writer or llm_script_writer

    def work(state) -> Path:
        d = settings.work_dir / f"topic_{state['topic']['id']}"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def write_script(state: ProdState):
        return {"script": script_writer(state["topic"]).model_dump()}

    def voiceover(state: ProdState):
        text = " ".join(s["narration"] for s in state["script"]["scenes"])
        return {"voice": str(tts.synthesize(text, work(state) / "voice.wav"))}

    def caption_words(state: ProdState):
        hint = " ".join(s["narration"] for s in state["script"]["scenes"])
        return {"words": captions.transcribe_words(Path(state["voice"]), hint)}

    def gather_visuals(state: ProdState):
        fmt = state["topic"]["format"]
        w, h = render.MASTER[fmt]
        scenes = state["script"]["scenes"]
        secs = render.scene_timings([s["narration"] for s in scenes], state["words"], duration(Path(state["voice"])))
        import json

        from agent import niche as niches

        # don't reuse photos from recent videos, so a channel's videos don't all look the same
        recent = json.loads(store.get_kv("recent_photos") or "[]")
        used: set = set(recent)
        clips, credits = [], []

        broll = niches.broll(state["topic"].get("niche"))
        context = list(state["topic"].get("keywords") or []) + [state["topic"]["title"]]
        visuals.prefetch([s["footage_query"] for s in scenes] + broll)  # searches in parallel
        for i, (scene, sec) in enumerate(zip(scenes, secs)):
            fallbacks = broll[i % len(broll):] + broll[:i % len(broll)] if broll else []  # vary per scene
            src = visuals.clip_for_scene(scene["footage_query"], fmt == "short", sec, w, h, work(state), i, used,
                                         credits=credits, fallback_queries=fallbacks, context=context)
            clips.append(str(render.make_scene(src, sec, w, h, work(state) / f"scene_{i:02d}.mp4")))
        store.set_kv("recent_photos", json.dumps((recent + [c["id"] for c in credits])[-300:]))
        return {"scene_clips": clips, "credits": credits}

    def master(state: ProdState):
        out = render.build_master([Path(p) for p in state["scene_clips"]], Path(state["voice"]),
                                  work(state) / "master.mp4")
        return {"master": str(out)}

    def platforms(state: ProdState):
        fmt = state["topic"]["format"]
        outputs = {}
        for name, preset in load_platforms().items():
            if preset.get("enabled") and fmt in preset["formats"]:
                outputs[name] = str(render.render_for_platform(Path(state["master"]), state["words"], name,
                                                               preset, work(state) / "out"))
                log.info("rendered %s", outputs[name])
        store.update_topic(state["topic"]["id"], status="produced", outputs=outputs)
        return {"outputs": outputs}

    def publish(state: ProdState):
        from agent.publish import publish_all
        script = dict(state["script"])
        if state.get("credits"):
            script["description"] += "\n\nPhotos (CC / public domain):\n" + "\n".join(
                visuals.credit_line(c) for c in state["credits"])
        published = publish_all(state["topic"], script, state["outputs"])
        if published:
            store.update_topic(state["topic"]["id"], status="published")
        return {"published": published}

    def should_publish(state: ProdState) -> str:
        return "publish" if state.get("publish", True) else END

    g = StateGraph(ProdState)
    for name, fn in [("write_script", write_script), ("voiceover", voiceover), ("captions", caption_words),
                     ("visuals", gather_visuals), ("master", master), ("platforms", platforms),
                     ("publish", publish)]:
        g.add_node(name, fn)
    g.add_edge(START, "write_script")
    g.add_edge("write_script", "voiceover")
    g.add_edge("voiceover", "captions")
    g.add_edge("captions", "visuals")
    g.add_edge("visuals", "master")
    g.add_edge("master", "platforms")
    g.add_conditional_edges("platforms", should_publish, ["publish", END])
    g.add_edge("publish", END)
    return g.compile(checkpointer=checkpointer)


def produce(topic: dict, publish: bool = True, script_writer: ScriptWriter | None = None) -> ProdState:
    conn = sqlite3.connect(settings.checkpoint_db, check_same_thread=False)
    try:
        graph = build_production_graph(SqliteSaver(conn), script_writer)
        config = {"configurable": {"thread_id": f"produce-{topic['id']}"}}
        snap = graph.get_state(config)
        try:
            if snap.next:  # an earlier run stopped part-way: resume from the failed step
                log.info("resuming topic %s at %s", topic["id"], snap.next)
                return graph.invoke(None, config)
            return graph.invoke({"topic": topic, "publish": publish}, config)
        except Exception as e:
            store.update_topic(topic["id"], status="approved", error=str(e)[:500])  # retried next run
            raise
    finally:
        conn.close()

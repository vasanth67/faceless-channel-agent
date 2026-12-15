"""Daily production graph for one approved topic.

write_script -> voiceover -> captions -> visuals -> master -> platforms -> publish

Checkpointed per topic, so if a step fails (e.g. the TTS server was down) the next
run resumes from that step instead of starting over.
"""

from __future__ import annotations

import logging
import sqlite3
from pathlib import Path
from typing import Callable, TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from agent import store
from agent.config import load_platforms, settings
from agent.media import captions, render, tts, visuals
from agent.media.ffmpeg import duration

log = logging.getLogger(__name__)


class Scene(BaseModel):
    narration: str = Field(description="What the voiceover says during this scene")
    footage_query: str = Field(description="2-4 word stock footage search with concrete, filmable nouns")


class VideoScript(BaseModel):
    title: str = Field(description="Final title, under 70 characters")
    description: str = Field(description="2-3 sentence description with keywords; no hashtags")
    tags: list[str] = Field(description="5-10 tags")
    scenes: list[Scene]


SCRIPT_PROMPT = """Write a {length} faceless video script.

Topic: {title}
Opening hook (use as the first line, may polish): {hook}
Angle: {angle}
Niche: {niche}
Keywords: {keywords}

Requirements:
- {words} words of narration in total, split into {scenes} scenes.
- Spoken style: short sentences, no stage directions, no emojis, no "in this video".
- Concrete facts only; do not invent statistics. Say "reportedly" if unsure.
- End with a one-line call to follow for more.
"""

FORMAT_SPEC = {
    "short": {"length": "45-55 second vertical", "words": "110-140", "scenes": "5-8"},
    "long": {"length": "6-8 minute horizontal", "words": "850-1100", "scenes": "20-35"},
}

ScriptWriter = Callable[[dict], VideoScript]


def llm_script_writer(topic: dict) -> VideoScript:
    from agent.llm import structured

    prompt = SCRIPT_PROMPT.format(**topic, keywords=", ".join(topic["keywords"]), **FORMAT_SPEC[topic["format"]])
    return structured(VideoScript).invoke(prompt)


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
        used: set[int] = set()
        clips = []
        for i, (scene, sec) in enumerate(zip(scenes, secs)):
            src = visuals.clip_for_scene(scene["footage_query"], fmt == "short", sec, w, h, work(state), i, used)
            clips.append(str(render.make_scene(src, sec, w, h, work(state) / f"scene_{i:02d}.mp4")))
        return {"scene_clips": clips}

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
        published = publish_all(state["topic"], state["script"], state["outputs"])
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

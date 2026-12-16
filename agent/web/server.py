"""Local web dashboard:  python -m agent.cli web  ->  http://127.0.0.1:8080

Drives the same graphs as the CLI and Telegram bot: generate the weekly plan, approve /
revise / reject it, produce videos, and preview every platform version side by side.
Long steps run as one background job at a time; the page polls /api/state.
"""

from __future__ import annotations

import logging
import os
import threading
import time
import uuid
from collections import deque
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from agent import niche as niches
from agent import store, trends
from agent.config import load_platforms, settings

log = logging.getLogger("agent.web")
STATIC = Path(__file__).parent / "static"

app = FastAPI(title="Faceless Channel Agent", docs_url="/api/docs")


# ---------------------------------------------------------------- live log
class _LogBuffer(logging.Handler):
    def __init__(self):
        super().__init__(logging.INFO)
        self.lines: deque[dict] = deque(maxlen=300)
        self.seq = 0

    def emit(self, record):
        if record.name.startswith(("httpx", "httpcore", "uvicorn", "watchfiles")):
            return
        self.seq += 1
        self.lines.append({"seq": self.seq, "t": time.strftime("%H:%M:%S", time.localtime(record.created)),
                           "level": record.levelname, "src": record.name.removeprefix("agent."),
                           "msg": record.getMessage()[:500]})


LOGS = _LogBuffer()
logging.getLogger().addHandler(LOGS)
logging.getLogger().setLevel(logging.INFO)


# ---------------------------------------------------------------- background jobs
_job_lock = threading.Lock()
JOB: dict | None = None


def _reachable(url: str) -> bool:
    import socket
    from urllib.parse import urlparse

    u = urlparse(url)
    try:
        with socket.create_connection((u.hostname, u.port or 80), timeout=1):
            return True
    except OSError:
        return False


def _friendly(e: Exception, kind: str) -> str:
    """Turn 'Connection refused' into which local service is down and how to start it."""
    text = f"{type(e).__name__}: {e}"
    low = text.lower()
    if "connect" in low or "refused" in low or "ollama" in low:
        if settings.llm_provider == "ollama" and kind in ("plan", "approve", "produce") \
                and not _reachable("http://127.0.0.1:11434"):
            return "Can't reach Ollama (the local AI model). Start it with `ollama serve`, then " \
                   f"`ollama pull {settings.ollama_model}`. Or set LLM_PROVIDER=gemini in .env."
        if kind == "produce" and os.getenv("TTS_PROVIDER", settings.tts_provider) == "styletts2" \
                and not _reachable(settings.tts_url):
            return f"The StyleTTS2 voice server isn't running at {settings.tts_url}. " \
                   "Start it, or set TTS_PROVIDER=say in .env to use the macOS voice."
    return text[:400]


def start_job(kind: str, label: str, fn) -> dict:
    global JOB
    with _job_lock:
        if JOB and JOB["status"] == "running":
            raise HTTPException(409, f"Busy: {JOB['label']}")
        JOB = {"id": uuid.uuid4().hex[:8], "kind": kind, "label": label, "status": "running",
               "started": time.time(), "finished": None, "error": None, "log_from": LOGS.seq}
        job = JOB

    def run():
        log.info("▶ %s", label)
        try:
            job["result"] = fn()
            job["status"] = "done"
            log.info("✔ %s (%.0fs)", label, time.time() - job["started"])
        except Exception as e:  # shown in the dashboard
            log.exception("✖ %s failed", label)
            job["status"], job["error"] = "error", _friendly(e, kind)
        job["finished"] = time.time()

    threading.Thread(target=run, daemon=True).start()
    return job


def _notify(thread_id: str, payload: dict) -> None:
    """The dashboard shows pending plans itself; also ping Telegram if it's configured."""
    if settings.telegram_token and settings.telegram_chat_id:
        try:
            from agent.telegram_bot import notify_proposal
            notify_proposal(thread_id, payload)
        except Exception as e:
            log.warning("Telegram notify failed: %s", e)


# ---------------------------------------------------------------- state
def _pending() -> dict | None:
    thread = store.latest_pending()
    if not thread:
        return None
    from agent.planning_graph import open_graph, pending_interrupt

    with open_graph() as graph:
        payload = pending_interrupt(graph, thread)
    return {"thread_id": thread, **payload} if payload else None


def _voice_label() -> str:
    from agent.media import tts

    p = tts.provider()
    if p == "kokoro":
        return f"kokoro · {settings.kokoro_voice}" if tts.kokoro_ready() else "macOS (run setup-voice)"
    return p


def _config() -> dict:
    llm = settings.ollama_model if settings.llm_provider == "ollama" else settings.gemini_model
    return {
        "llm": f"{settings.llm_provider} · {llm}",
        "voice": _voice_label(),
        "telegram": bool(settings.telegram_token and settings.telegram_chat_id),
        "pexels": bool(settings.pexels_api_key),
        "youtube_trends": bool(settings.youtube_api_key),
        "youtube_upload": (settings.data_dir / "youtube_token.json").exists(),
        "meta": (settings.data_dir / "meta.json").exists(),
        "reddit": trends.reddit_connected(),
    }


def _topic_view(t: dict, presets: dict) -> dict:
    videos = []
    for platform, path in t["outputs"].items():
        p = presets.get(platform, {})
        if Path(path).exists():
            videos.append({"platform": platform, "url": f"/media/{t['id']}/{platform}?v={int(Path(path).stat().st_mtime)}",
                           "width": p.get("width"), "height": p.get("height"), "fit": p.get("fit"),
                           "max_seconds": p.get("max_seconds")})
    return {**t, "videos": videos, "posts": store.posts_for(t["id"])}


@app.get("/api/state")
def state(since: int = 0):
    presets = load_platforms()
    return {
        "pending": _pending(),
        "topics": [_topic_view(t, presets) for t in store.list_topics(50)],
        "job": {k: v for k, v in JOB.items() if k != "result"} if JOB else None,
        "logs": [line for line in LOGS.lines if line["seq"] > since],
        "config": _config(),
        "niche": {**niches.get_mode(), "options": niches.niche_names(), "last_scores": niches.last_scores()},
        "platforms": {k: {"width": v["width"], "height": v["height"], "formats": v["formats"], "enabled": v["enabled"]}
                      for k, v in presets.items()},
    }


# ---------------------------------------------------------------- actions
class Decision(BaseModel):
    thread_id: str | None = None
    action: str                       # approve | revise | reject
    keep: list[int] | None = None
    feedback: str = ""
    niche: str | None = None          # revise: redo the plan for this niche


class NicheMode(BaseModel):
    mode: str                         # auto | manual
    manual_niche: str | None = None


class ProduceReq(BaseModel):
    topic_id: int
    publish: bool = False


class DemoReq(BaseModel):
    format: str = "short"


@app.post("/api/plan")
def plan():
    from agent.planning_graph import start_week

    return start_job("plan", "Researching trends and drafting this week's plan", lambda: start_week(_notify))


@app.post("/api/approve")
def approve(d: Decision):
    from agent.planning_graph import resume_week

    thread = d.thread_id or store.latest_pending()
    if not thread:
        raise HTTPException(404, "Nothing is waiting for approval")
    if d.action not in ("approve", "revise", "reject"):
        raise HTTPException(400, "action must be approve, revise or reject")
    if d.action == "revise" and not d.feedback.strip() and not d.niche:
        raise HTTPException(400, "Write what should change")
    decision = {"action": d.action}
    if d.niche:
        try:
            decision["niche"] = niches.resolve(d.niche)
        except ValueError as e:
            raise HTTPException(400, str(e))
    if d.keep:
        decision["keep"] = d.keep
    if d.feedback.strip():
        decision["feedback"] = d.feedback.strip()
    label = {"approve": "Saving the approved plan",
             "revise": f"Redoing the plan for {decision['niche']}" if d.niche else "Revising the plan with your feedback",
             "reject": "Rejecting this week's plan"}[d.action]
    return start_job("approve", label, lambda: resume_week(thread, decision, _notify))


@app.post("/api/niche-mode")
def niche_mode(m: NicheMode):
    try:
        return niches.set_mode(m.mode, m.manual_niche)
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.post("/api/niche-scores")
def niche_scores():
    if not trends.reddit_connected():
        raise HTTPException(400, "Reddit isn't connected. Add REDDIT_CLIENT_ID and REDDIT_CLIENT_SECRET to .env "
                                 "(free app at reddit.com/prefs/apps, type 'script').")
    return start_job("score", "Scoring niches from Reddit", lambda: len(niches.score_niches()))


@app.post("/api/produce")
def produce(r: ProduceReq):
    from agent.production_graph import produce as run

    topic = store.get_topic(r.topic_id)
    verb = "Producing and publishing" if r.publish else "Producing"
    return start_job("produce", f"{verb}: {topic['title']}", lambda: run(topic, publish=r.publish)["outputs"])


@app.post("/api/demo")
def demo(r: DemoReq):
    from agent.demo import run_demo

    if r.format not in ("short", "long"):
        raise HTTPException(400, "format must be short or long")
    return start_job("demo", f"Offline demo render ({r.format})", lambda: run_demo(r.format))


# ---------------------------------------------------------------- media + page
@app.get("/media/{topic_id}/{platform}")
def media(topic_id: int, platform: str):
    try:
        path = store.get_topic(topic_id)["outputs"].get(platform)
    except KeyError:
        path = None
    if not path or not Path(path).exists():
        raise HTTPException(404, "video not found")
    return FileResponse(path, media_type="video/mp4")


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")

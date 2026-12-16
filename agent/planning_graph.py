"""Weekly planning graph.

collect_trends -> score_niches -> choose_niche -> propose_plan -> await_approval --approve--> save_plan
   (YouTube,       (Reddit, per      (auto: best      (LLM writes        |  pauses with interrupt()
    Google Trends)  niche, 0-100)     score; manual:   topics for the     |  until you answer
                                      your pick)       chosen niche)      |
                                          ^                  ^            |
                                          +-- "use niche X" -+-- revise --+
                                                                          +--reject--> END
"""

from __future__ import annotations

import logging
import sqlite3
from contextlib import contextmanager
from datetime import date, timedelta
from typing import Callable, Literal, TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field

from agent import niche as niches
from agent import store
from agent.config import settings

log = logging.getLogger(__name__)
MAX_REVISIONS = 3


# ---------------------------------------------------------------- schemas
class TopicIdea(BaseModel):
    title: str = Field(description="Click-worthy but honest video title, under 70 characters")
    hook: str = Field(description="The first spoken sentence; must grab attention in 3 seconds")
    angle: str = Field(description="What makes this video original and useful, in one sentence")
    format: Literal["short", "long"] = Field(description="short = 9:16 under 60s, long = 16:9 5-8 min")
    keywords: list[str] = Field(description="3-6 search keywords, also used to find stock footage")
    trend_evidence: str = Field(description="Which Reddit post or trend signal supports this topic")


class TopicList(BaseModel):
    topics: list[TopicIdea]


class PlanState(TypedDict, total=False):
    week_id: str
    week_start: str
    mode: str                 # auto | manual
    manual_niche: str
    signals: list[dict]
    niche_scores: list[dict]
    niche: str
    niche_reasoning: str
    proposal: dict
    feedback: str
    revisions: int
    decision: dict
    saved_ids: list[int]


# planner(niche, niche_reddit_posts, other_signals, feedback, recent_titles, count) -> topics
Planner = Callable[[str, list[dict], list[dict], str, list[str], int], list[TopicIdea]]
Scorer = Callable[[], list[dict]]


# ---------------------------------------------------------------- default LLM planner
PLANNER_PROMPT = """You are the content strategist for a faceless YouTube channel that also posts to
Instagram Reels and Facebook Reels. Videos use AI voiceover, stock footage and captions.

This week's niche: {niche}
Write {count} video topics for this niche.

Rules:
- Every topic must clearly belong to "{niche}". A viewer who subscribed for {niche} must want it.
- Use the Reddit posts below as your main inspiration and cite the post in trend_evidence.
- The general trend signals are mostly UNRELATED news. Use one ONLY if it is genuinely about
  {niche}. Never bend an unrelated headline (a celebrity, a country, a film, a market report)
  into the niche. If none fit, write evergreen topics people in this niche keep searching for,
  and set trend_evidence to "evergreen".
- Each video must give real value: explain, compare, teach or reveal something specific
  (YouTube demonetizes mass-produced, repetitive content). Do not copy a post; build on it.
- hook: one spoken sentence, at most 15 words, starting with the most surprising concrete fact
  or question. Never start with "Discover", "Learn", "Explore", "In this video" or "Did you know".
- title: specific and curiosity-driven, no colons, no "What You Need to Know".
- Nothing that needs a real person on camera, no medical/financial advice framed as personal advice,
  no misleading claims, nothing about private individuals.
- Default format is "{default_format}".
- Do not repeat these recent titles: {recent}
{feedback}
Top Reddit posts this week in the niche's subreddits (subreddit | title | upvotes | comments):
{reddit}

General trend signals, mostly unrelated (source | title | extra):
{signals}
"""


def _compact(signals: list[dict], limit: int = 80) -> str:
    lines = []
    for s in signals[:limit]:
        extra = s.get("views") or s.get("traffic") or s.get("score") or ""
        lines.append(f"- {s['source']} | {s['title']} | {extra}")
    return "\n".join(lines) or "- (none)"


def _reddit_lines(posts: list[dict]) -> str:
    return "\n".join(f"- r/{p['subreddit']} | {p['title']} | {p['score']} | {p['comments']}" for p in posts) \
        or "- (Reddit not connected: rely on the other signals and evergreen questions in this niche)"


def llm_planner(niche, niche_posts, signals, feedback, recent, count) -> list[TopicIdea]:
    from agent.llm import structured

    prompt = PLANNER_PROMPT.format(
        niche=niche, count=count, default_format=settings.default_format,
        recent="; ".join(recent) or "none",
        feedback=f"\nThe owner REJECTED the previous draft with this feedback; fix it:\n{feedback}\n" if feedback else "",
        reddit=_reddit_lines(niche_posts), signals=_compact(signals),
    )
    return structured(TopicList).invoke(prompt).topics


def _compact_scores(rows: list[dict]) -> list[dict]:
    """What the approval screen shows for every niche."""
    keep = ("niche", "subreddits", "available", "score", "posts", "upvotes", "comments", "fresh_share", "subscribers")
    return [{k: r[k] for k in keep} | {"top_posts": r["top_posts"][:3]} for r in rows]


# ---------------------------------------------------------------- graph
def build_planning_graph(checkpointer, fetch_signals: Callable[[], list[dict]] | None = None,
                         planner: Planner | None = None, scorer: Scorer | None = None):
    if fetch_signals is None:
        from agent.trends import collect_signals as fetch_signals
    planner = planner or llm_planner
    scorer = scorer or niches.score_niches

    def collect_trends(state: PlanState):
        return {"signals": fetch_signals()}

    def score_niches(state: PlanState):
        rows = scorer()
        for r in rows:
            log.info("niche %-30s score %s", r["niche"], r["score"] if r["available"] else "n/a (no Reddit data)")
        return {"niche_scores": rows}

    def choose_niche(state: PlanState):
        chosen, why = niches.choose_niche(state["niche_scores"], state.get("mode", "auto"),
                                          state.get("manual_niche"), store.get_kv("current_niche"))
        log.info("niche: %s (%s mode)", chosen, state.get("mode", "auto"))
        return {"niche": chosen, "niche_reasoning": why}

    def propose_plan(state: PlanState):
        row = next((r for r in state["niche_scores"] if r["niche"] == state["niche"]), None)
        topics = planner(state["niche"], row["top_posts"] if row else [], state.get("signals", []),
                         state.get("feedback", ""), store.recent_titles(), settings.posts_per_week)
        return {"proposal": {
            "niche": state["niche"], "niche_reasoning": state["niche_reasoning"],
            "mode": state.get("mode", "auto"), "scores": _compact_scores(state["niche_scores"]),
            "topics": [t.model_dump() for t in topics[: settings.posts_per_week]],
        }}

    def await_approval(state: PlanState):
        # Everything before interrupt() re-runs on resume, so keep this node side-effect free.
        decision = interrupt({
            "week_id": state["week_id"],
            "week_start": state["week_start"],
            "revision": state.get("revisions", 0),
            "proposal": state["proposal"],
        })
        update: dict = {"decision": decision}
        if decision.get("action") == "revise":
            update["feedback"] = decision.get("feedback", "")
            update["revisions"] = state.get("revisions", 0) + 1
            if decision.get("niche"):  # "use this niche instead" from the approval screen
                update["mode"], update["manual_niche"] = "manual", decision["niche"]
        return update

    def route(state: PlanState) -> str:
        d = state["decision"]
        if d.get("action") == "approve":
            return "save_plan"
        if d.get("action") == "revise" and state.get("revisions", 0) <= MAX_REVISIONS:
            return "choose_niche" if d.get("niche") else "propose_plan"
        return END

    def save_plan(state: PlanState):
        proposal = state["proposal"]
        keep = state["decision"].get("keep")  # optional 1-based topic numbers
        topics = [t for i, t in enumerate(proposal["topics"], 1) if not keep or i in keep]
        start = date.fromisoformat(state["week_start"])
        n = max(len(topics), 1)
        for i, t in enumerate(topics):
            t["publish_on"] = (start + timedelta(days=(i * 7) // n)).isoformat()
        ids = store.save_week(state["week_id"], proposal["niche"], topics)
        log.info("saved %d approved topics for %s", len(ids), state["week_id"])
        return {"saved_ids": ids}

    g = StateGraph(PlanState)
    for name, fn in [("collect_trends", collect_trends), ("score_niches", score_niches),
                     ("choose_niche", choose_niche), ("propose_plan", propose_plan),
                     ("await_approval", await_approval), ("save_plan", save_plan)]:
        g.add_node(name, fn)
    g.add_edge(START, "collect_trends")
    g.add_edge("collect_trends", "score_niches")
    g.add_edge("score_niches", "choose_niche")
    g.add_edge("choose_niche", "propose_plan")
    g.add_edge("propose_plan", "await_approval")
    g.add_conditional_edges("await_approval", route, ["save_plan", "propose_plan", "choose_niche", END])
    g.add_edge("save_plan", END)
    return g.compile(checkpointer=checkpointer)


# ---------------------------------------------------------------- service API used by CLI + bot
Notify = Callable[[str, dict], None]


@contextmanager
def open_graph(**kw):
    conn = sqlite3.connect(settings.checkpoint_db, check_same_thread=False)
    try:
        yield build_planning_graph(SqliteSaver(conn), **kw)
    finally:
        conn.close()


def pending_interrupt(graph, thread_id: str) -> dict | None:
    snap = graph.get_state({"configurable": {"thread_id": thread_id}})
    for task in snap.tasks:
        for intr in task.interrupts:
            return intr.value
    return None


def next_week_start(today: date | None = None) -> date:
    today = today or date.today()
    return today + timedelta(days=(7 - today.weekday()) % 7)  # next Monday (today if Monday)


def _after_step(graph, thread_id: str, notify: Notify) -> dict:
    payload = pending_interrupt(graph, thread_id)
    if payload:
        store.add_pending(thread_id)
        notify(thread_id, payload)
        return {"status": "awaiting_approval", "payload": payload}
    store.remove_pending(thread_id)
    values = graph.get_state({"configurable": {"thread_id": thread_id}}).values
    status = "saved" if values.get("saved_ids") else "rejected"
    return {"status": status, "saved_ids": values.get("saved_ids", [])}


def start_week(notify: Notify, week_start: date | None = None, mode: str | None = None,
               niche: str | None = None, **graph_kw) -> dict:
    """mode/niche override the saved niche mode for this run only (see agent/niche.py)."""
    saved = niches.get_mode()
    if niche:
        mode, niche = "manual", niches.resolve(niche)
    mode = mode or saved["mode"]
    manual = niche or saved["manual_niche"]
    week_start = week_start or next_week_start()
    iso = week_start.isocalendar()
    week_id = f"{iso.year}-W{iso.week:02d}"
    thread_id = f"plan-{week_id}"
    with open_graph(**graph_kw) as graph:
        if pending_interrupt(graph, thread_id):
            log.info("week %s already waiting for approval; re-sending", week_id)
            return _after_step(graph, thread_id, notify)
        graph.invoke({"week_id": week_id, "week_start": week_start.isoformat(), "revisions": 0,
                      "mode": mode, "manual_niche": manual, "feedback": ""},
                     {"configurable": {"thread_id": thread_id}})
        return {"thread_id": thread_id, **_after_step(graph, thread_id, notify)}


def resume_week(thread_id: str, decision: dict, notify: Notify, **graph_kw) -> dict:
    """decision = {"action": "approve"|"revise"|"reject", "feedback": str, "keep": [1,3,...],
                   "niche": str (revise only: switch to this niche, manual mode)}"""
    if decision.get("niche"):
        decision = {**decision, "niche": niches.resolve(decision["niche"])}
    with open_graph(**graph_kw) as graph:
        if not pending_interrupt(graph, thread_id):
            raise RuntimeError(f"{thread_id} is not waiting for approval")
        graph.invoke(Command(resume=decision), {"configurable": {"thread_id": thread_id}})
        return {"thread_id": thread_id, **_after_step(graph, thread_id, notify)}


def format_proposal(payload: dict) -> str:
    p = payload["proposal"]
    rev = f" (revision {payload['revision']})" if payload.get("revision") else ""
    lines = [f"📅 Content plan for week of {payload['week_start']}{rev}",
             f"🎯 Niche ({p.get('mode', 'auto')} mode): {p['niche']}", f"Why: {p['niche_reasoning']}", ""]
    scored = [r for r in p.get("scores", []) if r["available"]]
    if scored:
        lines.append("📊 Reddit niche scores: " + " · ".join(f"{r['niche']} {r['score']}" for r in scored))
        lines.append("")
    for i, t in enumerate(p["topics"], 1):
        lines += [f"{i}. [{t['format']}] {t['title']}",
                  f"   Hook: {t['hook']}",
                  f"   Angle: {t['angle']}",
                  f"   Trend: {t['trend_evidence']}", ""]
    lines.append("Approve all, reject, or reply:\n  keep 1,3,5    → approve only those\n"
                 "  niche <name>  → redo the plan for another niche\n  any other text → revise with that feedback")
    return "\n".join(lines)

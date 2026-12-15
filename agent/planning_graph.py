"""Weekly planning graph.

collect_trends -> propose_plan -> await_approval --approve--> save_plan -> END
                       ^               |  (pauses with interrupt() until you answer,
                       +----revise-----+   state is checkpointed in SQLite)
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
    trend_evidence: str = Field(description="Which trend signal(s) support this topic")


class WeekPlan(BaseModel):
    niche: str = Field(description="The channel niche for this week")
    niche_reasoning: str = Field(description="Why this niche: demand, competition, faceless suitability, ad value")
    topics: list[TopicIdea]


class PlanState(TypedDict, total=False):
    week_id: str
    week_start: str
    signals: list[dict]
    proposal: dict
    feedback: str
    revisions: int
    decision: dict
    saved_ids: list[int]


Planner = Callable[[list[dict], str | None, str, list[str], int], WeekPlan]


# ---------------------------------------------------------------- default LLM planner
PLANNER_PROMPT = """You are the content strategist for a faceless YouTube channel that also posts to
Instagram Reels and Facebook Reels. Videos use AI voiceover, stock footage and captions.

Pick the niche for the coming week and {count} video topics.

Rules:
- Choose the niche ONLY from this list: {niches}
- Current niche: {current}. Prefer keeping it (audiences follow consistency); switch only if the
  trend data clearly favours another niche, and say why.
- Every topic must be tied to the trend signals below and give viewers real value
  (YouTube demonetizes mass-produced, repetitive content).
- Nothing that needs a real person on camera, no medical/financial advice framed as personal advice,
  no misleading claims.
- Default format is "{default_format}".
- Do not repeat these recent titles: {recent}
{feedback}
Trend signals (source | title | extra):
{signals}
"""


def _compact(signals: list[dict], limit: int = 150) -> str:
    lines = []
    for s in signals[:limit]:
        extra = s.get("views") or s.get("traffic") or s.get("score") or ""
        lines.append(f"- {s['source']} | {s['title']} | {extra}")
    return "\n".join(lines) or "- (no trend data available; rely on evergreen topics)"


def llm_planner(signals, current_niche, feedback, recent, count) -> WeekPlan:
    from agent.llm import structured

    prompt = PLANNER_PROMPT.format(
        count=count,
        niches=", ".join(settings.candidate_niches),
        current=current_niche or "none yet",
        default_format=settings.default_format,
        recent="; ".join(recent) or "none",
        feedback=f"\nThe owner REJECTED the previous draft with this feedback; fix it:\n{feedback}\n" if feedback else "",
        signals=_compact(signals),
    )
    return structured(WeekPlan).invoke(prompt)


# ---------------------------------------------------------------- graph
def build_planning_graph(checkpointer, fetch_signals: Callable[[], list[dict]] | None = None,
                         planner: Planner | None = None):
    if fetch_signals is None:
        from agent.trends import collect_signals as fetch_signals
    planner = planner or llm_planner

    def collect_trends(state: PlanState):
        return {"signals": fetch_signals()}

    def propose_plan(state: PlanState):
        plan = planner(
            state.get("signals", []),
            store.get_kv("current_niche"),
            state.get("feedback", ""),
            store.recent_titles(),
            settings.posts_per_week,
        )
        plan.topics = plan.topics[: settings.posts_per_week]
        return {"proposal": plan.model_dump()}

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
        return update

    def route(state: PlanState) -> str:
        action = state["decision"].get("action")
        if action == "approve":
            return "save_plan"
        if action == "revise" and state.get("revisions", 0) <= MAX_REVISIONS:
            return "propose_plan"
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
    g.add_node("collect_trends", collect_trends)
    g.add_node("propose_plan", propose_plan)
    g.add_node("await_approval", await_approval)
    g.add_node("save_plan", save_plan)
    g.add_edge(START, "collect_trends")
    g.add_edge("collect_trends", "propose_plan")
    g.add_edge("propose_plan", "await_approval")
    g.add_conditional_edges("await_approval", route, ["save_plan", "propose_plan", END])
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


def start_week(notify: Notify, week_start: date | None = None, **graph_kw) -> dict:
    week_start = week_start or next_week_start()
    iso = week_start.isocalendar()
    week_id = f"{iso.year}-W{iso.week:02d}"
    thread_id = f"plan-{week_id}"
    with open_graph(**graph_kw) as graph:
        if pending_interrupt(graph, thread_id):
            log.info("week %s already waiting for approval; re-sending", week_id)
            return _after_step(graph, thread_id, notify)
        graph.invoke({"week_id": week_id, "week_start": week_start.isoformat(), "revisions": 0},
                     {"configurable": {"thread_id": thread_id}})
        return {"thread_id": thread_id, **_after_step(graph, thread_id, notify)}


def resume_week(thread_id: str, decision: dict, notify: Notify, **graph_kw) -> dict:
    """decision = {"action": "approve"|"revise"|"reject", "feedback": str, "keep": [1,3,...]}"""
    with open_graph(**graph_kw) as graph:
        if not pending_interrupt(graph, thread_id):
            raise RuntimeError(f"{thread_id} is not waiting for approval")
        graph.invoke(Command(resume=decision), {"configurable": {"thread_id": thread_id}})
        return {"thread_id": thread_id, **_after_step(graph, thread_id, notify)}


def format_proposal(payload: dict) -> str:
    p = payload["proposal"]
    rev = f" (revision {payload['revision']})" if payload.get("revision") else ""
    lines = [f"📅 Content plan for week of {payload['week_start']}{rev}",
             f"🎯 Niche: {p['niche']}", f"Why: {p['niche_reasoning']}", ""]
    for i, t in enumerate(p["topics"], 1):
        lines += [f"{i}. [{t['format']}] {t['title']}",
                  f"   Hook: {t['hook']}",
                  f"   Angle: {t['angle']}",
                  f"   Trend: {t['trend_evidence']}", ""]
    lines.append("Approve all, reject, or reply:\n  keep 1,3,5   → approve only those\n  any other text → revise with that feedback")
    return "\n".join(lines)

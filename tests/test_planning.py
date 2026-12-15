"""Weekly approval flow: pause for approval, revise, approve, save to the calendar.
Runs offline with a fake planner and fake trend data."""

from datetime import date

from agent import store
from agent.planning_graph import TopicIdea, WeekPlan, resume_week, start_week

calls = []


def fake_planner(signals, current_niche, feedback, recent, count):
    calls.append(feedback)
    tag = "v2" if feedback else "v1"
    return WeekPlan(
        niche="science facts", niche_reasoning="strong search demand",
        topics=[TopicIdea(title=f"{tag} topic {i}", hook="h", angle="a", format="short",
                          keywords=["k"], trend_evidence=signals[0]["title"]) for i in range(1, 8)],
    )


def fake_signals():
    return [{"source": "test", "title": "octopus facts"}]


KW = dict(fetch_signals=fake_signals, planner=fake_planner)


def test_pause_revise_approve_save():
    sent = []
    notify = lambda thread, payload: sent.append(payload)  # noqa: E731

    r = start_week(notify, week_start=date(2026, 12, 21), **KW)
    assert r["status"] == "awaiting_approval"
    assert r["thread_id"] == "plan-2026-W52"
    assert sent[-1]["proposal"]["topics"][0]["title"] == "v1 topic 1"
    assert store.latest_pending() == "plan-2026-W52"
    assert store.list_topics() == []  # nothing saved before approval

    r = resume_week(r["thread_id"], {"action": "revise", "feedback": "more ocean topics"}, notify, **KW)
    assert r["status"] == "awaiting_approval"
    assert calls[-1] == "more ocean topics"
    assert sent[-1]["revision"] == 1
    assert sent[-1]["proposal"]["topics"][0]["title"] == "v2 topic 1"

    r = resume_week(r["thread_id"], {"action": "approve", "keep": [1, 2, 3]}, notify, **KW)
    assert r["status"] == "saved"
    topics = sorted(store.list_topics(), key=lambda t: t["publish_on"])
    assert [t["title"] for t in topics] == ["v2 topic 1", "v2 topic 2", "v2 topic 3"]
    assert [t["publish_on"] for t in topics] == ["2026-12-21", "2026-12-23", "2026-12-25"]
    assert store.get_kv("current_niche") == "science facts"
    assert store.latest_pending() is None


def test_reject():
    r = start_week(lambda *_: None, week_start=date(2027, 1, 4), **KW)
    r = resume_week(r["thread_id"], {"action": "reject"}, lambda *_: None, **KW)
    assert r["status"] == "rejected"


def test_parse_reply():
    from agent.telegram_bot import parse_reply

    assert parse_reply("approve") == {"action": "approve"}
    assert parse_reply("keep 1, 3,5") == {"action": "approve", "keep": [1, 3, 5]}
    assert parse_reply("Reject") == {"action": "reject"}
    assert parse_reply("swap topic 4 for something on AI") == {
        "action": "revise", "feedback": "swap topic 4 for something on AI"}

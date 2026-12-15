"""Weekly approval flow: niche choice (auto / manual), pause for approval, revise,
switch niche, approve a subset, save to the calendar. Offline with fakes."""

from datetime import date

from agent import store
from agent.planning_graph import TopicIdea, resume_week, start_week

calls = []

SCORES = [  # what agent.niche.score_niches returns (already sorted best first)
    {"niche": "AI tools & tech explainers", "subreddits": ["ChatGPT"], "available": True, "score": 90,
     "posts": 2, "upvotes": 5000, "comments": 900, "fresh_share": 0.5, "subscribers": 10_000_000, "errors": [],
     "top_posts": [{"subreddit": "ChatGPT", "title": "New model released", "score": 4000, "comments": 700, "url": "u"}]},
    {"niche": "Science facts", "subreddits": ["science"], "available": True, "score": 40,
     "posts": 1, "upvotes": 800, "comments": 100, "fresh_share": 0.0, "subscribers": 30_000_000, "errors": [],
     "top_posts": [{"subreddit": "science", "title": "Octopus study", "score": 800, "comments": 100, "url": "u"}]},
]


def fake_planner(niche, posts, signals, feedback, recent, count):
    calls.append({"niche": niche, "posts": posts, "feedback": feedback})
    tag = "v2" if feedback else "v1"
    return [TopicIdea(title=f"{tag} {niche} {i}", hook="h", angle="a", format="short",
                      keywords=["k"], trend_evidence=posts[0]["title"] if posts else "none") for i in range(1, 8)]


KW = dict(fetch_signals=lambda: [], planner=fake_planner, scorer=lambda: SCORES)


def test_auto_mode_revise_switch_niche_approve():
    store.set_kv("current_niche", "")
    sent = []
    notify = lambda thread, payload: sent.append(payload)  # noqa: E731

    r = start_week(notify, week_start=date(2026, 12, 21), mode="auto", **KW)
    assert r["status"] == "awaiting_approval" and r["thread_id"] == "plan-2026-W52"
    p = sent[-1]["proposal"]
    assert p["niche"] == "AI tools & tech explainers" and p["mode"] == "auto"
    assert "90/100" in p["niche_reasoning"]
    assert [s["niche"] for s in p["scores"]] == ["AI tools & tech explainers", "Science facts"]
    assert calls[-1]["posts"][0]["title"] == "New model released"  # chosen niche's Reddit posts feed the LLM
    assert store.list_topics() == []  # nothing saved before approval

    r = resume_week(r["thread_id"], {"action": "revise", "feedback": "shorter hooks"}, notify, **KW)
    assert calls[-1]["feedback"] == "shorter hooks" and sent[-1]["revision"] == 1
    assert sent[-1]["proposal"]["niche"] == "AI tools & tech explainers"

    # "Use this niche" from the approval screen (name resolved case-insensitively)
    r = resume_week(r["thread_id"], {"action": "revise", "niche": "science"}, notify, **KW)
    p = sent[-1]["proposal"]
    assert p["niche"] == "Science facts" and p["mode"] == "manual"
    assert calls[-1]["posts"][0]["title"] == "Octopus study"

    r = resume_week(r["thread_id"], {"action": "approve", "keep": [1, 2, 3]}, notify, **KW)
    assert r["status"] == "saved"
    topics = sorted(store.list_topics(), key=lambda t: t["publish_on"])
    assert [t["title"] for t in topics] == ["v1 Science facts 1", "v1 Science facts 2", "v1 Science facts 3"]
    assert [t["publish_on"] for t in topics] == ["2026-12-21", "2026-12-23", "2026-12-25"]
    assert store.get_kv("current_niche") == "Science facts"
    assert store.latest_pending() is None


def test_manual_mode_and_reject():
    sent = []
    r = start_week(lambda t, p: sent.append(p), week_start=date(2027, 1, 4), niche="history", **KW)
    assert sent[-1]["proposal"]["niche"] == "History mysteries"
    assert sent[-1]["proposal"]["niche_reasoning"].startswith("Manual mode")
    r = resume_week(r["thread_id"], {"action": "reject"}, lambda *_: None, **KW)
    assert r["status"] == "rejected"


def test_parse_reply():
    from agent.telegram_bot import parse_reply

    assert parse_reply("approve") == {"action": "approve"}
    assert parse_reply("keep 1, 3,5") == {"action": "approve", "keep": [1, 3, 5]}
    assert parse_reply("Reject") == {"action": "reject"}
    assert parse_reply("niche Science facts") == {"action": "revise", "niche": "Science facts"}
    assert parse_reply("swap topic 4 for something on AI") == {
        "action": "revise", "feedback": "swap topic 4 for something on AI"}

"""Reddit niche scoring and auto/manual choice (fake Reddit, no network)."""

import pytest

from agent import niche

NOW = 1_800_000_000
DAY = 86_400


def post(sub, score, comments, age_days):
    return {"subreddit": sub, "title": f"{sub} post {score}", "score": score, "comments": comments,
            "created_utc": NOW - age_days * DAY, "url": f"https://www.reddit.com/r/{sub}/x"}


REDDIT = {  # busy + fresh AI subs, quiet finance, nothing for the rest
    "ChatGPT": [post("ChatGPT", 9000, 1500, 1), post("ChatGPT", 5000, 800, 2)],
    "artificial": [post("artificial", 2000, 300, 1)],
    "personalfinance": [post("personalfinance", 400, 90, 6)],
}
SUBS = {"ChatGPT": 11_000_000, "artificial": 1_000_000, "personalfinance": 20_000_000}


def fake_top(sub):
    return REDDIT.get(sub, [])


def fake_about(sub):
    if sub == "history":
        raise RuntimeError("429 Too Many Requests")
    return {"subscribers": SUBS.get(sub, 0)}


@pytest.fixture
def rows():
    return niche.score_niches(fake_top, fake_about, now=NOW)


def test_scores_rank_and_explain(rows):
    by = {r["niche"]: r for r in rows}
    ai, fin = by["AI tools & tech explainers"], by["Personal finance tips"]
    assert rows[0]["niche"] == "AI tools & tech explainers"
    assert ai["upvotes"] == 16000 and ai["comments"] == 2600 and ai["fresh_share"] == 1.0
    assert 0 <= fin["score"] < ai["score"] <= 100
    assert ai["top_posts"][0]["title"] == "ChatGPT post 9000"
    assert not by["Science facts"]["available"] and by["Science facts"]["score"] is None
    assert any("429" in e for e in by["History mysteries"]["errors"])  # one failing subreddit doesn't crash
    assert niche.last_scores()["rows"][0]["niche"] == rows[0]["niche"]  # saved for the dashboard


def test_auto_picks_best(rows):
    chosen, why = niche.choose_niche(rows, "auto", None, current=None, margin=10)
    assert chosen == "AI tools & tech explainers"
    assert "top Reddit trend score" in why and "16.0k upvotes" in why


def test_auto_keeps_current_within_margin(rows):
    fin = next(r for r in rows if r["niche"] == "Personal finance tips")
    gap = rows[0]["score"] - fin["score"]
    kept, why = niche.choose_niche(rows, "auto", None, current="Personal finance tips", margin=gap + 1)
    assert kept == "Personal finance tips" and "kept" in why
    switched, why = niche.choose_niche(rows, "auto", None, current="Personal finance tips", margin=gap)
    assert switched == "AI tools & tech explainers" and "switching from Personal finance tips" in why


def test_manual_and_no_reddit(rows):
    chosen, why = niche.choose_niche(rows, "manual", "Science facts", current="AI tools & tech explainers")
    assert chosen == "Science facts" and why.startswith("Manual mode")

    empty = niche.score_niches(lambda s: [], lambda s: {}, now=NOW)
    chosen, why = niche.choose_niche(empty, "auto", None, current="Productivity hacks")
    assert chosen == "Productivity hacks" and "no Reddit data" in why


def test_mode_persistence_and_resolve():
    assert niche.set_mode("manual", "personal") == {"mode": "manual", "manual_niche": "Personal finance tips"}
    assert niche.get_mode()["mode"] == "manual"
    assert niche.set_mode("auto")["mode"] == "auto"
    with pytest.raises(ValueError):
        niche.resolve("cooking")
    with pytest.raises(ValueError):
        niche.set_mode("random")

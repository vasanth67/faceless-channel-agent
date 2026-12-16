"""Niche selection from Reddit trends, with auto and manual modes.

Score (0-100, relative to the other niches this week):
    55%  demand     log of upvotes + 2x comments on the subreddits' top posts of the week
    25%  freshness  share of those top posts made in the last 72 h (is it heating up now?)
    20%  audience   log of total subscribers

auto   -> highest score wins, but the current niche is kept unless another beats it by
          `switch_margin` points (consistency matters for a channel)
manual -> you pick the niche; its Reddit posts still feed the topic ideas
"""

from __future__ import annotations

import json
import logging
import math
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Callable

import yaml

from agent import store
from agent.config import ROOT

log = logging.getLogger(__name__)
FRESH_HOURS = 72
W_DEMAND, W_FRESH, W_AUDIENCE = 0.55, 0.25, 0.20


# ---------------------------------------------------------------- config + mode
def load_config() -> dict:
    with open(ROOT / "config" / "niches.yaml") as f:
        return yaml.safe_load(f)


def broll(name: str | None) -> list[str]:
    """Safe, on-theme fallback footage searches for a niche (config/niches.yaml)."""
    return list((load_config()["niches"].get(name or "") or {}).get("broll") or [])


def niche_names() -> list[str]:
    return list(load_config()["niches"])


def get_mode() -> dict:
    """Current mode: saved choice (dashboard / CLI) overrides niches.yaml defaults."""
    cfg = load_config()
    mode = store.get_kv("niche_mode") or cfg.get("mode", "auto")
    manual = store.get_kv("manual_niche") or cfg.get("manual_niche") or niche_names()[0]
    return {"mode": mode, "manual_niche": manual}


def set_mode(mode: str, manual_niche: str | None = None) -> dict:
    if mode not in ("auto", "manual"):
        raise ValueError("mode must be auto or manual")
    store.set_kv("niche_mode", mode)
    if manual_niche:
        store.set_kv("manual_niche", resolve(manual_niche))
    return get_mode()


def resolve(name: str) -> str:
    """Match a niche name case-insensitively, by prefix if unambiguous."""
    names = niche_names()
    low = name.strip().lower()
    exact = [n for n in names if n.lower() == low]
    prefix = [n for n in names if n.lower().startswith(low)]
    if exact or len(prefix) == 1:
        return (exact or prefix)[0]
    raise ValueError(f"Unknown niche {name!r}. Choose one of: {', '.join(names)}")


# ---------------------------------------------------------------- scoring
def _fetch(sub: str, fetch_top, fetch_about) -> tuple[list[dict], int, str | None]:
    try:
        return fetch_top(sub), int(fetch_about(sub).get("subscribers", 0)), None
    except Exception as e:
        log.warning("reddit r/%s failed: %s", sub, e)
        return [], 0, str(e)[:120]


def score_niches(fetch_top: Callable | None = None, fetch_about: Callable | None = None,
                 now: float | None = None) -> list[dict]:
    from agent import trends

    fetch_top = fetch_top or trends.reddit_top
    fetch_about = fetch_about or trends.reddit_about
    now = now or time.time()
    niches = load_config()["niches"]

    subs = sorted({s for n in niches.values() for s in n["subreddits"]})
    with ThreadPoolExecutor(max_workers=6) as pool:
        data = dict(zip(subs, pool.map(lambda s: _fetch(s, fetch_top, fetch_about), subs)))

    rows = []
    for name, n in niches.items():
        posts, subscribers, errors = [], 0, []
        for s in n["subreddits"]:
            p, subs_count, err = data[s]
            posts += p
            subscribers += subs_count
            if err:
                errors.append(f"r/{s}: {err}")
        upvotes = sum(p["score"] for p in posts)
        comments = sum(p["comments"] for p in posts)
        fresh = sum(1 for p in posts if now - p["created_utc"] <= FRESH_HOURS * 3600)
        top = sorted(posts, key=lambda p: p["score"] + 2 * p["comments"], reverse=True)
        rows.append({
            "niche": name, "subreddits": n["subreddits"], "available": bool(posts),
            "posts": len(posts), "upvotes": upvotes, "comments": comments,
            "fresh_share": round(fresh / len(posts), 2) if posts else 0.0,
            "subscribers": subscribers, "errors": errors,
            "top_posts": [{k: p[k] for k in ("subreddit", "title", "score", "comments", "url")} for p in top[:12]],
        })

    live = [r for r in rows if r["available"]]

    def norm(vals):
        lo, hi = min(vals), max(vals)
        return [1.0 if hi == lo else (v - lo) / (hi - lo) for v in vals]

    if live:
        demand = norm([math.log10(1 + r["upvotes"] + 2 * r["comments"]) for r in live])
        audience = norm([math.log10(1 + r["subscribers"]) for r in live])
        for r, d, a in zip(live, demand, audience):
            r["score"] = round(100 * (W_DEMAND * d + W_FRESH * r["fresh_share"] + W_AUDIENCE * a))
    for r in rows:
        r.setdefault("score", None)
    rows.sort(key=lambda r: (r["score"] is not None, r["score"] or 0), reverse=True)
    store.set_kv("last_niche_scores", json.dumps({"at": now, "rows": rows}))
    return rows


def last_scores() -> dict | None:
    raw = store.get_kv("last_niche_scores")
    return json.loads(raw) if raw else None


# ---------------------------------------------------------------- choice
def _k(n: int) -> str:
    return f"{n / 1000:.1f}k" if n >= 1000 else str(n)


def _stats(r: dict) -> str:
    subs = ", ".join(f"r/{s}" for s in r["subreddits"][:3])
    return (f"{_k(r['upvotes'])} upvotes and {_k(r['comments'])} comments on this week's top posts in {subs}; "
            f"{round(100 * r['fresh_share'])}% posted in the last {FRESH_HOURS} h")


def choose_niche(rows: list[dict], mode: str, manual_niche: str | None,
                 current: str | None, margin: int | None = None) -> tuple[str, str]:
    """Returns (niche, human-readable reasoning)."""
    margin = load_config().get("switch_margin", 10) if margin is None else margin
    by_name = {r["niche"]: r for r in rows}

    if mode == "manual":
        r = by_name.get(manual_niche)
        extra = f" Reddit this week: {_stats(r)} (score {r['score']}/100)." if r and r["available"] else ""
        return manual_niche, f"Manual mode: you chose {manual_niche}.{extra}"

    live = [r for r in rows if r["available"]]
    if not live:
        names = [r["niche"] for r in rows] or niche_names()
        fallback = current if current in names else names[0]
        return fallback, (f"Auto mode, but no Reddit data this week (connect a free Reddit app in .env). "
                          f"Kept {fallback}. Switch to manual mode to pick a niche yourself.")

    best = live[0]
    cur = by_name.get(current)
    if cur and cur["available"] and cur is not best and best["score"] - cur["score"] < margin:
        return cur["niche"], (f"Auto mode: kept {cur['niche']} (score {cur['score']}/100). "
                              f"{best['niche']} leads with {best['score']}, but by less than {margin} points, "
                              f"and staying consistent helps the channel. Reddit: {_stats(cur)}.")
    switched = f" (switching from {current})" if current and current != best["niche"] else ""
    runner = f" Next best: {live[1]['niche']} at {live[1]['score']}." if len(live) > 1 else ""
    return best["niche"], (f"Auto mode: {best['niche']} has the top Reddit trend score, {best['score']}/100"
                           f"{switched}. {_stats(best)}.{runner}")

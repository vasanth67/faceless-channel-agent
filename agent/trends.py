"""Free trend sources. Each one fails soft: a broken source just returns []."""

from __future__ import annotations

import logging
import xml.etree.ElementTree as ET

import httpx

from agent.config import settings

log = logging.getLogger(__name__)
UA = {"User-Agent": "faceless-agent/0.1 (trend research)"}


def youtube_trending(region: str, max_results: int = 50) -> list[dict]:
    """Most popular videos right now. Costs 1 unit of the free 10,000/day quota."""
    if not settings.youtube_api_key:
        return []
    r = httpx.get(
        "https://www.googleapis.com/youtube/v3/videos",
        params={
            "part": "snippet,statistics",
            "chart": "mostPopular",
            "regionCode": region,
            "maxResults": max_results,
            "key": settings.youtube_api_key,
        },
        timeout=20,
    )
    r.raise_for_status()
    return [
        {
            "source": "youtube",
            "title": it["snippet"]["title"],
            "channel": it["snippet"]["channelTitle"],
            "views": int(it["statistics"].get("viewCount", 0)),
            "tags": it["snippet"].get("tags", [])[:8],
        }
        for it in r.json().get("items", [])
    ]


def google_trends(region: str) -> list[dict]:
    """Daily trending searches from Google Trends' public RSS feed (no key)."""
    r = httpx.get(f"https://trends.google.com/trending/rss?geo={region}", headers=UA, timeout=20)
    r.raise_for_status()
    ns = {"ht": "https://trends.google.com/trending/rss"}
    out = []
    for item in ET.fromstring(r.content).iter("item"):
        traffic = item.findtext("ht:approx_traffic", default="", namespaces=ns)
        news = [n.findtext("ht:news_item_title", default="", namespaces=ns) for n in item.findall("ht:news_item", ns)]
        out.append({"source": "google_trends", "title": item.findtext("title"), "traffic": traffic, "news": news[:2]})
    return out


_reddit_token: str | None = None


def reddit_connected() -> bool:
    return bool(settings.reddit_client_id and settings.reddit_client_secret)


def _reddit_auth() -> str:
    """App-only OAuth token. Reddit blocks anonymous requests (403 / login page), but a free
    'script' app works: reddit.com/prefs/apps -> create app -> type 'script'."""
    global _reddit_token
    if _reddit_token is None:
        r = httpx.post(
            "https://www.reddit.com/api/v1/access_token",
            data={"grant_type": "client_credentials"},
            auth=(settings.reddit_client_id, settings.reddit_client_secret),
            headers=UA, timeout=20,
        )
        r.raise_for_status()
        _reddit_token = r.json()["access_token"]
    return _reddit_token


def _reddit_get(path: str, **params) -> dict:
    r = httpx.get(f"https://oauth.reddit.com{path}", params=params,
                  headers={**UA, "Authorization": f"Bearer {_reddit_auth()}"}, timeout=20)
    r.raise_for_status()
    return r.json()


def reddit_top(subreddit: str, limit: int = 25) -> list[dict]:
    """Top posts of the week from a subreddit (needs a free Reddit app, see _reddit_auth)."""
    if not reddit_connected():
        return []
    return [
        {"source": f"reddit/r/{subreddit}", "subreddit": subreddit, "title": d["title"],
         "score": d["score"], "comments": d["num_comments"], "created_utc": d["created_utc"],
         "url": f"https://www.reddit.com{d['permalink']}"}
        for d in (c["data"] for c in _reddit_get(f"/r/{subreddit}/top", t="week", limit=limit)["data"]["children"])
        if not d.get("stickied") and not d.get("over_18")
    ]


def reddit_about(subreddit: str) -> dict:
    """Community size, used as the audience part of a niche's score."""
    if not reddit_connected():
        return {}
    d = _reddit_get(f"/r/{subreddit}/about")["data"]
    return {"subscribers": d.get("subscribers") or 0}


def collect_signals() -> list[dict]:
    jobs = [("youtube", lambda: youtube_trending(settings.trend_region)),
            ("google_trends", lambda: google_trends(settings.trend_region))]
    # Reddit is used per niche in agent/niche.py

    signals: list[dict] = []
    for name, fn in jobs:
        try:
            got = fn()
            log.info("trend source %s: %d items", name, len(got))
            signals.extend(got)
        except Exception as e:  # one dead source must not kill the weekly plan
            log.warning("trend source %s failed: %s", name, e)
    return signals

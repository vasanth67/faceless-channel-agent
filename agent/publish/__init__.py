"""Publishers. Each takes a rendered file + metadata and returns (remote_id, url)."""

from __future__ import annotations

import logging

from agent import store
from agent.config import load_platforms

log = logging.getLogger(__name__)


def _publisher(name: str):
    if name == "youtube":
        from agent.publish import youtube
        return youtube.publish
    if name == "instagram":
        from agent.publish import instagram
        return instagram.publish
    if name == "facebook":
        from agent.publish import facebook
        return facebook.publish
    raise NotImplementedError(f"no publisher for {name}")


def publish_all(topic: dict, script: dict, outputs: dict[str, str]) -> dict[str, str]:
    presets = load_platforms()
    done = store.posted_platforms(topic["id"])
    published: dict[str, str] = {}
    for platform, path in outputs.items():
        if platform in done:
            continue
        meta = {
            "title": script["title"],
            "description": script["description"],
            "tags": script["tags"],
            "is_short": topic["format"] == "short",
            "platform": platform,
        }
        try:
            remote_id, url = _publisher(presets[platform]["publisher"])(path, meta)
        except NotImplementedError as e:
            log.info("skip %s: %s", platform, e)
            continue
        except Exception:
            log.exception("publishing to %s failed (will retry next run)", platform)
            continue
        store.record_post(topic["id"], platform, remote_id, url)
        published[platform] = url
        log.info("published %s -> %s", platform, url)
    return published

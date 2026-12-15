"""Free B-roll from the Pexels API. Without a key (or when nothing matches),
a placeholder gradient clip is generated so the pipeline still runs."""

from __future__ import annotations

import logging
import random
from pathlib import Path

import httpx

from agent.config import settings
from agent.media import ffmpeg

log = logging.getLogger(__name__)
PALETTE = ["0x0f172a", "0x1e293b", "0x312e81", "0x134e4a", "0x3f1d38", "0x1c1917"]


def fetch_clip(query: str, portrait: bool, cache_dir: Path, used: set[int]) -> Path | None:
    if not settings.pexels_api_key:
        return None
    r = httpx.get(
        "https://api.pexels.com/videos/search",
        params={"query": query, "orientation": "portrait" if portrait else "landscape",
                "per_page": 15, "size": "medium"},
        headers={"Authorization": settings.pexels_api_key},
        timeout=30,
    )
    r.raise_for_status()
    target_w = 1080 if portrait else 1920
    for video in r.json().get("videos", []):
        if video["id"] in used or video["duration"] < 3:
            continue
        files = [f for f in video["video_files"] if f.get("file_type") == "video/mp4" and f.get("width")]
        if not files:
            continue
        # smallest file that is still at least target width, else the largest
        big_enough = [f for f in files if f["width"] >= target_w]
        best = min(big_enough, key=lambda f: f["width"]) if big_enough else max(files, key=lambda f: f["width"])
        path = cache_dir / f"pexels_{video['id']}_{best['width']}.mp4"
        if not path.exists():
            cache_dir.mkdir(parents=True, exist_ok=True)
            with httpx.stream("GET", best["link"], timeout=120, follow_redirects=True) as s:
                s.raise_for_status()
                with open(path, "wb") as f:
                    for chunk in s.iter_bytes():
                        f.write(chunk)
        used.add(video["id"])
        return path
    return None


def placeholder_clip(out: Path, width: int, height: int, seconds: float, seed: int) -> Path:
    rnd = random.Random(seed)
    c0, c1 = rnd.sample(PALETTE, 2)
    ffmpeg.run(["-f", "lavfi", "-i",
                f"gradients=s={width}x{height}:d={seconds:.2f}:c0={c0}:c1={c1}:speed=0.02:r=30",
                "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", out])
    return out


def clip_for_scene(query: str, portrait: bool, seconds: float, width: int, height: int,
                   work: Path, idx: int, used: set[int]) -> Path:
    try:
        clip = fetch_clip(query, portrait, settings.data_dir / "stock_cache", used)
        if clip:
            return clip
        log.info("no stock clip for %r, using placeholder", query)
    except Exception as e:
        log.warning("Pexels lookup failed for %r: %s", query, e)
    return placeholder_clip(work / f"placeholder_{idx:02d}.mp4", width, height, seconds + 0.5, idx)

"""B-roll for each scene, all free:

1. Pexels stock video (needs a free PEXELS_API_KEY), best quality.
2. A free photo (no key) from Openverse (Flickr, Wikimedia, museums...), else Wikimedia Commons,
   turned into a clip with slow motion. Only licences that allow commercial reuse AND changes
   (CC0, public domain, CC BY, CC BY-SA) are used; credits go into the video description.
3. A gradient placeholder, so the pipeline never stops.
"""

from __future__ import annotations

import logging
import random
import re
import time
from pathlib import Path

import httpx

from agent.config import settings
from agent.media import ffmpeg

log = logging.getLogger(__name__)
PALETTE = ["0x0f172a", "0x1e293b", "0x312e81", "0x134e4a", "0x3f1d38", "0x1c1917"]
UA = {"User-Agent": "faceless-channel-agent/0.1 (open-source video tool; https://github.com/)"}
COMMONS_API = "https://commons.wikimedia.org/w/api.php"
# Licences that allow reuse in monetised videos (with attribution where required).
OK_LICENCES = ("cc0", "public domain", "pd", "cc by", "cc-by", "cc by-sa", "cc-by-sa")
SKIP_TITLES = re.compile(
    r"\b(map|logo|diagram|flag|coat of arms|icon|seal|svg|signature|scan|page|stamps?|poster|postcard|"
    r"illustration|drawing|painting|engraving|cartoon|screenshot|book|cover|label|banner|sign|text|"
    r"chart|graph|infographic|meme|no known restrictions|"
    r"1[0-8]\d\d|19[0-8]\ds?|1[0-9]00s|ca\.)\b", re.I)  # old archive photos ("ca. 1911", "early 1900s") look out of place
# Never show identifiable people: it's a faceless channel, and a stranger's or a politician's
# photo under unrelated narration is misleading (and a legal risk).
PEOPLE = {"owner", "someone", "speaker", "leader", "president", "minister", "politician", "ceo",
          "celebrity", "actor", "actress", "singer", "player", "soldier", "soldiers", "officer", "police",
          "protest", "protester", "army", "military", "war", "fight", "speech", "election", "refugee",
          "funeral", "victim", "gun", "weapon", "rally", "parliament", "senator", "king", "queen", "prince",
          # events and officials almost always mean identifiable people
          "conference", "seminar", "meeting", "festival", "ceremony", "visit", "visits", "summit", "workshop",
          "event", "party", "secretary", "official", "delegation", "award", "graduation", "community", "team",
          "lt", "col", "colonel", "general", "sergeant", "captain", "scientist", "scientists", "researcher",
          "researchers", "doctor", "nurse", "engineer", "employee", "staff", "volunteer", "volunteers",
          "squadron", "airman", "airmen", "marine", "marines", "navy", "sailor", "troops", "guard",
          "people", "person", "man", "woman", "men", "women", "girl", "boy", "child", "children", "kids",
          "family", "portrait", "selfie", "wedding", "crowd", "couple", "bride", "groom", "model", "face",
          "guy", "lady", "friends", "baby", "teen", "student", "students", "traders", "trader", "worker"}


# ---------------------------------------------------------------- 1. Pexels video
def fetch_clip(query: str, portrait: bool, cache_dir: Path, used: set) -> Path | None:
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


# ---------------------------------------------------------------- 2. Wikimedia Commons photo
def _plain(html: str) -> str:
    return re.sub(r"<[^>]+>", "", html or "").strip()


def _get(url: str, tries: int = 4, **kw) -> httpx.Response:
    """GET with polite back-off: Wikimedia sometimes answers 429 for a few seconds."""
    for attempt in range(tries):
        r = httpx.get(url, headers=UA, follow_redirects=True, **kw)
        if r.status_code not in (429, 502, 503, 504) or attempt == tries - 1:
            r.raise_for_status()
            return r
        wait = float(r.headers.get("retry-after") or 2 ** attempt)
        log.info("Wikimedia busy (%s), retrying in %.0fs", r.status_code, min(wait, 10))
        time.sleep(min(wait, 10))
    raise AssertionError("unreachable")


_last_search = 0.0
BUSY_CODES = {"cirrussearch-too-busy-error", "ratelimited", "maxlag", "internal_api_error_DBQueryTimeoutError"}


def _search_json(params: dict, tries: int = 3) -> dict:  # a backup source: don't wait a minute on it
    """Commons search, spaced >= 1.5 s apart; its search engine sometimes answers 'too busy'
    with HTTP 200, so that is retried like a 429."""
    global _last_search
    for attempt in range(tries):
        time.sleep(max(0.0, 1.5 - (time.time() - _last_search)))
        _last_search = time.time()
        j = _get(COMMONS_API, timeout=30, params=params).json()
        code = j.get("error", {}).get("code")
        if code not in BUSY_CODES:
            if code:
                raise RuntimeError(f"Wikimedia API error: {code}")
            return j
        log.info("Wikimedia search busy, retrying in %ds", 2 ** (attempt + 1))
        time.sleep(2 ** (attempt + 1))
    raise RuntimeError("Wikimedia search stayed busy")


def commons_search(query: str, limit: int = 20) -> list[dict]:
    """Photos for a query, best candidates first. Each: id, title, url, width, height, author, licence, page.
    Results are cached on disk per query, so re-renders don't search again."""
    import json

    cache = settings.data_dir / "stock_cache" / "commons_search"
    key = cache / (re.sub(r"[^a-z0-9]+", "_", query.lower()).strip("_")[:80] + ".json")
    if key.exists():
        return json.loads(key.read_text())
    j = _search_json({
        "action": "query", "format": "json", "generator": "search", "gsrnamespace": 6,
        "gsrsearch": query, "gsrlimit": limit, "prop": "imageinfo",
        "iiprop": "url|size|mime|extmetadata", "iiurlwidth": 1920,
    })
    pages = sorted(j.get("query", {}).get("pages", {}).values(), key=lambda p: p.get("index", 99))
    out = []
    for p in pages:
        ii = (p.get("imageinfo") or [{}])[0]
        meta = ii.get("extmetadata", {})
        licence = _plain(meta.get("LicenseShortName", {}).get("value", ""))
        if ii.get("mime") not in ("image/jpeg", "image/png", "image/webp"):
            continue
        if min(ii.get("width", 0), ii.get("height", 0)) < 700 or SKIP_TITLES.search(p["title"]):
            continue
        if not licence.lower().startswith(OK_LICENCES) or "nc" in licence.lower().split("-"):
            continue
        out.append({
            "id": f"commons:{p['pageid']}", "title": p["title"].removeprefix("File:"),
            "url": ii.get("thumburl") or ii["url"], "width": ii["width"], "height": ii["height"],
            "author": _plain(meta.get("Artist", {}).get("value", "")) or "unknown",
            "licence": licence, "page": ii.get("descriptionurl", ""),
        })
    cache.mkdir(parents=True, exist_ok=True)
    key.write_text(json.dumps(out))
    return out


OPENVERSE_API = "https://api.openverse.org/v1/images/"


def openverse_search(query: str, limit: int = 20) -> list[dict]:
    """Same shape as commons_search. Openverse is reliable and its photos are more 'stock-like'."""
    import json

    cache = settings.data_dir / "stock_cache" / "openverse_search"
    key = cache / (re.sub(r"[^a-z0-9]+", "_", query.lower()).strip("_")[:80] + ".json")
    if key.exists():
        return json.loads(key.read_text())
    r = _get(OPENVERSE_API, timeout=40, params={
        "q": query, "page_size": limit, "license": "cc0,pdm,by,by-sa", "mature": "false",
        "category": "photograph",
        "excluded_source": "stocksnap",  # blocks direct downloads (403)
    })
    out = []
    for x in r.json().get("results", []):
        w, h = x.get("width") or 0, x.get("height") or 0
        if min(w, h) < 600 or max(w, h) < 900 or SKIP_TITLES.search(x.get("title") or ""):
            continue
        out.append({
            "id": f"openverse:{x['id']}", "title": (x.get("title") or "photo").strip(),
            "url": x["url"], "width": w, "height": h,
            "author": x.get("creator") or "unknown",
            "licence": f"CC {x['license'].upper()} {x.get('license_version') or ''}".strip()
                       if x["license"] not in ("cc0", "pdm") else x["license"].upper(),
            "page": x.get("foreign_landing_url") or x.get("detail_url") or "",
            "tags": [t["name"] for t in (x.get("tags") or []) if t.get("name")][:30],
        })
    cache.mkdir(parents=True, exist_ok=True)
    key.write_text(json.dumps(out))
    return out


def photo_search(query: str) -> list[dict]:
    """Openverse first; Wikimedia Commons if Openverse is down or finds nothing."""
    try:
        found = openverse_search(query)
        if found:
            return found
    except Exception as e:
        log.warning("Openverse lookup failed for %r: %s", query, e)
    return commons_search(query)


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]+", text.lower()) if len(w) > 2}


def rank(cands: list[dict], query: str, context: list[str] | None = None) -> list[dict]:
    """Search engines match words, not meaning ('octopus' -> a fungus, 'ocean reef' -> a golf club,
    'chat' -> a cat). Keep only photos whose title or tags contain a word from the search, drop
    people / news / old archive photos, then rank: tags (what is IN the photo) count most, topic
    words break ties, and the search engine's order is kept otherwise."""
    q, ctx = _words(query), _words(" ".join(context or [])) - _words(query)
    kept = []
    for c in cands:
        title, tags = _words(c["title"]), _words(" ".join(c.get("tags", [])))
        if SKIP_TITLES.search(c["title"]) or (title | tags) & PEOPLE:
            continue
        hits = 3 * len(q & tags) + len(q & title)
        # one-word searches are ambiguous ("chat" = a cat in French, "siri" = a talk series):
        # then the word must be in the tags (what the photo shows), not only in the title
        topical = len(ctx & (title | tags))
        if not hits or (len(q) == 1 and ((tags and not q & tags) or (ctx and not topical))):
            continue  # ...and must also relate to the video's topic, else use the niche's safe B-roll
        kept.append((hits + 2 * topical, c))
    kept.sort(key=lambda sc: sc[0], reverse=True)  # stable: ties keep relevance order
    return [c for _, c in kept]


def prefetch(queries: list[str], workers: int = 3) -> None:
    """Run the slow photo searches (~10 s each) in parallel; results land in the on-disk cache."""
    from concurrent.futures import ThreadPoolExecutor

    def one(q):
        try:
            photo_search(q)
        except Exception as e:
            log.info("prefetch %r failed: %s", q, e)
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, dict.fromkeys(q for q in queries if q)))


def fetch_photo(query: str, cache_dir: Path, used: set, search=None,
                context: list[str] | None = None) -> tuple[Path, dict] | None:
    for cand in rank((search or photo_search)(query), query, context):
        title_key = "title:" + cand["title"].lower()
        if cand["id"] in used or title_key in used:  # same title = usually the same shot re-uploaded
            continue
        ext = ".png" if cand["url"].lower().endswith(".png") else ".jpg"
        path = cache_dir / f"{cand['id'].replace(':', '_')}{ext}"
        if not path.exists():
            try:
                data = _get(cand["url"], tries=2, timeout=60).content
            except Exception as e:  # dead link / hotlink blocked: try the next photo
                log.info("skipping photo %s: %s", cand["url"][:80], e)
                continue
            cache_dir.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        used.update({cand["id"], title_key})
        return path, cand
    return None


def ken_burns(image: Path, out: Path, width: int, height: int, seconds: float, seed: int,
              src_size: tuple[int, int] | None = None) -> Path:
    """Still photo -> clip with slow motion.

    If the photo roughly matches the frame shape, it fills the frame with a slow pan + zoom.
    Otherwise (e.g. a landscape photo in a 9:16 Short) it is shown sharp at full width over a
    blurred, zoomed copy of itself, instead of being blown up 3x and going soft.
    """
    frames = max(int(seconds * 30), 1)
    rnd = random.Random(seed)
    zoom_in = rnd.random() < 0.6
    z = f"min(1.0+0.12*on/{frames},1.12)" if zoom_in else f"max(1.12-0.12*on/{frames},1.0)"
    sw, sh = src_size or _image_size(image)
    fills = abs((sw / sh) / (width / height) - 1) < 0.45   # close enough to crop without losing the subject
    if fills:
        # zoompan on a 2x canvas keeps the motion smooth (no pixel jitter)
        cw, ch = width * 2, height * 2
        x = f"(iw-iw/zoom)*{'on' if rnd.random() < 0.5 else f'({frames}-on)'}/{frames}"
        vf = (f"scale={cw}:{ch}:force_original_aspect_ratio=increase,crop={cw}:{ch},"
              f"zoompan=z='{z}':x='{x}':y='(ih-ih/zoom)/2':d={frames}:s={width}x{height}:fps=30,"
              f"unsharp=5:5:0.6,format=yuv420p")
        ffmpeg.run(["-loop", "1", "-i", image, "-vf", vf, "-frames:v", frames,
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", out])
        return out
    # fit inside, over a blurred fill; the foreground slowly zooms
    fw, fh = (width, round(width * sh / sw / 2) * 2) if sw / sh > width / height else \
             (round(height * sw / sh / 2) * 2, height)
    fg = (f"[f]scale={fw * 2}:{fh * 2},zoompan=z='{z}':x='(iw-iw/zoom)/2':y='(ih-ih/zoom)/2':"
          f"d={frames}:s={fw}x{fh}:fps=30,unsharp=5:5:0.5[fg]")
    bg = (f"[b]scale={width // 4}:{height // 4}:force_original_aspect_ratio=increase,"
          f"crop={width // 4}:{height // 4},gblur=sigma=6,scale={width}:{height},"
          f"eq=brightness=-0.12:saturation=1.1,loop=loop=-1:size=1,fps=30[bg]")
    graph = f"[0:v]split[f][b];{fg};{bg};[bg][fg]overlay=(W-w)/2:(H-h)/2:shortest=1,format=yuv420p[v]"
    ffmpeg.run(["-loop", "1", "-i", image, "-filter_complex", graph, "-map", "[v]", "-frames:v", frames,
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", out])
    return out


def _image_size(image: Path) -> tuple[int, int]:
    from PIL import Image

    with Image.open(image) as im:
        return im.size


# ---------------------------------------------------------------- 3. placeholder
def placeholder_clip(out: Path, width: int, height: int, seconds: float, seed: int) -> Path:
    rnd = random.Random(seed)
    c0, c1 = rnd.sample(PALETTE, 2)
    ffmpeg.run(["-f", "lavfi", "-i",
                f"gradients=s={width}x{height}:d={seconds:.2f}:c0={c0}:c1={c1}:speed=0.02:r=30",
                "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", out])
    return out


def credit_line(c: dict) -> str:
    return f'"{c["title"]}" by {c["author"]} ({c["licence"]}) {c["page"]}'.strip()


def clip_for_scene(query: str, portrait: bool, seconds: float, width: int, height: int,
                   work: Path, idx: int, used: set, credits: list | None = None,
                   fallback_queries: list[str] | None = None, context: list[str] | None = None) -> Path:
    cache = settings.data_dir / "stock_cache"
    try:
        clip = fetch_clip(query, portrait, cache, used)
        if clip:
            return clip
    except Exception as e:
        log.warning("Pexels lookup failed for %r: %s", query, e)
    # the scene's own search first, then safe on-theme B-roll for the niche (config/niches.yaml).
    # Single loose words are NOT tried: "chat" finds cats, "graph" finds blankets.
    for q in dict.fromkeys(x for x in [query, *(fallback_queries or [])] if x and len(x) > 2):
        try:
            got = fetch_photo(q, cache, used, context=context)
        except Exception as e:
            log.warning("photo lookup failed for %r: %s", q, e)
            continue
        if got:
            photo, cand = got
            log.info("scene %d: photo %r for %r", idx + 1, cand["title"][:60], q)
            if credits is not None:
                credits.append(cand)
            return ken_burns(photo, work / f"photo_{idx:02d}.mp4", width, height, seconds + 0.5, idx)
    log.info("no footage for %r, using placeholder", query)
    return placeholder_clip(work / f"placeholder_{idx:02d}.mp4", width, height, seconds + 0.5, idx)

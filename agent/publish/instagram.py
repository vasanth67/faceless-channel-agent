"""Instagram Reels via the Instagram Graph API (Facebook Login flow). Setup: see meta.py.

Flow: create REELS container (resumable) -> upload file to rupload.facebook.com
      -> poll status_code until FINISHED -> media_publish -> read permalink.
"""

from __future__ import annotations

from agent.publish import meta

CAPTION_LIMIT = 2200
MAX_HASHTAGS = 30


def build_caption(m: dict) -> str:
    tags = " ".join("#" + "".join(ch for ch in t if ch.isalnum()) for t in m["tags"][:MAX_HASHTAGS])
    return f"{m['title']}\n\n{m['description']}\n\n{tags}".strip()[:CAPTION_LIMIT]


def publish(path: str, m: dict) -> tuple[str, str]:
    cfg = meta.load_config()
    ig, token = cfg.get("ig_user_id"), cfg["page_token"]
    if not ig:
        raise meta.MetaError("No Instagram professional account is linked to your Page; see meta.py setup")

    container = meta.graph("POST", f"{ig}/media", token,
                           media_type="REELS", upload_type="resumable", caption=build_caption(m))
    cid = container["id"]
    upload_url = container.get("uri") or f"https://rupload.facebook.com/ig-api-upload/{meta.version()}/{cid}"
    meta.rupload(upload_url, token, path)

    def finished():
        status = meta.graph("GET", cid, token, fields="status_code,status").get("status_code")
        if status in ("ERROR", "EXPIRED"):
            raise meta.MetaError(f"Instagram processing {status} for container {cid}")
        return status == "FINISHED"

    meta.wait_until(finished, "Instagram to process the Reel")
    media_id = meta.graph("POST", f"{ig}/media_publish", token, creation_id=cid)["id"]
    permalink = meta.graph("GET", media_id, token, fields="permalink").get("permalink", "")
    return media_id, permalink

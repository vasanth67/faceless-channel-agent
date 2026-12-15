"""Facebook Page Reels via the Graph API. Setup: see meta.py.

Flow: video_reels upload_phase=start -> upload file to rupload.facebook.com
      -> upload_phase=finish (video_state=PUBLISHED) -> poll status until published.
Reels must be 3-90 seconds (config/platforms.yaml trims to 90).
"""

from __future__ import annotations

from agent.publish import meta


def publish(path: str, m: dict) -> tuple[str, str]:
    cfg = meta.load_config()
    page, token = cfg["page_id"], cfg["page_token"]

    start = meta.graph("POST", f"{page}/video_reels", token, upload_phase="start")
    video_id = start["video_id"]
    upload_url = f"https://rupload.facebook.com/video-upload/{meta.version()}/{video_id}"
    meta.rupload(upload_url, token, path)

    tags = " ".join("#" + "".join(ch for ch in t if ch.isalnum()) for t in m["tags"][:5])
    meta.graph("POST", f"{page}/video_reels", token,
               upload_phase="finish", video_id=video_id, video_state="PUBLISHED",
               title=m["title"][:255], description=f"{m['description']}\n\n{tags}".strip(),
               is_ai_generated="true")  # AI voice/visuals disclosure

    def published():
        status = meta.graph("GET", video_id, token, fields="status").get("status", {})
        if status.get("video_status") in ("error", "expired", "upload_failed"):
            raise meta.MetaError(f"Facebook Reel {video_id} failed: {status}")
        phase = status.get("publishing_phase", {})
        if phase.get("status") == "error":
            raise meta.MetaError(f"Facebook Reel {video_id} publishing error: {status}")
        return phase.get("status") == "completed" or phase.get("publish_status") == "published"

    meta.wait_until(published, "Facebook to publish the Reel")
    return video_id, f"https://www.facebook.com/reel/{video_id}"

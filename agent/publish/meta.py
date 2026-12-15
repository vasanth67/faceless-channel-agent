"""Shared Meta Graph API plumbing for Instagram and Facebook Reels (free).

One-time setup (about 15 minutes):
  1. Instagram: switch your account to Professional (Creator or Business) and link it to
     a Facebook Page you manage (Instagram app -> Settings -> Account type / Linked accounts).
  2. developers.facebook.com -> My Apps -> Create app -> type "Business".
     Add products "Facebook Login for Business" and "Instagram" (API setup with Facebook login).
     Put the App ID and App Secret in .env (META_APP_ID / META_APP_SECRET).
  3. Graph API Explorer (developers.facebook.com/tools/explorer): pick your app, "Get User
     Access Token" with these permissions:
        pages_show_list, pages_read_engagement, pages_manage_posts,
        instagram_basic, instagram_content_publish
     Copy the token.
  4. python -m agent.cli meta-setup        (paste the token when asked)
     This swaps it for a long-lived token, finds your Page and linked Instagram account,
     and stores a non-expiring Page token in data/meta.json.

While your app is in Development mode, Meta's docs say data it creates (e.g. test posts)
"can only be seen by role users" until the app is switched to Live. Going Live with these
permissions requires Meta App Review.

Limits (Meta docs, checked Dec 2026): Instagram 100 API posts / 24 h, Facebook Page
30 Reels / 24 h. Graph API version is configurable via META_GRAPH_VERSION.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import httpx

from agent.config import settings

GRAPH = "https://graph.facebook.com"
POLL_SECONDS = 20       # tests set this to 0
MAX_POLLS = 30          # ~10 minutes


class MetaError(RuntimeError):
    pass


def version() -> str:
    return os.getenv("META_GRAPH_VERSION", "v27.0")


def _config_path() -> Path:
    return settings.data_dir / "meta.json"


def load_config() -> dict:
    p = _config_path()
    if not p.exists():
        raise MetaError("Meta not set up. Run: python -m agent.cli meta-setup")
    return json.loads(p.read_text())


def client() -> httpx.Client:  # patched in tests
    return httpx.Client(timeout=httpx.Timeout(60, read=600))


def _check(r: httpx.Response) -> dict:
    try:
        data = r.json()
    except ValueError:
        data = {}
    if r.is_error or "error" in data:
        err = data.get("error", {})
        raise MetaError(f"Graph API {r.status_code}: {err.get('message') or r.text[:300]} "
                        f"(code {err.get('code')}, subcode {err.get('error_subcode')})")
    return data


def graph(method: str, path: str, token: str, **params) -> dict:
    with client() as c:
        r = c.request(method, f"{GRAPH}/{version()}/{path.lstrip('/')}",
                      params=params if method == "GET" else None,
                      data=params if method != "GET" else None,
                      headers={"Authorization": f"Bearer {token}"})
    return _check(r)


def rupload(url: str, token: str, video: str) -> dict:
    """Upload a local file to Meta's resumable upload host in one request."""
    size = os.path.getsize(video)
    with open(video, "rb") as f, client() as c:
        r = c.post(url, content=f.read(), headers={
            "Authorization": f"OAuth {token}",
            "offset": "0",
            "file_size": str(size),
            "Content-Type": "application/octet-stream",
        })
    data = _check(r)
    if not data.get("success"):
        raise MetaError(f"upload failed: {data}")
    return data


def wait_until(check, what: str):
    """Poll check() until it returns a truthy value; it raises MetaError on failure."""
    for _ in range(MAX_POLLS):
        result = check()
        if result:
            return result
        time.sleep(POLL_SECONDS)
    raise MetaError(f"timed out waiting for {what}")


# ---------------------------------------------------------------- setup
def setup(short_token: str, page_id: str | None = None) -> dict:
    app_id, app_secret = os.getenv("META_APP_ID", ""), os.getenv("META_APP_SECRET", "")
    if not (app_id and app_secret):
        raise MetaError("Set META_APP_ID and META_APP_SECRET in .env first")

    long_user = graph("GET", "oauth/access_token", short_token, grant_type="fb_exchange_token",
                      client_id=app_id, client_secret=app_secret,
                      fb_exchange_token=short_token)["access_token"]
    pages = graph("GET", "me/accounts", long_user,
                  fields="id,name,access_token,tasks,instagram_business_account{id,username}")["data"]
    if not pages:
        raise MetaError("No Pages found. Did you grant pages_show_list for your Page?")
    if page_id:
        pages = [p for p in pages if p["id"] == page_id] or pages
    if len(pages) > 1 and not page_id:
        listing = "\n".join(f"  {p['id']}  {p['name']}" for p in pages)
        raise MetaError(f"You manage several Pages; re-run with --page-id:\n{listing}")

    page = pages[0]
    ig = page.get("instagram_business_account") or {}
    cfg = {
        "page_id": page["id"],
        "page_name": page["name"],
        "page_token": page["access_token"],   # long-lived Page token: no expiry date
        "ig_user_id": ig.get("id"),
        "ig_username": ig.get("username"),
    }
    p = _config_path()
    p.write_text(json.dumps(cfg, indent=2))
    p.chmod(0o600)
    return cfg

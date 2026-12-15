"""YouTube upload via the free YouTube Data API (OAuth, your own channel).

One-time setup:
  1. console.cloud.google.com -> new project -> enable "YouTube Data API v3"
  2. OAuth consent screen: External, add yourself as a test user
  3. Credentials -> OAuth client ID -> Desktop app -> download JSON to data/client_secret.json
  4. python -m agent.cli youtube-auth     (opens a browser once, stores data/youtube_token.json)

Note: until Google audits your API project, uploads are locked to private.
Each upload costs about 1,600 of the free 10,000 daily quota units.
"""

from __future__ import annotations

from agent.config import settings

SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]
EDUCATION = "27"


def _token_path():
    return settings.data_dir / "youtube_token.json"


def credentials(interactive: bool = False):
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow

    creds = None
    if _token_path().exists():
        creds = Credentials.from_authorized_user_file(str(_token_path()), SCOPES)
    if creds and creds.expired and creds.refresh_token:
        creds.refresh(Request())
    if not creds or not creds.valid:
        if not interactive:
            raise RuntimeError("YouTube not authorised. Run: python -m agent.cli youtube-auth")
        flow = InstalledAppFlow.from_client_secrets_file(str(settings.youtube_client_secrets), SCOPES)
        creds = flow.run_local_server(port=0)
    _token_path().write_text(creds.to_json())
    return creds


def publish(path: str, meta: dict) -> tuple[str, str]:
    from googleapiclient.discovery import build
    from googleapiclient.http import MediaFileUpload

    description = meta["description"]
    if meta["is_short"]:
        description += "\n\n#Shorts"
    body = {
        "snippet": {
            "title": meta["title"][:100],
            "description": description[:5000],
            "tags": meta["tags"][:15],
            "categoryId": EDUCATION,
        },
        "status": {
            "privacyStatus": settings.youtube_privacy,
            "selfDeclaredMadeForKids": False,
            "containsSyntheticMedia": True,  # AI voice/visuals disclosure
        },
    }
    yt = build("youtube", "v3", credentials=credentials())
    req = yt.videos().insert(
        part="snippet,status", body=body,
        media_body=MediaFileUpload(path, mimetype="video/mp4", chunksize=8 * 1024 * 1024, resumable=True),
    )
    resp = None
    while resp is None:
        _, resp = req.next_chunk()
    vid = resp["id"]
    return vid, (f"https://youtube.com/shorts/{vid}" if meta["is_short"] else f"https://youtu.be/{vid}")

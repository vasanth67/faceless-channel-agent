"""Voiceover. Default: the local StyleTTS2 service (services/styletts2_local_api.py)
built from the ElevenLabs-Clone repo. Fallback for testing: macOS `say`."""

from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path

import httpx

from agent.config import settings
from agent.media import ffmpeg


def synthesize(text: str, out_wav: Path) -> Path:
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    # read at call time so `agent.cli demo` can force the macOS voice
    if os.getenv("TTS_PROVIDER", settings.tts_provider) == "say":
        return _say(text, out_wav)
    return _styletts2(text, out_wav)


def _styletts2(text: str, out_wav: Path) -> Path:
    headers = {"Authorization": f"Bearer {settings.tts_api_key}"} if settings.tts_api_key else {}
    # CPU synthesis of a long script can take minutes.
    r = httpx.post(f"{settings.tts_url}/generate", json={"text": text, "target_voice": settings.tts_voice},
                   headers=headers, timeout=1800)
    r.raise_for_status()
    out_wav.write_bytes(r.content)
    return out_wav


def _say(text: str, out_wav: Path) -> Path:
    with tempfile.TemporaryDirectory() as tmp:
        txt, aiff = Path(tmp) / "script.txt", Path(tmp) / "voice.aiff"
        txt.write_text(text)
        subprocess.run(["say", "-o", str(aiff), "-f", str(txt)], check=True)
        ffmpeg.run(["-i", aiff, "-ar", "24000", "-ac", "1", out_wav])
    return out_wav

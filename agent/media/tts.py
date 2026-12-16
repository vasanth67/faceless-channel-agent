"""Voiceover, all local and free. TTS_PROVIDER picks one:

- kokoro    (default) Kokoro-82M neural voice via kokoro-onnx; natural narration, fast on CPU.
            One-time setup: `python -m agent.cli setup-voice` (~180 MB of model files).
- styletts2 your cloned voice from the ElevenLabs-Clone repo (services/styletts2_local_api.py).
- say       the built-in macOS voice; robotic, used as the fallback when the others are unavailable.
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import tempfile
import wave
from functools import lru_cache
from pathlib import Path

import httpx

from agent.config import settings
from agent.media import ffmpeg

log = logging.getLogger(__name__)


KOKORO_FILES = {  # MIT-licensed export of the Apache-2.0 Kokoro-82M model
    "kokoro-v1.0.fp16.onnx":
        "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/kokoro-v1.0.fp16.onnx",
    "voices-v1.0.bin":
        "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/voices-v1.0.bin",
}


def provider() -> str:
    # read at call time so `agent.cli demo` can force the macOS voice
    return os.getenv("TTS_PROVIDER", settings.tts_provider)


def kokoro_dir() -> Path:
    return settings.data_dir / "models" / "kokoro"


def kokoro_ready() -> bool:
    if not all((kokoro_dir() / f).exists() for f in KOKORO_FILES):
        return False
    try:
        import kokoro_onnx  # noqa: F401
    except ImportError:
        return False
    return True


def synthesize(text: str, out_wav: Path) -> Path:
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    p = provider()
    if p == "say":
        return _say(text, out_wav)
    if p == "kokoro":
        if kokoro_ready():
            return _kokoro(text, out_wav)
        if sys.platform != "darwin":
            raise RuntimeError("Kokoro voice isn't set up: run `python -m agent.cli setup-voice`")
        log.warning("Kokoro voice isn't set up yet; using the macOS voice "
                    "(run `python -m agent.cli setup-voice` once for the natural voice)")
        return _say(text, out_wav)
    try:
        return _styletts2(text, out_wav)
    except (httpx.ConnectError, httpx.ConnectTimeout):
        if sys.platform != "darwin":
            raise
        log.warning("voice server not reachable at %s; using the macOS voice instead "
                    "(start services/styletts2_local_api.py for the cloned voice)", settings.tts_url)
        return _say(text, out_wav)


@lru_cache(maxsize=1)
def _kokoro_model():
    import onnxruntime
    from kokoro_onnx import Kokoro

    onnxruntime.set_default_logger_severity(3)  # hide harmless fp16 constant-folding warnings

    d = kokoro_dir()
    return Kokoro(str(d / "kokoro-v1.0.fp16.onnx"), str(d / "voices-v1.0.bin"))


def _kokoro(text: str, out_wav: Path) -> Path:
    import numpy as np

    samples, rate = _kokoro_model().create(text, voice=settings.kokoro_voice,
                                           speed=settings.kokoro_speed, lang="en-us")
    pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype("<i2")
    with wave.open(str(out_wav), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())
    return out_wav


def setup_kokoro() -> Path:
    """Download the Kokoro model files once (about 180 MB)."""
    d = kokoro_dir()
    d.mkdir(parents=True, exist_ok=True)
    for name, url in KOKORO_FILES.items():
        dest = d / name
        if dest.exists():
            continue
        tmp = dest.with_suffix(dest.suffix + ".part")
        with httpx.stream("GET", url, follow_redirects=True, timeout=120) as r:
            r.raise_for_status()
            total = int(r.headers.get("content-length", 0))
            got = 0
            with open(tmp, "wb") as f:
                for chunk in r.iter_bytes(1 << 20):
                    f.write(chunk)
                    got += len(chunk)
                    if total:
                        print(f"\r{name}: {got * 100 // total}% of {total >> 20} MB", end="", flush=True)
        print()
        tmp.rename(dest)
    return d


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
        # 170 wpm is a natural narration pace (macOS default ~175 can sound rushed or slow by voice)
        subprocess.run(["say", "-r", "170", "-o", str(aiff), "-f", str(txt)], check=True)
        ffmpeg.run(["-i", aiff, "-ar", "24000", "-ac", "1", out_wav])
    return out_wav

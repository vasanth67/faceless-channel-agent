"""Settings loaded from .env (see .env.example)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


def _env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


def _list(name: str, default: str = "") -> list[str]:
    return [x.strip() for x in _env(name, default).split(",") if x.strip()]


def _path(name: str, default: str) -> Path:
    p = Path(_env(name, default))
    return p if p.is_absolute() else ROOT / p


@dataclass(frozen=True)
class Settings:
    data_dir: Path = field(default_factory=lambda: _path("DATA_DIR", "data"))

    # LLM
    llm_provider: str = field(default_factory=lambda: _env("LLM_PROVIDER", "ollama"))
    ollama_model: str = field(default_factory=lambda: _env("OLLAMA_MODEL", "qwen2.5:7b"))
    gemini_model: str = field(default_factory=lambda: _env("GEMINI_MODEL", "gemini-2.5-flash"))

    # Trends
    youtube_api_key: str = field(default_factory=lambda: _env("YOUTUBE_API_KEY"))
    trend_region: str = field(default_factory=lambda: _env("TREND_REGION", "US"))
    reddit_client_id: str = field(default_factory=lambda: _env("REDDIT_CLIENT_ID"))
    reddit_client_secret: str = field(default_factory=lambda: _env("REDDIT_CLIENT_SECRET"))
    subreddits: list[str] = field(default_factory=lambda: _list("REDDIT_SUBREDDITS", "technology,science"))
    candidate_niches: list[str] = field(default_factory=lambda: _list("CANDIDATE_NICHES", "AI tools & tech explainers"))
    posts_per_week: int = field(default_factory=lambda: int(_env("POSTS_PER_WEEK", "7")))
    default_format: str = field(default_factory=lambda: _env("DEFAULT_FORMAT", "short"))
    language: str = field(default_factory=lambda: _env("CHANNEL_LANGUAGE", "en"))

    # Telegram
    telegram_token: str = field(default_factory=lambda: _env("TELEGRAM_BOT_TOKEN"))
    telegram_chat_id: str = field(default_factory=lambda: _env("TELEGRAM_CHAT_ID"))

    # Media
    tts_provider: str = field(default_factory=lambda: _env("TTS_PROVIDER", "styletts2"))
    tts_url: str = field(default_factory=lambda: _env("TTS_URL", "http://127.0.0.1:8000"))
    tts_api_key: str = field(default_factory=lambda: _env("TTS_API_KEY"))
    tts_voice: str = field(default_factory=lambda: _env("TTS_VOICE", "my_voice"))
    whisper_model: str = field(default_factory=lambda: _env("WHISPER_MODEL", "small.en"))
    pexels_api_key: str = field(default_factory=lambda: _env("PEXELS_API_KEY"))

    # Publishing
    youtube_client_secrets: Path = field(default_factory=lambda: _path("YOUTUBE_CLIENT_SECRETS", "data/client_secret.json"))
    youtube_privacy: str = field(default_factory=lambda: _env("YOUTUBE_PRIVACY", "private"))

    @property
    def db_path(self) -> Path:
        return self.data_dir / "agent.db"

    @property
    def checkpoint_db(self) -> Path:
        return self.data_dir / "checkpoints.db"

    @property
    def work_dir(self) -> Path:
        return self.data_dir / "work"


settings = Settings()
settings.data_dir.mkdir(parents=True, exist_ok=True)


def load_platforms() -> dict[str, dict]:
    with open(ROOT / "config" / "platforms.yaml") as f:
        return yaml.safe_load(f)

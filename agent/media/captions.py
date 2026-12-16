"""Word-timed captions: faster-whisper gives word timestamps, Pillow draws each
caption as a transparent PNG (current word highlighted), and FFmpeg overlays the
sequence. This avoids needing an FFmpeg build with libass/drawtext."""

from __future__ import annotations

import logging
import os
import re
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from agent.config import settings

log = logging.getLogger(__name__)

FONT_CANDIDATES = [
    "/System/Library/Fonts/Supplemental/Impact.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "C:/Windows/Fonts/impact.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
]
HIGHLIGHT = (255, 214, 0, 255)
WHITE = (255, 255, 255, 255)


@dataclass
class Word:
    text: str
    start: float
    end: float


@lru_cache(maxsize=2)
def _whisper(name: str):
    from faster_whisper import WhisperModel

    return WhisperModel(name, device="cpu", compute_type="int8")


def _quiet_ctranslate2():
    try:
        import ctranslate2

        ctranslate2.set_log_level(logging.ERROR)  # hides the per-run "try device=mps" tip
    except Exception:
        pass


def name_hint(script: str, limit: int = 400) -> str:
    """Only the unusual names (DALL-E, Midjourney, NASA...) as a spelling hint. Passing the whole
    script makes Whisper treat it as 'already said' and skip the start of the audio."""
    sentence_starts = {m.group(1) for m in re.finditer(r"(?:^|[.!?]\s+)([A-Z][\w'-]*)", script)}
    # "DALL-E", "GPT-4", "OpenAI": always names; "Tokyo": a name unless it just starts a sentence
    names = [w for w in re.findall(r"\b[A-Z][\w'-]*[A-Z0-9-][\w'-]*\b|\b[A-Z][a-z]+\b", script)
             if re.search(r"[A-Z0-9-]", w[1:]) or w not in sentence_starts]
    return ", ".join(dict.fromkeys(names))[:limit]


def transcribe_words(wav: Path, script_hint: str = "") -> list[dict]:
    # read at call time so the offline demo can use the small, already-cached model
    model = os.getenv("WHISPER_MODEL") or settings.whisper_model
    _quiet_ctranslate2()
    expected = len(script_hint.split())
    words = _transcribe(model, wav, name_hint(script_hint))
    if expected and len(words) < expected * 0.8:  # safety net: Whisper skipped part of the audio
        log.info("captions cover %d of %d words; transcribing again without a hint", len(words), expected)
        retry = _transcribe(model, wav, "")
        words = retry if len(retry) > len(words) else words
    log.info("transcribed %d words", len(words))
    return [asdict(w) for w in words]


def _transcribe(model: str, wav: Path, hint: str) -> list[Word]:
    segments, _ = _whisper(model).transcribe(
        str(wav), word_timestamps=True, language=settings.language, initial_prompt=hint or None,
    )
    # plain floats: numpy types can't be stored in the LangGraph checkpoint
    words: list[Word] = []
    for s in segments:
        for w in s.words:
            text = w.word.strip()
            if not text:
                continue
            # Whisper starts a new word with a space; a piece without one ("-driving", "'s", "%")
            # belongs to the previous word, else captions show "SELF -DRIVING"
            if words and not w.word.startswith(" ") and text[0] in "-'’%.,!?;:":
                words[-1] = Word(words[-1].text + text, words[-1].start, round(float(w.end), 3))
                continue
            words.append(Word(text, round(float(w.start), 3), round(float(w.end), 3)))
    return words


def group_words(words: list[dict], max_words: int = 3, max_gap: float = 0.5) -> list[list[dict]]:
    groups: list[list[dict]] = []
    for w in words:
        if groups and len(groups[-1]) < max_words and w["start"] - groups[-1][-1]["end"] <= max_gap \
                and not groups[-1][-1]["text"].endswith((".", "!", "?")):
            groups[-1].append(w)
        else:
            groups.append([w])
    return groups


def _font(size: int) -> ImageFont.FreeTypeFont:
    for path in FONT_CANDIDATES:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size)


def _draw_group(words: list[str], active: int, width: int, height: int, caption_y: float) -> Image.Image:
    portrait = height > width
    font = _font(int((width if portrait else height) * (0.085 if portrait else 0.075)))
    stroke = max(3, font.size // 12)
    space = font.getlength(" ")
    max_w = width * 0.86

    # lay words out into lines
    lines: list[list[int]] = [[]]
    line_w = 0.0
    for i, w in enumerate(words):
        ww = font.getlength(w)
        if lines[-1] and line_w + space + ww > max_w:
            lines.append([])
            line_w = 0.0
        line_w += (space if lines[-1] else 0) + ww
        lines[-1].append(i)

    line_h = int(font.size * 1.15)
    top = int(height * caption_y - line_h * len(lines) / 2)
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    for li, idxs in enumerate(lines):
        total = sum(font.getlength(words[i]) for i in idxs) + space * (len(idxs) - 1)
        x = (width - total) / 2
        y = top + li * line_h
        for i in idxs:
            d.text((x, y), words[i], font=font, fill=HIGHLIGHT if i == active else WHITE,
                   stroke_width=stroke, stroke_fill=(0, 0, 0, 255))
            x += font.getlength(words[i]) + space
    return img


def build_caption_track(words: list[dict], width: int, height: int, caption_y: float,
                        total: float, out_dir: Path) -> Path:
    """Render PNGs and an FFmpeg concat list that plays them on the right timestamps."""
    out_dir = out_dir.resolve()  # concat lists resolve relative paths against the list's folder
    out_dir.mkdir(parents=True, exist_ok=True)
    blank = out_dir / "blank.png"
    Image.new("RGBA", (width, height), (0, 0, 0, 0)).save(blank)

    # (png, start, end) for each word, highlighted within its group
    frames: list[tuple[Path, float, float]] = []
    for gi, group in enumerate(group_words(words)):
        texts = [w["text"].upper() for w in group]
        for wi, w in enumerate(group):
            end = group[wi + 1]["start"] if wi + 1 < len(group) else w["end"] + 0.15
            png = out_dir / f"g{gi:04d}_{wi}.png"
            _draw_group(texts, wi, width, height, caption_y).save(png, optimize=True)
            frames.append((png, w["start"], end))

    lines, t = [], 0.0
    for i, (png, start, end) in enumerate(frames):
        if i + 1 < len(frames):
            end = min(end, frames[i + 1][1])
        end = min(end, total)
        if start > t + 0.01:
            lines += [f"file '{Path(blank).as_posix()}'", f"duration {start - t:.3f}"]
            t = start
        if end - t > 0.01:
            lines += [f"file '{Path(png).as_posix()}'", f"duration {end - t:.3f}"]
            t = end
    if total > t:
        lines += [f"file '{Path(blank).as_posix()}'", f"duration {total - t:.3f}"]
    lines.append(f"file '{Path(blank).as_posix()}'")  # concat demuxer ignores the last duration otherwise

    track = out_dir / "captions.txt"
    track.write_text("\n".join(lines) + "\n")
    return track

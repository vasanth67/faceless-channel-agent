"""Master render + automatic per-platform versions (size, aspect, bitrate, length)."""

from __future__ import annotations

import logging
from pathlib import Path

from agent.media import ffmpeg
from agent.media.captions import build_caption_track

log = logging.getLogger(__name__)
FPS = 30
MASTER = {"short": (1080, 1920), "long": (1920, 1080)}


def scene_timings(scene_texts: list[str], words: list[dict], total: float) -> list[float]:
    """Seconds per scene, aligned to where each scene's first word is actually spoken."""
    counts = [max(len(t.split()), 1) for t in scene_texts]
    n_script = sum(counts)
    starts, cum = [0.0], 0
    for c in counts[:-1]:
        cum += c
        if words:
            idx = min(round(cum / n_script * len(words)), len(words) - 1)
            starts.append(words[idx]["start"])
        else:
            starts.append(total * cum / n_script)
    ends = starts[1:] + [total]
    return [max(e - s, 0.5) for s, e in zip(starts, ends)]


def make_scene(src: Path, seconds: float, width: int, height: int, out: Path) -> Path:
    vf = (f"scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height},"
          f"fps={FPS},setsar=1,format=yuv420p")
    ffmpeg.run(["-stream_loop", "-1", "-i", src, "-t", f"{seconds:.3f}", "-vf", vf, "-an",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", out])
    return out


def build_master(scene_clips: list[Path], voice: Path, out: Path) -> Path:
    listing = out.with_suffix(".txt")
    listing.write_text("".join(f"file '{p.resolve().as_posix()}'\n" for p in scene_clips))
    ffmpeg.run([
        "-f", "concat", "-safe", "0", "-i", listing, "-i", voice,
        "-map", "0:v", "-map", "1:a", "-c:v", "copy",
        "-af", "loudnorm=I=-14:TP=-1.5:LRA=11",  # social platforms normalise to about -14 LUFS
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-shortest", out,
    ])
    return out


def _reframe(src_w: int, src_h: int, w: int, h: int, fit: str) -> str:
    """Filter graph from [0:v] to [v] at w x h."""
    if abs(src_w / src_h - w / h) < 0.01:
        return f"[0:v]scale={w}:{h},setsar=1[v]"
    if fit == "blur_pad":
        return (f"[0:v]split[a][b];"
                f"[a]scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},gblur=sigma=40[bg];"
                f"[b]scale={w}:{h}:force_original_aspect_ratio=decrease[fg];"
                f"[bg][fg]overlay=(W-w)/2:(H-h)/2,setsar=1[v]")
    return f"[0:v]scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},setsar=1[v]"


def render_for_platform(master: Path, words: list[dict], name: str, preset: dict, out_dir: Path) -> Path:
    w, h = preset["width"], preset["height"]
    src_w, src_h = ffmpeg.video_size(master)
    total = ffmpeg.duration(master)
    limit = preset.get("max_seconds")
    if limit and total > limit:
        log.warning("%s: %.0fs video trimmed to the platform limit of %ss", name, total, limit)
        total = float(limit)

    track = build_caption_track(words, w, h, preset.get("caption_y", 0.75), total,
                                out_dir / f"captions_{w}x{h}_{preset.get('caption_y')}")
    graph = (_reframe(src_w, src_h, w, h, preset.get("fit", "crop"))
             + ";[1:v]format=rgba[cap];[v][cap]overlay=0:0:eof_action=pass,format=yuv420p[out]")
    out = out_dir / f"{name}.mp4"
    br = preset.get("video_bitrate", "6M")
    ffmpeg.run([
        "-i", master, "-f", "concat", "-safe", "0", "-i", track,
        "-filter_complex", graph, "-map", "[out]", "-map", "0:a",
        "-t", f"{total:.3f}", "-r", FPS,
        "-c:v", "libx264", "-preset", "medium", "-profile:v", "high",
        "-b:v", br, "-maxrate", br, "-bufsize", br,
        "-g", FPS * 2, "-keyint_min", FPS * 2, "-sc_threshold", 0,  # fixed 2 s GOP (Meta Reels spec)
        "-c:a", "aac", "-b:a", "160k", "-ar", "48000", "-ac", 2,
        "-movflags", "+faststart", out,
    ])
    return out

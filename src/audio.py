"""Audio processing: EBU R128 loudness normalization and background music mixing."""

from __future__ import annotations

import os
import random
import re
import subprocess

import imageio_ffmpeg

from src.config import AUDIO_EXTENSIONS, DEFAULT_MUSIC_DIR, NO_WINDOW, OPTIONS, log_message

FFMPEG: str = imageio_ffmpeg.get_ffmpeg_exe()


def get_video_audio_info(path: str) -> tuple[bool, float]:
    """Detect whether the media file has an audio stream and return its duration in seconds."""
    r = subprocess.run([FFMPEG, "-i", path], capture_output=True, text=True, creationflags=NO_WINDOW)
    has_audio = "Audio:" in r.stderr
    m_dur = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", r.stderr)
    dur = 0.0
    if m_dur:
        dur = int(m_dur.group(1)) * 3600 + int(m_dur.group(2)) * 60 + float(m_dur.group(3))
    return has_audio, dur


def pick_music_track() -> str | None:
    """Randomly pick an audio track from the configured background music folder."""
    folder = str(OPTIONS.get("music_dir", DEFAULT_MUSIC_DIR))
    if not OPTIONS.get("music") or not folder or not os.path.isdir(folder):
        return None
    tracks = [os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith(AUDIO_EXTENSIONS)]
    return random.choice(tracks) if tracks else None


def build_ffmpeg_audio_args(
    input_path: str, orig_audio_idx: int, next_input_idx: int
) -> tuple[list[str], str, list[str], int]:
    """Build FFmpeg extra inputs, audio filter graph (loudnorm/amix), and mapping flags."""
    has_audio, _ = get_video_audio_info(input_path)
    use_loudnorm = bool(OPTIONS.get("loudnorm", True))
    track = pick_music_track()

    if not has_audio and not track:
        return [], "", [], next_input_idx

    if not use_loudnorm and not track:
        return [], "", ["-map", f"{orig_audio_idx}:a?", "-c:a", "copy"], next_input_idx

    extra_inputs: list[str] = []
    parts: list[str] = []
    if track:
        bgm_idx = next_input_idx
        next_input_idx += 1
        extra_inputs = ["-stream_loop", "-1", "-i", track]
        vol = max(0.03, min(0.80, float(OPTIONS.get("music_volume", 15)) / 100.0))
        if has_audio:
            voice = (
                f"[{orig_audio_idx}:a]loudnorm=I=-16:TP=-1.5:LRA=11,aresample=44100[voice]"
                if use_loudnorm
                else f"[{orig_audio_idx}:a]aresample=44100[voice]"
            )
            parts.append(voice)
            parts.append(f"[{bgm_idx}:a]volume={vol:.2f},aresample=44100[bgm]")
            parts.append("[voice][bgm]amix=inputs=2:duration=first:dropout_transition=2:normalize=0,aresample=44100[aout]")
        else:
            parts.append(f"[{bgm_idx}:a]volume={vol:.2f},aresample=44100[aout]")
        log_message(f"Mixed background music ({int(vol * 100)}%): {os.path.basename(track)}")
    else:
        parts.append(f"[{orig_audio_idx}:a]loudnorm=I=-16:TP=-1.5:LRA=11,aresample=44100[aout]")

    return extra_inputs, ";".join(parts), ["-map", "[aout]", "-c:a", "aac", "-b:a", "192k"], next_input_idx

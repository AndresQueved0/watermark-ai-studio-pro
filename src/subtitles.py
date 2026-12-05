"""Whisper speech transcription, disk caching, and dynamic ASS subtitle generation."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
import time
from types import SimpleNamespace
from typing import Any

import cv2
from faster_whisper import WhisperModel

from src.config import OPTIONS, SUBS_CACHE_DIR, WORDS_PER_LINE, get_page_style, log_message
from src.fonts import get_font_info

_WHISPER_LOCK = threading.Lock()
_WHISPER_MODEL: WhisperModel | None = None


def ass_color(hex_rgb: str, alpha: int = 0) -> str:
    """Convert #RRGGBB to ASS &HAABBGGRR& color format."""
    h = hex_rgb.lstrip("#")
    return f"&H{alpha:02X}{h[4:6]}{h[2:4]}{h[0:2]}&".upper()


def _video_cache_key(input_path: str) -> str:
    st = os.stat(input_path)
    raw = f"{os.path.abspath(input_path)}|{st.st_size}|{int(st.st_mtime)}".encode("utf-8")
    return hashlib.md5(raw).hexdigest()


def load_transcript_cache(input_path: str) -> list[SimpleNamespace] | None:
    """Load cached word timestamps from JSON if available for this file."""
    try:
        path = os.path.join(SUBS_CACHE_DIR, f"{_video_cache_key(input_path)}.json")
        if not os.path.isfile(path):
            return None
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return [SimpleNamespace(word=d["w"], start=float(d["s"]), end=float(d["e"])) for d in data]
    except Exception:
        return None


def save_transcript_cache(input_path: str, words: list[Any]) -> None:
    """Persist word timestamps to disk cache for reuse."""
    try:
        os.makedirs(SUBS_CACHE_DIR, exist_ok=True)
        path = os.path.join(SUBS_CACHE_DIR, f"{_video_cache_key(input_path)}.json")
        data = [{"w": w.word, "s": round(float(w.start), 3), "e": round(float(w.end), 3)} for w in words]
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
    except Exception:
        pass


def _load_whisper(force_cpu: bool = False) -> None:
    global _WHISPER_MODEL
    if force_cpu:
        log_message("Loading Whisper 'small' model on CPU...")
        _WHISPER_MODEL = WhisperModel("small", device="cpu", compute_type="int8")
        log_message("Whisper CPU model ready.")
    elif _WHISPER_MODEL is None:
        try:
            log_message("Loading Whisper 'medium' model on GPU (CUDA)...")
            _WHISPER_MODEL = WhisperModel("medium", device="cuda", compute_type="float16")
            log_message("Whisper GPU model ready.")
        except Exception as exc:
            log_message(f"Whisper GPU unavailable ({exc}), falling back to CPU 'small'...")
            _WHISPER_MODEL = WhisperModel("small", device="cpu", compute_type="int8")
            log_message("Whisper CPU model ready.")


def ass_timestamp(seconds: float) -> str:
    """Format seconds as H:MM:SS.cc for ASS subtitle files."""
    cs = int(round(max(0.0, seconds) * 100))
    return f"{cs // 360000}:{(cs // 6000) % 60:02d}:{(cs // 100) % 60:02d}.{cs % 100:02d}"


def get_subtitle_words(input_path: str) -> list[Any]:
    """Return word-level timestamps from cache or by transcribing audio."""
    if not OPTIONS["subtitles"]:
        return []
    name = os.path.basename(input_path)
    cached = load_transcript_cache(input_path)
    if cached is not None:
        log_message(f"Using cached transcript for {name} ({len(cached)} words).")
        return cached

    with _WHISPER_LOCK:
        _load_whisper()
        assert _WHISPER_MODEL is not None
        log_message(f"Transcribing audio for {name} (Spanish)...")
        try:
            segs, _ = _WHISPER_MODEL.transcribe(input_path, word_timestamps=True, vad_filter=True, language="es")
            words = [w for s in segs for w in (s.words or [])]
            log_message(f"Transcribed {name}: {len(words)} words detected.")
            if words:
                save_transcript_cache(input_path, words)
            return words
        except Exception as exc:
            log_message(f"Whisper GPU failed on {name}: {exc}; retrying on CPU...")
            _load_whisper(force_cpu=True)
            try:
                segs, _ = _WHISPER_MODEL.transcribe(input_path, word_timestamps=True, vad_filter=True, language="es")
                words = [w for s in segs for w in (s.words or [])]
                log_message(f"Transcribed {name} on CPU: {len(words)} words.")
                if words:
                    save_transcript_cache(input_path, words)
                return words
            except Exception as exc2:
                log_message(f"Could not transcribe {name}: {exc2}")
                return []


def group_subtitle_lines(words: list[Any]) -> list[list[Any]]:
    """Group words into short chunks of up to WORDS_PER_LINE or until punctuation."""
    lines: list[list[Any]] = []
    current: list[Any] = []
    for w in words:
        current.append(w)
        text = w.word.strip()
        if len(current) >= WORDS_PER_LINE or text.endswith((".", "?", "!", ",")):
            lines.append(current)
            current = []
    if current:
        lines.append(current)
    return lines


def generate_subtitles(
    input_path: str,
    cancel_event: threading.Event | None = None,
    page: str | None = None,
    words_override: list[Any] | None = None,
) -> str | None:
    """Generate a temporary .ASS subtitle file with pop animation and page styling."""
    if not OPTIONS["subtitles"]:
        log_message(f"Subtitles disabled for {os.path.basename(input_path)}")
        return None
    try:
        cap = cv2.VideoCapture(input_path)
        w = cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 720
        h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 1280
        cap.release()

        words = words_override if words_override is not None else get_subtitle_words(input_path)
        if not words or (cancel_event and cancel_event.is_set()):
            log_message(f"No subtitles generated for {os.path.basename(input_path)} (no speech or cancelled).")
            return None

        style = get_page_style(page)
        f_info = get_font_info(style.get("font"), page)
        font_ass = f_info["ass"]
        bold_ass = f_info.get("bold", -1)

        log_message(
            f"Building subtitles [{page or 'default'}] for {os.path.basename(input_path)}: "
            f"font={style.get('font')}, size={style.get('size')}%, pos={style.get('position')}%, "
            f"color={style.get('color')}, box={style.get('box')}"
        )
        play_x = 1080
        play_y = int(round(play_x * h / w))
        # Scale ASS Fontsize by 1.48 so libass cap-height matches the PIL preview 1:1.
        fs = int(round(play_y * float(style["size"]) / 100 * 1.48))
        outline = max(0, int(round(fs * float(style.get("outline", 9)) / 100)))
        shadow = max(0, int(style.get("shadow", 2)))
        mv = int(play_y * float(style["position"]) / 100)
        highlight_ass = ass_color(style["color"])

        if style.get("box", False):
            border_style = 3
            alpha_box = int(round((100 - float(style.get("box_opacity", 55))) * 255 / 100))
            box_ass = ass_color(style.get("box_color", "#000000"), alpha_box)
            outline_col = box_ass
            back_col = box_ass
            outline_style = max(8, int(fs * 0.16))
            shadow_style = 0
        else:
            border_style = 1
            outline_col = "&H00000000"
            back_col = "&H64000000"
            outline_style = outline
            shadow_style = shadow

        lines = group_subtitle_lines(words)
        events: list[str] = []
        for line in lines:
            for i, word_obj in enumerate(line):
                start = word_obj.start
                end = line[i + 1].start if i + 1 < len(line) else word_obj.end
                parts: list[str] = []
                for j, q in enumerate(line):
                    t = q.word.strip().upper().replace("{", "").replace("}", "")
                    if j == i:
                        parts.append(f"{{\\c{highlight_ass}\\fscx85\\fscy85\\t(0,90,\\fscx115\\fscy115)}}{t}{{\\r}}")
                    else:
                        parts.append(t)
                events.append(
                    f"Dialogue: 0,{ass_timestamp(start)},{ass_timestamp(end)},Default,,0,0,0,,{' '.join(parts)}"
                )

        content = (
            "[Script Info]\nScriptType: v4.00+\n"
            f"PlayResX: {play_x}\nPlayResY: {play_y}\nWrapStyle: 2\n\n"
            "[V4+ Styles]\n"
            "Format: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,OutlineColour,BackColour,"
            "Bold,Italic,Underline,StrikeOut,ScaleX,ScaleY,Spacing,Angle,BorderStyle,Outline,Shadow,"
            "Alignment,MarginL,MarginR,MarginV,Encoding\n"
            f"Style: Default,{font_ass},{fs},&H00FFFFFF,&H000000FF,{outline_col},{back_col},"
            f"{bold_ass},0,0,0,100,100,0,0,{border_style},{outline_style},{shadow_style},2,60,60,{mv},1\n\n"
            "[Events]\nFormat: Layer,Start,End,Style,Name,MarginL,MarginR,MarginV,Effect,Text\n"
            + "\n".join(events) + "\n"
        )
        out_path = os.path.join(
            tempfile.gettempdir(), f"subs_{os.getpid()}_{threading.get_ident()}_{int(time.time() * 1000)}.ass"
        )
        with open(out_path, "w", encoding="utf-8-sig") as f:
            f.write(content)
        log_message(f"Subtitle file ready: {os.path.basename(out_path)}")
        return out_path
    except Exception as exc:
        log_message(f"Error generating subtitles for {os.path.basename(input_path)}: {exc}")
        return None

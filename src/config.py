"""Global configuration, page profiles, and JSON persistence."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import datetime
from typing import Any, Callable

import torch

BASE_DIR: str = (
    os.path.dirname(sys.executable)
    if getattr(sys, "frozen", False)
    else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
NO_WINDOW: int = getattr(subprocess, "CREATE_NO_WINDOW", 0)

VIDEO_EXTENSIONS: tuple[str, ...] = (".mp4", ".mov", ".mkv", ".avi", ".webm")
AUDIO_EXTENSIONS: tuple[str, ...] = (".mp3", ".wav", ".m4a", ".aac", ".ogg", ".flac")
QUALITY_PRESETS: dict[str, int | None] = {
    "Original (No AI)": None,
    "720p (AI)": 720,
    "1080p (AI)": 1080,
}
_LEGACY_QUALITY_MAP: dict[str, str] = {
    "Original (sin IA)": "Original (No AI)",
    "720p (IA)": "720p (AI)",
    "1080p (IA)": "1080p (AI)",
}

LOGOS_DIR: str = os.path.join(BASE_DIR, "logos")
OUTPUT_DIR: str = os.path.join(BASE_DIR, "output")

BASE_PROFILES: dict[str, dict[str, Any]] = {
    "Daily Prayer": {
        "logo": os.path.join(LOGOS_DIR, "daily_prayer.png"),
        "dest": os.path.join(OUTPUT_DIR, "daily_prayer"),
        "prefix": "Watermark - ",
        "opacity": 0.5,
        "width": 0.30,
        "pos_x": 11.4,
        "pos_y": 94.6,
        "margin": 0.08,
        "x": "{m}",
        "y": "H-h-{m}",
    },
    "Oraciones Cristianas": {
        "logo": os.path.join(LOGOS_DIR, "oraciones_cristianas.png"),
        "dest": os.path.join(OUTPUT_DIR, "oraciones_cristianas"),
        "prefix": "Watermark - ",
        "opacity": 0.5,
        "width": 0.55,
        "pos_x": 50.0,
        "pos_y": 13.9,
        "margin": 0.08,
        "x": "(W-w)/2",
        "y": "H*0.12",
    },
    "Dios es amor": {
        "logo": os.path.join(LOGOS_DIR, "dios_es_amor.png"),
        "dest": os.path.join(OUTPUT_DIR, "dios_es_amor"),
        "prefix": "Watermark - ",
        "opacity": 0.5,
        "width": 0.30,
        "pos_x": 11.4,
        "pos_y": 94.6,
        "margin": 0.08,
        "x": "{m}",
        "y": "H-h-{m}",
    },
}
PROFILES: dict[str, dict[str, Any]] = {k: dict(v) for k, v in BASE_PROFILES.items()}

DEFAULT_STYLE: dict[str, Any] = {
    "color": "#FFE600",
    "size": 4.5,
    "position": 22,
    "font": "Arial Black",
    "outline": 9,
    "shadow": 2,
    "box": False,
    "box_color": "#000000",
    "box_opacity": 55,
}
PAGE_STYLES: dict[str, dict[str, Any]] = {k: dict(DEFAULT_STYLE) for k in PROFILES}

COLOR_PALETTE: dict[str, str] = {
    "Yellow": "#FFE600",
    "Green": "#39FF14",
    "Cyan": "#00E5FF",
    "Orange": "#FF8A00",
    "Pink": "#FF4FA3",
    "White": "#FFFFFF",
}


def _resolve_path(relative: str) -> str:
    """Resolve a path inside BASE_DIR, falling back to the development root."""
    candidate = os.path.join(BASE_DIR, relative)
    if os.path.exists(candidate):
        return candidate
    dev_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    alt = os.path.join(dev_root, relative)
    return alt if os.path.exists(alt) else candidate


MODEL_PATH: str = _resolve_path(os.path.join("realesrgan", "models", "4x-NomosUni_span_multijpg.pth"))
RIFE_DIR: str = _resolve_path("rife")
RIFE_WEIGHTS: str = (
    os.path.join(RIFE_DIR, "flownet.pkl")
    if os.path.isfile(os.path.join(RIFE_DIR, "flownet.pkl"))
    else os.path.join(RIFE_DIR, "train_log", "flownet.pkl")
)
FONTS_DIR: str = _resolve_path("fuentes")
SUBS_CACHE_DIR: str = os.path.join(BASE_DIR, "cache_transcripciones")
DEFAULT_MUSIC_DIR: str = os.path.join(BASE_DIR, "musica")
os.makedirs(DEFAULT_MUSIC_DIR, exist_ok=True)

GPU_ID: int = 0
DEVICE: torch.device = torch.device(f"cuda:{GPU_ID}" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.benchmark = True

OPTIONS: dict[str, Any] = {
    "subtitles": True,
    "outro": True,
    "fps_60": True,
    "loudnorm": True,
    "music": False,
    "music_dir": DEFAULT_MUSIC_DIR,
    "music_volume": 15,
    "review_subs": False,
    "current_page": "Daily Prayer",
}
OUTRO_DURATION: float = 2.0
WORDS_PER_LINE: int = 3

LOG_CALLBACK: Callable[[str], None] | None = None


def log_message(msg: str) -> None:
    """Log a timestamped message to stdout and the live GUI log viewer."""
    ts = datetime.now().strftime("%H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    if LOG_CALLBACK is not None:
        try:
            LOG_CALLBACK(line)
        except Exception:
            pass


def normalize_quality_label(value: str | None) -> str:
    """Map legacy Spanish quality labels to English labels."""
    if not value:
        return "1080p (AI)"
    mapped = _LEGACY_QUALITY_MAP.get(value, value)
    return mapped if mapped in QUALITY_PRESETS else "1080p (AI)"


def read_config_file(config_path: str) -> dict[str, Any]:
    """Read a JSON configuration file, returning {} if missing or invalid."""
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_config_file(config_path: str, data: dict[str, Any]) -> None:
    """Write the configuration dictionary as UTF-8 JSON."""
    try:
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    except Exception as exc:
        log_message(f"Could not save configuration: {exc}")


def get_page_style(page: str | None = None) -> dict[str, Any]:
    """Return the subtitle style dictionary for the specified page."""
    pag = page or str(OPTIONS.get("current_page", "Daily Prayer"))
    if pag not in PAGE_STYLES:
        PAGE_STYLES[pag] = dict(DEFAULT_STYLE)
    st = PAGE_STYLES[pag]
    for k, v in DEFAULT_STYLE.items():
        st.setdefault(k, v)
    return st


def _normalize_style_dict(raw: dict[str, Any]) -> dict[str, Any]:
    """Accept both English and legacy Spanish style keys."""
    aliases = {
        "tamano": "size",
        "posicion": "position",
        "fuente": "font",
        "borde": "outline",
        "sombra": "shadow",
        "caja": "box",
        "caja_color": "box_color",
        "caja_opacidad": "box_opacity",
    }
    out: dict[str, Any] = {}
    for k, v in raw.items():
        target = aliases.get(k, k)
        if target in DEFAULT_STYLE:
            out[target] = v
    return out


def apply_global_config(data: dict[str, Any]) -> None:
    """Apply persisted configuration onto PROFILES, PAGE_STYLES, and OPTIONS."""
    if not isinstance(data, dict):
        return

    marks = data.get("watermarks") or data.get("marcas") or {}
    if isinstance(marks, dict):
        wm_aliases = {"ancho": "width", "opacidad": "opacity", "pos_x": "pos_x", "pos_y": "pos_y"}
        bounds = {"width": (0.08, 0.90), "pos_x": (0.0, 100.0), "pos_y": (0.0, 100.0), "opacity": (0.10, 1.0)}
        for name, profile in PROFILES.items():
            m = marks.get(name)
            if not isinstance(m, dict):
                continue
            for raw_k, target_k in wm_aliases.items():
                val = m.get(target_k, m.get(raw_k))
                if val is not None:
                    lo, hi = bounds[target_k]
                    try:
                        profile[target_k] = max(lo, min(hi, float(val)))
                    except (TypeError, ValueError):
                        pass
            for str_k in ("logo", "dest", "prefix"):
                if isinstance(m.get(str_k), str) and m[str_k].strip():
                    profile[str_k] = m[str_k]

    legacy_style = data.get("style") or data.get("estilo") or {}
    page_styles = data.get("page_styles") or data.get("estilos_pagina") or {}
    for name in PROFILES:
        base = dict(DEFAULT_STYLE)
        if isinstance(legacy_style, dict):
            base.update(_normalize_style_dict(legacy_style))
        if isinstance(page_styles, dict) and isinstance(page_styles.get(name), dict):
            base.update(_normalize_style_dict(page_styles[name]))
        PAGE_STYLES[name] = base

    bool_aliases = (
        ("subtitles", "subtitulos"),
        ("outro", "outro"),
        ("fps_60", "fps_60"),
        ("loudnorm", "loudnorm"),
        ("music", "musica"),
        ("review_subs", "revisar_subs"),
    )
    for en_k, es_k in bool_aliases:
        if en_k in data:
            OPTIONS[en_k] = bool(data[en_k])
        elif es_k in data:
            OPTIONS[en_k] = bool(data[es_k])

    music_dir = data.get("music_dir") or data.get("musica_carpeta")
    if isinstance(music_dir, str):
        OPTIONS["music_dir"] = music_dir

    music_vol = data.get("music_volume", data.get("musica_volumen"))
    if music_vol is not None:
        try:
            OPTIONS["music_volume"] = max(5, min(60, int(music_vol)))
        except (TypeError, ValueError):
            pass

    page_val = data.get("page") or data.get("pagina")
    if page_val in PROFILES:
        OPTIONS["current_page"] = page_val


def export_watermarks() -> dict[str, dict[str, Any]]:
    """Serialize watermark coordinates, width, opacity, and local paths per page."""
    return {
        name: {
            "logo": str(p.get("logo", "")),
            "dest": str(p.get("dest", "")),
            "prefix": str(p.get("prefix", "")),
            "width": round(float(p["width"]), 3),
            "pos_x": round(float(p.get("pos_x", 50.0)), 1),
            "pos_y": round(float(p.get("pos_y", 50.0)), 1),
            "opacity": round(float(p.get("opacity", 0.5)), 2),
        }
        for name, p in PROFILES.items()
    }


def export_page_styles() -> dict[str, dict[str, Any]]:
    """Serialize subtitle styles configured per page."""
    return {k: dict(v) for k, v in PAGE_STYLES.items()}


def resolve_output_dir(profile: dict[str, Any], input_folder: str | None = None) -> str:
    """Resolve the dated output directory for ``profile``, falling back to ``input_folder/output``."""
    base_dest = str(profile.get("dest", "")).strip()
    date_folder = datetime.now().strftime("%d%m%Y")
    if base_dest:
        return os.path.join(base_dest, date_folder)
    if input_folder:
        return os.path.join(input_folder, "output", date_folder)
    return os.path.join(OUTPUT_DIR, date_folder)

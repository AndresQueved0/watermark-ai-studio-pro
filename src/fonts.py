"""Font discovery and catalog (local fuentes/ directory and Windows Fonts)."""

from __future__ import annotations

import os
from typing import Any

from PIL import ImageFont

from src.config import FONTS_DIR, get_page_style

_FEATURED_FONTS: tuple[str, ...] = (
    "Montserrat ExtraBold", "Montserrat Black", "Poppins ExtraBold", "Poppins Bold",
    "Bebas Neue", "Anton", "Lilita One", "Bangers", "Bungee", "Passion One",
    "Titan One", "Luckiest Guy", "Arial Black", "Impact", "Franklin Gothic Heavy",
    "Tw Cen MT Condensed Extra Bold", "Gill Sans Ultra Bold", "Rockwell Extra Bold",
    "Cooper Black", "Arial Rounded MT Bold", "Britannic Bold", "Elephant",
    "Eras Bold ITC", "Showcard Gothic", "Trebuchet MS", "Verdana", "Segoe UI",
    "Century Gothic", "Georgia", "Rockwell", "Bahnschrift", "Calibri", "Tahoma",
)
_EXCLUDED_FONTS: tuple[str, ...] = (
    "wingding", "webding", "symbol", "marlett", "holomdl", "segoe mdl", "segoe fluent",
    "mt extra", "ms outlook", "simsun", "mingliu", "noto sans sc", "source han",
    "malgun", "javatext", "himalaya", "phagspa", "tai le", "new tai lue", "yi baiti",
    "mongolian", "myanmar", "mtg", "refspcl",
)


def _build_font_catalog() -> dict[str, dict[str, Any]]:
    """Scan custom fonts and Windows system fonts, placing featured fonts first."""
    cat: dict[str, dict[str, Any]] = {}

    if os.path.isdir(FONTS_DIR):
        for fn in sorted(os.listdir(FONTS_DIR)):
            if not fn.lower().endswith((".ttf", ".otf")):
                continue
            path = os.path.join(FONTS_DIR, fn)
            try:
                font = ImageFont.truetype(path, 24)
                fam, sty = font.getname()
                sty_l = (sty or "").lower()
                if sty_l in ("regular", ""):
                    name = fam
                elif sty_l in ("bold", "extrabold", "black", "heavy", "semibold"):
                    name = fam if sty_l in fam.lower() else f"{fam} {sty}"
                else:
                    name = f"{fam} {sty}".strip()
                cat[name] = {"ass": name, "ttf": path, "bold": 0, "custom": True}
            except Exception:
                continue

    win_fonts = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")
    if os.path.isdir(win_fonts):
        by_fam: dict[str, tuple[int, str, bool]] = {}
        for fn in sorted(os.listdir(win_fonts)):
            if not fn.lower().endswith((".ttf", ".otf")):
                continue
            path = os.path.join(win_fonts, fn)
            try:
                font = ImageFont.truetype(path, 24)
                fam, sty = font.getname()
                fam_l = (fam or "").lower()
                if not fam or any(ex in fam_l for ex in _EXCLUDED_FONTS):
                    continue
                sty_l = (sty or "").lower()
                if sty_l in ("black", "heavy", "extrabold", "ultra bold"):
                    disp = fam if sty_l in fam_l else f"{fam} {sty}"
                    cat.setdefault(disp, {"ass": disp, "ttf": path, "bold": 0, "custom": False})
                    continue
                if "italic" in sty_l or "oblique" in sty_l:
                    continue
                prio = 2 if sty_l == "bold" else (1 if sty_l in ("regular", "") else 0)
                if fam not in by_fam or prio > by_fam[fam][0]:
                    by_fam[fam] = (prio, path, sty_l == "bold")
            except Exception:
                continue
        for fam, (_, path, is_bold) in by_fam.items():
            cat.setdefault(fam, {"ass": fam, "ttf": path, "bold": -1 if is_bold else 0, "custom": False})

    ordered: dict[str, dict[str, Any]] = {}
    for name in _FEATURED_FONTS:
        if name in cat:
            ordered[name] = cat[name]
    for name in sorted(cat.keys(), key=str.lower):
        if name not in ordered:
            ordered[name] = cat[name]

    if not ordered:
        ordered["Arial Black"] = {
            "ass": "Arial Black",
            "ttf": r"C:\Windows\Fonts\ariblk.ttf",
            "bold": 0,
            "custom": False,
        }
    return ordered


FONT_CATALOG: dict[str, dict[str, Any]] = _build_font_catalog()


def get_font_info(name: str | None = None, page: str | None = None) -> dict[str, Any]:
    """Return metadata (.ttf path, ASS name, and bold flag) for the requested font."""
    font_name = name or str(get_page_style(page).get("font", "Arial Black"))
    if font_name in FONT_CATALOG:
        return FONT_CATALOG[font_name]
    if "Arial Black" in FONT_CATALOG:
        return FONT_CATALOG["Arial Black"]
    return next(iter(FONT_CATALOG.values()))

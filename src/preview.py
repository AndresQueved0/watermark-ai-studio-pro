"""Real-time preview rendering (frames, animated clip loop, watermark, subtitles)."""

from __future__ import annotations

import os
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.config import VIDEO_EXTENSIONS, get_page_style
from src.fonts import get_font_info


def extract_sample_frame(folder: str) -> np.ndarray | None:
    """Extract a representative frame from the first video found in ``folder``."""
    try:
        if not folder or not os.path.isdir(folder):
            return None
        for f in sorted(os.listdir(folder)):
            if f.lower().endswith(VIDEO_EXTENSIONS):
                cap = cv2.VideoCapture(os.path.join(folder, f))
                cap.set(cv2.CAP_PROP_POS_MSEC, 1000)
                ok, fr = cap.read()
                cap.release()
                if ok:
                    return fr
    except Exception:
        pass
    return None


def compute_preview_size(frame: np.ndarray | None = None, max_w: int = 340, max_h: int = 480) -> tuple[int, int]:
    """Compute proportional preview canvas dimensions."""
    if frame is None:
        return 270, 480
    fh, fw = frame.shape[:2]
    if fw <= 0 or fh <= 0:
        return 270, 480
    scale = min(max_w / fw, max_h / fh)
    return max(120, int(round(fw * scale))), max(120, int(round(fh * scale)))


def prepare_preview_background(frame: np.ndarray | None = None, max_w: int = 340, max_h: int = 480) -> Image.Image:
    """Convert an OpenCV BGR frame into a resized RGB PIL image for previewing."""
    width, height = compute_preview_size(frame, max_w, max_h)
    if frame is not None:
        return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).resize((width, height), Image.Resampling.LANCZOS)
    return Image.new("RGB", (width, height), (45, 45, 55))


def extract_preview_video_frames(
    folder: str, max_frames: int = 50, max_w: int = 340, max_h: int = 480
) -> list[Image.Image]:
    """Extract up to ~2.5s of pre-scaled frames for smooth looped preview playback."""
    try:
        if not folder or not os.path.isdir(folder):
            return []
        for f in sorted(os.listdir(folder)):
            if f.lower().endswith(VIDEO_EXTENSIONS):
                cap = cv2.VideoCapture(os.path.join(folder, f))
                fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
                stride = max(1, int(round(fps / 20.0)))
                frames: list[Image.Image] = []
                idx = 0
                width, height = 270, 480
                while len(frames) < max_frames:
                    ok, fr = cap.read()
                    if not ok:
                        break
                    if idx % stride == 0:
                        if not frames:
                            width, height = compute_preview_size(fr, max_w, max_h)
                        pil = Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)).resize(
                            (width, height), Image.Resampling.BILINEAR
                        )
                        frames.append(pil)
                    idx += 1
                cap.release()
                if frames:
                    return frames
    except Exception:
        pass
    return []


def load_preview_logo(logo_path: str | None, max_side: int = 600) -> Image.Image | None:
    """Load a watermark PNG in RGBA resized for fast interactive previewing."""
    if not logo_path or not os.path.isfile(logo_path):
        return None
    try:
        im = Image.open(logo_path).convert("RGBA")
        if max(im.size) > max_side:
            im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        return im
    except Exception:
        return None


def _hex_to_rgba(hex_rgb: str, op_pct: float = 100.0) -> tuple[int, int, int, int]:
    h = hex_rgb.lstrip("#")
    return (
        int(h[0:2], 16),
        int(h[2:4], 16),
        int(h[4:6], 16),
        int(round(max(0.0, min(100.0, op_pct)) * 255 / 100)),
    )


def render_composite_preview(
    frame: np.ndarray | None = None,
    width: int | None = None,
    height: int | None = None,
    profile: dict[str, Any] | None = None,
    show_subs: bool = True,
    highlight_watermark: bool = False,
    bg_img: Image.Image | None = None,
    logo_img: Image.Image | None = None,
    sample_text: str = "FAITH MOVES MOUNTAINS",
    style: dict[str, Any] | None = None,
    active_word: int | None = None,
) -> tuple[Image.Image, tuple[int, int, int, int] | None]:
    """Composite background + watermark + dynamic subtitle preview onto a PIL image."""
    if bg_img is not None:
        img = bg_img.copy()
        width, height = img.size
    else:
        if width is None or height is None:
            width, height = compute_preview_size(frame)
        img = prepare_preview_background(frame) if frame is not None else Image.new("RGB", (width, height), (45, 45, 55))

    wm_rect: tuple[int, int, int, int] | None = None
    if profile is not None:
        logo = logo_img if logo_img is not None else load_preview_logo(profile.get("logo"))
        if logo is not None:
            lw, lh = logo.size
            wm_w = max(8, min(width, int(round(width * float(profile.get("width", 0.3))))))
            wm_h = max(8, min(height, int(round(wm_w * lh / max(1, lw)))))
            wm = logo.resize((wm_w, wm_h), Image.Resampling.LANCZOS)
            op = max(0.05, min(1.0, float(profile.get("opacity", 0.5))))
            if op < 0.999:
                wm.putalpha(wm.getchannel("A").point(lambda v: int(v * op)))
            px = max(0.0, min(100.0, float(profile.get("pos_x", 50.0)))) / 100.0
            py = max(0.0, min(100.0, float(profile.get("pos_y", 50.0)))) / 100.0
            x = int(round((width - wm_w) * px))
            y = int(round((height - wm_h) * py))
            img.paste(wm, (x, y), wm)
            wm_rect = (x, y, wm_w, wm_h)

            if highlight_watermark:
                d_box = ImageDraw.Draw(img)
                d_box.rectangle([x, y, x + wm_w - 1, y + wm_h - 1], outline="#38bdf8", width=2)
                for cx, cy in [(x, y), (x + wm_w - 1, y), (x, y + wm_h - 1), (x + wm_w - 1, y + wm_h - 1)]:
                    d_box.rectangle([cx - 3, cy - 3, cx + 3, cy + 3], fill="#38bdf8")

    if show_subs:
        st = style if style is not None else get_page_style()
        fs = max(8, int(height * float(st["size"]) / 100))
        f_info = get_font_info(st.get("font"))
        try:
            font: ImageFont.FreeTypeFont | ImageFont.ImageFont = ImageFont.truetype(f_info["ttf"], fs)
        except Exception:
            font = ImageFont.load_default()

        words = [w for w in (sample_text or "FAITH MOVES MOUNTAINS").strip().upper().split() if w] or ["FAITH", "MOVES"]
        d_tmp = ImageDraw.Draw(img)
        widths = [d_tmp.textlength(w, font=font) for w in words]
        space = fs * 0.3
        total_w = sum(widths) + space * (len(words) - 1)
        x = (width - total_w) / 2
        y = height - height * float(st["position"]) / 100 - fs * 0.2

        if st.get("box", False):
            pad_x = max(6, int(fs * 0.35))
            pad_y = max(4, int(fs * 0.22))
            overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
            d_ov = ImageDraw.Draw(overlay)
            col_box = _hex_to_rgba(str(st.get("box_color", "#000000")), float(st.get("box_opacity", 55)))
            d_ov.rounded_rectangle(
                [x - pad_x, y - fs * 0.9 - pad_y, x + total_w + pad_x, y + fs * 0.2 + pad_y],
                radius=max(4, int(fs * 0.25)),
                fill=col_box,
            )
            img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")

        d = ImageDraw.Draw(img)
        outline = max(0, int(round(fs * float(st.get("outline", 9)) / 100))) if not st.get("box", False) else 0
        shadow = max(0, int(round(float(st.get("shadow", 2)) * 0.6))) if not st.get("box", False) else 0
        active_idx = (active_word % len(words)) if active_word is not None else min(1, len(words) - 1)

        cur_x = x
        for i, w in enumerate(words):
            col = str(st["color"]) if i == active_idx else "#FFFFFF"
            if shadow > 0:
                d.text((cur_x + shadow, y + shadow), w, font=font, fill="#000000", stroke_width=outline, stroke_fill="#000000", anchor="ls")
            d.text((cur_x, y), w, font=font, fill=col, stroke_width=outline, stroke_fill="#000000", anchor="ls")
            cur_x += widths[i] + space

    return img, wm_rect


def render_preview(
    frame: np.ndarray | None = None,
    width: int = 270,
    height: int = 480,
    profile: dict[str, Any] | None = None,
    bg_img: Image.Image | None = None,
    logo_img: Image.Image | None = None,
    sample_text: str = "FAITH MOVES MOUNTAINS",
    style: dict[str, Any] | None = None,
    active_word: int | None = None,
) -> Image.Image:
    """Return only the rendered PIL preview image."""
    img, _ = render_composite_preview(
        frame=frame, width=width, height=height, profile=profile, show_subs=True,
        highlight_watermark=False, bg_img=bg_img, logo_img=logo_img,
        sample_text=sample_text, style=style, active_word=active_word,
    )
    return img

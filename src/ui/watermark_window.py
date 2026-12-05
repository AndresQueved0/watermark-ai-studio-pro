"""Interactive watermark preview and drag-and-drop positioning window."""

from __future__ import annotations

import os
import threading
from tkinter import filedialog
from typing import Any, Callable

import customtkinter as ctk

from src.config import BASE_PROFILES, OPTIONS, PROFILES, get_page_style
from src.preview import (
    extract_preview_video_frames,
    extract_sample_frame,
    load_preview_logo,
    prepare_preview_background,
    render_composite_preview,
)


class WatermarkPreviewWindow(ctk.CTkToplevel):
    """Drag the watermark directly on a video frame and adjust size/opacity."""

    def __init__(
        self,
        master: ctk.CTk,
        folder: str,
        initial_page: str,
        on_save: Callable[[], None],
        on_page_change: Callable[[str], None] | None = None,
    ) -> None:
        super().__init__(master)
        self.title("Watermark Preview & Positioning")
        self.geometry("720x630")
        self.resizable(False, False)
        self.on_save = on_save
        self.on_page_change = on_page_change
        self.folder = folder
        self.current_page = initial_page if initial_page in PROFILES else next(iter(PROFILES))
        self.static_bg = prepare_preview_background(extract_sample_frame(folder))
        self.base_bg = self.static_bg
        self.prev_w, self.prev_h = self.base_bg.size
        self._logos_cache: dict[str, Any] = {}
        self._wm_rect = (0, 0, 50, 50)
        self._drag_offset = (0.0, 0.0)
        self._save_after_id: str | None = None
        self.anim_frames: list[Any] = []
        self.anim_running = False
        self._anim_idx = 0
        self.show_subs_var = ctk.BooleanVar(value=OPTIONS["subtitles"])

        self.protocol("WM_DELETE_WINDOW", self._close)
        self.after(150, self.lift)

        f_left = ctk.CTkFrame(self, fg_color="transparent")
        f_left.pack(side="left", fill="y", padx=(20, 12), pady=16)

        self.lbl_prev = ctk.CTkLabel(f_left, text="", cursor="fleur")
        self.lbl_prev.pack(pady=(0, 8))
        self.lbl_prev.bind("<Button-1>", self._on_mouse_down)
        self.lbl_prev.bind("<B1-Motion>", self._on_mouse_drag)
        self.lbl_prev.bind("<ButtonRelease-1>", self._on_mouse_up)

        self.btn_anim = ctk.CTkButton(
            f_left, text="▶ Motion Preview (2.5s)", height=30,
            fg_color="#2563eb", hover_color="#1d4ed8",
            font=ctk.CTkFont(family="Segoe UI", size=11, weight="bold"),
            command=self._toggle_anim,
        )
        self.btn_anim.pack(fill="x", pady=(0, 6))

        ctk.CTkLabel(
            f_left, text="💡 Drag the watermark on the preview or use sliders",
            font=ctk.CTkFont(family="Segoe UI", size=11), text_color="#a1a1aa",
        ).pack()

        self.lbl_coords = ctk.CTkLabel(
            f_left, text="", font=ctk.CTkFont(family="Consolas", size=11, weight="bold"),
            fg_color="#27272a", text_color="#38bdf8", corner_radius=6, padx=10, pady=4,
        )
        self.lbl_coords.pack(pady=(6, 0))

        panel = ctk.CTkFrame(self, fg_color="transparent")
        panel.pack(side="left", fill="both", expand=True, padx=(8, 20), pady=16)

        ctk.CTkLabel(
            panel, text="Facebook Page", anchor="w",
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"),
        ).pack(fill="x", pady=(0, 4))
        f_pg = ctk.CTkFrame(panel, fg_color="transparent")
        f_pg.pack(fill="x", pady=(0, 14))
        self.page_menu = ctk.CTkOptionMenu(f_pg, values=list(PROFILES.keys()), command=self._select_page)
        self.page_menu.set(self.current_page)
        self.page_menu.pack(side="left", fill="x", expand=True, padx=(0, 6))
        ctk.CTkButton(
            f_pg, text="📂 Logo...", width=84, height=28, fg_color="#3f3f46", hover_color="#52525b",
            command=self._pick_logo,
        ).pack(side="right")

        self.lbl_val_size = self._slider_row(panel, "Size (Video Width %)")
        self.s_size = ctk.CTkSlider(panel, from_=10, to=85, number_of_steps=75, command=self._on_change)
        self.s_size.pack(fill="x", pady=(2, 12))

        self.lbl_val_x = self._slider_row(panel, "Horizontal Position X (Left ➔ Right)")
        self.s_x = ctk.CTkSlider(panel, from_=0, to=100, number_of_steps=200, command=self._on_change)
        self.s_x.pack(fill="x", pady=(2, 12))

        self.lbl_val_y = self._slider_row(panel, "Vertical Position Y (Top ➔ Bottom)")
        self.s_y = ctk.CTkSlider(panel, from_=0, to=100, number_of_steps=200, command=self._on_change)
        self.s_y.pack(fill="x", pady=(2, 12))

        self.lbl_val_op = self._slider_row(panel, "Opacity")
        self.s_op = ctk.CTkSlider(panel, from_=10, to=100, number_of_steps=90, command=self._on_change)
        self.s_op.pack(fill="x", pady=(2, 12))

        ctk.CTkCheckBox(
            panel, text="Show reference subtitles",
            variable=self.show_subs_var, command=self._refresh,
            font=ctk.CTkFont(family="Segoe UI", size=11), fg_color="#16a34a", hover_color="#15803d",
        ).pack(anchor="w", pady=(2, 12))

        f_acc = ctk.CTkFrame(panel, fg_color="transparent")
        f_acc.pack(fill="x", pady=(0, 10))
        ctk.CTkButton(f_acc, text="⌖ Center X", height=32, fg_color="#3f3f46", hover_color="#52525b", command=self._center_x).pack(side="left", fill="x", expand=True, padx=(0, 6))
        ctk.CTkButton(f_acc, text="↺ Reset", height=32, fg_color="#3f3f46", hover_color="#52525b", command=self._reset).pack(side="right", fill="x", expand=True, padx=(6, 0))

        self.lbl_saved = ctk.CTkLabel(
            panel, text="✔ Changes saved automatically",
            font=ctk.CTkFont(family="Segoe UI", size=11), text_color="#34d399",
        )
        self.lbl_saved.pack(anchor="w", pady=(2, 6))

        ctk.CTkButton(
            panel, text="✔ Done", height=38, fg_color="#16a34a", hover_color="#15803d",
            font=ctk.CTkFont(family="Segoe UI", size=13, weight="bold"), command=self._close,
        ).pack(side="bottom", fill="x")

        self.load_page(self.current_page)

    def _slider_row(self, parent: ctk.CTkBaseClass, title: str) -> ctk.CTkLabel:
        f = ctk.CTkFrame(parent, fg_color="transparent")
        f.pack(fill="x")
        ctk.CTkLabel(f, text=title, anchor="w", font=ctk.CTkFont(family="Segoe UI", size=11)).pack(side="left")
        lbl_val = ctk.CTkLabel(f, text="", anchor="e", font=ctk.CTkFont(family="Consolas", size=11, weight="bold"), text_color="#e4e4e7")
        lbl_val.pack(side="right")
        return lbl_val

    def _get_logo(self, path: str) -> Any:
        if path not in self._logos_cache:
            self._logos_cache[path] = load_preview_logo(path)
        return self._logos_cache[path]

    def update_folder(self, folder: str) -> None:
        """Reload preview background frame when the user picks a new input folder."""
        self.folder = folder
        self.anim_running = False
        self.anim_frames = []
        self.btn_anim.configure(text="▶ Motion Preview (2.5s)")
        self.static_bg = prepare_preview_background(extract_sample_frame(folder))
        self.base_bg = self.static_bg
        self.prev_w, self.prev_h = self.base_bg.size
        self._refresh()

    def _toggle_anim(self) -> None:
        if self.anim_running:
            self.anim_running = False
            self.base_bg = self.static_bg
            self.btn_anim.configure(text="▶ Motion Preview (2.5s)", fg_color="#2563eb")
            self._refresh()
            return
        self.btn_anim.configure(text="⏳ Loading clip...", state="disabled")

        def _load() -> None:
            frames = self.anim_frames or extract_preview_video_frames(self.folder)

            def _ready() -> None:
                self.btn_anim.configure(state="normal")
                if not frames:
                    self.btn_anim.configure(text="▶ No video in folder")
                    return
                self.anim_frames = frames
                self.anim_running = True
                self._anim_idx = 0
                self.btn_anim.configure(text="⏹ Stop Playback", fg_color="#dc2626")
                self._tick_anim()

            self.after(0, _ready)

        threading.Thread(target=_load, daemon=True).start()

    def _tick_anim(self) -> None:
        if not self.anim_running or not self.winfo_exists():
            return
        self.base_bg = self.anim_frames[self._anim_idx]
        self._anim_idx = (self._anim_idx + 1) % len(self.anim_frames)
        self._refresh()
        self.after(50, self._tick_anim)

    def load_page(self, name: str) -> None:
        """Load the saved watermark position, size, and opacity for ``name``."""
        if name not in PROFILES:
            return
        self.current_page = name
        self.page_menu.set(name)
        p = PROFILES[name]
        self.s_size.set(round(float(p["width"]) * 100.0))
        self.s_x.set(float(p.get("pos_x", 50.0)))
        self.s_y.set(float(p.get("pos_y", 50.0)))
        self.s_op.set(round(float(p.get("opacity", 0.5)) * 100.0))
        self._refresh()

    def _pick_logo(self) -> None:
        path = filedialog.askopenfilename(
            title="Select Watermark PNG",
            filetypes=[("PNG Images", "*.png"), ("All Images", "*.png;*.webp")],
        )
        if path:
            norm = os.path.normpath(path)
            PROFILES[self.current_page]["logo"] = norm
            self._logos_cache.pop(norm, None)
            self._refresh()
            self._save_now()

    def _select_page(self, name: str) -> None:
        self.load_page(name)
        if self.on_page_change:
            self.on_page_change(name)

    def _on_change(self, _val: Any = None) -> None:
        p = PROFILES[self.current_page]
        p["width"] = round(self.s_size.get() / 100.0, 3)
        p["pos_x"] = round(self.s_x.get(), 1)
        p["pos_y"] = round(self.s_y.get(), 1)
        p["opacity"] = round(self.s_op.get() / 100.0, 2)
        self._refresh()
        self._schedule_autosave()

    def _event_to_preview_coords(self, event: Any) -> tuple[float, float]:
        w_wid = max(1, self.lbl_prev.winfo_width())
        h_wid = max(1, self.lbl_prev.winfo_height())
        return event.x * (self.prev_w / w_wid), event.y * (self.prev_h / h_wid)

    def _on_mouse_down(self, event: Any) -> None:
        ex, ey = self._event_to_preview_coords(event)
        rx, ry, rw, rh = self._wm_rect
        if rx <= ex <= rx + rw and ry <= ey <= ry + rh:
            self._drag_offset = (ex - rx, ey - ry)
        else:
            self._drag_offset = (rw / 2.0, rh / 2.0)
            self._move_watermark_to(ex - rw / 2.0, ey - rh / 2.0)

    def _on_mouse_drag(self, event: Any) -> None:
        ex, ey = self._event_to_preview_coords(event)
        ox, oy = self._drag_offset
        self._move_watermark_to(ex - ox, ey - oy)

    def _on_mouse_up(self, _event: Any) -> None:
        self._save_now()

    def _move_watermark_to(self, nx: float, ny: float) -> None:
        _, _, rw, rh = self._wm_rect
        max_x = max(0.0, float(self.prev_w - rw))
        max_y = max(0.0, float(self.prev_h - rh))
        nx = max(0.0, min(max_x, nx))
        ny = max(0.0, min(max_y, ny))
        pos_x = round((nx / max_x) * 100.0, 1) if max_x > 0 else 50.0
        pos_y = round((ny / max_y) * 100.0, 1) if max_y > 0 else 50.0
        p = PROFILES[self.current_page]
        p["pos_x"] = pos_x
        p["pos_y"] = pos_y
        self.s_x.set(pos_x)
        self.s_y.set(pos_y)
        self._refresh()
        self._schedule_autosave()

    def _center_x(self) -> None:
        PROFILES[self.current_page]["pos_x"] = 50.0
        self.s_x.set(50.0)
        self._refresh()
        self._save_now()

    def _reset(self) -> None:
        base = BASE_PROFILES[self.current_page]
        p = PROFILES[self.current_page]
        for k in ("width", "pos_x", "pos_y", "opacity"):
            p[k] = base[k]
        self.load_page(self.current_page)
        self._save_now()

    def _refresh(self) -> None:
        p = PROFILES[self.current_page]
        st = get_page_style(self.current_page)
        logo_img = self._get_logo(str(p["logo"]))
        img, rect = render_composite_preview(
            profile=p, show_subs=self.show_subs_var.get(),
            highlight_watermark=True, bg_img=self.base_bg, logo_img=logo_img, style=st,
        )
        if rect is not None:
            self._wm_rect = rect
        self.img_ctk = ctk.CTkImage(light_image=img, dark_image=img, size=img.size)
        self.lbl_prev.configure(image=self.img_ctk)

        size_pct = int(round(float(p["width"]) * 100))
        px = float(p.get("pos_x", 50.0))
        py = float(p.get("pos_y", 50.0))
        op_pct = int(round(float(p.get("opacity", 0.5)) * 100))
        self.lbl_val_size.configure(text=f"{size_pct}%")
        self.lbl_val_x.configure(text=f"{px:.1f}%")
        self.lbl_val_y.configure(text=f"{py:.1f}%")
        self.lbl_val_op.configure(text=f"{op_pct}%")
        self.lbl_coords.configure(text=f"X: {px:.1f}%  |  Y: {py:.1f}%  |  Width: {size_pct}%  |  Opacity: {op_pct}%")

    def _schedule_autosave(self) -> None:
        if self._save_after_id is not None:
            try:
                self.after_cancel(self._save_after_id)
            except Exception:
                pass
        self.lbl_saved.configure(text="💾 Saving changes...", text_color="#fbbf24")
        self._save_after_id = self.after(180, self._save_now)

    def _save_now(self) -> None:
        if self._save_after_id is not None:
            try:
                self.after_cancel(self._save_after_id)
            except Exception:
                pass
            self._save_after_id = None
        self.on_save()
        try:
            self.lbl_saved.configure(text="✔ Changes saved automatically", text_color="#34d399")
        except Exception:
            pass

    def _close(self) -> None:
        self.anim_running = False
        self._save_now()
        self.destroy()

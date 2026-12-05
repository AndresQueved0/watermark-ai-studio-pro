"""Subtitle & font studio window with live static and animated preview."""

from __future__ import annotations

import threading
from tkinter import colorchooser
from typing import Any, Callable

import customtkinter as ctk

from src.config import COLOR_PALETTE, PROFILES, get_page_style
from src.fonts import FONT_CATALOG
from src.preview import (
    extract_preview_video_frames,
    extract_sample_frame,
    prepare_preview_background,
    render_preview,
)


class SubtitleStyleWindow(ctk.CTkToplevel):
    """Customize subtitle color, font, size, outline, shadow, and box per page."""

    def __init__(
        self,
        master: ctk.CTk,
        folder: str,
        initial_page: str,
        on_close: Callable[[], None],
        on_page_change: Callable[[str], None] | None = None,
    ) -> None:
        super().__init__(master)
        self.title("Subtitle & Font Studio")
        self.geometry("860x700")
        self.resizable(False, False)
        self.on_close = on_close
        self.on_page_change = on_page_change
        self.folder = folder
        self.current_page = initial_page if initial_page in PROFILES else next(iter(PROFILES))
        self.static_bg = prepare_preview_background(extract_sample_frame(folder))
        self.base_bg = self.static_bg
        self._save_after_id: str | None = None
        self._font_buttons: dict[str, ctk.CTkButton] = {}
        self.anim_frames: list[Any] = []
        self.anim_running = False
        self._anim_idx = 0
        self._anim_tick = 0
        self.protocol("WM_DELETE_WINDOW", self._close)
        self.after(150, self.lift)

        f_left = ctk.CTkFrame(self, fg_color="transparent")
        f_left.pack(side="left", fill="y", padx=(20, 10), pady=16)

        self.lbl_prev = ctk.CTkLabel(f_left, text="")
        self.lbl_prev.pack(pady=(0, 8))

        self.btn_anim = ctk.CTkButton(
            f_left, text="▶ Motion Preview (2.5s)", height=30,
            fg_color="#2563eb", hover_color="#1d4ed8",
            font=ctk.CTkFont(family="Segoe UI", size=11, weight="bold"),
            command=self._toggle_anim,
        )
        self.btn_anim.pack(fill="x", pady=(0, 8))

        self.sample_text_var = ctk.StringVar(value="FAITH MOVES MOUNTAINS")
        self.sample_text_var.trace_add("write", lambda *_: self._refresh())
        ctk.CTkLabel(
            f_left, text="Sample subtitle text:", anchor="w",
            font=ctk.CTkFont(family="Segoe UI", size=11), text_color="#a1a1aa",
        ).pack(fill="x")
        ctk.CTkEntry(
            f_left, textvariable=self.sample_text_var, height=30,
            font=ctk.CTkFont(family="Segoe UI", size=11), fg_color="#18181b", border_color="#3f3f46",
        ).pack(fill="x", pady=(2, 0))

        panel = ctk.CTkScrollableFrame(self, fg_color="transparent")
        panel.pack(side="left", fill="both", expand=True, padx=(8, 16), pady=16)

        f_pg = ctk.CTkFrame(panel, fg_color="transparent")
        f_pg.pack(fill="x", pady=(0, 8))
        ctk.CTkLabel(f_pg, text="Style for page:", font=ctk.CTkFont(family="Segoe UI", size=11, weight="bold")).pack(side="left")
        self.page_menu = ctk.CTkOptionMenu(f_pg, values=list(PROFILES.keys()), width=190, command=self._select_page)
        self.page_menu.set(self.current_page)
        self.page_menu.pack(side="right")

        ctk.CTkLabel(
            panel, text="Active word highlight color", anchor="w",
            font=ctk.CTkFont(family="Segoe UI", size=11, weight="bold"),
        ).pack(fill="x", pady=(2, 2))
        f_col = ctk.CTkFrame(panel, fg_color="transparent")
        f_col.pack(fill="x", pady=(0, 8))
        self.color_menu = ctk.CTkOptionMenu(f_col, values=list(COLOR_PALETTE.keys()), command=self._on_preset_color)
        self.color_menu.pack(side="left", fill="x", expand=True, padx=(0, 6))
        ctk.CTkButton(f_col, text="🎨 Custom...", width=90, fg_color="#3f3f46", hover_color="#52525b", command=self._pick_custom_color).pack(side="right")

        f_fhead = ctk.CTkFrame(panel, fg_color="transparent")
        f_fhead.pack(fill="x")
        ctk.CTkLabel(
            f_fhead, text=f"Font ({len(FONT_CATALOG)} available)", anchor="w",
            font=ctk.CTkFont(family="Segoe UI", size=11, weight="bold"),
        ).pack(side="left")
        self.lbl_current_font = ctk.CTkLabel(
            f_fhead, text="", anchor="e",
            font=ctk.CTkFont(family="Segoe UI", size=11, weight="bold"), text_color="#34d399",
        )
        self.lbl_current_font.pack(side="right")

        self.search_var = ctk.StringVar()
        self.search_var.trace_add("write", lambda *_: self._filter_fonts())
        ctk.CTkEntry(
            panel, textvariable=self.search_var, placeholder_text="🔍 Search font (Montserrat, Bebas, Impact...)",
            height=28, font=ctk.CTkFont(family="Segoe UI", size=11), fg_color="#18181b", border_color="#3f3f46",
        ).pack(fill="x", pady=(4, 4))

        self.font_scroll = ctk.CTkScrollableFrame(panel, height=160, fg_color="#18181b", corner_radius=8)
        self.font_scroll.pack(fill="x", pady=(0, 8))

        for name, info in FONT_CATALOG.items():
            label = f"★ {name}" if info.get("custom") else name
            try:
                f_btn = (
                    ctk.CTkFont(family=info["ass"], size=12)
                    if not info.get("custom")
                    else ctk.CTkFont(family="Segoe UI", size=11, weight="bold")
                )
            except Exception:
                f_btn = ctk.CTkFont(family="Segoe UI", size=11)
            btn = ctk.CTkButton(
                self.font_scroll, text=label, anchor="w", height=26, font=f_btn,
                fg_color="#27272a", hover_color="#3f3f46",
                command=lambda n=name: self._select_font(n),
            )
            btn.pack(fill="x", padx=4, pady=2)
            self._font_buttons[name] = btn

        self.lbl_size_val, self.s_size = self._create_slider(panel, "Font Size", 3, 8, 50)
        self.lbl_pos_val, self.s_pos = self._create_slider(panel, "Vertical Position (from bottom)", 8, 70, 62)
        self.lbl_outline_val, self.s_outline = self._create_slider(panel, "Outline Thickness", 0, 20, 20)
        self.lbl_shadow_val, self.s_shadow = self._create_slider(panel, "Drop Shadow", 0, 8, 8)

        f_box = ctk.CTkFrame(panel, fg_color="#27272a", corner_radius=8)
        f_box.pack(fill="x", pady=(4, 8))
        self.box_var = ctk.BooleanVar(value=False)
        f_box_top = ctk.CTkFrame(f_box, fg_color="transparent")
        f_box_top.pack(fill="x", padx=10, pady=(6, 4))
        ctk.CTkCheckBox(
            f_box_top, text="Background Box", variable=self.box_var,
            command=self._on_change, font=ctk.CTkFont(family="Segoe UI", size=11, weight="bold"),
            fg_color="#16a34a", hover_color="#15803d",
        ).pack(side="left")
        ctk.CTkButton(f_box_top, text="Box Color", width=80, height=24, fg_color="#3f3f46", hover_color="#52525b", command=self._pick_box_color).pack(side="right")
        self.lbl_box_op, self.s_box_op = self._create_slider(f_box, "Box Opacity", 15, 95, 80, pad_x=10)

        self.lbl_saved = ctk.CTkLabel(
            panel, text="✔ Changes saved automatically",
            font=ctk.CTkFont(family="Segoe UI", size=11), text_color="#34d399",
        )
        self.lbl_saved.pack(anchor="w", pady=(0, 6))

        ctk.CTkButton(
            panel, text="✔ Done", height=36, fg_color="#16a34a", hover_color="#15803d",
            font=ctk.CTkFont(family="Segoe UI", size=13, weight="bold"),
            command=self._close,
        ).pack(fill="x")

        self.load_page(self.current_page)

    def _create_slider(
        self, parent: ctk.CTkBaseClass, title: str, vmin: float, vmax: float, steps: int, pad_x: int = 0
    ) -> tuple[ctk.CTkLabel, ctk.CTkSlider]:
        f = ctk.CTkFrame(parent, fg_color="transparent")
        f.pack(fill="x", padx=pad_x)
        ctk.CTkLabel(f, text=title, anchor="w", font=ctk.CTkFont(family="Segoe UI", size=11)).pack(side="left")
        lbl = ctk.CTkLabel(f, text="", font=ctk.CTkFont(family="Consolas", size=11, weight="bold"))
        lbl.pack(side="right")
        s = ctk.CTkSlider(parent, from_=vmin, to=vmax, number_of_steps=steps, command=self._on_change)
        s.pack(fill="x", padx=pad_x, pady=(1, 6))
        return lbl, s

    def _select_page(self, name: str) -> None:
        self.load_page(name)
        if self.on_page_change:
            self.on_page_change(name)

    def load_page(self, name: str) -> None:
        """Load the saved subtitle style for ``name`` into all controls."""
        if name not in PROFILES:
            return
        self.current_page = name
        self.page_menu.set(name)
        st = get_page_style(name)
        current_color = next((n for n, c in COLOR_PALETTE.items() if c.lower() == str(st["color"]).lower()), "Custom")
        self.color_menu.set(current_color)
        self.s_size.set(st["size"])
        self.s_pos.set(st["position"])
        self.s_outline.set(st.get("outline", 9))
        self.s_shadow.set(st.get("shadow", 2))
        self.box_var.set(bool(st.get("box", False)))
        self.s_box_op.set(st.get("box_opacity", 55))
        self._highlight_font_button(str(st.get("font", "Arial Black")))
        self._update_labels(st)
        self._refresh()

    def _highlight_font_button(self, name: str) -> None:
        self.lbl_current_font.configure(text=name)
        for font_name, btn in self._font_buttons.items():
            if font_name == name:
                btn.configure(fg_color="#16a34a", hover_color="#15803d")
            else:
                btn.configure(fg_color="#27272a", hover_color="#3f3f46")

    def _update_labels(self, st: dict[str, Any]) -> None:
        self.lbl_size_val.configure(text=f"{st['size']}%")
        self.lbl_pos_val.configure(text=f"{st['position']}%")
        self.lbl_outline_val.configure(text=f"{int(st.get('outline', 9))}%")
        self.lbl_shadow_val.configure(text=f"{int(st.get('shadow', 2))} px")
        self.lbl_box_op.configure(text=f"{int(st.get('box_opacity', 55))}%")

    def update_folder(self, folder: str) -> None:
        """Reload preview background frame when the user picks a new input folder."""
        self.folder = folder
        self.anim_running = False
        self.anim_frames = []
        self.btn_anim.configure(text="▶ Motion Preview (2.5s)")
        self.static_bg = prepare_preview_background(extract_sample_frame(folder))
        self.base_bg = self.static_bg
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
                self._anim_tick = 0
                self.btn_anim.configure(text="⏹ Stop Playback", fg_color="#dc2626")
                self._tick_anim()

            self.after(0, _ready)

        threading.Thread(target=_load, daemon=True).start()

    def _tick_anim(self) -> None:
        if not self.anim_running or not self.winfo_exists():
            return
        self.base_bg = self.anim_frames[self._anim_idx]
        self._anim_idx = (self._anim_idx + 1) % len(self.anim_frames)
        self._anim_tick += 1
        self._refresh(active_word=self._anim_tick // 8)
        self.after(50, self._tick_anim)

    def _filter_fonts(self) -> None:
        q = self.search_var.get().strip().lower()
        for name, btn in self._font_buttons.items():
            if not q or q in name.lower():
                btn.pack(fill="x", padx=4, pady=2)
            else:
                btn.pack_forget()

    def _select_font(self, name: str) -> None:
        get_page_style(self.current_page)["font"] = name
        self._highlight_font_button(name)
        self._refresh()
        self._save_now()

    def _on_preset_color(self, name: str) -> None:
        get_page_style(self.current_page)["color"] = COLOR_PALETTE[name]
        self._refresh()
        self._save_now()

    def _pick_custom_color(self) -> None:
        st = get_page_style(self.current_page)
        c = colorchooser.askcolor(color=st["color"], title="Active Word Highlight Color")[1]
        if c:
            st["color"] = c
            self.color_menu.set("Custom")
            self._refresh()
            self._save_now()

    def _pick_box_color(self) -> None:
        st = get_page_style(self.current_page)
        c = colorchooser.askcolor(color=st.get("box_color", "#000000"), title="Subtitle Box Background Color")[1]
        if c:
            st["box_color"] = c
            self._refresh()
            self._save_now()

    def _on_change(self, _val: Any = None) -> None:
        st = get_page_style(self.current_page)
        st["size"] = round(self.s_size.get(), 1)
        st["position"] = int(self.s_pos.get())
        st["outline"] = int(self.s_outline.get())
        st["shadow"] = int(self.s_shadow.get())
        st["box"] = bool(self.box_var.get())
        st["box_opacity"] = int(self.s_box_op.get())
        self._update_labels(st)
        self._refresh()
        self._schedule_autosave()

    def _refresh(self, active_word: int | None = None) -> None:
        profile = PROFILES.get(self.current_page)
        st = get_page_style(self.current_page)
        img = render_preview(
            profile=profile, bg_img=self.base_bg, sample_text=self.sample_text_var.get(),
            style=st, active_word=active_word,
        )
        self.img_ctk = ctk.CTkImage(light_image=img, dark_image=img, size=img.size)
        self.lbl_prev.configure(image=self.img_ctk)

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
        self.on_close()
        try:
            self.lbl_saved.configure(text="✔ Changes saved automatically", text_color="#34d399")
        except Exception:
            pass

    def _close(self) -> None:
        self.anim_running = False
        self._save_now()
        self.destroy()

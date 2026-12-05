"""Shared Studio GUI base class for desktop batch-processing applications."""

from __future__ import annotations

import os
import subprocess
import threading
from tkinter import filedialog, messagebox
from typing import Any

import customtkinter as ctk
import torch

import src.config as cfg
from src.config import (
    GPU_ID,
    MODEL_PATH,
    OPTIONS,
    PROFILES,
    QUALITY_PRESETS,
    apply_global_config,
    export_page_styles,
    export_watermarks,
    log_message,
    normalize_quality_label,
    read_config_file,
    save_config_file,
)
from src.gpu_pipeline import preload_models_async
from src.ui.style_window import SubtitleStyleWindow
from src.ui.transcript_window import TranscriptEditorWindow
from src.ui.watermark_window import WatermarkPreviewWindow


class StudioAppBase(ctk.CTk):
    """Reusable 2-column Studio main window."""

    APP_TITLE: str = "Watermark AI Studio Pro"
    APP_SUBTITLE: str = "1080p AI Upscaling • Cached Whisper Subtitles • Interactive Watermark"
    BADGE_SUFFIX: str = "NVENC + RIFE 60fps  •  2x Parallel"
    BADGE_COLOR: str = "#34d399"
    START_BTN_TEXT: str = "▶ Start Processing"
    DEFAULT_DETAIL: str = "Select your options and press Start"
    BASE_HEIGHT: int = 710
    MIN_HEIGHT: int = 680

    def __init__(self, config_path: str, include_keep_individual: bool = False) -> None:
        super().__init__(fg_color="#09090b")
        ctk.set_appearance_mode("Dark")
        ctk.set_default_color_theme("blue")

        self.config_path = config_path
        self.include_keep_individual = include_keep_individual

        self.title(self.APP_TITLE)
        self.geometry(f"920x{self.BASE_HEIGHT}")
        self.minsize(880, self.MIN_HEIGHT)
        self.resizable(True, True)

        self.app_config: dict[str, Any] = read_config_file(self.config_path)
        apply_global_config(self.app_config)

        folder_val = self.app_config.get("folder") or self.app_config.get("carpeta") or ""
        self.folder_var = ctk.StringVar(value=str(folder_val))

        page_val = str(self.app_config.get("page") or self.app_config.get("pagina") or "Daily Prayer")
        self.page_var = ctk.StringVar(value=page_val if page_val in PROFILES else "Daily Prayer")

        qual_val = normalize_quality_label(self.app_config.get("quality") or self.app_config.get("calidad"))
        self.quality_var = ctk.StringVar(value=qual_val)

        keep_val = self.app_config.get("keep_individual", self.app_config.get("conservar_individuales", True))
        self.keep_individual_var = ctk.BooleanVar(value=bool(keep_val))

        self.subtitles_var = ctk.BooleanVar(value=bool(OPTIONS["subtitles"]))
        self.review_subs_var = ctk.BooleanVar(value=bool(OPTIONS["review_subs"]))
        self.outro_var = ctk.BooleanVar(value=bool(OPTIONS["outro"]))
        self.fps60_var = ctk.BooleanVar(value=bool(OPTIONS["fps_60"]))
        self.loudnorm_var = ctk.BooleanVar(value=bool(OPTIONS["loudnorm"]))
        self.music_var = ctk.BooleanVar(value=bool(OPTIONS["music"]))
        self.music_dir_var = ctk.StringVar(value=str(OPTIONS["music_dir"]))
        self.music_vol_var = ctk.IntVar(value=int(OPTIONS["music_volume"]))

        self.cancel_event = threading.Event()
        self.active_subprocesses: set[subprocess.Popen] = set()
        self.subproc_lock = threading.Lock()
        self.editor_ui_lock = threading.Lock()
        self.is_running = False

        self._build_ui()
        preload_models_async()

    def _card(self, parent: ctk.CTkBaseClass) -> ctk.CTkFrame:
        c = ctk.CTkFrame(parent, fg_color="#18181b", corner_radius=12, border_width=1, border_color="#27272a")
        c.pack(fill="x", pady=(0, 10))
        return c

    def _build_ui(self) -> None:
        main = ctk.CTkFrame(self, fg_color="#111114", corner_radius=16, border_width=1, border_color="#27272a")
        main.pack(fill="both", expand=True, padx=16, pady=16)

        head = ctk.CTkFrame(main, fg_color="transparent")
        head.pack(fill="x", padx=18, pady=(14, 10))

        f_title = ctk.CTkFrame(head, fg_color="transparent")
        f_title.pack(fill="x")
        ctk.CTkLabel(
            f_title, text=self.APP_TITLE,
            font=ctk.CTkFont(family="Segoe UI", size=22, weight="bold"), text_color="#f4f4f5",
        ).pack(side="left")

        gpu_name = torch.cuda.get_device_name(GPU_ID) if torch.cuda.is_available() else "CPU Mode"
        ctk.CTkLabel(
            f_title, text=f"⚡ {gpu_name}  •  {self.BADGE_SUFFIX}",
            font=ctk.CTkFont(family="Segoe UI", size=11, weight="bold"),
            fg_color="#18181b", text_color=self.BADGE_COLOR, corner_radius=8, padx=12, pady=5,
        ).pack(side="right")

        ctk.CTkLabel(
            head, text=self.APP_SUBTITLE,
            font=ctk.CTkFont(family="Segoe UI", size=11), text_color="#a1a1aa",
        ).pack(anchor="w", pady=(2, 0))

        cols = ctk.CTkFrame(main, fg_color="transparent")
        cols.pack(fill="x", padx=18, pady=4)
        cols.grid_columnconfigure(0, weight=1, uniform="col")
        cols.grid_columnconfigure(1, weight=1, uniform="col")

        col_l = ctk.CTkFrame(cols, fg_color="transparent")
        col_l.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        col_r = ctk.CTkFrame(cols, fg_color="transparent")
        col_r.grid(row=0, column=1, sticky="nsew", padx=(8, 0))

        # --- Left Column ---
        card_page = self._card(col_l)
        f_pag_h = ctk.CTkFrame(card_page, fg_color="transparent")
        f_pag_h.pack(fill="x", padx=14, pady=(10, 6))
        ctk.CTkLabel(
            f_pag_h, text="1. Facebook Page",
            font=ctk.CTkFont(family="Segoe UI", size=13, weight="bold"), text_color="#f4f4f5",
        ).pack(side="left")
        ctk.CTkButton(
            f_pag_h, text="🖼️ Position & Size", width=140, height=26, command=self._open_watermark_editor,
            font=ctk.CTkFont(family="Segoe UI", size=11, weight="bold"),
            fg_color="#27272a", hover_color="#3f3f46", border_width=1, border_color="#3f3f46",
        ).pack(side="right")
        self.seg_page = ctk.CTkSegmentedButton(
            card_page, values=list(PROFILES.keys()),
            variable=self.page_var, command=self._on_page_changed,
            font=ctk.CTkFont(family="Segoe UI", size=11, weight="bold"),
            selected_color="#2563eb", selected_hover_color="#1d4ed8",
            unselected_color="#09090b", unselected_hover_color="#27272a", height=34, corner_radius=8,
        )
        self.seg_page.pack(fill="x", padx=14, pady=(0, 12))

        card_qual = self._card(col_l)
        ctk.CTkLabel(
            card_qual, text="2. Quality & Smoothness (GPU)",
            font=ctk.CTkFont(family="Segoe UI", size=13, weight="bold"), text_color="#f4f4f5",
        ).pack(anchor="w", padx=14, pady=(10, 6))
        self.seg_quality = ctk.CTkSegmentedButton(
            card_qual, values=list(QUALITY_PRESETS.keys()),
            variable=self.quality_var, command=self._save_preferences,
            font=ctk.CTkFont(family="Segoe UI", size=11, weight="bold"),
            selected_color="#16a34a", selected_hover_color="#15803d",
            unselected_color="#09090b", unselected_hover_color="#27272a", height=34, corner_radius=8,
        )
        self.seg_quality.pack(fill="x", padx=14, pady=(0, 8))

        ctk.CTkSwitch(
            card_qual, text="Interpolate to 60 fps (RIFE AI on GPU)",
            variable=self.fps60_var, command=self._save_preferences,
            font=ctk.CTkFont(family="Segoe UI", size=11), progress_color="#16a34a",
        ).pack(anchor="w", padx=14, pady=(2, 4))
        ctk.CTkSwitch(
            card_qual, text="Append 2s logo outro clip",
            variable=self.outro_var, command=self._save_preferences,
            font=ctk.CTkFont(family="Segoe UI", size=11), progress_color="#16a34a",
        ).pack(anchor="w", padx=14, pady=(2, 12))

        card_dir = self._card(col_l)
        ctk.CTkLabel(
            card_dir, text="3. Input Videos Folder",
            font=ctk.CTkFont(family="Segoe UI", size=13, weight="bold"), text_color="#f4f4f5",
        ).pack(anchor="w", padx=14, pady=(10, 6))
        f_dir = ctk.CTkFrame(card_dir, fg_color="transparent")
        f_dir.pack(fill="x", padx=14, pady=(0, 8 if self.include_keep_individual else 12))
        self.entry_dir = ctk.CTkEntry(
            f_dir, textvariable=self.folder_var, state="readonly",
            font=ctk.CTkFont(family="Segoe UI", size=11),
            fg_color="#09090b", border_color="#27272a", text_color="#e4e4e7", height=34, corner_radius=8,
        )
        self.entry_dir.pack(side="left", fill="x", expand=True, padx=(0, 8))
        ctk.CTkButton(
            f_dir, text="📁 Browse", command=self._pick_folder,
            font=ctk.CTkFont(family="Segoe UI", size=11, weight="bold"),
            fg_color="#27272a", hover_color="#3f3f46", height=34, width=90, corner_radius=8,
        ).pack(side="right")

        if self.include_keep_individual:
            ctk.CTkSwitch(
                card_dir, text="Also keep individual watermarked clips",
                variable=self.keep_individual_var, command=self._save_preferences,
                font=ctk.CTkFont(family="Segoe UI", size=11), progress_color="#2563eb",
            ).pack(anchor="w", padx=14, pady=(0, 12))

        # --- Right Column ---
        card_subs = self._card(col_r)
        f_sh = ctk.CTkFrame(card_subs, fg_color="transparent")
        f_sh.pack(fill="x", padx=14, pady=(10, 6))
        ctk.CTkLabel(
            f_sh, text="4. Subtitles (Whisper)",
            font=ctk.CTkFont(family="Segoe UI", size=13, weight="bold"), text_color="#f4f4f5",
        ).pack(side="left")
        ctk.CTkButton(
            f_sh, text="🎨 Style & Fonts", width=135, height=26, command=self._open_style_editor,
            font=ctk.CTkFont(family="Segoe UI", size=11, weight="bold"),
            fg_color="#27272a", hover_color="#3f3f46", border_width=1, border_color="#3f3f46",
        ).pack(side="right")

        ctk.CTkSwitch(
            card_subs, text="Automatic POP subtitles",
            variable=self.subtitles_var, command=self._save_preferences,
            font=ctk.CTkFont(family="Segoe UI", size=11), progress_color="#16a34a",
        ).pack(anchor="w", padx=14, pady=(2, 4))
        ctk.CTkSwitch(
            card_subs, text="Review / edit transcript before burning",
            variable=self.review_subs_var, command=self._save_preferences,
            font=ctk.CTkFont(family="Segoe UI", size=11), progress_color="#2563eb",
        ).pack(anchor="w", padx=14, pady=(2, 4))
        ctk.CTkLabel(
            card_subs, text="⚡ Smart transcript cache active (skips re-transcribing)",
            font=ctk.CTkFont(family="Segoe UI", size=10), text_color="#38bdf8",
        ).pack(anchor="w", padx=14, pady=(0, 10))

        card_aud = self._card(col_r)
        ctk.CTkLabel(
            card_aud, text="5. Audio & Background Music",
            font=ctk.CTkFont(family="Segoe UI", size=13, weight="bold"), text_color="#f4f4f5",
        ).pack(anchor="w", padx=14, pady=(10, 6))
        ctk.CTkSwitch(
            card_aud, text="Normalize voice loudness (loudnorm)",
            variable=self.loudnorm_var, command=self._save_preferences,
            font=ctk.CTkFont(family="Segoe UI", size=11), progress_color="#16a34a",
        ).pack(anchor="w", padx=14, pady=(2, 4))

        f_mus = ctk.CTkFrame(card_aud, fg_color="transparent")
        f_mus.pack(fill="x", padx=14, pady=(2, 4))
        ctk.CTkSwitch(
            f_mus, text="Auto background music",
            variable=self.music_var, command=self._save_preferences,
            font=ctk.CTkFont(family="Segoe UI", size=11), progress_color="#16a34a",
        ).pack(side="left")
        ctk.CTkButton(
            f_mus, text="🎵 Folder", width=85, height=24, command=self._pick_music_folder,
            font=ctk.CTkFont(family="Segoe UI", size=11, weight="bold"), fg_color="#27272a", hover_color="#3f3f46",
        ).pack(side="right")

        f_vol = ctk.CTkFrame(card_aud, fg_color="transparent")
        f_vol.pack(fill="x", padx=14, pady=(2, 4))
        ctk.CTkLabel(f_vol, text="Music volume:", font=ctk.CTkFont(family="Segoe UI", size=11), text_color="#a1a1aa").pack(side="left")
        self.lbl_vol = ctk.CTkLabel(
            f_vol, text=f"{self.music_vol_var.get()}%",
            font=ctk.CTkFont(family="Consolas", size=11, weight="bold"), text_color="#e4e4e7",
        )
        self.lbl_vol.pack(side="right")
        s_vol = ctk.CTkSlider(card_aud, from_=5, to=50, number_of_steps=45, command=self._on_volume_change)
        s_vol.set(self.music_vol_var.get())
        s_vol.pack(fill="x", padx=14, pady=(0, 12))

        f_bot = ctk.CTkFrame(col_r, fg_color="transparent")
        f_bot.pack(fill="x", pady=(6, 0))
        self.btn_start = ctk.CTkButton(
            f_bot, text=self.START_BTN_TEXT, command=self.start_processing,
            font=ctk.CTkFont(family="Segoe UI", size=13, weight="bold"),
            fg_color="#16a34a", hover_color="#15803d", text_color="#ffffff", height=44, corner_radius=10,
        )
        self.btn_start.pack(side="left", fill="x", expand=True, padx=(0, 8))
        self.btn_cancel = ctk.CTkButton(
            f_bot, text="⏹ Cancel", command=self.cancel_processing,
            font=ctk.CTkFont(family="Segoe UI", size=13, weight="bold"),
            fg_color="#dc2626", hover_color="#b91c1c", text_color="#ffffff",
            height=44, width=120, corner_radius=10, state="disabled",
        )
        self.btn_cancel.pack(side="right")

        # --- Progress & Live Logs ---
        card_prog = ctk.CTkFrame(main, fg_color="#18181b", corner_radius=12, border_width=1, border_color="#27272a")
        card_prog.pack(fill="x", padx=18, pady=(10, 6))
        self.prog_bar = ctk.CTkProgressBar(card_prog, height=10, corner_radius=5, fg_color="#09090b", progress_color="#16a34a")
        self.prog_bar.pack(fill="x", padx=14, pady=(12, 6))
        self.prog_bar.set(0)

        f_st = ctk.CTkFrame(card_prog, fg_color="transparent")
        f_st.pack(fill="x", padx=14, pady=(0, 10))
        self.lbl_status = ctk.CTkLabel(
            f_st, text="Ready to start",
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"), text_color="#f4f4f5",
        )
        self.lbl_status.pack(anchor="w")
        self.lbl_detail = ctk.CTkLabel(
            f_st, text=self.DEFAULT_DETAIL,
            font=ctk.CTkFont(family="Segoe UI", size=11), text_color="#a1a1aa",
        )
        self.lbl_detail.pack(anchor="w")

        self.show_logs = False
        f_toggle = ctk.CTkFrame(main, fg_color="transparent")
        f_toggle.pack(fill="x", padx=18, pady=(2, 4))
        self.btn_toggle_logs = ctk.CTkButton(
            f_toggle, text="📋 Show Activity / Live Logs  [▼]", command=self._toggle_logs,
            font=ctk.CTkFont(family="Segoe UI", size=11, weight="bold"),
            fg_color="#18181b", hover_color="#27272a", text_color="#38bdf8",
            border_width=1, border_color="#27272a", height=32, corner_radius=8,
        )
        self.btn_toggle_logs.pack(fill="x")

        self.card_logs = ctk.CTkFrame(main, fg_color="#09090b", border_width=1, border_color="#27272a", corner_radius=10)
        self.txt_logs = ctk.CTkTextbox(
            self.card_logs, height=130, corner_radius=8,
            font=ctk.CTkFont(family="Consolas", size=10),
            fg_color="#09090b", text_color="#34d399", activate_scrollbars=True,
        )
        self.txt_logs.pack(fill="both", expand=True, padx=8, pady=8)
        cfg.LOG_CALLBACK = self._append_log_ui

    def _on_volume_change(self, val: float) -> None:
        v = int(round(val))
        self.music_vol_var.set(v)
        self.lbl_vol.configure(text=f"{v}%")
        self._save_preferences()

    def _pick_music_folder(self) -> None:
        path = filedialog.askdirectory(title="Select Background Music Folder (.mp3, .wav, .m4a)")
        if path:
            norm = os.path.normpath(path)
            self.music_dir_var.set(norm)
            self._save_preferences()
            log_message(f"Music folder: {norm}")

    def _open_style_editor(self) -> None:
        win = getattr(self, "style_window", None)
        if win is not None and win.winfo_exists():
            win.load_page(self.page_var.get())
            win.focus()
            return
        self.style_window = SubtitleStyleWindow(
            self, self.folder_var.get(), self.page_var.get(),
            self._save_preferences, on_page_change=self._sync_page_from_style,
        )

    def _open_watermark_editor(self) -> None:
        win = getattr(self, "watermark_window", None)
        if win is not None and win.winfo_exists():
            win.load_page(self.page_var.get())
            win.focus()
            return
        self.watermark_window = WatermarkPreviewWindow(
            self, self.folder_var.get(), self.page_var.get(),
            self._save_preferences, on_page_change=self._sync_page_from_watermark,
        )

    def _on_page_changed(self, *_args: Any) -> None:
        self._save_preferences()
        page = self.page_var.get()
        for attr in ("watermark_window", "style_window"):
            win = getattr(self, attr, None)
            if win is not None and win.winfo_exists():
                win.load_page(page)

    def _sync_page_from_watermark(self, page: str) -> None:
        if page in PROFILES and self.page_var.get() != page:
            self.page_var.set(page)
            self._save_preferences()
            win = getattr(self, "style_window", None)
            if win is not None and win.winfo_exists():
                win.load_page(page)

    def _sync_page_from_style(self, page: str) -> None:
        if page in PROFILES and self.page_var.get() != page:
            self.page_var.set(page)
            self._save_preferences()
            win = getattr(self, "watermark_window", None)
            if win is not None and win.winfo_exists():
                win.load_page(page)

    def _append_log_ui(self, line: str) -> None:
        def _append() -> None:
            try:
                self.txt_logs.insert("end", line + "\n")
                self.txt_logs.see("end")
            except Exception:
                pass

        self.after(0, _append)

    def _toggle_logs(self) -> None:
        self.show_logs = not self.show_logs
        if self.show_logs:
            self.card_logs.pack(fill="both", expand=True, padx=18, pady=(4, 10))
            self.btn_toggle_logs.configure(text="📋 Hide Activity / Live Logs  [▲]", text_color="#f87171")
            self.geometry(f"{self.winfo_width()}x{self.winfo_height() + 150}")
        else:
            self.card_logs.pack_forget()
            self.btn_toggle_logs.configure(text="📋 Show Activity / Live Logs  [▼]", text_color="#38bdf8")
            self.geometry(f"{self.winfo_width()}x{max(self.MIN_HEIGHT, self.winfo_height() - 150)}")

    def _pick_folder(self) -> None:
        path = filedialog.askdirectory(title="Select Input Videos Folder")
        if path:
            norm = os.path.normpath(path)
            self.folder_var.set(norm)
            self._save_preferences()
            for attr in ("watermark_window", "style_window"):
                win = getattr(self, attr, None)
                if win is not None and win.winfo_exists():
                    win.update_folder(norm)

    def _save_preferences(self, *_args: Any) -> None:
        OPTIONS["subtitles"] = self.subtitles_var.get()
        OPTIONS["review_subs"] = self.review_subs_var.get()
        OPTIONS["outro"] = self.outro_var.get()
        OPTIONS["fps_60"] = self.fps60_var.get()
        OPTIONS["loudnorm"] = self.loudnorm_var.get()
        OPTIONS["music"] = self.music_var.get()
        OPTIONS["music_dir"] = self.music_dir_var.get()
        OPTIONS["music_volume"] = self.music_vol_var.get()
        OPTIONS["current_page"] = self.page_var.get()

        data: dict[str, Any] = {
            "folder": self.folder_var.get(),
            "page": self.page_var.get(),
            "quality": self.quality_var.get(),
            "subtitles": OPTIONS["subtitles"],
            "review_subs": OPTIONS["review_subs"],
            "outro": OPTIONS["outro"],
            "fps_60": OPTIONS["fps_60"],
            "loudnorm": OPTIONS["loudnorm"],
            "music": OPTIONS["music"],
            "music_dir": OPTIONS["music_dir"],
            "music_volume": OPTIONS["music_volume"],
            "page_styles": export_page_styles(),
            "watermarks": export_watermarks(),
        }
        if self.include_keep_individual:
            data["keep_individual"] = self.keep_individual_var.get()
        save_config_file(self.config_path, data)

        # Keep page_styles and watermarks synchronized across both desktop apps.
        sibling_name = "config.json" if os.path.basename(self.config_path) == "config_unir.json" else "config_unir.json"
        sibling_path = os.path.join(os.path.dirname(self.config_path), sibling_name)
        sibling_data = read_config_file(sibling_path)
        if sibling_data or os.path.exists(sibling_path):
            sibling_data["page_styles"] = data["page_styles"]
            sibling_data["watermarks"] = data["watermarks"]
            save_config_file(sibling_path, sibling_data)

    def _request_transcript_edit(self, video_name: str, words: list[Any]) -> list[Any]:
        res_box: list[list[Any]] = [words]
        ev = threading.Event()

        def _open() -> None:
            ed = TranscriptEditorWindow(self, video_name, words)
            self.wait_window(ed)
            res_box[0] = ed.result if ed.result is not None else words
            ev.set()

        self.after(0, _open)
        ev.wait()
        return res_box[0]

    def _validate_start(self) -> tuple[str, str, dict[str, Any], int | None] | None:
        # Reload latest page styles and watermarks in case the sibling app updated them.
        latest = read_config_file(self.config_path)
        if latest:
            apply_global_config(
                {k: latest[k] for k in ("page_styles", "estilos_pagina", "watermarks", "marcas") if k in latest}
            )

        folder = self.folder_var.get()
        page = self.page_var.get()
        profile = PROFILES[page]
        target_width = QUALITY_PRESETS.get(self.quality_var.get())

        if not folder or not os.path.isdir(folder):
            messagebox.showwarning("Missing Folder", "Please select the input videos folder first.")
            return None
        if not os.path.isfile(str(profile["logo"])):
            messagebox.showerror("Logo Not Found", f"Watermark logo file does not exist:\n{profile['logo']}")
            return None
        if target_width and not os.path.isfile(MODEL_PATH):
            messagebox.showerror("AI Model Not Found", f"AI upscaling model not found at:\n{MODEL_PATH}")
            return None
        return folder, page, profile, target_width

    def _cleanup_temp_files(self, dest_dir: str) -> None:
        if os.path.isdir(dest_dir):
            for fname in os.listdir(dest_dir):
                if fname.endswith(".tmp.mp4") or fname.startswith(".tmp_"):
                    try:
                        os.remove(os.path.join(dest_dir, fname))
                    except Exception:
                        pass

    def start_processing(self) -> None:
        raise NotImplementedError

    def cancel_processing(self) -> None:
        """Signal cancellation and terminate active FFmpeg subprocesses."""
        if not self.is_running:
            return
        log_message("Operation cancelled by user. Stopping processes...")
        self.cancel_event.set()
        self.btn_cancel.configure(state="disabled", text="Cancelling...")
        self.lbl_status.configure(text="Cancelling tasks...")
        self.lbl_detail.configure(text="Stopping GPU processes and cleaning up temporary files...")
        with self.subproc_lock:
            for p in list(self.active_subprocesses):
                try:
                    p.kill()
                except Exception:
                    pass

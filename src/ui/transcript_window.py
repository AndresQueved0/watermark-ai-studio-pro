"""Quick transcript editor modal before burning subtitles onto video."""

from __future__ import annotations

import threading
from types import SimpleNamespace
from typing import Any

import customtkinter as ctk

from src.subtitles import ass_timestamp, group_subtitle_lines


class TranscriptEditorWindow(ctk.CTkToplevel):
    """Allow reviewing and fixing Whisper-transcribed lines before rendering."""

    def __init__(self, master: ctk.CTk, video_name: str, words: list[Any]) -> None:
        super().__init__(master)
        self.title(f"Edit Transcript — {video_name}")
        self.geometry("560x520")
        self.resizable(True, True)
        self.minsize(480, 400)
        self.grab_set()
        self.after(100, self.lift)

        self.orig_words = list(words)
        self.lines = group_subtitle_lines(self.orig_words)
        self.entries: list[tuple[list[Any], ctk.StringVar]] = []
        self.result: list[Any] | None = None
        self.done_event = threading.Event()
        self.protocol("WM_DELETE_WINDOW", self._apply_and_close)

        head = ctk.CTkFrame(self, fg_color="transparent")
        head.pack(fill="x", padx=18, pady=(14, 6))
        ctk.CTkLabel(
            head, text=f"✏️ Review text: {video_name}",
            font=ctk.CTkFont(family="Segoe UI", size=14, weight="bold"),
        ).pack(anchor="w")
        ctk.CTkLabel(
            head, text="Fix any misheard words. Word timings are adjusted automatically.",
            font=ctk.CTkFont(family="Segoe UI", size=11), text_color="#a1a1aa",
        ).pack(anchor="w")

        scroll = ctk.CTkScrollableFrame(self, fg_color="#18181b", corner_radius=10)
        scroll.pack(fill="both", expand=True, padx=18, pady=8)

        for line in self.lines:
            t_start = ass_timestamp(line[0].start)[:-3]
            t_end = ass_timestamp(line[-1].end)[:-3]
            row = ctk.CTkFrame(scroll, fg_color="#27272a", corner_radius=8)
            row.pack(fill="x", padx=4, pady=4)
            ctk.CTkLabel(
                row, text=f"[{t_start} ➔ {t_end}]", width=115,
                font=ctk.CTkFont(family="Consolas", size=10), text_color="#38bdf8",
            ).pack(side="left", padx=(8, 4), pady=6)
            var = ctk.StringVar(value=" ".join(w.word.strip() for w in line))
            ctk.CTkEntry(
                row, textvariable=var, font=ctk.CTkFont(family="Segoe UI", size=12),
                fg_color="#18181b", border_color="#3f3f46",
            ).pack(side="left", fill="x", expand=True, padx=(0, 8), pady=6)
            self.entries.append((line, var))

        ctk.CTkButton(
            self, text="✔ Apply & Continue Render", height=40,
            fg_color="#16a34a", hover_color="#15803d",
            font=ctk.CTkFont(family="Segoe UI", size=13, weight="bold"),
            command=self._apply_and_close,
        ).pack(fill="x", padx=18, pady=(6, 16))

    def _apply_and_close(self) -> None:
        updated: list[SimpleNamespace] = []
        for orig_line, var in self.entries:
            txt = var.get().strip()
            if not txt:
                continue
            tokens = txt.split()
            t_start = orig_line[0].start
            t_end = orig_line[-1].end
            step = max(0.05, t_end - t_start) / len(tokens)
            for idx, tok in enumerate(tokens):
                updated.append(SimpleNamespace(word=" " + tok, start=t_start + idx * step, end=t_start + (idx + 1) * step))
        self.result = updated if updated else self.orig_words
        self.done_event.set()
        self.destroy()

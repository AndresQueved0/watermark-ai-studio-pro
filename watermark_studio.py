"""Main desktop application for batch watermarking, Whisper subtitles, and AI upscaling."""

from __future__ import annotations

import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from tkinter import messagebox
from typing import Any

import torch

from src.audio import FFMPEG
from src.config import (
    BASE_DIR,
    DEVICE,
    MODEL_PATH,
    NO_WINDOW,
    OPTIONS,
    PROFILES,
    QUALITY_PRESETS,
    VIDEO_EXTENSIONS,
    log_message,
    resolve_output_dir,
)
from src.gpu_pipeline import (
    AI_MODEL,
    AI_SCALE,
    SubprocTracker,
    append_outro,
    apply_watermark,
    build_watermark_filter,
    get_video_fps,
    get_video_width,
    init_upscale_model,
    upscale_and_watermark,
)
from src.subtitles import get_subtitle_words, save_transcript_cache
from src.ui.base_app import StudioAppBase

__all__ = [
    "App",
    "WatermarkStudioApp",
    "PROFILES",
    "FFMPEG",
    "NO_WINDOW",
    "VIDEO_EXTENSIONS",
    "QUALITY_PRESETS",
    "MODEL_PATH",
    "DEVICE",
    "AI_MODEL",
    "AI_SCALE",
    "get_video_width",
    "get_video_fps",
    "build_watermark_filter",
    "init_upscale_model",
    "apply_watermark",
    "upscale_and_watermark",
    "list_pending_videos",
    "get_next_output_index",
]


def list_pending_videos(folder: str, prefix: str) -> list[str]:
    """List valid video files in ``folder`` excluding already processed outputs."""
    if not os.path.isdir(folder):
        return []
    return sorted(
        f
        for f in os.listdir(folder)
        if f.lower().endswith(VIDEO_EXTENSIONS)
        and not f.startswith(prefix)
        and not f.startswith(".")
    )


def get_next_output_index(folder: str, prefix: str) -> int:
    """Compute the next sequential output number for ``prefix`` in ``folder``."""
    if not os.path.isdir(folder):
        return 1
    pattern = re.compile(rf"^{re.escape(prefix)}(\d+)\.mp4$", re.IGNORECASE)
    max_idx = 0
    for name in os.listdir(folder):
        m = pattern.match(name)
        if m:
            max_idx = max(max_idx, int(m.group(1)))
    return max_idx + 1


class WatermarkStudioApp(StudioAppBase):
    """Main window for Watermark AI Studio Pro."""

    def __init__(self) -> None:
        super().__init__(
            config_path=os.path.join(BASE_DIR, "config.json"),
            include_keep_individual=False,
        )

    def start_processing(self) -> None:
        """Validate current settings and launch batch processing."""
        params = self._validate_start()
        if params is None:
            return

        folder, page, profile, target_width = params
        prefix = profile["prefix"]

        videos = list_pending_videos(folder, prefix)
        if not videos:
            messagebox.showinfo("No Videos", "No pending videos were found in the selected folder.")
            return

        self.is_running = True
        self.cancel_event.clear()
        self.btn_start.configure(state="disabled")
        self.btn_cancel.configure(state="normal", text="⏹ Cancel")
        self.prog_bar.set(0)

        threading.Thread(
            target=self._run_batch,
            args=(folder, page, profile, target_width, videos),
            daemon=True,
        ).start()

    def _run_batch(
        self,
        folder: str,
        page: str,
        profile: dict[str, Any],
        target_width: int | None,
        videos: list[str],
    ) -> None:
        """Execute the GPU/FFmpeg pipeline across all selected videos."""
        prefix = profile["prefix"]
        dest_dir = resolve_output_dir(profile, folder)
        os.makedirs(dest_dir, exist_ok=True)
        total_videos = len(videos)

        log_message(f"Starting batch of {total_videos} video(s) -> {dest_dir}")
        log_message(
            f"Page: {page} | Quality: {self.quality_var.get()} | "
            f"Subtitles: {'YES' if OPTIONS['subtitles'] else 'NO'} | "
            f"60 FPS: {'YES' if OPTIONS['fps_60'] else 'NO'} | "
            f"Loudnorm: {'YES' if OPTIONS['loudnorm'] else 'NO'}"
        )

        n = get_next_output_index(dest_dir, prefix)
        tasks: list[dict[str, Any]] = []
        for idx, name in enumerate(videos, start=1):
            out_path = os.path.join(dest_dir, f"{prefix}{n}.mp4")
            while os.path.exists(out_path):
                n += 1
                out_path = os.path.join(dest_dir, f"{prefix}{n}.mp4")
            tasks.append(
                {
                    "order": idx,
                    "name": name,
                    "input": os.path.join(folder, name),
                    "output": out_path,
                    "number": n,
                    "pct": 0.0,
                    "prog_txt": "Queued",
                }
            )
            n += 1

        done_count = 0
        errors: list[str] = []
        stats_lock = threading.Lock()
        in_progress: dict[int, dict[str, Any]] = {}
        subproc_tracker = SubprocTracker(self.subproc_lock, self.active_subprocesses)

        def update_status() -> None:
            if in_progress:
                names = "   |   ".join(
                    f"#{t['number']} {t['name']} ({t['prog_txt']})"
                    for t in list(in_progress.values())[:2]
                )
                status_txt = f"Processing ({done_count}/{total_videos} done • {len(in_progress)} on GPU):"
                detail_txt = names
            else:
                status_txt = f"Finalizing ({done_count}/{total_videos} completed)..."
                detail_txt = "Saving outputs..."
            partial = sum(t["pct"] for t in in_progress.values())
            total_pct = (done_count + len(errors) + partial) / total_videos if total_videos else 1.0
            self.after(0, self.prog_bar.set, min(1.0, total_pct))
            self.after(0, self.lbl_status.configure, {"text": status_txt})
            self.after(0, self.lbl_detail.configure, {"text": detail_txt})

        def worker_task(t: dict[str, Any]) -> bool:
            nonlocal done_count
            if self.cancel_event.is_set():
                return False

            log_message(f"Starting #{t['number']}: {t['name']}")
            with stats_lock:
                t["prog_txt"] = "Preparing..."
                in_progress[t["order"]] = t
                update_status()

            def on_progress(txt: str, curr: int, tot: int) -> None:
                with stats_lock:
                    if tot > 0:
                        t["pct"] = min(0.99, curr / tot)
                    t["prog_txt"] = txt
                    update_status()

            edited_words = None
            if OPTIONS["subtitles"] and OPTIONS["review_subs"]:
                words = get_subtitle_words(t["input"])
                if words and not self.cancel_event.is_set():
                    with self.editor_ui_lock:
                        edited_words = self._request_transcript_edit(t["name"], words)
                        save_transcript_cache(t["input"], edited_words)

            try:
                if target_width:
                    ok = upscale_and_watermark(
                        t["input"],
                        t["output"],
                        profile,
                        target_width,
                        progress_callback=on_progress,
                        cancel_event=self.cancel_event,
                        subproc_tracker=subproc_tracker,
                        page=page,
                        words_override=edited_words,
                    )
                else:
                    ok = apply_watermark(
                        t["input"],
                        t["output"],
                        profile,
                        progress_callback=on_progress,
                        cancel_event=self.cancel_event,
                        subproc_tracker=subproc_tracker,
                        page=page,
                        words_override=edited_words,
                    )
                if ok and not self.cancel_event.is_set():
                    append_outro(t["output"], profile, self.cancel_event, subproc_tracker)
            except Exception as exc:
                log_message(f"Error processing {t['name']}: {exc}")
                ok = False

            with stats_lock:
                in_progress.pop(t["order"], None)
                if not self.cancel_event.is_set():
                    if ok:
                        done_count += 1
                        log_message(f"Completed #{t['number']}: {os.path.basename(t['output'])}")
                    else:
                        errors.append(t["name"])
                        log_message(f"Failed #{t['number']}: {t['name']}")
                    update_status()
            return ok

        num_workers = 2 if total_videos >= 2 else 1
        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            futures = [executor.submit(worker_task, t) for t in tasks]
            for f in as_completed(futures):
                if self.cancel_event.is_set():
                    break

        self._cleanup_temp_files(dest_dir)
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

        self.after(0, self.finish_batch, dest_dir, done_count, errors)

    def finish_batch(self, dest_dir: str, done_count: int, errors: list[str]) -> None:
        """Restore UI controls and show the completion summary."""
        self.is_running = False
        self.btn_start.configure(state="normal")
        self.btn_cancel.configure(state="disabled", text="⏹ Cancel")

        if self.cancel_event.is_set():
            self.lbl_status.configure(text="Processing Cancelled")
            self.lbl_detail.configure(text=f"Operation cancelled. {done_count} video(s) completed.")
            messagebox.showinfo("Cancelled", f"Processing was cancelled.\nCompleted videos: {done_count}")
            return

        self.prog_bar.set(1.0)
        self.lbl_status.configure(text=f"Done! {done_count} video(s) processed")
        self.lbl_detail.configure(text="Batch completed successfully with GPU acceleration.")

        msg = f"Successfully processed {done_count} video(s) in:\n{dest_dir}"
        if errors:
            msg += "\n\nFailed to process:\n" + "\n".join(errors)
            msg += "\n\n(Check Activity / Live Logs below for details)"
            if not self.show_logs:
                self._toggle_logs()

        messagebox.showinfo("Batch Complete", msg)
        try:
            os.startfile(dest_dir)
        except Exception:
            pass


App = WatermarkStudioApp

if __name__ == "__main__":
    app = WatermarkStudioApp()
    app.mainloop()

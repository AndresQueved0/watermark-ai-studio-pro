"""Desktop application to batch-process videos in chronological order and merge them."""

from __future__ import annotations

import os
import re
import shutil
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from tkinter import messagebox
from typing import Any

import torch

from src.config import BASE_DIR, DEVICE, OPTIONS, VIDEO_EXTENSIONS, log_message, resolve_output_dir
from src.gpu_pipeline import (
    SubprocTracker,
    append_outro,
    apply_watermark,
    merge_videos,
    upscale_and_watermark,
)
from src.subtitles import get_subtitle_words, save_transcript_cache
from src.ui.base_app import StudioAppBase


def get_creation_timestamp(path: str) -> float:
    """Return the creation timestamp of a file."""
    try:
        return os.path.getctime(path)
    except Exception:
        return 0.0


def list_videos_chronological(folder: str, prefix: str) -> list[str]:
    """List pending videos sorted chronologically from oldest to newest."""
    if not os.path.isdir(folder):
        return []
    candidates = [
        f
        for f in os.listdir(folder)
        if f.lower().endswith(VIDEO_EXTENSIONS)
        and not f.startswith(prefix)
        and not f.startswith(".")
    ]
    return sorted(
        candidates,
        key=lambda f: (get_creation_timestamp(os.path.join(folder, f)), f.lower()),
    )


def get_next_merged_index(folder: str, prefix: str) -> int:
    """Return the next consecutive output index based on existing numbered or merged videos."""
    if not os.path.isdir(folder):
        return 1
    p_escaped = re.escape(prefix)
    pat_num = re.compile(rf"^{p_escaped}(\d+)\.mp4$", re.IGNORECASE)
    pat_merged = re.compile(
        rf"^{p_escaped}(?:MERGED|UNIDO)\s*(?:\(\s*(?:del\s+)?\d+\s+(?:to|al)\s+(\d+)\s*\)|(\d+))(?:_\d+)?\.mp4$",
        re.IGNORECASE,
    )
    max_idx = 0
    for name in os.listdir(folder):
        m = pat_num.match(name)
        if m:
            max_idx = max(max_idx, int(m.group(1)))
            continue
        m_old = pat_merged.match(name)
        if m_old:
            val = m_old.group(1) or m_old.group(2)
            if val:
                max_idx = max(max_idx, int(val))
    return max_idx + 1


class WatermarkMergerApp(StudioAppBase):
    """Window for batch-processing clips and concatenating them into one video."""

    def __init__(self) -> None:
        super().__init__(
            config_path=os.path.join(BASE_DIR, "config_unir.json"),
            include_keep_individual=False,
        )
        self.title("Watermark AI Studio Pro — Process & Merge")

    def start_processing(self) -> None:
        """Validate current settings and launch batch processing + chronological merge."""
        params = self._validate_start()
        if params is None:
            return

        folder, page, profile, target_width = params
        prefix = profile["prefix"]

        videos = list_videos_chronological(folder, prefix)
        if not videos:
            messagebox.showinfo("No Videos", "No pending videos were found to process and merge.")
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
        """Process clips in a temporary folder and save only the consecutive merged output."""
        prefix = profile["prefix"]
        dest_dir = resolve_output_dir(profile, folder)
        os.makedirs(dest_dir, exist_ok=True)
        temp_clips_dir = tempfile.mkdtemp(prefix="merge_clips_")
        total_videos = len(videos)

        log_message(f"Starting chronological batch of {total_videos} video(s) -> {dest_dir}")

        tasks: list[dict[str, Any]] = []
        for idx, name in enumerate(videos, start=1):
            in_path = os.path.join(folder, name)
            created_txt = datetime.fromtimestamp(get_creation_timestamp(in_path)).strftime("%Y-%m-%d %H:%M:%S")
            out_path = os.path.join(temp_clips_dir, f"clip_{idx:03d}.mp4")
            tasks.append(
                {
                    "order": idx,
                    "name": name,
                    "input": in_path,
                    "output": out_path,
                    "number": idx,
                    "created_at": created_txt,
                    "pct": 0.0,
                    "prog_txt": "Queued",
                    "ok": False,
                }
            )

        done_count = 0
        errors: list[str] = []
        stats_lock = threading.Lock()
        in_progress: dict[int, dict[str, Any]] = {}
        subproc_tracker = SubprocTracker(self.subproc_lock, self.active_subprocesses)

        def update_status() -> None:
            if in_progress:
                names = "   |   ".join(
                    f"Clip {t['number']} {t['name']} ({t['prog_txt']})"
                    for t in list(in_progress.values())[:2]
                )
                status_txt = f"Phase 1/2: Processing ({done_count}/{total_videos} done • {len(in_progress)} on GPU):"
                detail_txt = names
            else:
                status_txt = f"Finishing clips ({done_count}/{total_videos})..."
                detail_txt = "Preparing merge..."
            partial = sum(t["pct"] for t in in_progress.values())
            total_pct = ((done_count + len(errors) + partial) / total_videos * 0.85) if total_videos else 0.85
            self.after(0, self.prog_bar.set, min(0.85, total_pct))
            self.after(0, self.lbl_status.configure, {"text": status_txt})
            self.after(0, self.lbl_detail.configure, {"text": detail_txt})

        def worker_task(t: dict[str, Any]) -> bool:
            nonlocal done_count
            if self.cancel_event.is_set():
                return False

            log_message(f"Starting clip {t['number']}/{total_videos}: {t['name']} (created: {t['created_at']})")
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

            t["ok"] = ok
            with stats_lock:
                in_progress.pop(t["order"], None)
                if not self.cancel_event.is_set():
                    if ok:
                        done_count += 1
                        log_message(f"Completed clip {t['number']}/{total_videos}: {t['name']}")
                    else:
                        errors.append(t["name"])
                        log_message(f"Failed clip {t['number']}/{total_videos}: {t['name']}")
                    update_status()
            return ok

        merged_file: str | None = None
        try:
            num_workers = 2 if total_videos >= 2 else 1
            with ThreadPoolExecutor(max_workers=num_workers) as executor:
                futures = [executor.submit(worker_task, t) for t in tasks]
                for f in as_completed(futures):
                    if self.cancel_event.is_set():
                        break

            if self.cancel_event.is_set():
                self._finish_cancelled(dest_dir)
                return

            successful_clips = [t for t in tasks if t["ok"] and os.path.isfile(t["output"])]
            if successful_clips:
                next_num = get_next_merged_index(dest_dir, prefix)
                merged_file = os.path.join(dest_dir, f"{prefix}{next_num}.mp4")
                while os.path.exists(merged_file):
                    next_num += 1
                    merged_file = os.path.join(dest_dir, f"{prefix}{next_num}.mp4")

                if len(successful_clips) >= 2:
                    self.after(0, self.lbl_status.configure, {"text": "Phase 2/2: Merging clips in chronological order..."})
                    self.after(
                        0,
                        self.lbl_detail.configure,
                        {"text": f"Concatenating {len(successful_clips)} clips into #{next_num}..."},
                    )
                    self.after(0, self.prog_bar.set, 0.90)

                    paths_to_merge = [t["output"] for t in successful_clips]
                    log_message(f"Merging {len(paths_to_merge)} clips into {os.path.basename(merged_file)}...")
                    merge_ok = merge_videos(paths_to_merge, merged_file, cancel_event=self.cancel_event, subproc_tracker=subproc_tracker)
                    if merge_ok and not self.cancel_event.is_set():
                        log_message(f"Merge completed: {os.path.basename(merged_file)}")
                    else:
                        log_message("Video merge failed or was cancelled.")
                        if os.path.exists(merged_file):
                            try:
                                os.remove(merged_file)
                            except Exception:
                                pass
                        merged_file = None
                else:
                    shutil.move(successful_clips[0]["output"], merged_file)
                    log_message(f"Saved single processed video as: {os.path.basename(merged_file)}")

            self._cleanup_temp_files(dest_dir)
            if DEVICE.type == "cuda":
                torch.cuda.empty_cache()

            self.after(0, self._finish_process, done_count, errors, dest_dir, merged_file, tasks)
        finally:
            shutil.rmtree(temp_clips_dir, ignore_errors=True)

    def _finish_cancelled(self, dest_dir: str) -> None:
        self._cleanup_temp_files(dest_dir)
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()
        self.after(0, self.prog_bar.set, 0)
        self.after(0, self.lbl_status.configure, {"text": "Process Cancelled"})
        self.after(0, self.lbl_detail.configure, {"text": "Operation cancelled and incomplete files cleaned up."})
        self.after(0, self.btn_start.configure, {"state": "normal"})
        self.after(0, self.btn_cancel.configure, {"state": "disabled", "text": "⏹ Cancel"})
        self.is_running = False

    def _finish_process(
        self,
        done_count: int,
        errors: list[str],
        dest_dir: str,
        merged_file: str | None,
        tasks: list[dict[str, Any]],
    ) -> None:
        self.prog_bar.set(1.0)
        self.btn_start.configure(state="normal")
        self.btn_cancel.configure(state="disabled", text="⏹ Cancel")
        self.is_running = False

        if merged_file and os.path.isfile(merged_file):
            self.lbl_status.configure(text="Merge completed successfully!")
            self.lbl_detail.configure(text=f"Final video: {os.path.basename(merged_file)}")
            order_detail = "\n".join(
                f"  • Clip {t['number']}: {t['name']} (created: {t['created_at']})"
                for t in tasks
                if t.get("ok")
            )
            msg = (
                f"Successfully processed {done_count} video(s).\n\n"
                f"Final Merged Video:\n{os.path.basename(merged_file)}\n\n"
                f"Chronological order (oldest to newest):\n{order_detail}\n\n"
                f"Saved in:\n{dest_dir}"
            )
            if errors:
                msg += "\n\nFailed to process:\n" + "\n".join(errors)
                msg += "\n\n(Check Activity / Live Logs below for details)"
                if not self.show_logs:
                    self._toggle_logs()
            messagebox.showinfo("Processing & Merge Complete", msg)
        else:
            self.lbl_status.configure(text=f"Completed: {done_count} processed")
            self.lbl_detail.configure(text=f"Errors: {len(errors)}")
            msg = f"Successfully processed {done_count} video(s) in:\n{dest_dir}\n"
            if errors:
                msg += "\nFailed to process:\n" + "\n".join(errors)
                msg += "\n\n(Check Activity / Live Logs below for details)"
                if not self.show_logs:
                    self._toggle_logs()
            messagebox.showinfo("Processing Complete", msg)


if __name__ == "__main__":
    app = WatermarkMergerApp()
    app.mainloop()

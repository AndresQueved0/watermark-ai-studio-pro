"""GPU video processing pipeline (NomosUni 4x + RIFE 60fps + FFmpeg NVENC)."""

from __future__ import annotations

import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Iterator

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from spandrel import ModelLoader

from src.audio import FFMPEG, build_ffmpeg_audio_args
from src.config import (
    BASE_DIR,
    DEVICE,
    FONTS_DIR,
    GPU_ID,
    MODEL_PATH,
    NO_WINDOW,
    OPTIONS,
    OUTRO_DURATION,
    RIFE_DIR,
    RIFE_WEIGHTS,
    log_message,
)
from src.subtitles import generate_subtitles

try:
    import PyNvVideoCodec as _nvc
    HAS_NVDEC_ZERO_COPY: bool = DEVICE.type == "cuda"
except Exception:
    _nvc = None  # type: ignore[assignment]
    HAS_NVDEC_ZERO_COPY = False

try:
    import onnx as _onnx  # noqa: F401
    import tensorrt as _trt
    HAS_TENSORRT: bool = DEVICE.type == "cuda"
except Exception:
    _trt = None  # type: ignore[assignment]
    HAS_TENSORRT = False

_TRT_CACHE_DIR: str = os.path.join(BASE_DIR, "cache_trt")
_TRT_ENGINES: dict[tuple[int, int], tuple[Any, Any, torch.Tensor, torch.cuda.Stream]] = {}

_UPSCALE_LOCK = threading.Lock()
_RIFE_LOCK = threading.Lock()
AI_MODEL: Any = None
AI_SCALE: int = 4
_RIFE_MODEL: Any = None


def check_nvenc() -> bool:
    """Detect whether NVIDIA NVENC hardware encoding is available in FFmpeg."""
    try:
        r = subprocess.run(
            [FFMPEG, "-f", "lavfi", "-i", "color=c=black:s=256x256:d=0.1", "-c:v", "h264_nvenc", "-f", "null", "-"],
            capture_output=True, text=True, creationflags=NO_WINDOW,
        )
        return r.returncode == 0
    except Exception:
        return False


HAS_NVENC: bool = check_nvenc()


def get_video_encoder() -> list[str]:
    """Return video encoder flags (NVENC on GPU or libx264 CPU fallback)."""
    if HAS_NVENC:
        return ["-c:v", "h264_nvenc", "-cq", "19", "-preset", "p4", "-pix_fmt", "yuv420p"]
    return ["-c:v", "libx264", "-crf", "18", "-preset", "medium", "-pix_fmt", "yuv420p"]


def get_video_width(path: str) -> int:
    """Extract the video width in pixels via FFmpeg."""
    r = subprocess.run([FFMPEG, "-i", path], capture_output=True, text=True, creationflags=NO_WINDOW)
    m = re.search(r"Video:.*?, (\d{2,5})x(\d{2,5})", r.stderr)
    return int(m.group(1)) if m else 720


def get_video_fps(path: str) -> str:
    """Extract the video frame rate as a string."""
    r = subprocess.run([FFMPEG, "-i", path], capture_output=True, text=True, creationflags=NO_WINDOW)
    m = re.search(r"(\d+(?:\.\d+)?) fps", r.stderr)
    return m.group(1) if m else "24"


def _escape_filter_path(p: str) -> str:
    return p.replace("\\", "/").replace(":", "\\:")


def init_upscale_model() -> None:
    """Lazily load the NomosUni 4x super-resolution model into VRAM."""
    global AI_MODEL, AI_SCALE
    with _UPSCALE_LOCK:
        if AI_MODEL is None:
            if not os.path.isfile(MODEL_PATH):
                raise FileNotFoundError(f"AI model file not found:\n{MODEL_PATH}")
            AI_MODEL = ModelLoader().load_from_file(MODEL_PATH).to(DEVICE).eval()
            AI_SCALE = getattr(AI_MODEL, "scale", 4)
            if DEVICE.type == "cuda":
                getattr(AI_MODEL, "model", AI_MODEL).to(memory_format=torch.channels_last).half()


def preload_models_async() -> None:
    """Warm up upscale and RIFE models in a background thread at app startup."""
    def _warm() -> None:
        try:
            if os.path.isfile(MODEL_PATH):
                init_upscale_model()
            if os.path.isfile(RIFE_WEIGHTS):
                init_rife_model()
        except Exception:
            pass

    threading.Thread(target=_warm, daemon=True).start()


def init_rife_model() -> None:
    """Lazily load RIFE v4.25 into VRAM for 60 fps interpolation."""
    global _RIFE_MODEL
    with _RIFE_LOCK:
        if _RIFE_MODEL is None:
            if not os.path.isfile(RIFE_WEIGHTS):
                raise FileNotFoundError(f"RIFE weights not found:\n{RIFE_WEIGHTS}")
            if RIFE_DIR not in sys.path:
                sys.path.insert(0, RIFE_DIR)
            from rife_engine import cargar_rife

            log_message("Loading 60 fps interpolation model (RIFE v4.25) on GPU...")
            _RIFE_MODEL = cargar_rife(RIFE_WEIGHTS, DEVICE)
            log_message("RIFE 60 fps model ready on GPU.")


def _read_frame_tensor(p_in: subprocess.Popen, frame_bytes: int, h: int, w: int) -> torch.Tensor | None:
    assert p_in.stdout is not None
    raw = p_in.stdout.read(frame_bytes)
    if len(raw) < frame_bytes:
        return None
    arr = np.array(np.frombuffer(raw, dtype=np.uint8).reshape((h, w, 3)), copy=True)
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(DEVICE).float().div_(255.0)


def _iter_raw_tensors(
    p_in: subprocess.Popen, w: int, h: int, cancel_event: threading.Event | None = None
) -> Iterator[tuple[int, torch.Tensor]]:
    """Yield (frame_index, RGB GPU tensor) decoded from FFmpeg rawvideo stdout."""
    frame_bytes = w * h * 3
    idx = 0
    while True:
        if cancel_event and cancel_event.is_set():
            break
        t = _read_frame_tensor(p_in, frame_bytes, h, w)
        if t is None:
            break
        yield idx, t
        idx += 1


def generate_60fps_from_tensors(
    frame_iter: Iterator[tuple[int, torch.Tensor]],
    fps_in: float,
    cancel_event: threading.Event | None = None,
) -> Iterator[tuple[torch.Tensor, int]]:
    """Yield RGB GPU tensors interpolated to 60.0 fps from an iterator of (idx, tensor)."""
    from rife_engine import interpolar_par

    try:
        idx0, t0 = next(frame_iter)
    except StopIteration:
        return
    try:
        _, t1 = next(frame_iter)
    except StopIteration:
        yield t0, idx0
        return

    k = 0
    ratio = float(fps_in) / 60.0

    while True:
        if cancel_event and cancel_event.is_set():
            break
        pos = k * ratio
        target_idx = int(pos)
        while target_idx > idx0 and t1 is not None:
            t0 = t1
            idx0 += 1
            try:
                _, t1 = next(frame_iter)
            except StopIteration:
                t1 = None
        if t1 is None:
            if pos - idx0 < 0.99:
                yield t0, idx0
                k += 1
                continue
            break
        alpha = pos - idx0
        if alpha < 0.02:
            yield t0, idx0
        elif alpha > 0.98:
            yield t1, idx0
        else:
            with _RIFE_LOCK, torch.amp.autocast("cuda", dtype=torch.bfloat16):
                interp = interpolar_par(_RIFE_MODEL, t0, t1, timestep=alpha).float()
            yield interp, idx0
        k += 1


def generate_60fps_frames(
    p_in: subprocess.Popen, w: int, h: int, fps_in: float, cancel_event: threading.Event | None = None
) -> Iterator[tuple[torch.Tensor, int]]:
    """Yield RGB GPU tensors interpolated to 60.0 fps using RIFE."""
    return generate_60fps_from_tensors(_iter_raw_tensors(p_in, w, h, cancel_event), fps_in, cancel_event)


def build_watermark_filter(
    profile: dict[str, Any],
    ref_width: int,
    video_label: str,
    logo_idx: int,
    output_label: str | None = None,
    ass_path: str | None = None,
) -> str:
    """Build the FFmpeg filter_complex string for watermark overlay and ASS subtitles."""
    wm_width = max(2, int(ref_width * float(profile["width"])) // 2 * 2)
    if "pos_x" in profile and "pos_y" in profile:
        px = max(0.0, min(100.0, float(profile["pos_x"]))) / 100.0
        py = max(0.0, min(100.0, float(profile["pos_y"]))) / 100.0
        x = f"(W-w)*{px:.4f}"
        y = f"(H-h)*{py:.4f}"
    else:
        m = int(ref_width * float(profile.get("margin", 0.08)))
        x = str(profile["x"]).format(m=m)
        y = str(profile["y"]).format(m=m)

    out_tag = f"[{output_label}]" if output_label else ""
    if ass_path:
        fonts_arg = f":fontsdir='{_escape_filter_path(FONTS_DIR)}'" if os.path.isdir(FONTS_DIR) else ""
        subs = f",ass='{_escape_filter_path(ass_path)}'{fonts_arg}"
    else:
        subs = ""

    return (
        f"[{logo_idx}:v]scale={wm_width}:-1,format=rgba,colorchannelmixer=aa={profile['opacity']}[wm];"
        f"{video_label}[wm]overlay={x}:{y}{subs}{out_tag}"
    )


class SubprocTracker:
    """Track active FFmpeg subprocesses for immediate cancellation."""

    def __init__(self, lock: threading.Lock, proc_set: set[subprocess.Popen]) -> None:
        self.lock = lock
        self.proc_set = proc_set

    def add(self, p: subprocess.Popen | None) -> None:
        if p is not None:
            with self.lock:
                self.proc_set.add(p)

    def discard(self, p: subprocess.Popen | None) -> None:
        if p is not None:
            with self.lock:
                self.proc_set.discard(p)


def _silent_remove(path: str | None) -> None:
    if path and os.path.exists(path):
        try:
            os.remove(path)
        except Exception:
            pass


def _finalize_atomic_output(
    p_out: subprocess.Popen,
    tmp_output: str,
    final_output: str,
    cancel_event: threading.Event | None,
) -> bool:
    if cancel_event and cancel_event.is_set():
        _silent_remove(tmp_output)
        return False
    if p_out.returncode == 0 and os.path.exists(tmp_output):
        for _ in range(3):
            try:
                os.replace(tmp_output, final_output)
                return True
            except Exception:
                time.sleep(0.1)
        return os.path.exists(final_output)
    _silent_remove(tmp_output)
    return False


class _AsyncPipeWriter:
    """Write raw video frame chunks to FFmpeg stdin in a background thread."""

    def __init__(self, stream: Any, max_queued: int = 4) -> None:
        self._stream = stream
        self._queue: queue.Queue[bytes | None] = queue.Queue(maxsize=max_queued)
        self._error: BaseException | None = None
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        try:
            while True:
                chunk = self._queue.get()
                if chunk is None:
                    break
                self._stream.write(chunk)
        except BaseException as exc:
            self._error = exc

    def write(self, data: bytes) -> None:
        if self._error is not None:
            raise self._error
        self._queue.put(data)

    def close(self) -> None:
        self._queue.put(None)
        self._thread.join(timeout=30.0)
        try:
            self._stream.close()
        except Exception:
            pass
        if self._error is not None:
            raise self._error


def _get_trt_upscaler(h: int, w: int) -> tuple[Any, Any, torch.Tensor, torch.cuda.Stream] | None:
    """Load or build a cached native TensorRT FP16 engine for static (1, 3, h, w)."""
    if not HAS_TENSORRT or AI_MODEL is None:
        return None
    key = (h, w)
    if key in _TRT_ENGINES:
        return _TRT_ENGINES[key]
    try:
        os.makedirs(_TRT_CACHE_DIR, exist_ok=True)
        engine_path = os.path.join(_TRT_CACHE_DIR, f"nomos_fp16_{h}x{w}.engine")
        logger = _trt.Logger(_trt.Logger.WARNING)
        if os.path.isfile(engine_path):
            with open(engine_path, "rb") as f:
                serialized = f.read()
        else:
            log_message(f"Building TensorRT FP16 cache for {w}x{h} (one-time ~15s)...")
            inner = getattr(AI_MODEL, "model", AI_MODEL)
            dummy = torch.zeros((1, 3, h, w), device=DEVICE, dtype=torch.float16)
            fd, onnx_path = tempfile.mkstemp(suffix=".onnx")
            os.close(fd)
            try:
                with torch.inference_mode():
                    torch.onnx.export(
                        inner, dummy, onnx_path,
                        opset_version=17, input_names=["in"], output_names=["out"], dynamo=False,
                    )
                builder = _trt.Builder(logger)
                network = builder.create_network(0)
                parser = _trt.OnnxParser(network, logger)
                with open(onnx_path, "rb") as f:
                    if not parser.parse(f.read()):
                        return None
                config = builder.create_builder_config()
                mem = builder.build_serialized_network(network, config)
                if mem is None:
                    return None
                serialized = bytes(mem)
                with open(engine_path, "wb") as f:
                    f.write(serialized)
                log_message(f"TensorRT FP16 engine cached: {os.path.basename(engine_path)}")
            finally:
                _silent_remove(onnx_path)

        runtime = _trt.Runtime(logger)
        engine = runtime.deserialize_cuda_engine(serialized)
        ctx = engine.create_execution_context()
        out_buf = torch.empty((1, 3, h * AI_SCALE, w * AI_SCALE), device=DEVICE, dtype=torch.float16)
        stream = torch.cuda.Stream(device=DEVICE)
        entry = (engine, ctx, out_buf, stream)
        _TRT_ENGINES[key] = entry
        return entry
    except Exception as exc:
        log_message(f"TensorRT fallback to PyTorch ({exc})")
        return None


def _upscale_tensor_batch(tensor: torch.Tensor, target_size: tuple[int, int] | None = None) -> torch.Tensor:
    """Run NomosUni 4x via cached TensorRT FP16 or native PyTorch FP16 (with optional GPU downscale)."""
    if DEVICE.type == "cuda" and tensor.shape[0] == 1 and HAS_TENSORRT:
        trt_entry = _get_trt_upscaler(int(tensor.shape[2]), int(tensor.shape[3]))
        if trt_entry is not None:
            _engine, ctx, out_buf, trt_stream = trt_entry
            inp_c = tensor.contiguous().half()
            with torch.cuda.stream(trt_stream):
                ctx.set_tensor_address("in", inp_c.data_ptr())
                ctx.set_tensor_address("out", out_buf.data_ptr())
                ctx.execute_async_v3(trt_stream.cuda_stream)
                out_tensor = out_buf.float()
                if target_size is not None and out_tensor.shape[2:] != target_size:
                    out_tensor = F.interpolate(
                        out_tensor, size=target_size, mode="bicubic", align_corners=False, antialias=True
                    )
            torch.cuda.current_stream(DEVICE).wait_stream(trt_stream)
            return out_tensor

    if DEVICE.type == "cuda":
        tensor = tensor.to(memory_format=torch.channels_last).half()
    out_tensor = AI_MODEL(tensor).float()
    if target_size is not None and out_tensor.shape[2:] != target_size:
        out_tensor = F.interpolate(
            out_tensor, size=target_size, mode="bicubic", align_corners=False, antialias=True
        )
    return out_tensor


def _iter_nvdec_batches(
    input_path: str,
    batch_size: int,
    cancel_event: threading.Event | None = None,
) -> Iterator[torch.Tensor]:
    """Decode frames directly into CUDA tensors via PyNvVideoCodec (Zero-Copy NVDEC)."""
    assert _nvc is not None
    dec = _nvc.CreateThreadedDecoder(
        input_path,
        bufferSize=max(2, batch_size * 2),
        gpuid=GPU_ID,
        useDeviceMemory=True,
        outputColorType=_nvc.OutputColorType.RGBP,
    )
    try:
        while not (cancel_event and cancel_event.is_set()):
            frames = dec.get_batch_frames(batch_size)
            if not frames:
                break
            tensors = [torch.from_dlpack(fr).to(DEVICE).float().div_(255.0) for fr in frames]
            yield torch.stack(tensors, dim=0)
    finally:
        del dec


def _iter_input_batches(
    input_path: str,
    w: int,
    h: int,
    batch_size: int,
    cancel_event: threading.Event | None = None,
    subproc_tracker: SubprocTracker | None = None,
) -> Iterator[torch.Tensor]:
    """Yield (N, 3, H, W) GPU tensors using Zero-Copy NVDEC with FFmpeg pipe fallback."""
    if HAS_NVDEC_ZERO_COPY:
        try:
            yield from _iter_nvdec_batches(input_path, batch_size, cancel_event)
            return
        except Exception as exc:
            log_message(f"NVDEC Zero-Copy fallback to FFmpeg ({exc})")

    p_in = subprocess.Popen(
        [FFMPEG, "-hwaccel", "cuda", "-i", input_path, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=30 * 10**6, creationflags=NO_WINDOW,
    )
    if subproc_tracker is not None:
        subproc_tracker.add(p_in)
    try:
        yield from _iter_raw_batches(p_in, w, h, batch_size, cancel_event)
        if p_in.stdout:
            try:
                p_in.stdout.close()
            except Exception:
                pass
        p_in.wait()
    finally:
        if p_in.poll() is None:
            try:
                p_in.kill()
            except Exception:
                pass
        if subproc_tracker is not None:
            subproc_tracker.discard(p_in)


def _iter_raw_batches(
    p_in: subprocess.Popen,
    w: int,
    h: int,
    batch_size: int,
    cancel_event: threading.Event | None = None,
) -> Iterator[torch.Tensor]:
    """Prefetch decoded RGB batches in a background thread using pinned CPU memory."""
    assert p_in.stdout is not None
    frame_bytes = w * h * 3
    use_pinned = DEVICE.type == "cuda"
    q: queue.Queue[torch.Tensor | None] = queue.Queue(maxsize=1)

    def _reader() -> None:
        try:
            while not (cancel_event and cancel_event.is_set()):
                frames = []
                for _ in range(batch_size):
                    raw = p_in.stdout.read(frame_bytes)
                    if len(raw) < frame_bytes:
                        break
                    frames.append(np.frombuffer(raw, dtype=np.uint8).reshape((h, w, 3)))
                if not frames:
                    break
                batch_np = np.array(np.stack(frames, axis=0), copy=True)
                t = torch.from_numpy(batch_np).permute(0, 3, 1, 2).float().div_(255.0)
                if use_pinned:
                    t = t.pin_memory()
                q.put(t)
        finally:
            q.put(None)

    threading.Thread(target=_reader, daemon=True).start()
    while True:
        item = q.get()
        if item is None:
            break
        yield item.to(DEVICE, non_blocking=use_pinned)


def _tensor_to_uint8_bytes(tensor: torch.Tensor) -> bytes:
    """Convert a (N, C, H, W) float [0,1] GPU tensor to tightly packed RGB uint8 bytes."""
    out_u8 = (tensor.mul(255).clamp_(0, 255)).to(torch.uint8)
    return out_u8.permute(0, 2, 3, 1).contiguous().cpu().numpy().tobytes()


def _run_ai_tensor(tensor: torch.Tensor, target_size: tuple[int, int] | None = None) -> bytes:
    return _tensor_to_uint8_bytes(_upscale_tensor_batch(tensor, target_size))


def _infer_ai_batch_gpu(batch_tensor: torch.Tensor, target_size: tuple[int, int] | None = None) -> torch.Tensor:
    """Run NomosUni 4x returning a GPU tensor with OOM single-frame fallback."""
    with _UPSCALE_LOCK:
        try:
            return _upscale_tensor_batch(batch_tensor, target_size)
        except torch.cuda.OutOfMemoryError:
            if batch_tensor.shape[0] <= 1:
                raise
            torch.cuda.empty_cache()
            parts = [_upscale_tensor_batch(batch_tensor[i : i + 1], target_size) for i in range(batch_tensor.shape[0])]
            return torch.cat(parts, dim=0)


def _infer_ai_batch(batch_tensor: torch.Tensor, target_size: tuple[int, int] | None = None) -> bytes:
    """Run NomosUni 4x inference returning RGB bytes (with OOM single-frame fallback)."""
    return _tensor_to_uint8_bytes(_infer_ai_batch_gpu(batch_tensor, target_size))


def _apply_watermark_60fps(
    input_path: str,
    output_path: str,
    profile: dict[str, Any],
    w: int,
    h: int,
    fps: float,
    total_frames: int,
    ass_path: str | None,
    progress_callback: Callable[[str, int, int], None] | None = None,
    cancel_event: threading.Event | None = None,
    subproc_tracker: SubprocTracker | None = None,
) -> bool:
    init_rife_model()
    log_message(f"Interpolating {fps:.1f} fps -> 60 fps (RIFE GPU) on {os.path.basename(input_path)}...")
    tmp_output = output_path + ".tmp.mp4"
    filter_v = build_watermark_filter(profile, w, "[0:v]", 2, "outv", ass_path=ass_path)
    extra_in, filter_a, audio_maps, _ = build_ffmpeg_audio_args(input_path, 1, 3)
    filter_total = f"{filter_v};{filter_a}" if filter_a else filter_v

    p_out = subprocess.Popen(
        [
            FFMPEG, "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", "60", "-i", "-",
            "-i", input_path, "-i", profile["logo"], *extra_in,
            "-filter_complex", filter_total, "-map", "[outv]", *audio_maps,
            *get_video_encoder(), "-shortest", "-movflags", "+faststart", tmp_output,
        ],
        stdin=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=30 * 10**6, creationflags=NO_WINDOW,
    )
    if subproc_tracker is not None:
        subproc_tracker.add(p_out)

    writer: _AsyncPipeWriter | None = None
    try:
        assert p_out.stdin is not None
        writer = _AsyncPipeWriter(p_out.stdin)
        def _iter_single_frames() -> Iterator[tuple[int, torch.Tensor]]:
            idx = 0
            for batch_t in _iter_input_batches(input_path, w, h, 1, cancel_event, subproc_tracker):
                yield idx, batch_t
                idx += 1

        with torch.inference_mode():
            for tensor, idx_in in generate_60fps_from_tensors(_iter_single_frames(), fps, cancel_event):
                if cancel_event and cancel_event.is_set():
                    break
                out_u8 = (tensor.mul(255).clamp(0, 255)).to(torch.uint8)
                writer.write(out_u8.squeeze(0).permute(1, 2, 0).contiguous().cpu().numpy().tobytes())
                if progress_callback and total_frames > 0:
                    pct = min(100, int((idx_in / total_frames) * 100))
                    progress_callback(f"{idx_in}/{total_frames} ({pct}%)", idx_in, total_frames)
        writer.close()
        writer = None
        p_out.wait()
        return _finalize_atomic_output(p_out, tmp_output, output_path, cancel_event)
    except Exception as exc:
        log_message(f"60 fps pipeline error: {exc}")
        try:
            p_out.kill()
        except Exception:
            pass
        _silent_remove(tmp_output)
        return False
    finally:
        if subproc_tracker is not None:
            subproc_tracker.discard(p_out)
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()


def apply_watermark(
    input_path: str,
    output_path: str,
    profile: dict[str, Any],
    progress_callback: Callable[[str, int, int], None] | None = None,
    cancel_event: threading.Event | None = None,
    subproc_tracker: SubprocTracker | None = None,
    page: str | None = None,
    words_override: list[Any] | None = None,
) -> bool:
    """Apply watermark, subtitles, audio mixing, and optional 60 fps without AI upscaling."""
    ass_path = generate_subtitles(input_path, cancel_event, page=page, words_override=words_override)
    cap = cv2.VideoCapture(input_path)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or get_video_width(input_path)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1280
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    cap.release()

    if OPTIONS["fps_60"] and os.path.isfile(RIFE_WEIGHTS) and w > 0 and h > 0 and fps < 58.0:
        try:
            return _apply_watermark_60fps(
                input_path, output_path, profile, w, h, fps, total_frames, ass_path,
                progress_callback, cancel_event, subproc_tracker,
            )
        finally:
            _silent_remove(ass_path)

    tmp_output = output_path + ".tmp.mp4"
    filter_v = build_watermark_filter(profile, w, "[0:v]", 1, "outv", ass_path=ass_path)
    extra_in, filter_a, audio_maps, _ = build_ffmpeg_audio_args(input_path, 0, 2)
    filter_total = f"{filter_v};{filter_a}" if filter_a else filter_v

    p = subprocess.Popen(
        [
            FFMPEG, "-y", "-i", input_path, "-i", profile["logo"], *extra_in,
            "-filter_complex", filter_total, "-map", "[outv]", *audio_maps,
            *get_video_encoder(), "-shortest", "-movflags", "+faststart", tmp_output,
        ],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=NO_WINDOW,
    )
    if subproc_tracker is not None:
        subproc_tracker.add(p)

    try:
        while p.poll() is None:
            if cancel_event and cancel_event.is_set():
                p.kill()
                break
            time.sleep(0.1)
        return _finalize_atomic_output(p, tmp_output, output_path, cancel_event)
    finally:
        _silent_remove(ass_path)
        if subproc_tracker is not None:
            subproc_tracker.discard(p)


def upscale_and_watermark(
    input_path: str,
    output_path: str,
    profile: dict[str, Any],
    target_width: int,
    progress_callback: Callable[[str, int, int], None] | None = None,
    cancel_event: threading.Event | None = None,
    subproc_tracker: SubprocTracker | None = None,
    page: str | None = None,
    words_override: list[Any] | None = None,
) -> bool:
    """Upscale video with NomosUni 4x on GPU and apply watermark, subtitles, audio, and 60 fps."""
    if get_video_width(input_path) >= target_width:
        return apply_watermark(
            input_path, output_path, profile, progress_callback, cancel_event,
            subproc_tracker, page=page, words_override=words_override,
        )

    init_upscale_model()
    ass_path = generate_subtitles(input_path, cancel_event, page=page, words_override=words_override)

    cap = cv2.VideoCapture(input_path)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    if w <= 0 or h <= 0:
        _silent_remove(ass_path)
        return False

    out_w, out_h = w * AI_SCALE, h * AI_SCALE
    target_h = max(2, int(round(h * target_width / w)) // 2 * 2)
    gpu_downscale = out_w > target_width
    pipe_w, pipe_h = (target_width, target_h) if gpu_downscale else (out_w, out_h)
    target_size = (target_h, target_width) if gpu_downscale else None

    use_60fps = OPTIONS["fps_60"] and (fps < 58.0) and os.path.isfile(RIFE_WEIGHTS)
    out_fps = 60.0 if use_60fps else fps
    if use_60fps:
        init_rife_model()
        log_message(f"Interpolating {fps:.1f} fps -> 60 fps (RIFE GPU) + AI {target_width}p on {os.path.basename(input_path)}...")

    pre_scale = "[0:v]cas=0.7[v];" if gpu_downscale else f"[0:v]scale={target_width}:-2:flags=lanczos,cas=0.7[v];"
    filter_v = pre_scale + build_watermark_filter(
        profile, target_width, "[v]", 2, "outv", ass_path=ass_path
    )
    extra_in, filter_a, audio_maps, _ = build_ffmpeg_audio_args(input_path, 1, 3)
    filter_total = f"{filter_v};{filter_a}" if filter_a else filter_v

    tmp_output = output_path + ".tmp.mp4"
    p_out = subprocess.Popen(
        [
            FFMPEG, "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{pipe_w}x{pipe_h}", "-r", str(out_fps), "-i", "-",
            "-i", input_path, "-i", profile["logo"], *extra_in,
            "-filter_complex", filter_total, "-map", "[outv]", *audio_maps,
            *get_video_encoder(), "-shortest", "-movflags", "+faststart", tmp_output,
        ],
        stdin=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=30 * 10**6, creationflags=NO_WINDOW,
    )
    if subproc_tracker is not None:
        subproc_tracker.add(p_out)

    batch_size = 2 if (w * h) <= 480 * 854 else 1
    count = 0
    writer: _AsyncPipeWriter | None = None
    try:
        assert p_out.stdin is not None
        writer = _AsyncPipeWriter(p_out.stdin)
        with torch.inference_mode():
            if use_60fps:
                def _iter_upscaled_frames() -> Iterator[tuple[int, torch.Tensor]]:
                    idx_out = 0
                    for tensor in _iter_input_batches(input_path, w, h, batch_size, cancel_event, subproc_tracker):
                        up_batch = _infer_ai_batch_gpu(tensor, target_size)
                        for b_i in range(up_batch.shape[0]):
                            yield idx_out, up_batch[b_i : b_i + 1]
                            idx_out += 1

                for t_frame, idx_in in generate_60fps_from_tensors(_iter_upscaled_frames(), fps, cancel_event):
                    if cancel_event and cancel_event.is_set():
                        break
                    writer.write(_tensor_to_uint8_bytes(t_frame))
                    if progress_callback and total_frames > 0:
                        pct = min(100, int((idx_in / total_frames) * 100))
                        progress_callback(f"{idx_in}/{total_frames} ({pct}%)", idx_in, total_frames)
            else:
                for tensor in _iter_input_batches(input_path, w, h, batch_size, cancel_event, subproc_tracker):
                    if cancel_event and cancel_event.is_set():
                        break
                    writer.write(_infer_ai_batch(tensor, target_size))
                    count += int(tensor.shape[0])
                    if progress_callback and total_frames > 0:
                        pct = min(100, int((count / total_frames) * 100))
                        progress_callback(f"{count}/{total_frames} ({pct}%)", count, total_frames)

        writer.close()
        writer = None
        p_out.wait()
        return _finalize_atomic_output(p_out, tmp_output, output_path, cancel_event)
    except Exception as exc:
        log_message(f"Processing pipeline error: {exc}")
        try:
            p_out.kill()
        except Exception:
            pass
        _silent_remove(tmp_output)
        return False
    finally:
        _silent_remove(ass_path)
        if subproc_tracker is not None:
            subproc_tracker.discard(p_out)
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()


def append_outro(
    video_path: str,
    profile: dict[str, Any],
    cancel_event: threading.Event | None = None,
    subproc_tracker: SubprocTracker | None = None,
) -> None:
    """Append a 2-second fade-in logo outro clip at the end of the video."""
    if not OPTIONS["outro"]:
        return
    tmp = video_path + ".outro.tmp.mp4"
    p: subprocess.Popen | None = None
    try:
        info = subprocess.run([FFMPEG, "-i", video_path], capture_output=True, text=True, creationflags=NO_WINDOW).stderr
        m = re.search(r"Video:.*?, (\d{2,5})x(\d{2,5})", info)
        if not m:
            return
        w_out, h_out = int(m.group(1)) // 2 * 2, int(m.group(2)) // 2 * 2
        fps = get_video_fps(video_path)
        dur = OUTRO_DURATION
        lw = max(2, int(w_out * 0.45) // 2 * 2)
        has_audio = "Audio:" in info

        fc = (
            f"[1:v]scale={lw}:-2,format=rgba[lg];"
            f"color=c=black:s={w_out}x{h_out}:r={fps}:d={dur}[bg];"
            f"[bg][lg]overlay=(W-w)/2:(H-h)/2:format=auto,fade=t=in:st=0:d=0.5,format=yuv420p,setsar=1[ov];"
            f"[0:v]scale={w_out}:{h_out},setsar=1,fps={fps},format=yuv420p[mv];"
        )
        if has_audio:
            fc += (
                "[0:a]aresample=44100,aformat=sample_fmts=fltp:channel_layouts=stereo[ma];"
                f"anullsrc=r=44100:cl=stereo:d={dur},aformat=sample_fmts=fltp[oa];"
                "[mv][ma][ov][oa]concat=n=2:v=1:a=1[v][a]"
            )
        else:
            fc += "[mv][ov]concat=n=2:v=1:a=0[v]"

        cmd = [
            FFMPEG, "-y", "-i", video_path, "-loop", "1", "-t", str(dur), "-framerate", str(fps),
            "-i", profile["logo"], "-filter_complex", fc, "-map", "[v]",
        ]
        if has_audio:
            cmd += ["-map", "[a]"]
        cmd += [*get_video_encoder()]
        if has_audio:
            cmd += ["-c:a", "aac", "-b:a", "192k"]
        cmd += ["-movflags", "+faststart", tmp]

        log_message(f"Appending 2s outro to {os.path.basename(video_path)}...")
        p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=NO_WINDOW)
        if subproc_tracker is not None:
            subproc_tracker.add(p)
        while p.poll() is None:
            if cancel_event and cancel_event.is_set():
                p.kill()
                return
            time.sleep(0.1)
        if p.returncode == 0 and os.path.exists(tmp):
            for _ in range(3):
                try:
                    os.replace(tmp, video_path)
                    log_message(f"Outro appended to {os.path.basename(video_path)}.")
                    return
                except Exception:
                    time.sleep(0.1)
        else:
            log_message("Could not append outro; keeping video without it.")
    except Exception as exc:
        log_message(f"Outro skipped: {exc}")
    finally:
        if subproc_tracker is not None and p is not None:
            subproc_tracker.discard(p)
        _silent_remove(tmp)


def merge_videos(
    input_paths: list[str],
    output_path: str,
    cancel_event: threading.Event | None = None,
    subproc_tracker: SubprocTracker | None = None,
) -> bool:
    """Concatenate videos in the given order (stream copy or NVENC re-encode fallback)."""
    if not input_paths:
        return False
    if len(input_paths) == 1:
        try:
            shutil.copy2(input_paths[0], output_path)
            return True
        except Exception:
            return False

    tmp_dir = tempfile.mkdtemp(prefix="concat_")
    concat_txt = os.path.join(tmp_dir, "list.txt")
    tmp_output = output_path + ".tmp.mp4"

    try:
        with open(concat_txt, "w", encoding="utf-8") as f:
            for r in input_paths:
                r_esc = r.replace("\\", "/").replace("'", "'\\''")
                f.write(f"file '{r_esc}'\n")

        p = subprocess.Popen(
            [FFMPEG, "-y", "-f", "concat", "-safe", "0", "-i", concat_txt, "-c", "copy", "-movflags", "+faststart", tmp_output],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=NO_WINDOW,
        )
        if subproc_tracker:
            subproc_tracker.add(p)
        while p.poll() is None:
            if cancel_event and cancel_event.is_set():
                p.kill()
                return False
            time.sleep(0.1)
        if subproc_tracker:
            subproc_tracker.discard(p)

        ok = p.returncode == 0 and os.path.exists(tmp_output) and os.path.getsize(tmp_output) > 1000
        if not ok:
            if cancel_event and cancel_event.is_set():
                return False
            _silent_remove(tmp_output)
            p2 = subprocess.Popen(
                [
                    FFMPEG, "-y", "-f", "concat", "-safe", "0", "-i", concat_txt,
                    *get_video_encoder(), "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", tmp_output,
                ],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=NO_WINDOW,
            )
            if subproc_tracker:
                subproc_tracker.add(p2)
            while p2.poll() is None:
                if cancel_event and cancel_event.is_set():
                    p2.kill()
                    return False
                time.sleep(0.1)
            if subproc_tracker:
                subproc_tracker.discard(p2)
            ok = p2.returncode == 0 and os.path.exists(tmp_output) and os.path.getsize(tmp_output) > 1000

        if ok:
            for _ in range(3):
                try:
                    os.replace(tmp_output, output_path)
                    return True
                except Exception:
                    time.sleep(0.1)
            return os.path.exists(output_path)
        return False
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        _silent_remove(tmp_output)

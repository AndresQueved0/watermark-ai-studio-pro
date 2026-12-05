# Watermark AI Studio Pro

Desktop application and local web server for GPU-accelerated batch vertical video editing: configurable watermarks, dynamic karaoke-style subtitles (Whisper), loudness normalization (`loudnorm`), background music mixing, 60 FPS frame interpolation (RIFE), and AI super-resolution (Real-ESRGAN / Spandrel).

## Tech Stack & Requirements

- **Python:** 3.10+
- **Recommended GPU:** NVIDIA CUDA (NVENC hardware encoding; automatic `libx264` CPU fallback)
- **Core Dependencies:** PyTorch, Spandrel, RIFE, `faster-whisper`, `ffmpeg` (`imageio-ffmpeg`), `CustomTkinter`, `Pillow`, `OpenCV`, `Flask` + `Waitress`

## Model Downloads (Required)

Model weights are excluded from Git due to file size. Download them separately and place them in the paths below:

1. **AI Upscaling — `4x-NomosUni_span_multijpg.pth`** (used for 720p / 1080p AI upscaling)
   - Download from Hugging Face: https://huggingface.co/Phips/4xNomosUni_span_multijpg
   - Or OpenModelDB: https://openmodeldb.info/models/4x-NomosUni_span_multijpg
   - Target path: `realesrgan/models/4x-NomosUni_span_multijpg.pth`

2. **60 FPS Frame Interpolation — RIFE v4.25 (`flownet.pkl`)**
   - Official repository: https://github.com/hzwer/Practical-RIFE (Model List → `4.25`)
   - Hugging Face mirror: https://huggingface.co/daydreamlive/RIFE
   - Target path: `rife/flownet.pkl`

3. **Speech-to-Text Subtitles — `faster-whisper`**
   - Automatically downloaded on first run (`medium` on CUDA GPU, `small` fallback on CPU).

## Quick Start

1. Install Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Place the downloaded model weights in `realesrgan/models/4x-NomosUni_span_multijpg.pth` and `rife/flownet.pkl`.
3. Launch the desktop app, the chronological merger, or the local web server:
   ```bash
   python watermark_studio.py
   python watermark_merger.py
   python web_server.py
   ```
4. Open **Position & Size** in the app and click **Logo...** to select your watermark PNG per profile. All paths, coordinates, and styles are saved locally in `config.json` (gitignored).

## Project Structure

```text
├── watermark_studio.py       # Main batch-processing desktop app
├── watermark_merger.py       # Batch-processing + chronological video merger
├── web_server.py             # Local LAN/mobile web server (Flask + Waitress)
├── src/
│   ├── config.py             # Portable paths, profiles, styles, and JSON persistence
│   ├── fonts.py              # Local and Windows system font catalog
│   ├── audio.py              # Audio stream detection, background music, and FFmpeg mixing
│   ├── subtitles.py          # Whisper transcription, disk cache, and ASS generation
│   ├── gpu_pipeline.py       # CUDA pipeline (Real-ESRGAN, RIFE 60 FPS, NVENC, concat)
│   ├── preview.py            # Real-time composite preview rendering
│   └── ui/
│       ├── base_app.py       # Shared Studio GUI base (CustomTkinter)
│       ├── style_window.py   # Live subtitle & font studio editor
│       ├── watermark_window.py # Interactive drag-and-drop watermark & logo editor
│       └── transcript_window.py # Manual transcript review modal
├── rife/                     # RIFE 60 FPS interpolation engine (weights excluded)
├── fuentes/                  # Custom .ttf / .otf fonts
└── musica/                   # Background music tracks
```

## Usage

- **Standard Batch Processing (`watermark_studio.py`):** Select the input folder, target profile, quality preset (`Original (No AI)`, `720p (AI)`, `1080p (AI)`), and toggle subtitles, 60 FPS interpolation, `loudnorm`, background music, or 2s outro.
- **Process & Merge (`watermark_merger.py`):** Processes clips in chronological creation order and concatenates them into a single output video.
- **Interactive Previews:** Open **Position & Size** to drag, scale, pick a PNG logo, or adjust watermark opacity over a live frame, or **Style & Fonts** to customize subtitle typography, colors, outline, shadow, and background box. Changes are saved automatically.

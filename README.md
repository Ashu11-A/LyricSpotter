<div align="center">

# LyricSpotter

![License](https://img.shields.io/github/license/Ashu11-A/LyricSpotter?style=for-the-badge&color=302D41&labelColor=f9e2af&logoColor=302D41)
![Stars](https://img.shields.io/github/stars/Ashu11-A/LyricSpotter?style=for-the-badge&color=302D41&labelColor=f9e2af&logoColor=302D41)
![Last Commit](https://img.shields.io/github/last-commit/Ashu11-A/LyricSpotter?style=for-the-badge&color=302D41&labelColor=b4befe&logoColor=302D41)
![Repo Size](https://img.shields.io/github/repo-size/Ashu11-A/LyricSpotter?style=for-the-badge&color=302D41&labelColor=90dceb&logoColor=302D41)

<br>

<p align="center">
  <strong>OCR-powered extractor for lyrics, subtitles, and overlaid video text, developed by <a href="https://github.com/Ashu11-A">@Ashu</a>.</strong>
  <br>
  <sub>
    Detects subtitle regions, refines timestamps, and exports SRT plus plain-text transcriptions.
    <br>
    Currently supports PaddleOCR and Surya OCR.
  </sub>
</p>

<p align="center">
  <a href="https://github.com/Ashu11-A/LyricSpotter/stargazers">
    <img src="https://img.shields.io/badge/Leave%20a%20Star%20-302D41?style=for-the-badge&color=302D41&labelColor=302D41" alt="Star Repo">
  </a>
</p>

</div>

---

LyricSpotter extracts lyrics, subtitles, and overlaid text from videos using OCR. It is currently focused on music videos and clips where the text appears near the bottom of the frame, then exports synchronized subtitles and a chronological text transcription.

## Current Features

- Reads a video file and normalizes processing resolution to a maximum of `1920x1080`.
- Detects a broad subtitle search area in the lower third of the frame.
- Dynamically calibrates a smaller working ROI from OCR text boxes.
- Samples video segments in parallel to detect text changes.
- Refines transition timestamps with binary search.
- Uses PaddleOCR by default.
- Supports Surya OCR with `--ocr surya`.
- Deduplicates nearby similar entries to reduce OCR noise.
- Generates `subtitles.srt` and `transcription.txt`.
- Optionally saves debug PNG crops and a `video_debug.mp4` with ROI and heatmap overlays.
- Includes a benchmark mode for comparing PaddleOCR and Surya OCR on problematic timestamps.

## Output Files

Normal processing writes:

- `subtitles.srt`: synchronized subtitles with timestamps.
- `transcription.txt`: extracted text in chronological order, without timestamps.

With `--debug-video`, it also writes:

- `video_debug.mp4`: a 720p debug video with the search area, active ROI, and pixel-difference heatmap.

With `--debug-images`, it also writes debug crops under:

- `debug/ocr_input/`
- `debug/ocr_input_tratado/`

## Requirements

- Linux x86_64.
- Python `>=3.12,<3.14`.
- `uv`.
- `ffmpeg` available in `PATH`.
- NVIDIA GPU recommended for PaddleOCR GPU.

The project uses `paddlepaddle-gpu` from the CUDA 12.3 index configured in `pyproject.toml`. Your NVIDIA driver must be compatible with CUDA 12.3 or newer.

## Installation

```bash
uv sync
```

The first run may take longer if PaddleOCR or Surya OCR needs to download model files.

## Usage

```bash
# Basic extraction
uv run src/main.py input.mp4 --output ./output

# Explicitly use PaddleOCR
uv run src/main.py input.mp4 --output ./output --ocr paddle

# Use Surya OCR
uv run src/main.py input.mp4 --output ./output --ocr surya

# Process a specific time range with start/end
uv run src/main.py input.mp4 --output ./output \
  --start 00:00:58,406 \
  --end 00:01:19,250

# Process a specific time range with --range
uv run src/main.py input.mp4 --output ./output \
  --range "00:00:58,406 to 00:01:19,250"

# Save OCR debug crops
uv run src/main.py input.mp4 --output ./output --debug-images

# Generate debug video
uv run src/main.py input.mp4 --output ./output --debug-video

# Compare PaddleOCR and Surya OCR against a reference text file
uv run src/main.py input.mp4 \
  --output ./output \
  --compare-models \
  --original-file original.txt
```

Accepted timestamp formats include `HH:MM:SS,mmm` and decimal-point variants.

## Pipeline

1. Open the video with OpenCV to read metadata.
2. Stream frames by time range with ffmpeg.
3. Use the lower frame area as the initial subtitle search region.
4. Detect OCR text boxes and update the active ROI.
5. Split the video into parallel processing segments.
6. Detect text changes and refine transition timestamps.
7. Deduplicate similar consecutive entries.
8. Write the final SRT and plain-text transcription.

## Benchmark Mode

After generating an SRT, benchmark mode compares OCR output against a reference `original.txt` file. It finds SRT entries with high character error rate, runs both OCR engines on those timestamps, and writes a comparison report to `benchmark_report.json`.

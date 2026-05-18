"""Main entry point for subtitle extraction from video files."""

import argparse
import re
import sys
from pathlib import Path

# Allow running `python src/main.py` directly by adding project root to path
if __name__ == "__main__" and __package__ is None:
    project_root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(project_root))

import cv2

from src.benchmark.comparison import (
    find_problematic_timestamps,
    print_benchmark_report,
    run_ocr_comparison,
)
from src.video.processor import process_video


SRT_TIME_RE = re.compile(
    r"^(?:(?P<hours>\d{1,2}):)?(?P<minutes>\d{1,2}):"
    r"(?P<seconds>\d{1,2})(?:[,.](?P<milliseconds>\d{1,3}))?$"
)


def parse_timestamp_ms(value: str) -> int:
    """Parse timestamps like HH:MM:SS,mmm or MM:SS.mmm to milliseconds."""
    normalized = value.strip()
    match = SRT_TIME_RE.match(normalized)
    if not match:
        raise argparse.ArgumentTypeError(
            f"invalid timestamp: {value!r}. Use HH:MM:SS,mmm, e.g. 00:00:58,406"
        )

    hours = int(match.group("hours") or 0)
    minutes = int(match.group("minutes"))
    seconds = int(match.group("seconds"))
    milliseconds_text = match.group("milliseconds") or "0"
    milliseconds = int(milliseconds_text.ljust(3, "0"))

    if minutes >= 60 or seconds >= 60:
        raise argparse.ArgumentTypeError(
            f"invalid timestamp: {value!r}. Minutes and seconds must be lower than 60."
        )

    return ((hours * 60 + minutes) * 60 + seconds) * 1_000 + milliseconds


def parse_time_range(value: str) -> tuple[int, int]:
    """Parse a text time range, e.g. '00:00:58,406 to 00:01:19,250'."""
    parts = re.split(
        r"\s+(?:to|until|through|a|à|á|ate|até|->|-)\s+",
        value.strip(),
        maxsplit=1,
    )
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(
            "invalid range. Use, for example: "
            "'00:00:58,406 to 00:01:19,250'"
        )
    return parse_timestamp_ms(parts[0]), parse_timestamp_ms(parts[1])


def main() -> None:
    arg_parser = argparse.ArgumentParser(
        description="Extract video subtitles with high temporal precision using OCR."
    )
    arg_parser.add_argument("video", type=Path, help="Path to the video file")
    arg_parser.add_argument(
        "--output",
        dest="output_dir",
        type=Path,
        default=Path("."),
        help="Output directory for generated files (default: current directory)",
    )
    arg_parser.add_argument(
        "--compare-models",
        dest="compare_models",
        action="store_true",
        help="Run a PaddleOCR vs Surya OCR benchmark on problematic frames",
    )
    arg_parser.add_argument(
        "--srt-file",
        dest="srt_file",
        type=Path,
        default=None,
        help="SRT file used to find problematic timestamps (default: output/subtitles.srt)",
    )
    arg_parser.add_argument(
        "--original-file",
        dest="original_file",
        type=Path,
        default=Path("original.txt"),
        help="Reference text file for comparison (default: original.txt)",
    )
    arg_parser.add_argument(
        "--ocr",
        dest="ocr_name",
        choices=("paddle", "surya"),
        default="paddle",
        help="OCR backend for normal extraction (default: paddle)",
    )
    arg_parser.add_argument(
        "--debug-images",
        dest="save_debug_images",
        action="store_true",
        help="Save OCR/calibration PNG crops for diagnostics (disabled by default)",
    )
    arg_parser.add_argument(
        "--debug-video",
        dest="save_debug_video",
        action="store_true",
        help="Generate video_debug.mp4 with ROI/heatmap overlays (disabled by default)",
    )
    arg_parser.add_argument(
        "--start",
        dest="start_ms",
        type=parse_timestamp_ms,
        default=None,
        help="Start timestamp to process, e.g. 00:00:58,406",
    )
    arg_parser.add_argument(
        "--end",
        dest="end_ms",
        type=parse_timestamp_ms,
        default=None,
        help="End timestamp to process, e.g. 00:01:19,250",
    )
    arg_parser.add_argument(
        "--range",
        dest="time_range",
        type=parse_time_range,
        default=None,
        help="Time range to process, e.g. '00:00:58,406 to 00:01:19,250'",
    )
    args = arg_parser.parse_args()

    video_path: Path = args.video
    output_dir: Path = args.output_dir

    if not video_path.exists():
        print(f"Error: file not found: {video_path}", file=sys.stderr)
        sys.exit(1)

    start_ms = args.start_ms
    end_ms = args.end_ms
    if args.time_range is not None:
        if start_ms is not None or end_ms is not None:
            print(
                "Error: use --range or --start/--end, not both.",
                file=sys.stderr,
            )
            sys.exit(1)
        start_ms, end_ms = args.time_range

    if (start_ms is None) != (end_ms is None):
        print("Error: provide --start and --end together.", file=sys.stderr)
        sys.exit(1)
    if start_ms is not None and end_ms is not None and start_ms >= end_ms:
        print("Error: --start must be lower than --end.", file=sys.stderr)
        sys.exit(1)

    output_dir.mkdir(parents=True, exist_ok=True)

    # Model comparison mode
    if args.compare_models:
        srt_path = args.srt_file or (output_dir / "subtitles.srt")
        original_path = args.original_file

        if not srt_path.exists():
            print(f"SRT file not found: {srt_path}")
            print("Run extraction without --compare-models first to generate the SRT.")
            sys.exit(1)

        if not original_path.exists():
            print(f"Reference file not found: {original_path}")
            sys.exit(1)

        print(f"Analyzing problematic timestamps in: {srt_path}")
        problematic = find_problematic_timestamps(srt_path, original_path)

        if not problematic:
            print("No problematic timestamps found (CER >= 15%)")
            sys.exit(0)

        print(f"Found {len(problematic)} problematic timestamps for analysis")

        # Extract video dimensions
        probe_capture = cv2.VideoCapture(str(video_path))
        frame_width = int(probe_capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(probe_capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        probe_capture.release()

        # Normalize resolution
        proc_scale = min(1.0, 1920 / frame_width, 1080 / frame_height)
        proc_width = (int(frame_width * proc_scale) // 2) * 2
        proc_height = (int(frame_height * proc_scale) // 2) * 2

        # Load reference lines
        with original_path.open("r", encoding="utf-8") as f:
            original_lines = [l.strip() for l in f.readlines() if l.strip()]

        # Run comparison
        results = run_ocr_comparison(
            video_path, proc_width, proc_height, problematic, original_lines
        )

        # Generate report
        report_path = output_dir / "benchmark_report.json"
        print_benchmark_report(results, report_path)
        sys.exit(0)

    # Normal extraction mode
    try:
        process_video(
            video_path,
            output_dir,
            args.ocr_name,
            args.save_debug_images,
            args.save_debug_video,
            start_ms=start_ms,
            end_ms=end_ms,
        )
    except Exception as error:
        print(f"\nError during processing: {error}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

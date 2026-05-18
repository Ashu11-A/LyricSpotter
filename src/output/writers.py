"""Output file writers for subtitles and transcriptions."""

from pathlib import Path

from src.delimiter.data import SubtitleEntry


def ms_to_srt_timestamp(milliseconds: int) -> str:
    hours = milliseconds // 3_600_000
    minutes = (milliseconds % 3_600_000) // 60_000
    seconds = (milliseconds % 60_000) // 1_000
    ms = milliseconds % 1_000
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{ms:03d}"


def write_srt_file(subtitle_entries: list[SubtitleEntry], output_path: Path) -> None:
    with output_path.open("w", encoding="utf-8") as srt_file:
        for entry in subtitle_entries:
            srt_file.write(f"{entry.index}\n")
            srt_file.write(
                f"{ms_to_srt_timestamp(entry.start_ms)} --> {ms_to_srt_timestamp(entry.end_ms)}\n"
            )
            srt_file.write(f"{entry.text}\n\n")


def write_transcription_file(
    subtitle_entries: list[SubtitleEntry],
    output_path: Path,
) -> None:
    with output_path.open("w", encoding="utf-8") as transcription_file:
        for entry in subtitle_entries:
            transcription_file.write(f"{entry.text}\n")

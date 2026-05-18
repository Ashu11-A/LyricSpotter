"""Subtitle entry deduplication utilities."""

from src.delimiter.data import SubtitleEntry
from src.utils.text import pick_representative_text, text_similarity


def deduplicate_subtitle_entries(
    entries: list[SubtitleEntry],
    similarity_threshold: float = 0.88,
    max_gap_ms: int = 300,
) -> list[SubtitleEntry]:
    """
    Agrupa entradas consecutivas cujos textos são semanticamente equivalentes
    (pequenos erros de OCR) e retém o texto medóide de cada grupo.
    Entradas separadas por mais de `max_gap_ms` nunca são agrupadas, mesmo que similares,
    para preservar repetições intencionais de letra.
    """
    if not entries:
        return []

    merged_entries: list[SubtitleEntry] = []
    active_group: list[SubtitleEntry] = [entries[0]]

    for current_entry in entries[1:]:
        last_in_group = active_group[-1]
        time_gap_ms = current_entry.start_ms - last_in_group.end_ms
        similarity = text_similarity(current_entry.text, last_in_group.text)

        if time_gap_ms <= max_gap_ms and similarity >= similarity_threshold:
            active_group.append(current_entry)
        else:
            representative_text = pick_representative_text([entry.text for entry in active_group])
            merged_entries.append(SubtitleEntry(
                index=0,
                start_ms=active_group[0].start_ms,
                end_ms=active_group[-1].end_ms,
                text=representative_text,
            ))
            active_group = [current_entry]

    representative_text = pick_representative_text([entry.text for entry in active_group])
    merged_entries.append(SubtitleEntry(
        index=0,
        start_ms=active_group[0].start_ms,
        end_ms=active_group[-1].end_ms,
        text=representative_text,
    ))

    for new_index, entry in enumerate(merged_entries, start=1):
        entry.index = new_index

    return merged_entries

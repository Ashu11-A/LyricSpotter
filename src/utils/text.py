"""Text processing and clustering utilities."""

import difflib

import numpy as np


def text_similarity(text_a: str, text_b: str) -> float:
    """Similaridade normalizada entre dois textos, insensível a maiúsculas/minúsculas."""
    return difflib.SequenceMatcher(None, text_a.upper(), text_b.upper()).ratio()


def pick_representative_text(texts: list[str]) -> str:
    """
    Seleciona o texto medóide do grupo: aquele com a menor soma de distâncias
    aos demais membros, representando a versão mais central/correta do conjunto.
    """
    if len(texts) == 1:
        return texts[0]
    best_text = texts[0]
    best_total_distance = float("inf")
    for candidate in texts:
        total_distance = sum(1.0 - text_similarity(candidate, other) for other in texts)
        if total_distance < best_total_distance:
            best_total_distance = total_distance
            best_text = candidate
    return best_text


def cluster_y_positions(
    y_values: list[float],
    gap_threshold: float = 80.0,
) -> list[list[float]]:
    """Agrupa posições Y próximas em clusters separados por lacunas maiores que `gap_threshold`."""
    if not y_values:
        return []
    sorted_y = sorted(y_values)
    clusters: list[list[float]] = [[sorted_y[0]]]
    for y_value in sorted_y[1:]:
        if y_value - clusters[-1][-1] > gap_threshold:
            clusters.append([])
        clusters[-1].append(y_value)
    return clusters

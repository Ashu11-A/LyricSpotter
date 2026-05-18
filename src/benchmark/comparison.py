"""OCR benchmark and comparison utilities."""

import json
import time
from pathlib import Path

import numpy as np

from src.delimiter.roi import extract_default_subtitle_region
from src.models.ocr import OCRController
from src.utils.text import text_similarity
from src.video.ffmpeg import ffmpeg_read_frame


def parse_srt_time(time_str: str) -> int:
    """Converte '00:00:05,718' para milissegundos."""
    time_str = time_str.replace(",", ".")
    parts = time_str.split(":")
    hours = int(parts[0])
    minutes = int(parts[1])
    seconds = float(parts[2])
    return int((hours * 3600 + minutes * 60 + seconds) * 1000)


def parse_srt_timestamps(srt_path: Path) -> list[tuple[int, int, str]]:
    """Parseia arquivo SRT e retorna lista de (start_ms, end_ms, text)."""
    entries = []
    with srt_path.open("r", encoding="utf-8") as f:
        lines = f.readlines()

    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.isdigit():
            # Próxima linha tem timestamps
            i += 1
            if i < len(lines):
                time_line = lines[i].strip()
                parts = time_line.split(" --> ")
                if len(parts) == 2:
                    start_ms = parse_srt_time(parts[0])
                    end_ms = parse_srt_time(parts[1])
                    # Pular linha em branco e pegar texto
                    i += 1
                    text_lines = []
                    while i < len(lines) and lines[i].strip():
                        text_lines.append(lines[i].strip())
                        i += 1
                    text = " ".join(text_lines)
                    entries.append((start_ms, end_ms, text))
                    continue
        i += 1
    return entries


def compute_character_error_rate(reference: str, hypothesis: str) -> float:
    """Calcula Character Error Rate (CER) usando distância de Levenshtein."""
    ref = reference.lower().strip()
    hyp = hypothesis.lower().strip()

    if len(ref) == 0:
        return 0.0 if len(hyp) == 0 else 1.0

    # Programação dinâmica para Levenshtein
    m, n = len(ref), len(hyp)
    dp = [[0] * (n + 1) for _ in range(m + 1)]

    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if ref[i - 1] == hyp[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = 1 + min(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1])

    return dp[m][n] / m


def compute_word_error_rate(reference: str, hypothesis: str) -> float:
    """Calcula Word Error Rate (WER)."""
    ref_words = reference.lower().strip().split()
    hyp_words = hypothesis.lower().strip().split()

    if len(ref_words) == 0:
        return 0.0 if len(hyp_words) == 0 else 1.0

    m, n = len(ref_words), len(hyp_words)
    dp = [[0] * (n + 1) for _ in range(m + 1)]

    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if ref_words[i - 1] == hyp_words[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = 1 + min(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1])

    return dp[m][n] / m


def find_problematic_timestamps(
    srt_path: Path,
    original_path: Path,
    min_cer: float = 0.15,
) -> list[tuple[int, str, str, float]]:
    """Encontra timestamps do SRT com alto CER comparado ao original.

    Retorna lista de (timestamp_ms, srt_text, best_match, cer).
    """
    if not srt_path.exists() or not original_path.exists():
        return []

    srt_entries = parse_srt_timestamps(srt_path)

    with original_path.open("r", encoding="utf-8") as f:
        original_lines = [l.strip() for l in f.readlines() if l.strip()]

    problematic = []
    for start_ms, end_ms, srt_text in srt_entries:
        # Encontrar melhor match no original
        best_cer = 1.0
        best_match = ""
        for orig_line in original_lines:
            cer = compute_character_error_rate(orig_line, srt_text)
            if cer < best_cer:
                best_cer = cer
                best_match = orig_line

        if best_cer >= min_cer:
            # Usar timestamp do meio do intervalo
            mid_ms = (start_ms + end_ms) // 2
            problematic.append((mid_ms, srt_text, best_match, best_cer))

    # Ordenar por CER (piores primeiro) e limitar a 15 exemplos
    problematic.sort(key=lambda x: x[3], reverse=True)
    return problematic[:15]


def run_ocr_comparison(
    video_path: Path,
    frame_width: int,
    frame_height: int,
    timestamps: list[tuple[int, str, str, float]],
    original_lines: list[str],
) -> dict:
    """Executa comparação PaddleOCR vs Surya em timestamps problemáticos.

    Retorna dicionário com métricas de comparação.
    """
    print("\n" + "=" * 70)
    print("BENCHMARK: PaddleOCR vs Surya OCR")
    print("=" * 70)

    ocr_controllers = {
        "paddle": OCRController(engine="paddle", device="gpu"),
        "surya": OCRController(engine="surya", device="gpu"),
    }

    results = {
        "paddle": {"cer": [], "wer": [], "time": [], "similarity": []},
        "surya": {"cer": [], "wer": [], "time": [], "similarity": []},
        "frames": [],
    }

    try:
        for idx, (timestamp_ms, srt_text, best_match, srt_cer) in enumerate(timestamps):
            print(f"\n--- Frame {idx + 1}/{len(timestamps)} @ {timestamp_ms}ms ---")
            print(f"SRT (PaddleOCR): \"{srt_text}\"")
            print(f"Original:        \"{best_match}\"")
            print(f"CER atual:       {srt_cer:.2%}")

            # Extrair frame
            frame = ffmpeg_read_frame(video_path, timestamp_ms, frame_width, frame_height)
            if frame is None:
                print("  [ERRO] Frame não pôde ser extraído")
                continue

            roi_frame = extract_default_subtitle_region(frame)

            ocr_outputs: dict[str, tuple[str, float]] = {}
            for engine_name, controller in ocr_controllers.items():
                start = time.perf_counter()
                text, _ = controller.recognize_region(roi_frame)
                elapsed = time.perf_counter() - start
                ocr_outputs[engine_name] = (text, elapsed)

            paddle_text, paddle_time = ocr_outputs["paddle"]
            surya_text, surya_time = ocr_outputs["surya"]

            print(f"PaddleOCR: \"{paddle_text}\" ({paddle_time:.3f}s)")
            print(f"Surya:     \"{surya_text}\" ({surya_time:.3f}s)")

            # Calcular métricas contra o original
            for engine_name, text in [("paddle", paddle_text), ("surya", surya_text)]:
                cer = compute_character_error_rate(best_match, text)
                wer = compute_word_error_rate(best_match, text)
                similarity = text_similarity(best_match, text)

                results[engine_name]["cer"].append(cer)
                results[engine_name]["wer"].append(wer)
                results[engine_name]["similarity"].append(similarity)
                results[engine_name]["time"].append(
                    paddle_time if engine_name == "paddle" else surya_time
                )

                print(f"  {engine_name.upper()} CER: {cer:.2%} | WER: {wer:.2%} | Sim: {similarity:.2%}")

            results["frames"].append({
                "timestamp_ms": timestamp_ms,
                "original": best_match,
                "paddle_text": paddle_text,
                "surya_text": surya_text,
                "srt_text": srt_text,
            })

    finally:
        for controller in ocr_controllers.values():
            controller.shutdown()

    return results


def print_benchmark_report(results: dict, output_path: Path | None = None) -> None:
    """Gera relatório comparativo formatado."""
    print("\n" + "=" * 70)
    print("RELATÓRIO DE COMPARAÇÃO")
    print("=" * 70)

    paddle_cer_mean = np.mean(results["paddle"]["cer"]) if results["paddle"]["cer"] else 0
    surya_cer_mean = np.mean(results["surya"]["cer"]) if results["surya"]["cer"] else 0
    paddle_wer_mean = np.mean(results["paddle"]["wer"]) if results["paddle"]["wer"] else 0
    surya_wer_mean = np.mean(results["surya"]["wer"]) if results["surya"]["wer"] else 0
    paddle_sim_mean = np.mean(results["paddle"]["similarity"]) if results["paddle"]["similarity"] else 0
    surya_sim_mean = np.mean(results["surya"]["similarity"]) if results["surya"]["similarity"] else 0
    paddle_time_mean = np.mean(results["paddle"]["time"]) if results["paddle"]["time"] else 0
    surya_time_mean = np.mean(results["surya"]["time"]) if results["surya"]["time"] else 0

    print(f"\n{'Métrica':<25} {'PaddleOCR':>12} {'Surya OCR':>12} {'Vencedor':>12}")
    print("-" * 65)

    # CER (menor é melhor)
    cer_winner = "Surya" if surya_cer_mean < paddle_cer_mean else "PaddleOCR"
    print(f"{'CER Médio (↓ melhor)':<25} {paddle_cer_mean:>11.2%} {surya_cer_mean:>11.2%} {cer_winner:>12}")

    # WER (menor é melhor)
    wer_winner = "Surya" if surya_wer_mean < paddle_wer_mean else "PaddleOCR"
    print(f"{'WER Médio (↓ melhor)':<25} {paddle_wer_mean:>11.2%} {surya_wer_mean:>11.2%} {wer_winner:>12}")

    # Similarity (maior é melhor)
    sim_winner = "Surya" if surya_sim_mean > paddle_sim_mean else "PaddleOCR"
    print(f"{'Similaridade (↑ melhor)':<25} {paddle_sim_mean:>11.2%} {surya_sim_mean:>11.2%} {sim_winner:>12}")

    # Tempo (menor é melhor)
    time_winner = "Surya" if surya_time_mean < paddle_time_mean else "PaddleOCR"
    print(f"{'Tempo Médio (↓ melhor)':<25} {paddle_time_mean:>10.3f}s {surya_time_mean:>10.3f}s {time_winner:>12}")

    # Melhorias percentuais
    cer_improvement = (paddle_cer_mean - surya_cer_mean) / paddle_cer_mean * 100 if paddle_cer_mean > 0 else 0
    wer_improvement = (paddle_wer_mean - surya_wer_mean) / paddle_wer_mean * 100 if paddle_wer_mean > 0 else 0
    sim_improvement = (surya_sim_mean - paddle_sim_mean) / paddle_sim_mean * 100 if paddle_sim_mean > 0 else 0

    print(f"\n{'Melhoria Surya vs PaddleOCR:':<30}")
    print(f"  CER: {cer_improvement:+.1f}%")
    print(f"  WER: {wer_improvement:+.1f}%")
    print(f"  Similaridade: {sim_improvement:+.1f}%")

    # Salvar relatório JSON se solicitado
    if output_path:
        report = {
            "summary": {
                "paddle": {
                    "cer_mean": float(paddle_cer_mean),
                    "wer_mean": float(paddle_wer_mean),
                    "similarity_mean": float(paddle_sim_mean),
                    "time_mean": float(paddle_time_mean),
                },
                "surya": {
                    "cer_mean": float(surya_cer_mean),
                    "wer_mean": float(surya_wer_mean),
                    "similarity_mean": float(surya_sim_mean),
                    "time_mean": float(surya_time_mean),
                },
                "improvements": {
                    "cer_percent": float(cer_improvement),
                    "wer_percent": float(wer_improvement),
                    "similarity_percent": float(sim_improvement),
                },
            },
            "frames": results["frames"],
        }
        with output_path.open("w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"\nRelatório salvo: {output_path}")

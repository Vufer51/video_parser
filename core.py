"""
core.py — логика пайплайна транскрипции с диаризацией.
Никакого UI здесь нет — это переиспользуемые функции для app.py (и для CLI при желании).
"""

import json
import subprocess
from pathlib import Path


# --------------------------------------------------------------------------
# Извлечение аудио
# --------------------------------------------------------------------------

def extract_audio(input_path: str, out_wav: str) -> None:
    cmd = [
        "ffmpeg", "-y", "-i", input_path,
        "-ac", "1", "-ar", "16000",
        "-vn",
        out_wav,
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


# --------------------------------------------------------------------------
# Форматирование таймкодов
# --------------------------------------------------------------------------

def format_ts_srt(seconds: float) -> str:
    if seconds is None:
        seconds = 0.0
    ms = int(round(seconds * 1000))
    h, ms = divmod(ms, 3600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def format_ts_readable(seconds: float) -> str:
    if seconds is None:
        seconds = 0.0
    total = int(round(seconds))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


# --------------------------------------------------------------------------
# Экспорт
# --------------------------------------------------------------------------

def write_srt(segments, out_path: str) -> None:
    lines = []
    for i, seg in enumerate(segments, start=1):
        speaker = seg.get("speaker", "UNKNOWN")
        text = seg["text"].strip()
        start = format_ts_srt(seg["start"])
        end = format_ts_srt(seg["end"])
        lines.append(str(i))
        lines.append(f"{start} --> {end}")
        lines.append(f"[{speaker}] {text}")
        lines.append("")
    Path(out_path).write_text("\n".join(lines), encoding="utf-8")


def write_txt(segments, out_path: str) -> None:
    lines = []
    for seg in segments:
        speaker = seg.get("speaker", "UNKNOWN")
        text = seg["text"].strip()
        start = format_ts_readable(seg["start"])
        end = format_ts_readable(seg["end"])
        lines.append(f"[{start}-{end}] {speaker}: {text}")
    Path(out_path).write_text("\n".join(lines), encoding="utf-8")


def write_json(segments, out_path: str) -> None:
    Path(out_path).write_text(
        json.dumps(segments, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def apply_speaker_names(segments, name_map: dict):
    """name_map: {'SPEAKER_00': 'Иван', ...}. Отсутствующие ключи не трогаем."""
    result = []
    for seg in segments:
        new_seg = dict(seg)
        old_label = seg.get("speaker", "UNKNOWN")
        new_seg["speaker"] = name_map.get(old_label, old_label)
        result.append(new_seg)
    return result


# --------------------------------------------------------------------------
# Основной пайплайн
# --------------------------------------------------------------------------

def run_pipeline(
    input_path: str,
    hf_token: str,
    model_name: str = "large-v3",
    language: str = "ru",
    device: str = None,
    min_speakers: int = None,
    max_speakers: int = None,
    outdir: str = "output",
    progress_cb=None,
):
    """
    progress_cb(fraction: float, desc: str) — необязательный callback для UI-прогрессбара.
    Возвращает (segments, wav_path, base_name).
    """
    import torch
    import whisperx

    def report(frac, desc):
        if progress_cb:
            progress_cb(frac, desc)

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    compute_type = "float16" if device == "cuda" else "int8"

    outdir_path = Path(outdir)
    outdir_path.mkdir(parents=True, exist_ok=True)
    base_name = Path(input_path).stem

    # 1. Извлечение аудио
    report(0.05, "Извлечение аудио из видео...")
    wav_path = str(outdir_path / f"{base_name}.wav")
    if Path(input_path).suffix.lower() != ".wav":
        extract_audio(input_path, wav_path)
    else:
        wav_path = input_path

    # 2. ASR
    report(0.15, f"Распознавание речи (Whisper {model_name}, {device})...")
    model = whisperx.load_model(model_name, device, compute_type=compute_type, language=language)
    audio = whisperx.load_audio(wav_path)
    result = model.transcribe(audio, batch_size=16, language=language)

    # 3. Alignment
    report(0.55, "Уточнение таймингов (alignment)...")
    align_model, metadata = whisperx.load_align_model(language_code=language, device=device)
    result = whisperx.align(result["segments"], align_model, metadata, audio, device, return_char_alignments=False)

    # 4. Диаризация
    report(0.75, "Диаризация (разделение по спикерам)...")
    diarize_model = whisperx.diarize.DiarizationPipeline(token=hf_token, device=device)
    diarize_kwargs = {}
    if min_speakers:
        diarize_kwargs["min_speakers"] = int(min_speakers)
    if max_speakers:
        diarize_kwargs["max_speakers"] = int(max_speakers)
    diarize_segments = diarize_model(wav_path, **diarize_kwargs)
    result = whisperx.assign_word_speakers(diarize_segments, result)

    segments = [
        {
            "speaker": seg.get("speaker", "UNKNOWN"),
            "start": seg["start"],
            "end": seg["end"],
            "text": seg["text"],
        }
        for seg in result["segments"]
    ]

    report(1.0, "Готово.")
    return segments, wav_path, base_name


def export_all(segments, outdir: str, base_name: str):
    """Пишет srt/txt/json и возвращает пути к файлам."""
    outdir_path = Path(outdir)
    outdir_path.mkdir(parents=True, exist_ok=True)
    srt_path = str(outdir_path / f"{base_name}.srt")
    txt_path = str(outdir_path / f"{base_name}.txt")
    json_path = str(outdir_path / f"{base_name}.json")
    write_srt(segments, srt_path)
    write_txt(segments, txt_path)
    write_json(segments, json_path)
    return srt_path, txt_path, json_path

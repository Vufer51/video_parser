"""
app.py — веб-интерфейс для транскрипции с диаризацией (Gradio).

Запуск:
    python app.py

Откроется локально в браузере (обычно http://127.0.0.1:7860).
HF-токен можно один раз прописать в файле .env (переменная HF_TOKEN),
тогда пользователю не нужно знать, что это такое — поле будет предзаполнено.
"""

import os
import shutil
import tempfile
from pathlib import Path

import gradio as gr

import core

# Пытаемся подтянуть HF_TOKEN из .env, если он там есть (не обязательно)
DEFAULT_HF_TOKEN = ""
env_path = Path(__file__).parent / ".env"
if env_path.exists():
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("HF_TOKEN="):
            DEFAULT_HF_TOKEN = line.split("=", 1)[1].strip().strip('"').strip("'")

MODEL_CHOICES = ["large-v3", "large-v2", "medium", "small", "base", "tiny"]
LANG_CHOICES = [("Русский", "ru"), ("Английский", "en"), ("Автоопределение", None)]

WORKDIR = Path(tempfile.gettempdir()) / "zoom_transcribe_sessions"
WORKDIR.mkdir(parents=True, exist_ok=True)


def run_transcription(file_path, hf_token, model_name, language, min_speakers, max_speakers, progress=gr.Progress()):
    if not file_path:
        raise gr.Error("Сначала загрузите файл (видео или аудио).")
    if not hf_token or not hf_token.strip():
        raise gr.Error("Нужен HuggingFace-токен (поле 'HF токен').")

    session_dir = WORKDIR / Path(file_path).stem
    session_dir.mkdir(parents=True, exist_ok=True)

    def cb(frac, desc):
        progress(frac, desc=desc)

    segments, wav_path, base_name = core.run_pipeline(
        input_path=file_path,
        hf_token=hf_token.strip(),
        model_name=model_name,
        language=language,
        min_speakers=int(min_speakers) if min_speakers else None,
        max_speakers=int(max_speakers) if max_speakers else None,
        outdir=str(session_dir),
        progress_cb=cb,
    )

    srt_path, txt_path, json_path = core.export_all(segments, str(session_dir), base_name)

    speakers = sorted(set(s["speaker"] for s in segments))
    # Таблица для переименования: колонка "Метка" (только чтение по смыслу) и "Имя"
    rename_table = [[sp, sp] for sp in speakers]

    status = f"Готово. Найдено спикеров: {len(speakers)} ({', '.join(speakers)})"

    return (
        status,
        segments,          # gr.State: сырые сегменты
        str(session_dir),  # gr.State: папка сессии
        base_name,         # gr.State: имя файла
        rename_table,       # таблица для переименования
        srt_path, txt_path, json_path,
    )


def apply_rename(segments, session_dir, base_name, rename_table):
    if not segments:
        raise gr.Error("Сначала запустите обработку.")

    name_map = {}
    for row in rename_table:
        label, new_name = row[0], row[1]
        if new_name and new_name.strip():
            name_map[label] = new_name.strip()

    renamed_segments = core.apply_speaker_names(segments, name_map)
    srt_path, txt_path, json_path = core.export_all(renamed_segments, session_dir, base_name)

    return (
        "Имена применены, файлы обновлены.",
        renamed_segments,
        srt_path, txt_path, json_path,
    )


with gr.Blocks(title="Транскрипция Zoom-записей по спикерам") as demo:
    gr.Markdown("## Транскрипция записи по спикерам\nЗагрузите видео или аудио, настройте параметры и запустите обработку.")

    with gr.Row():
        with gr.Column(scale=1):
            file_input = gr.File(label="Видео или аудио файл", file_types=[".mp4", ".mkv", ".mov", ".avi", ".wav", ".m4a", ".mp3"])
            hf_token_input = gr.Textbox(label="HF токен", value=DEFAULT_HF_TOKEN, type="password",
                                          placeholder="hf_xxxxxxxxxxxxxxxx")
            model_input = gr.Dropdown(label="Модель распознавания", choices=MODEL_CHOICES, value="large-v3")
            language_input = gr.Dropdown(label="Язык записи", choices=LANG_CHOICES, value="ru")
            with gr.Row():
                min_speakers_input = gr.Number(label="Мин. спикеров (опционально)", value=None, precision=0)
                max_speakers_input = gr.Number(label="Макс. спикеров (опционально)", value=None, precision=0)
            run_btn = gr.Button("Запустить обработку", variant="primary")
            status_box = gr.Textbox(label="Статус", interactive=False)

        with gr.Column(scale=1):
            gr.Markdown("### Переименование спикеров\nПосле обработки замените SPEAKER_00 и т.п. на реальные имена и нажмите «Применить».")
            rename_df = gr.Dataframe(headers=["Метка", "Имя"], datatype=["str", "str"], row_count=(0, "dynamic"), interactive=True)
            apply_btn = gr.Button("Применить имена и обновить файлы")
            rename_status = gr.Textbox(label="Статус переименования", interactive=False)

    gr.Markdown("### Результаты")
    with gr.Row():
        srt_out = gr.File(label="Субтитры (.srt)")
        txt_out = gr.File(label="Диалог (.txt)")
        json_out = gr.File(label="Данные (.json)")

    # Скрытое состояние между шагами
    segments_state = gr.State()
    session_dir_state = gr.State()
    base_name_state = gr.State()

    run_btn.click(
        fn=run_transcription,
        inputs=[file_input, hf_token_input, model_input, language_input, min_speakers_input, max_speakers_input],
        outputs=[status_box, segments_state, session_dir_state, base_name_state, rename_df, srt_out, txt_out, json_out],
    )

    apply_btn.click(
        fn=apply_rename,
        inputs=[segments_state, session_dir_state, base_name_state, rename_df],
        outputs=[rename_status, segments_state, srt_out, txt_out, json_out],
    )


if __name__ == "__main__":
    demo.launch(inbrowser=True)

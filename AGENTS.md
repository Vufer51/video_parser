# AGENTS.md — zoom_transcribe_app

Flat Python project. Windows-only deployment (bat launcher). No tests, no linting, no typechecking config.

## Commands

```bash
# Run locally (dev)
python app.py           # Opens http://127.0.0.1:7860

# User deployment
run_windows.bat         # Auto-creates venv, detects CUDA, installs deps, launches
```

## Architecture

- **`app.py`** — Gradio `gr.Blocks` UI (Russian language). Entrypoint.
- **`core.py`** — Pipeline: `ffmpeg extract_audio → whisperx.load_model→transcribe → whisperx.align → whisperx.diarize.DiarizationPipeline→assign_word_speakers → export .srt/.txt/.json`
- **`run_windows.bat`** — Idempotent setup: creates `venv/`, detects CUDA via `nvidia-smi`, installs PyTorch 2.8.0 + `requirements.txt`, prompts for HF token once (saved to `.env`), marks done with `venv\installed.ok`

## Key quirks

- **PyTorch installed separately from requirements.txt** — `run_windows.bat` hardcodes `torch==2.8.0` with CUDA index auto-detected (cu130 > cu128 > cu126 > cu121 > cpu fallback). `requirements.txt` only lists `gradio` and `whisperx`.
- **HF token required** — diarization uses gated pyannote models. Token stored in `.env` as `HF_TOKEN=...`. Users must also accept model licenses manually at huggingface.co (pyannote/speaker-diarization-community-1 + segmentation-3.0).
- **Session artifacts** stored in `%TEMP%\zoom_transcribe_sessions\{filename}\` — 3 output files per run: `.srt`, `.txt`, `.json`.
- **GPU memory** — `large-v3` can OOM on modest GPUs; fallback to `medium` in the UI dropdown.
- **Delete `venv\` + `.env`** to force full reinstall from scratch.

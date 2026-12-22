#!/usr/bin/env python3
"""Gradio UI for Seed-VC 44.1 kHz f0 (singing voice conversion / covers).

Запускать из корня репозитория Seed-VC:
    python gradio_app.py --checkpoint runs/<run>/ft_model.pth \
        --config runs/<run>/config_dit_mel_seed_uvit_whisper_base_f0_44k.yml --share

Без --checkpoint/--config используется базовый pretrained 44k f0-чекпоинт.
Модель грузится один раз и кэшируется между запросами (inference.load_models патчится).
"""
import argparse
import glob
import os
import re
import shutil
import sys
import tempfile
import time
import traceback
import zipfile
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import gradio as gr  # noqa: E402
import inference  # noqa: E402

CHECKPOINT = None
CONFIG = None
OUTPUT_ROOT = tempfile.mkdtemp(prefix="seedvc_gradio_")

# --------------------------------------------------------------------------
# Кэш модели: inference.main() вызывает load_models(args) при каждом запросе,
# поэтому подменяем load_models на кэширующую обёртку (модель грузится 1 раз).
# --------------------------------------------------------------------------
_ORIG_LOAD_MODELS = inference.load_models
_MODEL_CACHE = {}


def _cached_load_models(args):
    key = (args.checkpoint, args.config, bool(args.f0_condition), bool(args.fp16))
    inference.fp16 = bool(args.fp16)  # inference.main() читает глобал fp16
    if key not in _MODEL_CACHE:
        print("[gradio_app] loading model:", key, flush=True)
        _MODEL_CACHE[key] = _ORIG_LOAD_MODELS(args)
    return _MODEL_CACHE[key]


inference.load_models = _cached_load_models


def _make_args(source, target, out_dir, diffusion_steps, length_adjust, inference_cfg_rate,
               auto_f0_adjust, semi_tone_shift, fp16, checkpoint, config):
    return SimpleNamespace(
        source=os.path.abspath(source),
        target=os.path.abspath(target),
        output=os.path.abspath(out_dir),
        diffusion_steps=int(diffusion_steps),
        length_adjust=float(length_adjust),
        inference_cfg_rate=float(inference_cfg_rate),
        f0_condition=True,
        auto_f0_adjust=bool(auto_f0_adjust),
        semi_tone_shift=int(semi_tone_shift),
        checkpoint=(checkpoint or None),
        config=(config or None),
        fp16=bool(fp16),
    )


def convert_one(source, target, diffusion_steps=40, length_adjust=1.0,
                inference_cfg_rate=0.7, auto_f0_adjust=False, semi_tone_shift=0,
                fp16=True, checkpoint=None, config=None, out_dir=None):
    """Конвертирует один файл, возвращает путь к готовому WAV."""
    if not source or not os.path.isfile(source):
        raise ValueError("Не найден source-файл")
    if not target or not os.path.isfile(target):
        raise ValueError("Не найден reference-файл")
    checkpoint = checkpoint or CHECKPOINT or None
    config = config or CONFIG or None
    if checkpoint and not config:
        raise ValueError("Нужно указать и checkpoint, и config")
    if config and not checkpoint:
        raise ValueError("Нужно указать и checkpoint, и config")
    if out_dir is None:
        out_dir = tempfile.mkdtemp(prefix="one_", dir=OUTPUT_ROOT)
    os.makedirs(out_dir, exist_ok=True)
    args = _make_args(source, target, out_dir, diffusion_steps, length_adjust,
                      inference_cfg_rate, auto_f0_adjust, semi_tone_shift,
                      fp16, checkpoint, config)
    before = set(glob.glob(os.path.join(out_dir, "*.wav")))
    inference.main(args)
    created = [p for p in glob.glob(os.path.join(out_dir, "*.wav")) if p not in before]
    if not created:
        wavs = sorted(glob.glob(os.path.join(out_dir, "*.wav")), key=os.path.getmtime)
        if not wavs:
            raise RuntimeError("inference.py не создал WAV-файл")
        created = [wavs[-1]]
    return created[0]


def _normalize_files(files):
    if files is None:
        return []
    if isinstance(files, (str, os.PathLike)):
        return [os.fspath(files)]
    out = []
    for f in files:
        if f is None:
            continue
        out.append(f.name if hasattr(f, "name") else os.fspath(f))
    return out


def _safe_stem(path):
    stem = os.path.splitext(os.path.basename(path))[0]
    stem = re.sub(r"[^\w.-]+", "_", stem, flags=re.UNICODE).strip("._") or "track"
    return stem[:60]


# --------------------------------------------------------------------------
# Callbacks Gradio
# --------------------------------------------------------------------------
def ui_convert(source, target, diffusion_steps, length_adjust, cfg_rate,
               auto_f0_adjust, semitones, fp16, progress=gr.Progress()):
    if not source:
        return None, "Загрузи source — вокал/стем песни."
    if not target:
        return None, "Загрузи reference — 10–30 сек голоса-цели."
    try:
        progress(0.1, desc="Конвертация...")
        t0 = time.time()
        wav = convert_one(source, target, diffusion_steps=diffusion_steps,
                          length_adjust=length_adjust, inference_cfg_rate=cfg_rate,
                          auto_f0_adjust=auto_f0_adjust, semi_tone_shift=semitones,
                          fp16=fp16)
        progress(1.0, desc="Готово")
        return wav, f"Готово за {time.time() - t0:.1f} с\n{wav}"
    except Exception as e:
        traceback.print_exc()
        return None, f"Ошибка: {e}"


def ui_batch(files, target, diffusion_steps, length_adjust, cfg_rate,
             auto_f0_adjust, semitones, fp16, progress=gr.Progress()):
    files = _normalize_files(files)
    if not files:
        return None, "Загрузи один или несколько файлов-источников."
    if not target:
        return None, "Загрузи reference — 10–30 сек голоса-цели."
    root = tempfile.mkdtemp(prefix="batch_", dir=OUTPUT_ROOT)
    work = os.path.join(root, "work")
    wav_dir = os.path.join(root, "wav")
    os.makedirs(work, exist_ok=True)
    os.makedirs(wav_dir, exist_ok=True)
    log, ok = [], 0
    for i, path in enumerate(files, 1):
        name = os.path.basename(path)
        try:
            progress((i - 1) / len(files), desc=f"({i}/{len(files)}) {name}")
            wav = convert_one(path, target, diffusion_steps=diffusion_steps,
                              length_adjust=length_adjust, inference_cfg_rate=cfg_rate,
                              auto_f0_adjust=auto_f0_adjust, semi_tone_shift=semitones,
                              fp16=fp16, out_dir=os.path.join(work, f"{i:03d}"))
            dst = os.path.join(wav_dir, f"{i:03d}_{_safe_stem(path)}.wav")
            shutil.move(wav, dst)
            ok += 1
            log.append(f"OK   {name}")
        except Exception as e:
            traceback.print_exc()
            log.append(f"ERR  {name}: {e}")
    if ok == 0:
        return None, "Ничего не сконвертировано:\n" + "\n".join(log)
    zip_path = os.path.join(root, "seedvc_results.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for name in sorted(os.listdir(wav_dir)):
            if name.lower().endswith(".wav"):
                zf.write(os.path.join(wav_dir, name), arcname=name)
    progress(1.0, desc="Готово")
    return zip_path, f"Готово: {ok}/{len(files)}\n" + "\n".join(log)


# --------------------------------------------------------------------------
# UI
# --------------------------------------------------------------------------
def _common_params():
    """Общие контролы для вкладок (создаются внутри текущей вкладки/строки)."""
    with gr.Row():
        steps = gr.Slider(10, 100, value=40, step=1,
                          label="Diffusion steps (40–50 — качество, 20–30 — быстрее)")
        cfg = gr.Slider(0.0, 1.0, value=0.7, step=0.05, label="Inference CFG rate")
        length = gr.Slider(0.5, 2.0, value=1.0, step=0.05, label="Length adjust (темп)")
        semis = gr.Slider(-12, 12, value=0, step=1, label="Сдвиг тональности, полутонов")
    with gr.Row():
        auto = gr.Checkbox(value=False, label="auto_f0_adjust (для каверов держи выключенным)")
        fp16 = gr.Checkbox(value=True, label="fp16")
    return dict(steps=steps, cfg=cfg, length=length, semis=semis, auto=auto, fp16=fp16)


def build_ui():
    model_label = CHECKPOINT or "pretrained 44k f0 (скачается с Hugging Face при старте)"
    with gr.Blocks(title="Seed-VC 44k f0 — каверы") as demo:
        gr.Markdown(
            "## 🎤 Seed-VC 44.1 kHz f0 — певческая конверсия\n"
            f"**Модель:** `{model_label}`\n\n"
            "- **Source** — вокал/стем песни, который конвертируем.\n"
            "- **Reference** — 10–30 сек чистого голоса-цели.\n"
            "- Для каверов `auto_f0_adjust` — **выключен** (мелодия остаётся из source).\n"
            "- `semi_tone_shift` — сдвиг тональности всего результата."
        )
        with gr.Tabs():
            with gr.Tab("Один трек"):
                with gr.Row():
                    with gr.Column():
                        src = gr.Audio(type="filepath", label="Source — вокал / стем")
                    with gr.Column():
                        ref = gr.Audio(type="filepath", label="Reference — голос-цель (10–30 сек)")
                p1 = _common_params()
                btn1 = gr.Button("Конвертировать", variant="primary")
                out1 = gr.Audio(type="filepath", label="Результат")
                status1 = gr.Textbox(label="Статус", lines=3)
                btn1.click(
                    ui_convert,
                    inputs=[src, ref, p1["steps"], p1["length"], p1["cfg"],
                            p1["auto"], p1["semis"], p1["fp16"]],
                    outputs=[out1, status1],
                )

            with gr.Tab("Батч (ZIP)"):
                gr.Markdown("Загрузи несколько вокалов и один reference — получишь ZIP с WAV-файлами.")
                files = gr.File(label="Файлы-источники", file_count="multiple", type="filepath")
                ref2 = gr.Audio(type="filepath", label="Reference — голос-цель (10–30 сек)")
                p2 = _common_params()
                btn2 = gr.Button("Конвертировать все", variant="primary")
                out2 = gr.File(label="ZIP с результатами")
                status2 = gr.Textbox(label="Лог", lines=8)
                btn2.click(
                    ui_batch,
                    inputs=[files, ref2, p2["steps"], p2["length"], p2["cfg"],
                            p2["auto"], p2["semis"], p2["fp16"]],
                    outputs=[out2, status2],
                )
        gr.Markdown(
            "Первый запрос после старта может быть медленнее (модель уже прогрета при запуске). "
            "Очередь: 1 запрос за раз."
        )
    return demo


def main():
    global CHECKPOINT, CONFIG
    parser = argparse.ArgumentParser(description="Gradio UI for Seed-VC 44k f0")
    parser.add_argument("--checkpoint", type=str, default=None, help="ft_model.pth (иначе pretrained 44k f0)")
    parser.add_argument("--config", type=str, default=None, help="config_..._44k.yml к чекпоинту")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--share", action="store_true", help="публичная ссылка gradio.live")
    parser.add_argument("--no-warmup", action="store_true", help="не грузить модель до запуска UI")
    args = parser.parse_args()

    if bool(args.checkpoint) != bool(args.config):
        parser.error("--checkpoint и --config нужно указывать вместе")
    if args.checkpoint and not os.path.isfile(args.checkpoint):
        parser.error(f"checkpoint не найден: {args.checkpoint}")
    if args.config and not os.path.isfile(args.config):
        parser.error(f"config не найден: {args.config}")
    CHECKPOINT, CONFIG = args.checkpoint, args.config

    # Прогрев: сразу грузим модель (и качаем чекпоинты), чтобы ошибки были видны до открытия UI
    if not args.no_warmup:
        warm = SimpleNamespace(checkpoint=CHECKPOINT, config=CONFIG, f0_condition=True, fp16=True)
        _cached_load_models(warm)

    demo = build_ui()
    demo.queue(default_concurrency_limit=1)
    demo.launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()

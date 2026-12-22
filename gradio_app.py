#!/usr/bin/env python3
"""Gradio UI for Seed-VC 44.1 kHz f0: training + voice conversion (covers).

Запуск из корня репозитория:
    # только конвертация (fine-tuned чекпоинт подхватывается автоматически, если есть)
    python gradio_app.py --share

    # с вкладкой обучения (Colab: так делает ноутбук)
    python gradio_app.py --train --run-name ru_svc_44k \
        --drive-base /content/drive/MyDrive/SeedVC-RU \
        --data-src /content/drive/MyDrive/SeedVC-RU/dataset_raw \
        --work-dir /content/seedvc_work --share

Вкладки:
  * Обучение (если --train): датасет -> prepare_dataset.py, запуск train.py в фоне,
    живой лог/статус (gr.Timer), остановка. При повторном «Обучить» продолжает
    с самого свежего чекпоинта (ft_model.pth или DiT_epoch_*_step_*.pth).
  * Один трек / Батч (ZIP): конвертация 44k f0 моделью; если в runs/<run_name>/
    есть ft_model.pth + конфиг, используется он, иначе базовый pretrained 44k f0.
"""
import argparse
import glob
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import zipfile
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
import gradio as gr  # noqa: E402
import inference  # noqa: E402

CONFIG_NAME = "config_dit_mel_seed_uvit_whisper_base_f0_44k.yml"
CONFIG_PATH = f"configs/presets/{CONFIG_NAME}"
RUNS_DIR = os.path.join(HERE, "runs")

CHECKPOINT = None
CONFIG = None
RUN_NAME = "ru_svc_44k"
DRIVE_BASE = "/content/drive/MyDrive/SeedVC-RU"
DATA_SRC = None
WORK_DIR = "/content/seedvc_work"
TRAIN_ENABLED = False

OUTPUT_ROOT = tempfile.mkdtemp(prefix="seedvc_gradio_")
_TRAIN_JOB = {"proc": None, "log_path": None, "logf": None, "started": 0.0, "returncode": None}

# --------------------------------------------------------------------------
# Кэш модели: inference.main() вызывает load_models(args) при каждом запросе,
# подменяем load_models на кэширующую обёртку (модель грузится 1 раз на чекпоинт).
# --------------------------------------------------------------------------
_ORIG_LOAD_MODELS = inference.load_models
_MODEL_CACHE = {}
_LOAD_LOCK = threading.Lock()


def _cached_load_models(args):
    key = (args.checkpoint, args.config, bool(args.f0_condition), bool(args.fp16))
    inference.fp16 = bool(args.fp16)  # inference.main() читает глобал fp16
    if key not in _MODEL_CACHE:
        with _LOAD_LOCK:
            if key not in _MODEL_CACHE:
                print("[gradio_app] loading model:", key, flush=True)
                _MODEL_CACHE[key] = _ORIG_LOAD_MODELS(args)
                print("[gradio_app] model ready:", key, flush=True)
    return _MODEL_CACHE[key]


inference.load_models = _cached_load_models


def _finetuned_paths():
    run_dir = os.path.join(RUNS_DIR, RUN_NAME)
    ckpt = os.path.join(run_dir, "ft_model.pth")
    cfg = os.path.join(run_dir, CONFIG_NAME)
    if os.path.isfile(ckpt) and os.path.isfile(cfg):
        return ckpt, cfg
    return None, None


def _resolve_model(checkpoint=None, config=None):
    """Явный чекпоинт (аргументы/CLI) > auto fine-tuned из runs/<RUN_NAME> > pretrained 44k f0."""
    if checkpoint or config:
        if not (checkpoint and config):
            raise ValueError("Нужно указать и checkpoint, и config")
        return checkpoint, config
    if CHECKPOINT and CONFIG:
        return CHECKPOINT, CONFIG
    ft = _finetuned_paths()
    if ft[0]:
        return ft
    return None, None


def _model_label():
    ckpt, _ = _resolve_model()
    if ckpt:
        return f"**Модель:** `{ckpt}`"
    return "**Модель:** базовая pretrained 44k f0 (fine-tuned пока нет)"


# --------------------------------------------------------------------------
# Конвертация
# --------------------------------------------------------------------------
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
    checkpoint, config = _resolve_model(checkpoint, config)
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
# Обучение
# --------------------------------------------------------------------------
def _run_prepare(data_src, holdout_count, max_clip_sec, min_clip_sec, force_prep=False):
    cmd = [sys.executable, os.path.join(HERE, "prepare_dataset.py"),
           "--src", os.path.expanduser(str(data_src)),
           "--work-dir", WORK_DIR,
           "--holdout-count", str(int(holdout_count)),
           "--max-clip-sec", str(float(max_clip_sec)),
           "--min-clip-sec", str(float(min_clip_sec))]
    if DRIVE_BASE:
        cmd += ["--drive-base", os.path.expanduser(DRIVE_BASE)]
    if force_prep:
        cmd.append("--force")
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    try:
        r = subprocess.run(cmd, cwd=HERE, text=True, capture_output=True, env=env)
        out = (r.stdout or "") + (("\n" + r.stderr) if r.stderr else "")
        return r.returncode == 0, out.strip()
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"


def _latest_checkpoint(run_dir):
    cands = glob.glob(os.path.join(run_dir, "DiT_epoch_*_step_*.pth"))
    ft = os.path.join(run_dir, "ft_model.pth")
    if os.path.isfile(ft):
        cands.append(ft)
    return max(cands, key=os.path.getmtime) if cands else None


def _log_tail(path, lines=40, max_chars=6000):
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            data = f.readlines()
        return "".join(data[-lines:])[-max_chars:]
    except Exception:
        return ""


def _job_running():
    proc = _TRAIN_JOB.get("proc")
    return proc is not None and proc.poll() is None


def ui_prepare(data_src, holdout_count, max_clip_sec, min_clip_sec, force_prep, progress=gr.Progress()):
    data_src = (data_src or DATA_SRC or "").strip()
    if not data_src:
        return "Укажи папку с датасетом (или zip)."
    progress(0.05, desc="Готовлю датасет...")
    ok, out = _run_prepare(data_src, holdout_count, max_clip_sec, min_clip_sec, bool(force_prep))
    progress(1.0, desc="Готово")
    return ("✅ Датасет готов\n" if ok else "❌ Ошибка подготовки\n") + (out[-4000:] if out else "")


def start_training(data_src, steps, batch_size, save_every, num_workers,
                   holdout_count, max_clip_sec, min_clip_sec, force_prep,
                   progress=gr.Progress()):
    if _job_running():
        return "Обучение уже идёт — дождись или нажми «Остановить»."
    data_src = (data_src or DATA_SRC or "").strip()
    if not data_src:
        return "Укажи папку с датасетом (или zip)."

    # 1) Датасет (prepare_dataset.py сам отдаёт кэш, если параметры совпали)
    progress(0.02, desc="Проверяю/готовлю датасет...")
    ok, out = _run_prepare(data_src, holdout_count, max_clip_sec, min_clip_sec, bool(force_prep))
    if not ok:
        return "Ошибка подготовки датасета:\n" + out[-3500:]
    train_dir = os.path.join(WORK_DIR, "dataset", "train")
    if not glob.glob(os.path.join(train_dir, "*.wav")):
        return "Нет train-клипов после подготовки:\n" + out[-2500:]

    # 2) train.py в фоне: стандартный вывод пишется в runs/<RUN_NAME>/train.log
    run_dir = os.path.join(RUNS_DIR, RUN_NAME)
    os.makedirs(run_dir, exist_ok=True)
    start_ckpt = _latest_checkpoint(run_dir)
    cmd = [sys.executable, "train.py",
           "--config", CONFIG_PATH,
           "--dataset-dir", train_dir,
           "--run-name", RUN_NAME,
           "--batch-size", str(int(batch_size)),
           "--max-steps", str(int(steps)),
           "--max-epochs", "1000",
           "--save-every", str(int(save_every)),
           "--num-workers", str(int(num_workers))]
    if start_ckpt:
        cmd += ["--pretrained-ckpt", start_ckpt]

    log_path = os.path.join(run_dir, "train.log")
    logf = open(log_path, "w", encoding="utf-8", errors="replace", buffering=1)
    logf.write("$ " + " ".join(cmd) + "\n\n")
    logf.flush()
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    proc = subprocess.Popen(cmd, cwd=HERE, stdout=logf, stderr=subprocess.STDOUT, env=env)
    _TRAIN_JOB.update(proc=proc, log_path=log_path, logf=logf,
                      started=time.time(), returncode=None)
    return ("🚀 Обучение запущено: " + str(int(steps)) + " шагов, batch " + str(int(batch_size)) + "\n"
            + ("Продолжаю с чекпоинта: " + start_ckpt + "\n" if start_ckpt
               else "Старт с базовой pretrained-модели.\n")
            + "Статус и лог обновляются ниже каждые 2 сек.")


def stop_training():
    proc = _TRAIN_JOB.get("proc")
    if proc is None or proc.poll() is not None:
        return "Обучение сейчас не идёт."
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
    return "⏹ Остановлено. Сохранённые чекпоинты остались на Drive; «Обучить» продолжит с последнего."


def _poll_training():
    """Вызывается gr.Timer каждые 2 сек."""
    job = _TRAIN_JOB
    proc = job.get("proc")
    if proc is None:
        status = "Обучение ещё не запускалось."
    else:
        rc = proc.poll()
        if rc is None:
            status = f"⏳ Обучение идёт... {(time.time() - job['started']) / 60:.1f} мин"
        else:
            if job.get("returncode") is None:
                job["returncode"] = rc
                try:
                    if job.get("logf"):
                        job["logf"].close()
                except Exception:
                    pass
                job["logf"] = None
            if rc == 0:
                ft = os.path.join(RUNS_DIR, RUN_NAME, "ft_model.pth")
                status = ("✅ Обучение завершено. Модель: " + ft) if os.path.isfile(ft) \
                    else "✅ Обучение завершено (код 0)."
            else:
                status = f"❌ Обучение остановлено/ошибка (код {rc})."
    return status, _log_tail(job.get("log_path")), _model_label()


# --------------------------------------------------------------------------
# UI
# --------------------------------------------------------------------------
def _common_params():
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
    with gr.Blocks(title="Seed-VC 44k f0 — обучение и каверы") as demo:
        gr.Markdown("## 🎤 Seed-VC 44.1 kHz f0 — обучение и каверы")
        model_box = gr.Markdown(_model_label())
        with gr.Tabs():
            if TRAIN_ENABLED:
                with gr.Tab("🎓 Обучение"):
                    gr.Markdown(
                        "1. Укажи папку с датасетом (или zip) — один исполнитель, сухие вокалы.\n"
                        "2. Нажми **🚀 Обучить**: датасет подготовится сам, обучение пойдёт в фоне.\n"
                        "3. Повторное нажатие **🚀 Обучить** добавляет ещё `Шаги` от последнего чекпоинта.\n"
                        "4. Когда обучение закончится — открой вкладку «Один трек» или «Батч (ZIP)»."
                    )
                    data_box = gr.Textbox(label="Датасет: папка с аудио или zip",
                                          value=(DATA_SRC or ""),
                                          placeholder="/content/drive/MyDrive/SeedVC-RU/dataset_raw")
                    with gr.Row():
                        train_btn = gr.Button("🚀 Обучить", variant="primary")
                        stop_btn = gr.Button("⏹ Остановить")
                    with gr.Accordion("Доп. настройки", open=False):
                        steps = gr.Number(value=1500, precision=0,
                                          label="Шаги обучения в этом запуске (1500 — первый рабочий запуск)")
                        batch_size = gr.Dropdown([1, 2], value=1, label="Batch size (T4 — 1)")
                        save_every = gr.Number(value=250, precision=0,
                                               label="Сохранять чекпоинт каждые N шагов")
                        num_workers = gr.Number(value=2, precision=0, label="DataLoader workers")
                        holdout = gr.Number(value=12, precision=0, label="Holdout клипов (для проверки)")
                        max_clip = gr.Number(value=15.0, label="Макс. длина клипа, сек")
                        min_clip = gr.Number(value=1.5, label="Мин. длина клипа, сек")
                        force_prep = gr.Checkbox(value=False, label="Пересобрать датасет заново")
                        prep_btn = gr.Button("📦 Только подготовить датасет")
                    train_status = gr.Textbox(label="Статус", lines=3, interactive=False)
                    train_log = gr.Textbox(label="Лог обучения (обновляется каждые 2 сек)",
                                           lines=16, interactive=False, autoscroll=True)

                    train_btn.click(
                        start_training,
                        inputs=[data_box, steps, batch_size, save_every, num_workers,
                                holdout, max_clip, min_clip, force_prep],
                        outputs=[train_status],
                    )
                    stop_btn.click(stop_training, outputs=[train_status])
                    prep_btn.click(
                        ui_prepare,
                        inputs=[data_box, holdout, max_clip, min_clip, force_prep],
                        outputs=[train_status],
                    )

            with gr.Tab("🎤 Один трек"):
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

            with gr.Tab("🎵 Батч (ZIP)"):
                gr.Markdown("Несколько вокалов + один reference → ZIP с WAV-файлами.")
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

        if TRAIN_ENABLED:
            timer = gr.Timer(2.0)
            timer.tick(_poll_training, outputs=[train_status, train_log, model_box])
    return demo


def main():
    global CHECKPOINT, CONFIG, RUN_NAME, DRIVE_BASE, DATA_SRC, WORK_DIR, TRAIN_ENABLED
    parser = argparse.ArgumentParser(description="Gradio UI for Seed-VC 44k f0: training + covers")
    parser.add_argument("--checkpoint", type=str, default=None, help="explicit ft_model.pth (overrides auto)")
    parser.add_argument("--config", type=str, default=None, help="config ...44k.yml for --checkpoint")
    parser.add_argument("--train", action="store_true", help="enable Training tab")
    parser.add_argument("--run-name", type=str, default="ru_svc_44k")
    parser.add_argument("--drive-base", type=str, default="/content/drive/MyDrive/SeedVC-RU")
    parser.add_argument("--data-src", type=str, default=None,
                        help="default dataset folder/zip (default: <drive-base>/dataset_raw)")
    parser.add_argument("--work-dir", type=str, default="/content/seedvc_work")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--share", action="store_true", help="public gradio.live link")
    parser.add_argument("--no-warmup", action="store_true", help="do not preload the model before launch")
    args = parser.parse_args()

    if bool(args.checkpoint) != bool(args.config):
        parser.error("--checkpoint и --config нужно указывать вместе")
    if args.checkpoint and not os.path.isfile(args.checkpoint):
        parser.error(f"checkpoint не найден: {args.checkpoint}")
    if args.config and not os.path.isfile(args.config):
        parser.error(f"config не найден: {args.config}")
    CHECKPOINT, CONFIG = args.checkpoint, args.config
    RUN_NAME = args.run_name
    WORK_DIR = os.path.expanduser(args.work_dir)
    DRIVE_BASE = os.path.expanduser(args.drive_base) if args.drive_base else None
    DATA_SRC = os.path.expanduser(args.data_src) if args.data_src else (
        os.path.join(DRIVE_BASE, "dataset_raw") if DRIVE_BASE else "")
    TRAIN_ENABLED = bool(args.train)

    # 1) Сначала поднимаем сервер (мгновенно), потом в фоне греем модель.
    #    Раньше прогрев шёл ДО launch: скачивание чекпоинтов/загрузка модели могли
    #    висеть минутами, и ссылка на Gradio не появлялась вовсе.
    demo = build_ui()
    demo.queue(default_concurrency_limit=1)
    demo.launch(server_name=args.host, server_port=args.port, share=args.share,
                prevent_thread_lock=True, inbrowser=False, quiet=False)

    print("", flush=True)
    print("=" * 64, flush=True)
    print("ЛОКАЛЬНЫЙ URL:", demo.local_url, flush=True)
    if demo.share_url:
        print("ПУБЛИЧНЫЙ URL (gradio.live):", demo.share_url, flush=True)
    print("=" * 64, flush=True)

    if not args.no_warmup:
        ckpt, cfg = _resolve_model()

        def _warmup():
            try:
                warm = SimpleNamespace(checkpoint=ckpt, config=cfg, f0_condition=True, fp16=True)
                _cached_load_models(warm)
            except Exception:
                traceback.print_exc()

        threading.Thread(target=_warmup, name="model-warmup", daemon=True).start()
        print("[gradio_app] модель грузится в фоне; интерфейс уже доступен.", flush=True)

    # Держим процесс живым, пока работает сервер / ячейка (Gradio работает в фоновом потоке)
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("[gradio_app] остановлено.", flush=True)


if __name__ == "__main__":
    main()

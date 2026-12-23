# Seed-VC 44.1 kHz f0 — форк PashaHatsune (Colab · русский вокал)

Форк репозитория [`pufferFish-sz/seed-vc-fine-tune`](https://github.com/pufferFish-sz/seed-vc-fine-tune) (который сам является форком [`Plachtaa/seed-vc`](https://github.com/Plachtaa/seed-vc)). Модель — певческая **Seed-VC 44.1 kHz f0** (`configs/presets/config_dit_mel_seed_uvit_whisper_base_f0_44k.yml`, 200M), fine-tune под один голос/исполнителя.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/PashaHatsune/seed-vc-fine-tune/blob/main/SeedVC_44k_RU_Finetune.ipynb)

## Что добавлено в этот форк

| Файл | Что это |
|---|---|
| **`SeedVC_44k_RU_Finetune.ipynb`** | Colab-ноутбук: **5 ячеек по порядку** — 1) Установка (по умолчанию системное окружение Colab, как в RVC-колабах; venv 3.10 — фолбэк через `USE_SYSTEM_RUNTIME = False`), 2) Датасет, 3) Обучение (короткие куски + авто-тест каждого чекпоинта на 10 сек аудио), 4) Конвертация одного трека, 5) Батч. Без Gradio и ссылок |
| **`SeedVC_44k_RU_Finetune_Kaggle.ipynb`** | То же для **Kaggle Notebooks**: пути `/kaggle/working`, без Google Drive, GPU T4 x2 (одна GPU), Internet On; датасет — Kaggle Dataset или `/kaggle/working/SeedVC-RU/dataset_raw` |
| **`gradio_app.py`** | Опциональный Gradio UI (вкладки «Обучение», «Один трек», «Батч (ZIP)»); ноутбуку не нужен |
| **`prepare_dataset.py`** | Подготовка датасета: 44.1 кГц моно WAV, обрезка тишины, нарезка 1.5–15 сек по тихому месту, holdout, кэш |
| **`requirements-colab.txt`** | Пины для фолбэк-пути venv (Colab T4: torch 2.4.0 cu121, transformers 4.46.3, gradio 5.23.0, …); системному пути нужен только `munch` |
| **`batch_convert_44k.py`** | Батч-конвертация папки (модель грузится один раз); `--auto-f0-adjust` выключен по умолчанию — правильно для каверов |
| **`train.py`** | Атомарные сохранения чекпоинтов (не бьются при обрыве), проверка целостности `.pth`, авто-тест каждого сохранённого чекпоинта на `--eval-source` (10 сек) → WAV в `runs/<run>/eval/` |

## Быстрый старт в Colab (ячейки по порядку)

1. Открой ноутбук по бейджу выше (`Runtime → Change runtime type → T4 GPU`).
2. Положи датасет **одного исполнителя** на Google Drive: папку с аудио в `MyDrive/SeedVC-RU/dataset_raw/` или один zip в `MyDrive/SeedVC-RU/`.
3. **1. Установка** (~5–10 мин): venv Python 3.10, пины, клон этого репо, `runs/` и `checkpoints/` на Drive.
4. **2. Датасет** — нарежет клипы 1.5–15 сек, отложит 12 клипов в holdout, напишет статистику.
5. **3. Обучение** — 44k f0 модель, по умолчанию **250 шагов за запуск** (`MAX_STEPS`), чекпоинт каждые 100 шагов (`SAVE_EVERY`). Каждое сохранение сразу тестируется на **10-сек аудио** (source — из holdout, reference — из train): WAV-тесты в `SeedVC-RU/runs/ru_svc_44k/eval/step_*.wav` и `final_*.wav`, лог в `eval_log.tsv`. Повторный запуск ячейки добавляет ещё 250 шагов от последнего **целого** чекпоинта; битые после обрыва файлы переименовываются в `.corrupt` и пропускаются. Хочешь больше за раз — увеличь `MAX_STEPS`.
6. **4. Конвертация одного трека** — укажи `SOURCE` (вокал/стем), `TARGET` (референс 10–30 сек), `OUT_DIR`; на выходе WAV + превью. Fine-tuned `ft_model.pth` подхватывается сам.
7. **5. Батч (опционально)** — папка вокалов + один референс → папка `vc_*.wav`.

Если сессия оборвалась: заново ячейку **1** (быстро — venv переиспользуется), потом нужную ячейку. Ячейка **3** продолжит с последнего целого чекпоинта.

**Лимиты бесплатного Colab.** Сообщение «Среда выполнения отключена из-за выполнения кода, недопустимого в бесплатной версии… Ваш баланс вычислительных единиц: 0» — это решение анти-абузной системы Colab по паттерну использования, а не ошибка ноутбука (RVC-колаб получит то же самое). Официальный FAQ запрещает на free-тарифе web UI/туннели (`--share`, ngrok), SSH/удалённые рабочие столы, фоновые сервисы, обход UI и несколько аккаунтов для обхода лимитов. Что помогает: убрать такие паттерны, подать appeal через `Help → Send feedback`, дождаться сброса флага, Colab Pro с вычислительными единицами, или **Kaggle Notebooks** (бесплатный T4, свои лимиты). Ноутбук к обрывам готов: обучение идёт кусками по 250 шагов, чекпоинты пишутся атомарно на Drive, проверяются на целостность, каждый тестируется на 10-сек аудио. Установка использует готовое окружение Colab (без второго torch), как в RVC-колабах.

## Быстрый старт в Kaggle

Ноутбук: [`SeedVC_44k_RU_Finetune_Kaggle.ipynb`](SeedVC_44k_RU_Finetune_Kaggle.ipynb).

1. Kaggle → **Create → Notebook → File → Import Notebook → GitHub** (или загрузи `.ipynb` файл).
2. `Settings → Accelerator → GPU T4 x2`, `Settings → Internet → On`.
3. Вокалы одного исполнителя загрузи как **Kaggle Dataset** (`Add Input → Datasets`) и укажи путь в `DATA_SRC` (ячейка 2), либо положи аудио в `/kaggle/working/SeedVC-RU/dataset_raw/`.
4. Ячейки по порядку, как в Colab. `/kaggle/working` сохраняется между сессиями после **Save Version**.

## Опционально: Gradio UI (`gradio_app.py`)

Ноутбуку он не нужен; если захочется веб-интерфейс:

```bash
python gradio_app.py --train --share --run-name ru_svc_44k \
  --drive-base /content/drive/MyDrive/SeedVC-RU \
  --data-src /content/drive/MyDrive/SeedVC-RU/dataset_raw \
  --work-dir /content/seedvc_work
```

- Сервер стартует сразу, модель прогревается в фоне; вкладки «Обучение», «Один трек», «Батч (ZIP)».
- Без `--train` — только конвертация. Явный `--checkpoint` + `--config` переопределяет авто-выбор модели.
- В Colab запасная ссылка берётся через `google.colab.kernel.proxyPort` (ноутбук её не использует).

## Датасет и batch без Colab

```bash
# подготовка клипов (44.1k mono WAV, 1.5–15 c, holdout 12)
python prepare_dataset.py --src /path/to/dataset_raw --work-dir /content/seedvc_work

# batch-конвертация папки (44k f0; для каверов auto-f0-adjust выключен)
python batch_convert_44k.py --source-dir /path/to/vocals --target ref.wav \
  --checkpoint runs/ru_svc_44k/ft_model.pth \
  --config runs/ru_svc_44k/config_dit_mel_seed_uvit_whisper_base_f0_44k.yml \
  --out output/44k_batch
```

Обучение (44k f0) вручную:

```bash
python train.py --config configs/presets/config_dit_mel_seed_uvit_whisper_base_f0_44k.yml \
  --dataset-dir /content/seedvc_work/dataset/train --run-name ru_svc_44k \
  --batch-size 1 --max-steps 1500 --max-epochs 1000 --save-every 250 --num-workers 2
```

> В датасете должен быть **один исполнитель**: Seed-VC в fine-tune не разделяет спикеров.
> Крики/гроулы/высокие ноты переносятся только если они есть в обучающих клипах.

---

Ниже — оригинальная документация форка pufferFish-sz (game-character fine-tuning, SECS-оценка) и upstream Seed-VC.

---

# Seed-VC for Game-Character Voice Conversion

Fine-tuned [Seed-VC](https://github.com/Plachtaa/seed-vc) models and tooling for converting voice-over into specific game characters' voices: two full fine-tunes at 44.1 kHz, a character conversion GUI with batch mode, and an objective speaker-similarity evaluation toolkit.

**Built by [Shangyi Zhu](https://github.com/pufferFish-sz).** The fork-specific work is summarized below; everything after the divider is the upstream Seed-VC documentation.

## What's in this fork 🍴
This fork adapts Seed-VC for **game-character voice conversion** (stylized cartoon-animal character voice-over). Everything
below is additional to the upstream repo; sections further down document each piece in detail.

### Fine-tuning performed
Two production models were fine-tuned from the official pretrained **44.1 kHz f0-conditioned** checkpoint
(`seed-uvit-whisper-base`, config `configs/presets/config_dit_mel_seed_uvit_whisper_base_f0_44k.yml`):

| Run | Training data | Use |
|---|---|---|
| `runs/game_vc_44k_clean_ft` | `data/_pgameVO_normalized` — dry VO, no effects, peak-normalized to −6 dBFS | GUI「干声」model (default; measurably less high-band grunge) |
| `runs/game_vc_44k_ft` | `data/` — original VO with baked-in effects | GUI「含特效」model |

The fine-tuning is **full fine-tuning, not adapter/LoRA-based**: all ~196M parameters of the generative
core (186M CFM DiT estimator + 10M length regulator) receive gradients, initialized from the pretrained
checkpoint and trained ~5000 steps at batch size 1 (fits a 12 GB RTX 3060). No layers are added or frozen
inside the generative core. The surrounding feature extractors stay frozen throughout: Whisper (content),
CAMPPlus (speaker), BigVGAN (vocoder), OpenVoice (training-time timbre perturbation), RMVPE (f0). Each
resulting checkpoint is a complete 785 MB weight set (`ft_model.pth`).

### Additions on top of upstream
- **Character VC web GUI** (`app_character_vc.py`) — Chinese UI; dropdown of all dataset characters,
  dry/effects model selector with hot weight-swapping, single-file + batch-zip conversion tabs, LAN
  sharing. See [Character Voice Conversion GUI](#character-voice-conversion-gui-).
- **Objective evaluation toolkit** — SECS speaker-similarity metric with per-character **centroid**
  references (`eval_similarity.py`), reference-prompt builder (`build_reference.py`), base-vs-fine-tuned
  comparison (`compare_models.py`), and cross-character accuracy/discrimination test (`voice_test.py`).
  See [Evaluating fine-tuned voices](#evaluating-fine-tuned-voices-secs-centroids--cross-character-test-).
- **Command-line batch conversion** (`batch_convert_44k.py`) — converts a whole folder with the f0 model,
  loading it once.
- **Windows setup notes** — verified install steps for Windows 10 + RTX 3060 (see
  [Local setup](#local-setup-verified-on-windows-rtx-3060-python-310-)).
- `.gitignore` rules keeping datasets, generated audio (`*.wav` beyond the committed examples), archives
  (`*.zip`), and model runs out of version control.


---

## Seed-VC (upstream)
[![Hugging Face](https://img.shields.io/badge/🤗%20Hugging%20Face-Demo-blue)](https://huggingface.co/spaces/Plachta/Seed-VC)  [![arXiv](https://img.shields.io/badge/arXiv-2411.09943-<COLOR>.svg)](https://arxiv.org/abs/2411.09943)

*English | [简体中文](README-ZH.md) | [日本語](README-JA.md)*  

[real-time-demo.webm](https://github.com/user-attachments/assets/86325c5e-f7f6-4a04-8695-97275a5d046c)

Currently released model supports *zero-shot voice conversion* 🔊 , *zero-shot real-time voice conversion* 🗣️ and *zero-shot singing voice conversion* 🎶. Without any training, it is able to clone a voice given a reference speech of 1~30 seconds.  

We support further fine-tuning on custom data to increase performance on specific speaker/speakers, with extremely low data requirement **(minimum 1 utterance per speaker)** and extremely fast training speed **(minimum 100 steps, 2 min on T4)**!

**Real-time voice conversion** is support, with algorithm delay of ~300ms and device side delay of ~100ms, suitable for online meetings, gaming and live streaming.

To find a list of demos and comparisons with previous voice conversion models, please visit our [demo page](https://plachtaa.github.io/seed-vc/)🌐  and [Evaluaiton](EVAL.md)📊.

We are keeping on improving the model quality and adding more features.

## Evaluation📊
See [EVAL.md](EVAL.md) for objective evaluation results and comparisons with other baselines.
## Installation📥
Suggested python 3.10 on Windows, Mac M Series (Apple Silicon) or Linux.
Windows and Linux:
```bash
pip install -r requirements.txt
```

Mac M Series:
```bash
pip install -r requirements-mac.txt
```

For Windows users, you may consider install `triton-windows` to enable `--compile` usage, which gains speed up on V2 models:
```bash
pip install triton-windows==3.2.0.post13
```

### Local setup (verified on Windows, RTX 3060, Python 3.10) 🧪
The `requirements.txt` cannot be installed verbatim (lines 1-3 put pip global flags such as
`--pre`/`--index-url` on per-requirement lines, which pip/uv reject, and they also conflict with the
pinned `torch==2.4.0` below). The steps below create a working environment named **`.venv`** in the
project root. We use [`uv`](https://github.com/astral-sh/uv) only as a fast installer, on top of a normal
**python.org Python 3.10**.

> Important (Windows): create the venv from a regular **python.org** Python install, *not* from uv's
> managed "standalone" Python (`uv python install` + `uv venv`). On some Windows machines the standalone
> interpreter intermittently fails to launch from its `AppData\Roaming\uv\python\...` location (antivirus
> scanning freshly-extracted binaries), producing errors like `No Python at '...python.exe'` or
> `Fatal Python error: init_fs_encoding ... No module named 'encodings'`. A python.org install lives in a
> stable, trusted location and uses the standard Windows venv launcher, which avoids all of this.

```powershell
# 1. Install a normal Python 3.10 (python.org build) and create the venv from IT
winget install --id Python.Python.3.10 -e --scope user --accept-package-agreements --accept-source-agreements
& "$env:LOCALAPPDATA\Programs\Python\Python310\python.exe" -m venv .venv

# 2. Install the CUDA build of the pinned torch stack (CUDA 12.1, works on RTX 30xx)
$env:VIRTUAL_ENV = (Resolve-Path .venv).Path
uv pip install torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 --index-url https://download.pytorch.org/whl/cu121

# 3. Install the remaining dependencies from PyPI
uv pip install accelerate scipy==1.13.1 librosa==0.10.2 "huggingface-hub>=0.28.1" munch==4.0.0 `
  einops==0.8.0 descript-audio-codec==1.0.0 gradio==5.23.0 pydub==0.25.1 resemblyzer jiwer==3.0.3 `
  transformers==4.46.3 FreeSimpleGUI==5.1.1 soundfile==0.12.1 sounddevice==0.5.0 modelscope==1.18.1 `
  funasr==1.1.5 numpy==1.26.4 hydra-core==1.3.2 pyyaml python-dotenv

# 4. Pin setuptools < 81 so pkg_resources stays available (webrtcvad/resemblyzer need it)
uv pip install "setuptools<81"
```
(If you don't have `uv`, replace `uv pip install` with `.\.venv\Scripts\python.exe -m pip install`.)

### Run a voice conversion test 🔊
The model checkpoint is downloaded automatically from HuggingFace on first run. Run from the project root:

```powershell
# Activate the venv. If you get "running scripts is disabled on this system", allow signed scripts once:
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
.\.venv\Scripts\activate

# Convert: make the voice in --source sound like --target
python inference.py --source examples\source\VO_Alpaca_idle_2.wav --target examples\target\VO_BatH_atk_2.wav --output .\output --diffusion-steps 30

1. python inference.py --source examples\source\VO_BatH_atk_2.wav --target examples\target\VO_Alpaca_idle_2.wav --output .\output --diffusion-steps 50

2. python inference.py --source examples\source\VO_ChameleonH_cheer_3.wav --target examples\target\VO_BatP_cheer_2.wav --output .\output --diffusion-steps 50

3. python inference.py --source examples\source\VO_CthulhuFishH_rest_1.wav --target examples\target\VO_DeerH_atk_2.wav --output .\output --diffusion-steps 50

4. python inference.py --source examples\source\VO_Fox_rest_3.wav --target examples\target\VO_DogElectric_cheer_1.wav --output .\output --diffusion-steps 50

# Web UI instead
python app_vc.py   # then open http://localhost:7860/
```
The converted audio is written to the `--output` folder (e.g.
`output\vc_VO_DeerH_atk_2_VO_BatH_atk_2_1.0_30_0.7.wav`). You can also skip activation and call the venv
python directly: `.\.venv\Scripts\python.exe inference.py ...`.

> Notes: CUDA is used automatically when available (verify with
> `.\.venv\Scripts\python.exe -c "import torch; print(torch.cuda.is_available())"`). `ffmpeg` is optional —
> torchaudio loads WAV files without it; install it only if you need compressed formats such as mp3.

## Usage🛠️
We have released 4 models for different purposes:

| Version | Name                                                                                                                                                                                                                       | Purpose                        | Sampling Rate | Content Encoder                                                        | Vocoder | Hidden Dim | N Layers | Params             | Remarks                                                |
|---------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|--------------------------------|---------------|------------------------------------------------------------------------|---------|------------|----------|--------------------|--------------------------------------------------------|
| v1.0    | seed-uvit-tat-xlsr-tiny ([🤗](https://huggingface.co/Plachta/Seed-VC/blob/main/DiT_uvit_tat_xlsr_ema.pth)[📄](configs/presets/config_dit_mel_seed_uvit_xlsr_tiny.yml))                                                     | Voice Conversion (VC)          | 22050         | XLSR-large                                                             | HIFT    | 384        | 9        | 25M                | suitable for real-time voice conversion                |
| v1.0    | seed-uvit-whisper-small-wavenet ([🤗](https://huggingface.co/Plachta/Seed-VC/blob/main/DiT_seed_v2_uvit_whisper_small_wavenet_bigvgan_pruned.pth)[📄](configs/presets/config_dit_mel_seed_uvit_whisper_small_wavenet.yml)) | Voice Conversion (VC)          | 22050         | Whisper-small                                                          | BigVGAN | 512        | 13       | 98M                | suitable for offline voice conversion                  |
| v1.0    | seed-uvit-whisper-base ([🤗](https://huggingface.co/Plachta/Seed-VC/blob/main/DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema.pth)[📄](configs/presets/config_dit_mel_seed_uvit_whisper_base_f0_44k.yml))       | Singing Voice Conversion (SVC) | 44100         | Whisper-small                                                          | BigVGAN | 768        | 17       | 200M               | strong zero-shot performance, singing voice conversion |
| v2.0    | hubert-bsqvae-small ([🤗](https://huggingface.co/Plachta/Seed-VC/blob/main/v2)[📄](configs/v2/vc_wrapper.yaml))                                                                                                            | Voice & Accent Conversion (VC) | 22050         | [ASTRAL-Quantization](https://github.com/Plachtaa/ASTRAL-quantization) | BigVGAN | 512        | 13       | 67M(CFM) + 90M(AR) | Best in suppressing source speaker traits              |

Checkpoints of the latest model release will be downloaded automatically when first run inference.  
If you are unable to access huggingface for network reason, try using mirror by adding `HF_ENDPOINT=https://hf-mirror.com` before every command.

Command line inference:
```bash
python inference.py --source <source-wav>
--target <referene-wav>
--output <output-dir>
--diffusion-steps 25 # recommended 30~50 for singingvoice conversion
--length-adjust 1.0
--inference-cfg-rate 0.7
--f0-condition False # set to True for singing voice conversion
--auto-f0-adjust False # set to True to auto adjust source pitch to target pitch level, normally not used in singing voice conversion
--semi-tone-shift 0 # pitch shift in semitones for singing voice conversion
--checkpoint <path-to-checkpoint>
--config <path-to-config>
 --fp16 True
```
where:
- `source` is the path to the speech file to convert to reference voice
- `target` is the path to the speech file as voice reference
- `output` is the path to the output directory
- `diffusion-steps` is the number of diffusion steps to use, default is 25, use 30-50 for best quality, use 4-10 for fastest inference
- `length-adjust` is the length adjustment factor, default is 1.0, set <1.0 for speed-up speech, >1.0 for slow-down speech
- `inference-cfg-rate` has subtle difference in the output, default is 0.7 
- `f0-condition` is the flag to condition the pitch of the output to the pitch of the source audio, default is False, set to True for singing voice conversion  
- `auto-f0-adjust` is the flag to auto adjust source pitch to target pitch level, default is False, normally not used in singing voice conversion
- `semi-tone-shift` is the pitch shift in semitones for singing voice conversion, default is 0  
- `checkpoint` is the path to the model checkpoint if you have trained or fine-tuned your own model, leave to blank to auto-download default model from huggingface.(`seed-uvit-whisper-small-wavenet` if `f0-condition` is `False` else `seed-uvit-whisper-base`)
- `config` is the path to the model config if you have trained or fine-tuned your own model, leave to blank to auto-download default config from huggingface  
- `fp16` is the flag to use float16 inference, default is True

Similarly, to use V2 model, you can run:
```bash
python inference_v2.py --source <source-wav>
--target <referene-wav>
--output <output-dir>
--diffusion-steps 25 # recommended 30~50 for singingvoice conversion
--length-adjust 1.0 # same as V1
--intelligibility-cfg-rate 0.7 # controls how clear the output linguistic content is, recommended 0.0~1.0
--similarity-cfg-rate 0.7 # controls how similar the output voice is to the reference voice, recommended 0.0~1.0
--convert-style true # whether to use AR model for accent & emotion conversion, set to false will only conduct timbre conversion similar to V1
--anonymization-only false # set to true will ignore reference audio but only anonymize source speech to an "average voice"
--top-p 0.9 # controls the diversity of the AR model output, recommended 0.5~1.0
--temperature 1.0 # controls the randomness of the AR model output, recommended 0.7~1.2
--repetition-penalty 1.0 # penalizes the repetition of the AR model output, recommended 1.0~1.5
--cfm-checkpoint-path <path-to-cfm-checkpoint> # path to the checkpoint of the CFM model, leave to blank to auto-download default model from huggingface
--ar-checkpoint-path <path-to-ar-checkpoint> # path to the checkpoint of the AR model, leave to blank to auto-download default model from huggingface
```


Voice Conversion Web UI:
```bash
python app_vc.py --checkpoint <path-to-checkpoint> --config <path-to-config> --fp16 True
```
- `checkpoint` is the path to the model checkpoint if you have trained or fine-tuned your own model, leave to blank to auto-download default model from huggingface. (`seed-uvit-whisper-small-wavenet`)
- `config` is the path to the model config if you have trained or fine-tuned your own model, leave to blank to auto-download default config from huggingface  

Then open the browser and go to `http://localhost:7860/` to use the web interface.

Singing Voice Conversion Web UI:
```bash
python app_svc.py --checkpoint <path-to-checkpoint> --config <path-to-config> --fp16 True
```
- `checkpoint` is the path to the model checkpoint if you have trained or fine-tuned your own model, leave to blank to auto-download default model from huggingface. (`seed-uvit-whisper-base`)
- `config` is the path to the model config if you have trained or fine-tuned your own model, leave to blank to auto-download default config from huggingface  

V2 model Web UI:
```bash
python app_vc_v2.py --cfm-checkpoint-path <path-to-cfm-checkpoint> --ar-checkpoint-path <path-to-ar-checkpoint>
```
- `cfm-checkpoint-path` is the path to the checkpoint of the CFM model, leave to blank to auto-download default model from huggingface
- `ar-checkpoint-path` is the path to the checkpoint of the AR model, leave to blank to auto-download default model from huggingface
- you may consider adding `--compile` to gain ~x6 speed-up on AR model inference  
- 
Integrated Web UI:
```bash
python app.py --enable-v1 --enable-v2
```
This will only load pretrained models for zero-shot inference. To use custom checkpoints, please run `app_vc.py` or `app_svc.py` as above.  
If you have limited memory, remove `--enable-v2` or `--enable-v1` to only load one of the model sets.

Real-time voice conversion GUI:
```bash
python real-time-gui.py --checkpoint-path <path-to-checkpoint> --config-path <path-to-config>
```
- `checkpoint` is the path to the model checkpoint if you have trained or fine-tuned your own model, leave to blank to auto-download default model from huggingface. (`seed-uvit-tat-xlsr-tiny`)
- `config` is the path to the model config if you have trained or fine-tuned your own model, leave to blank to auto-download default config from huggingface  

> [!IMPORTANT]
> It is strongly recommended to use a GPU for real-time voice conversion.
> Some performance testing has been done on a NVIDIA RTX 3060 Laptop GPU, results and recommended parameter settings are listed below:

| Model Configuration             | Diffusion Steps | Inference CFG Rate | Max Prompt Length | Block Time (s) | Crossfade Length (s) | Extra context (left) (s) | Extra context (right) (s) | Latency (ms) | Inference Time per Chunk (ms) |
|---------------------------------|-----------------|--------------------|-------------------|----------------|----------------------|--------------------------|---------------------------|--------------|-------------------------------| 
| seed-uvit-xlsr-tiny             | 10              | 0.7                | 3.0               | 0.18s          | 0.04s                | 2.5s                     | 0.02s                     | 430ms        | 150ms                         |

You can adjust the parameters in the GUI according to your own device performance, the voice conversion stream should work well as long as Inference Time is less than Block Time.  
Note that inference speed may drop if you are running other GPU intensive tasks (e.g. gaming, watching videos)  

Explanations for real-time voice conversion GUI parameters:
- `Diffusion Steps` is the number of diffusion steps to use, in real-time case usually set to 4~10 for fastest inference;
- `Inference CFG Rate` has subtle difference in the output, default is 0.7, set to 0.0 gains about 1.5x speed-up;
- `Max Prompt Length` is the maximum length of the prompt audio, setting to a low value can speed up inference, but may reduce similarity to prompt speech;
- `Block Time` is the time length of each audio chunk for inference, the higher the value, the higher the latency, note this value must be greater than the inference time per block, set according to your hardware condition;
- `Crossfade Length` is the time length of crossfade between audio chunks, normally not needed to change;
- `Extra context (left)` is the time length of extra history context for inference, the higher the value, the higher the inference time, but can increase stability;
- `Extra context (right)` is the time length of extra future context for inference, the higher the value, the higher the inference time and latency, but can increase stability;

The algorithm delay is appoximately calculated as `Block Time * 2 + Extra context (right)`, device side delay is usually of ~100ms. The overall delay is the sum of the two.

You may wish to use [VB-CABLE](https://vb-audio.com/Cable/) to route audio from GUI output stream to a virtual microphone.  

*(GUI and audio chunking logic are modified from [RVC](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI), thanks for their brilliant implementation!)*

## Training🏋️
Fine-tuning on custom data allow the model to clone someone's voice more accurately. It will largely improve speaker similarity on particular speakers, but may slightly increase WER.  
A Colab Tutorial is here for you to follow: [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1R1BJTqMsTXZzYAVx3j1BiemFXog9pbQG?usp=sharing)
1. Prepare your own dataset. It has to satisfy the following:
    - File structure does not matter
    - Each audio file should range from 1 to 30 seconds, otherwise will be ignored
    - All audio files should be in on of the following formats: `.wav` `.flac` `.mp3` `.m4a` `.opus` `.ogg`
    - Speaker label is not required, but make sure that each speaker has at least 1 utterance
    - Of course, the more data you have, the better the model will perform
    - Training data should be as clean as possible, BGM or noise is not desired
2. Choose a model configuration file from `configs/presets/` for fine-tuning, or create your own to train from scratch.
    - For fine-tuning, it should be one of the following:
        - `./configs/presets/config_dit_mel_seed_uvit_xlsr_tiny.yml` for real-time voice conversion
        - `./configs/presets/config_dit_mel_seed_uvit_whisper_small_wavenet.yml` for offline voice conversion
        - `./configs/presets/config_dit_mel_seed_uvit_whisper_base_f0_44k.yml` for singing voice conversion
3. Run the following command to start training:
```bash
python train.py 
--config <path-to-config> 
--dataset-dir <path-to-data>
--run-name <run-name>
--batch-size 2
--max-steps 1000
--max-epochs 1000
--save-every 500
--num-workers 0
```
where:
- `config` is the path to the model config, choose one of the above for fine-tuning or create your own for training from scratch
- `dataset-dir` is the path to the dataset directory, which should be a folder containing all the audio files
- `run-name` is the name of the run, which will be used to save the model checkpoints and logs
- `batch-size` is the batch size for training, choose depends on your GPU memory.
- `max-steps` is the maximum number of steps to train, choose depends on your dataset size and training time
- `max-epochs` is the maximum number of epochs to train, choose depends on your dataset size and training time
- `save-every` is the number of steps to save the model checkpoint
- `num-workers` is the number of workers for data loading, set to 0 for Windows    

Similarly, to train V2 model, you can run: (note that V2 training script supports multi-GPU training)
```bash
accelerate launch train_v2.py 
--dataset-dir <path-to-data>
--run-name <run-name>
--batch-size 2
--max-steps 1000
--max-epochs 1000
--save-every 500
--num-workers 0
--train-cfm
```

4. If training accidentially stops, you can resume training by running the same command again, the training will continue from the last checkpoint. (Make sure `run-name` and `config` arguments are the same so that latest checkpoint can be found)

5. After training, you can use the trained model for inference by specifying the path to the checkpoint and config file.
    - They should be under `./runs/<run-name>/`, with the checkpoint named `ft_model.pth` and config file with the same name as the training config file.
    - You still have to specify a reference audio file of the speaker you'd like to use during inference, similar to zero-shot usage.

## Evaluating fine-tuned voices: SECS, centroids & cross-character test 📐
Listening is subjective. To measure voice-conversion quality *numerically*, this repo adds a small
evaluation toolkit (helper scripts in the project root) built around **Speaker Embedding Cosine Similarity
(SECS)** — the standard objective metric for "does the converted audio sound like the target speaker".

### The metric: SECS
Each clip is mapped to a fixed-length speaker-identity vector; SECS is the cosine of the angle between two
such vectors (range `-1..1`, higher = more similar identity). Two encoders are reported:
- **CAMPPlus** — the speaker-verification model already shipped with Seed-VC (zero setup). Note it is also
  the encoder the model conditions timbre on, so its scores are slightly optimistic for this model.
- **Resemblyzer** — an independent GE2E speaker encoder (already in the install list) used as an unbiased
  cross-check. Auto-skipped if not installed.

### Why a centroid instead of a single reference clip
A character — especially expressive game VO — sounds different across clips (an attack grunt vs. a cheer),
so scoring against a single clip is noisy and arbitrary. Instead, score against the character's
**centroid**: the mean of the per-clip speaker embeddings over *all* of the character's clips, renormalized.
This is equivalent to multi-utterance speaker enrollment and is the rigorous "this character's voice in
general" target. Because each character has its own centroid, any character can be tested against any other.

> **Terminology:** "centroid" here is the **average of the per-clip speaker-identity vectors** for a
> character — the geometric center of that character's points in speaker-embedding space. It is **not** the
> audio *spectral centroid* (brightness) feature. Each clip is first encoded by a speaker-verification model
> into an identity vector (192-dim CAMPPlus / 256-dim Resemblyzer); those vectors are then averaged
> element-wise and renormalized to unit length.

> Do **not** concatenate all clips into one file to build the *metric* target — that only adds
> silence/boundary artifacts and hits `inference.py`'s 25 s reference truncation. Averaging the embeddings
> uses every clip cleanly and is truncation-free.

For the **inference prompt** (the `--target` fed to the model), more audio than a single 1–2 s clip *does*
help, but raw concatenation of everything is suboptimal. `build_reference.py` builds a clean prompt by
trimming silence from each clip and concatenating up to ~18 s — under the 25 s truncation and leaving room in
the model's 30 s context window:
```powershell
python build_reference.py --folder data\CthulhuFishH --out output\refs\CthulhuFishH_ref.wav
```

### Helper scripts
| Script | Purpose |
|---|---|
| `eval_similarity.py` | Score clips with SECS against a single `--ref`, a `--ref-dir` centroid, or as a full pairwise matrix |
| `build_reference.py` | Build a clean silence-trimmed concat prompt from a character folder |
| `compare_models.py`  | Single-target before/after: base vs fine-tuned, scored against one target voice |
| `voice_test.py`      | Cross-character test (below) |

Score arbitrary outputs against a character centroid:
```powershell
python eval_similarity.py --ref-dir data\CthulhuFishH --inputs output\voice_test\ft\vc_*.wav
```

### Cross-character test (`voice_test.py`)
Tests how well the model converts *into* each of several target characters, and whether the result is
correctly closer to the intended target than to the others. For each target character it builds its own
**centroid** (for scoring) and **concat prompt** (for inference); then every source clip is converted into
every target with both the base and fine-tuned models, and each output is scored against *every* centroid on
both encoders.
```powershell
# default: targets CthulhuFishH & BatH, sources = longest clip of each, models = base + ft
python voice_test.py
# arbitrary set of characters — each gets its own centroid automatically
python voice_test.py --targets CthulhuFishH BatH Lion --models base ft
# or pin your own source clips
python voice_test.py --sources examples\source\VO_Alpaca_rest_2.wav examples\source\VO_DeerH_eat_1.wav
```
It prints two tables per encoder:
- **Accuracy** — each output vs its *intended* target centroid, `base` vs `ft` with the `Δ` improvement.
  Same-character rows (e.g. a CthulhuFishH source → CthulhuFishH target) act as the realistic ceiling, since
  even genuine same-speaker SECS is well below 1.0 for expressive VO.
- **Discrimination** — each fine-tuned output vs *every* centroid, flagged `OK` when it is closest to the
  intended target (e.g. a "→ BatH" conversion really does land nearest BatH and not CthulhuFishH).

Generated audio and reference prompts are written under `output\voice_test\{base,ft}\` and
`output\voice_test\ref_<character>.wav` for A/B listening.

## Character Voice Conversion GUI 🎭
`app_character_vc.py` is a Gradio web app for turning **any** audio into one of your dataset characters'
voices: upload a clip, pick a character from a dropdown, click convert. The interface is in **Chinese (中文)**.

It uses the efficient zero-shot architecture — **one model + a per-character reference library**, not one
trained model per character:
- A single checkpoint (the fine-tuned `runs/game_vc_ft/ft_model.pth` by default) handles every character.
- Each character's target voice is a reference prompt auto-built on first use from `data/<character>/` via
  `build_reference.py` (silence-trimmed centroid concatenation), then cached to `output/refs/<character>.wav`.
- Adding a character is just dropping a folder of clips into `data/` — no retraining.

```powershell
.\.venv\Scripts\python.exe app_character_vc.py             # fine-tuned model, opens http://localhost:7860
.\.venv\Scripts\python.exe app_character_vc.py --prebuild  # build all character references at startup
.\.venv\Scripts\python.exe app_character_vc.py --checkpoint "" --config ""  # use base pretrained model
.\.venv\Scripts\python.exe app_character_vc.py --share     # create a public share link
```
- `checkpoint` / `config` — model to use; pass empty strings to fall back to the base pretrained model
- `data-dir` (default `data`) — folder of `<character>/*.wav` subfolders that populate the dropdown
- `ref-dir` (default `output/refs`) — where per-character reference prompts are cached
- `ref-dur` (default `18`) — max seconds of reference audio per character
- `prebuild` — build every character's reference up front (slower startup, instant first conversion)

The dropdown is type-to-filter, so a large character list is fine. Unlike `app_vc.py`, this app writes WAV
directly and needs no `ffmpeg`.

> For a character that needs higher fidelity than the shared model gives, train a per-character specialized
> checkpoint (see [Training](#training), e.g. `--pretrained-ckpt runs/game_vc_ft/ft_model.pth --dataset-dir
> data/<character> --max-steps 300`) and launch the GUI with that `--checkpoint`.

### Share the GUI on the LAN (verified on this machine)
By default the app binds to `127.0.0.1` (this machine only). To let others on the same internal network use
it, bind to all interfaces with `--host 0.0.0.0` and share **this machine's LAN IP**:

```powershell
# 1. Find this machine's LAN IPv4 (use the office Ethernet/Wi-Fi one, NOT the CorpLink VPN address)
Get-NetIPAddress -AddressFamily IPv4 | Where-Object { $_.IPAddress -notlike '127.*' -and $_.IPAddress -notlike '169.254.*' } | Select IPAddress, InterfaceAlias

# 2. One-time: allow inbound TCP 7860 through Windows Firewall (run PowerShell as Administrator)
New-NetFirewallRule -DisplayName "SeedVC GUI 7860" -Direction Inbound -Action Allow -Protocol TCP -LocalPort 7860 -Profile Any

# 3. Launch bound to all interfaces
.\.venv\Scripts\python.exe app_character_vc.py --host 0.0.0.0
```
Others then open `http://<this-machine-LAN-IP>:7860` (e.g. `http://10.1.53.178:7860`). Notes: this machine
must stay on with the server running; visitors must be on the same subnet; and everyone shares the one GPU
(Gradio queues requests, so conversions run one at a time). Use `--port <N>` to change the port.

## TODO📝
- [x] Release code
- [x] Release pretrained models: [![Hugging Face](https://img.shields.io/badge/🤗%20Hugging%20Face-SeedVC-blue)](https://huggingface.co/Plachta/Seed-VC)
- [x] Huggingface space demo: [![Hugging Face](https://img.shields.io/badge/🤗%20Hugging%20Face-Space-blue)](https://huggingface.co/spaces/Plachta/Seed-VC)
- [x] HTML demo page: [Demo](https://plachtaa.github.io/seed-vc/)
- [x] Streaming inference
- [x] Reduce streaming inference latency
- [x] Demo video for real-time voice conversion
- [x] Singing voice conversion
- [x] Noise resiliency for source audio
- [ ] Potential architecture improvements
    - [x] U-ViT style skip connections
    - [x] Changed input to OpenAI Whisper
    - [x] Time as Token
- [x] Code for training on custom data
- [x] Few-shot/One-shot speaker fine-tuning
- [x] Changed to BigVGAN from NVIDIA for singing voice decoding
- [x] Whisper version model for singing voice conversion
- [x] Objective evaluation and comparison with RVC/SoVITS for singing voice conversion
- [x] Improve audio quality
- [ ] NSF vocoder for better singing voice conversion
- [x] Fix real-time voice conversion artifact while not talking (done by adding a VAD model)
- [x] Colab Notebook for fine-tuning example
- [x] Replace whisper with more advanced linguistic content extractor
- [ ] More to be added
- [x] Add Apple Silicon support
- [ ] Release paper, evaluations and demo page for V2 model

## Known Issues
- On Mac - running `real-time-gui.py` might raise an error `ModuleNotFoundError: No module named '_tkinter'`, in this case a new Python version **with Tkinter support** should be installed. Refer to [This Guide on stack overflow](https://stackoverflow.com/questions/76105218/why-does-tkinter-or-turtle-seem-to-be-missing-or-broken-shouldnt-it-be-part) for explanation of the problem and a detailed fix.


## CHANGELOGS🗒️
- 2024-04-16
    - Released V2 model for voice and accent conversion, with better anonymization of source speaker
- 2025-03-03:
    - Added Mac M Series (Apple Silicon) support
- 2024-11-26:
    - Updated v1.0 tiny version pretrained model, optimized for real-time voice conversion
    - Support one-shot/few-shot single/multi speaker fine-tuning
    - Support using custom checkpoint for webUI & real-time GUI
- 2024-11-19:
    - arXiv paper released
- 2024-10-28:
    - Updated fine-tuned 44k singing voice conversion model with better audio quality
- 2024-10-27:
    - Added real-time voice conversion GUI
- 2024-10-25:
    - Added exhaustive evaluation results and comparisons with RVCv2 for singing voice conversion
- 2024-10-24:
    - Updated 44kHz singing voice conversion model, with OpenAI Whisper as speech content input
- 2024-10-07:
    - Updated v0.3 pretrained model, changed speech content encoder to OpenAI Whisper
    - Added objective evaluation results for v0.3 pretrained model
- 2024-09-22:
    - Updated singing voice conversion model to use BigVGAN from NVIDIA, providing large improvement to high-pitched singing voices
    - Support chunking and  streaming output for long audio files in Web UI
- 2024-09-18:
    - Updated f0 conditioned model for singing voice conversion
- 2024-09-14:
    - Updated v0.2 pretrained model, with smaller size and less diffusion steps to achieve same quality, and additional ability to control prosody preservation
    - Added command line inference script
    - Added installation and usage instructions

## Acknowledgements🙏
- [Amphion](https://github.com/open-mmlab/Amphion) for providing computational resources and inspiration!
- [Vevo](https://github.com/open-mmlab/Amphion/tree/main/models/vc/vevo) for theoretical foundation of V2 model
- [MegaTTS3](https://github.com/bytedance/MegaTTS3) for multi-condition CFG inference implemented in V2 model
- [ASTRAL-quantiztion](https://github.com/Plachtaa/ASTRAL-quantization) for the amazing speaker-disentangled speech tokenizer used by V2 model
- [RVC](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI) for foundationing the real-time voice conversion
- [SEED-TTS](https://arxiv.org/abs/2406.02430) for the initial idea

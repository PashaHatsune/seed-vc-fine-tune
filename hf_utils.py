import os
import zipfile

from huggingface_hub import hf_hub_download

_WEIGHT_EXTS = (".pth", ".pt", ".ckpt", ".bin", ".safetensors")


def _looks_valid(path):
    """Быстрая проверка скачанного веса: файл не обрезан?

    .pth/.pt/.ckpt/.bin: zip-архив с data.pkl (новый формат) или legacy pickle (\\x80).
    .safetensors: длина заголовка в первых 8 байтах должна влезать в файл.
    """
    low = path.lower()
    if not low.endswith(_WEIGHT_EXTS):
        return True
    try:
        size = os.path.getsize(path)
    except OSError:
        return False
    if size == 0:
        return False
    if low.endswith(".safetensors"):
        try:
            with open(path, "rb") as f:
                header = int.from_bytes(f.read(8), "little")
            return 8 <= header <= size - 8
        except Exception:
            return False
    try:
        with zipfile.ZipFile(path) as zf:
            return any(n.endswith("data.pkl") for n in zf.namelist())
    except zipfile.BadZipFile:
        try:
            with open(path, "rb") as f:
                head = f.read(2)
            return head[:1] == b"\x80" and size > 1024  # legacy torch.save pickle
        except Exception:
            return False
    except Exception:
        return False


def _download_checked(repo_id, filename, cache_dir):
    path = hf_hub_download(repo_id=repo_id, filename=filename, cache_dir=cache_dir)
    if _looks_valid(path):
        return path
    print(f"Кэш повреждён, качаю заново: {filename} ({repo_id})", flush=True)
    # Битый/обрезанный кэш: удаляем симлинк из snapshots и сам блоб, качаем заново.
    real = os.path.realpath(path)
    for p in {path, real}:
        try:
            os.remove(p)
        except OSError:
            pass
    path = hf_hub_download(repo_id=repo_id, filename=filename, cache_dir=cache_dir)
    if not _looks_valid(path):
        raise RuntimeError(f"Файл {filename} из {repo_id} скачался повреждённым: {path}")
    return path


def load_custom_model_from_hf(repo_id, model_filename="pytorch_model.bin", config_filename=None):
    os.makedirs("./checkpoints", exist_ok=True)
    model_path = _download_checked(repo_id, model_filename, "./checkpoints")
    if config_filename is None:
        return model_path
    config_path = _download_checked(repo_id, config_filename, "./checkpoints")

    return model_path, config_path

#!/usr/bin/env python3
"""Prepare a single-speaker dataset for Seed-VC 44.1 kHz f0 fine-tuning.

Takes a folder (or zip) of audio files, converts them to 44.1 kHz mono WAV,
trims leading/trailing silence, splits long files into clips of at most
--max-clip-sec (cut at the quietest frame near the boundary), holds out N clips
for evaluation and writes:

    <work-dir>/dataset/train/*.wav
    <work-dir>/dataset/holdout/*.wav
    <work-dir>/dataset/_prep_meta.json

Usage:
    python prepare_dataset.py --src /content/drive/MyDrive/SeedVC-RU/dataset_raw
    python prepare_dataset.py --src /path/to/dataset.zip --drive-base /content/drive/MyDrive/SeedVC-RU

The dataset must be ONE speaker: Seed-VC fine-tuning does not separate speakers.
Existing prepared data is reused unless --force is given or parameters change.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import re
import shutil
import sys
import time
import zipfile

import librosa
import numpy as np
import soundfile as sf

SR = 44100
AUDIO_EXTS = (".wav", ".flac", ".mp3", ".m4a", ".opus", ".ogg")


def _frame_rms(y, frame_length=2048, hop_length=512):
    """RMS per frame without a big frames matrix (via cumsum)."""
    y = np.asarray(y, dtype=np.float64)
    if len(y) < frame_length:
        return np.array([np.sqrt(np.mean(y * y) + 1e-12)])
    csum = np.concatenate([[0.0], np.cumsum(y * y)])
    n = 1 + (len(y) - frame_length) // hop_length
    starts = np.arange(n) * hop_length
    energy = csum[starts + frame_length] - csum[starts]
    return np.sqrt(np.maximum(energy / frame_length, 1e-12))


def split_long(y, sr, max_len, min_len):
    """Split long audio into chunks <= max_len, cutting at the quietest place near the boundary."""
    max_n = int(max_len * sr)
    min_n = int(min_len * sr)
    if len(y) <= max_n:
        return [y] if len(y) >= min_n else []
    rms = _frame_rms(y)
    hop, win = 512, 2048
    chunks, start = [], 0
    while len(y) - start > max_n:
        lo = start + max_n - int(2.5 * sr)
        hi = start + max_n - int(0.5 * sr)
        cut = start + max_n
        if hi > lo:
            f_lo = max(0, lo // hop)
            f_hi = min(len(rms), hi // hop)
            if f_hi > f_lo:
                cut = start + (f_lo + int(np.argmin(rms[f_lo:f_hi]))) * hop + win // 2
                cut = int(min(max(cut, start + min_n), start + max_n))
        chunks.append(y[start:cut])
        start = cut
    rest = y[start:]
    if len(rest) >= min_n:
        chunks.append(rest)
    elif chunks and len(rest) > int(0.25 * sr):
        chunks[-1] = np.concatenate([chunks[-1], rest])
    return [c for c in chunks if len(c) >= min_n]


def resolve_audio_sources(src, drive_base=None, raw_dir=None):
    """Return (directory_with_audio, source_id). Extracts zip to raw_dir if needed."""
    src = os.path.abspath(os.path.expanduser(src))
    raw_dir = raw_dir or os.path.join(os.path.dirname(src) or ".", "_raw_extract")
    if os.path.isfile(src):
        if src.lower().endswith(".zip"):
            out = raw_dir
            if os.path.isdir(out):
                shutil.rmtree(out)
            os.makedirs(out, exist_ok=True)
            with zipfile.ZipFile(src) as zf:
                zf.extractall(out)
            return out, f"zip:{src}"
        if os.path.splitext(src)[1].lower() in AUDIO_EXTS:
            out = raw_dir
            if os.path.isdir(out):
                shutil.rmtree(out)
            os.makedirs(out, exist_ok=True)
            shutil.copy2(src, out)
            return out, f"file:{src}"
    if os.path.isdir(src):
        return src, f"dir:{src}"
    if drive_base:
        zips = sorted(glob.glob(os.path.join(os.path.expanduser(drive_base), "*.zip")))
        if len(zips) == 1:
            return resolve_audio_sources(zips[0], drive_base, raw_dir)
        alt = os.path.join(os.path.expanduser(drive_base), "dataset")
        if os.path.isdir(alt):
            return alt, f"dir:{alt}"
    raise FileNotFoundError(
        f"Dataset not found: {src}. Put a folder of audio (or a zip) there, "
        f"or pass another --src / --drive-base."
    )


def _cache_ok(meta_path, src_abs, max_clip_sec, min_clip_sec, trim_silence,
              holdout_count, seed, train_dir):
    if not os.path.exists(meta_path):
        return None
    if not glob.glob(os.path.join(train_dir, "*.wav")):
        return None
    try:
        with open(meta_path, encoding="utf-8") as f:
            m = json.load(f)
    except Exception:
        return None
    if (m.get("data_src") == src_abs
            and m.get("max_clip_sec") == max_clip_sec
            and m.get("min_clip_sec") == min_clip_sec
            and m.get("trim_silence") == bool(trim_silence)
            and m.get("holdout_requested") == holdout_count
            and m.get("seed", 42) == seed):
        return m
    return None


def prepare_dataset(src, drive_base=None, work_dir="/content/seedvc_work",
                    max_clip_sec=15.0, min_clip_sec=1.5, holdout_count=12,
                    trim_silence=True, force=False, seed=42):
    """Prepare clips; returns meta dict. Reuses cache unless force=True."""
    t0 = time.time()
    src_abs = os.path.abspath(os.path.expanduser(src))
    work_dir = os.path.abspath(os.path.expanduser(work_dir))
    ds_root = os.path.join(work_dir, "dataset")
    train_dir = os.path.join(ds_root, "train")
    holdout_dir = os.path.join(ds_root, "holdout")
    meta_path = os.path.join(ds_root, "_prep_meta.json")

    if not force:
        cached = _cache_ok(meta_path, src_abs, max_clip_sec, min_clip_sec,
                           trim_silence, holdout_count, seed, train_dir)
        if cached:
            print("Dataset already prepared (cache). Use --force to rebuild.")
            print(json.dumps(cached, ensure_ascii=False, indent=2))
            return cached

    raw_dir = os.path.join(work_dir, "raw")
    src_dir, src_id = resolve_audio_sources(src_abs, drive_base, raw_dir)
    files = []
    for root, _, names in os.walk(src_dir):
        for n in sorted(names):
            if n.lower().endswith(AUDIO_EXTS) and not n.startswith("."):
                files.append(os.path.join(root, n))
    files = sorted(files)
    print(f"Found audio files: {len(files)} (source: {src_id})", flush=True)
    if not files:
        raise RuntimeError(f"No audio files in source: {src_dir}")

    if os.path.isdir(ds_root):
        shutil.rmtree(ds_root)
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(holdout_dir, exist_ok=True)

    clips, ignored, failed = [], 0, []  # clips: (np.float32 array, filename)
    for i, path in enumerate(files, 1):
        try:
            y, _ = librosa.load(path, sr=SR, mono=True)
            if len(y) < int(min_clip_sec * SR):
                ignored += 1
                continue
            if trim_silence:
                yt, _ = librosa.effects.trim(y, top_db=40, frame_length=2048, hop_length=512)
                if len(yt) >= int(0.25 * SR):
                    y = yt
            parts = split_long(y, SR, max_clip_sec, min_clip_sec)
            if not parts:
                ignored += 1
                continue
            base = re.sub(r"[^A-Za-z0-9_.-]+", "_", os.path.splitext(os.path.basename(path))[0])[:40] or "clip"
            for j, p in enumerate(parts):
                clips.append((p, f"{i:04d}_{base}_{j:02d}.wav"))
        except Exception as e:  # keep processing other files
            failed.append((path, str(e)[:200]))
        if i % 20 == 0 or i == len(files):
            print(f"  processed {i}/{len(files)}, clips: {len(clips)}, errors: {len(failed)}", flush=True)

    if not clips:
        raise RuntimeError("No clips were produced. Check audio formats/duration (need >= min clip length).")

    rng = random.Random(seed)
    n_hold = min(holdout_count, max(0, len(clips) - 20))
    hold_idx = set(rng.sample(range(len(clips)), n_hold)) if n_hold > 0 else set()
    for k, (y, name) in enumerate(clips):
        out_dir = holdout_dir if k in hold_idx else train_dir
        sf.write(os.path.join(out_dir, name), np.asarray(y, dtype=np.float32), SR, subtype="PCM_16")

    train_files = sorted(glob.glob(os.path.join(train_dir, "*.wav")))
    hold_files = sorted(glob.glob(os.path.join(holdout_dir, "*.wav")))

    def _dur(p):
        return sf.info(p).frames / SR

    meta = {
        "data_src": src_abs,
        "source": src_id,
        "source_files": len(files),
        "clips_total": len(clips),
        "train_clips": len(train_files),
        "holdout_clips": len(hold_files),
        "holdout_requested": holdout_count,
        "train_minutes": round(sum(_dur(p) for p in train_files) / 60.0, 2),
        "holdout_minutes": round(sum(_dur(p) for p in hold_files) / 60.0, 2),
        "ignored_short": ignored,
        "failed": len(failed),
        "max_clip_sec": max_clip_sec,
        "min_clip_sec": min_clip_sec,
        "trim_silence": bool(trim_silence),
        "seed": seed,
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print("\n=== Dataset ready ===")
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    if failed:
        print("Failed to load (first 5):")
        for p, e in failed[:5]:
            print(" ", os.path.basename(p), "->", e)
    print(f"Train:   {train_dir}\nHoldout: {holdout_dir}\nPrep time: {time.time() - t0:.1f} s")
    return meta


def main(argv=None):
    p = argparse.ArgumentParser(description="Prepare 44.1k mono WAV clips for Seed-VC 44k f0 fine-tuning")
    p.add_argument("--src", default="/content/drive/MyDrive/SeedVC-RU/dataset_raw",
                   help="audio folder, single audio file or zip")
    p.add_argument("--drive-base", default="/content/drive/MyDrive/SeedVC-RU",
                   help="if --src missing, look for one zip or dataset/ folder here")
    p.add_argument("--work-dir", default="/content/seedvc_work")
    p.add_argument("--max-clip-sec", type=float, default=15.0)
    p.add_argument("--min-clip-sec", type=float, default=1.5)
    p.add_argument("--holdout-count", type=int, default=12)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-trim-silence", action="store_true")
    p.add_argument("--force", action="store_true", help="rebuild even if cached")
    args = p.parse_args(argv)
    try:
        prepare_dataset(
            src=args.src,
            drive_base=args.drive_base,
            work_dir=args.work_dir,
            max_clip_sec=args.max_clip_sec,
            min_clip_sec=args.min_clip_sec,
            holdout_count=args.holdout_count,
            trim_silence=not args.no_trim_silence,
            force=args.force,
            seed=args.seed,
        )
    except (FileNotFoundError, RuntimeError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()

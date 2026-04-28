"""Аудио I/O, обрезка тишины с восстановлением длины, вспомогательные хелперы для форматов."""
from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torchaudio


SUPPORTED_EXT = {".wav", ".mp3"}


def validate_extension(filename: str) -> str:
    """Возвращает расширение в нижнем регистре, если оно поддерживается; иначе бросает ValueError."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXT:
        raise ValueError(f"Unsupported format '{ext}'. Allowed: {sorted(SUPPORTED_EXT)}")
    return ext


def load_audio(path: Path) -> tuple[torch.Tensor, int]:
    """Загружает WAV/MP3 в тензор float32 формы [channels, samples] + sample_rate.

    Если бэкенду torchaudio не хватает кодека для MP3 — fallback на librosa.
    """
    try:
        wav, sr = torchaudio.load(str(path))
    except Exception:
        import librosa
        # librosa.load по умолчанию даёт моно — запрашиваем сохранение каналов
        y, sr_l = librosa.load(str(path), sr=None, mono=False)
        if y.ndim == 1:
            y = np.stack([y, y], axis=0)
        wav = torch.from_numpy(y.astype(np.float32))
        sr = int(sr_l)
    if wav.dtype != torch.float32:
        wav = wav.float()
    if wav.ndim == 1:
        wav = wav.unsqueeze(0)
    if wav.shape[0] == 1:
        wav = wav.repeat(2, 1)  # моно → стерео для Demucs
    return wav, int(sr)


def save_wav(path: Path, wav: torch.Tensor, sr: int) -> None:
    """Сохраняет float-тензор [channels, samples] как 16-bit PCM WAV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    wav = wav.detach().cpu()
    if wav.ndim == 1:
        wav = wav.unsqueeze(0)
    wav = torch.clamp(wav, -1.0, 1.0)
    torchaudio.save(str(path), wav, sr, encoding="PCM_S", bits_per_sample=16)


def trim_silence(wav: torch.Tensor, sr: int, top_db: float = 35.0) -> Tuple[torch.Tensor, int, int, int]:
    """Обрезает ведущую и хвостовую тишину тише `top_db` относительно пика.

    Возвращает (trimmed_wav, lead_pad_samples, trail_pad_samples, original_length).
    Паддинги нужны для восстановления исходной длины на выходных стемах.
    """
    import librosa
    original_length = wav.shape[-1]
    # librosa.effects.trim работает с моно; используем сумму каналов как индикатор активности
    mono = wav.mean(dim=0).numpy()
    _, idx = librosa.effects.trim(mono, top_db=top_db)
    start, end = int(idx[0]), int(idx[1])
    if end <= start:
        # Весь файл выглядит как тишина — оставляем как есть
        return wav, 0, 0, original_length
    trimmed = wav[..., start:end].contiguous()
    lead_pad = start
    trail_pad = original_length - end
    return trimmed, lead_pad, trail_pad, original_length


def restore_length(stem: torch.Tensor, lead_pad: int, trail_pad: int, target_length: int) -> torch.Tensor:
    """Дополняет нулями до исходной длины, чтобы все стемы имели одинаковую продолжительность."""
    if lead_pad == 0 and trail_pad == 0 and stem.shape[-1] == target_length:
        return stem
    channels = stem.shape[0]
    out = torch.zeros((channels, target_length), dtype=stem.dtype)
    end = lead_pad + stem.shape[-1]
    if end > target_length:
        # Численный дрейф: подрезаем
        stem = stem[..., : target_length - lead_pad]
        end = lead_pad + stem.shape[-1]
    out[:, lead_pad:end] = stem
    return out

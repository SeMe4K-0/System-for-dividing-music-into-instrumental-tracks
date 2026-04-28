"""Генерация PNG mel-спектрограмм для стемов и микса."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import librosa
import librosa.display
import numpy as np


def render_spectrogram(wav_2ch: np.ndarray, sr: int, title: str, out_path: Path) -> None:
    """Рисует log-mel спектрограмму (каналы усреднены) и сохраняет в PNG."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if wav_2ch.ndim == 2:
        mono = wav_2ch.mean(axis=0)
    else:
        mono = wav_2ch
    n_fft = 2048
    hop = 512
    mel = librosa.feature.melspectrogram(
        y=mono.astype(np.float32),
        sr=sr,
        n_fft=n_fft,
        hop_length=hop,
        n_mels=128,
        fmax=min(sr // 2, 8000),
    )
    mel_db = librosa.power_to_db(mel + 1e-10, ref=np.max)

    fig, ax = plt.subplots(figsize=(10, 3.5), dpi=120)
    img = librosa.display.specshow(
        mel_db, sr=sr, hop_length=hop, x_axis="time", y_axis="mel", ax=ax, fmax=min(sr // 2, 8000)
    )
    ax.set_title(title)
    fig.colorbar(img, ax=ax, format="%+2.0f dB")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)

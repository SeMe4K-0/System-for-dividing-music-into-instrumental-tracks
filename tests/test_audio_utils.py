"""Юнит-тесты для audio_utils — работают без Demucs, быстрые."""
from __future__ import annotations

import numpy as np
import pytest
import soundfile as sf
import torch

from src import audio_utils


def test_validate_extension_ok():
    assert audio_utils.validate_extension("song.wav") == ".wav"
    assert audio_utils.validate_extension("song.MP3") == ".mp3"


def test_validate_extension_rejects_unknown():
    with pytest.raises(ValueError):
        audio_utils.validate_extension("song.flac")


def test_load_audio_returns_stereo_float32(synthetic_wav):
    wav, sr = audio_utils.load_audio(synthetic_wav)
    assert wav.dtype == torch.float32
    assert wav.dim() == 2
    assert wav.shape[0] == 2
    assert sr == 44100


def test_trim_silence_preserves_active_region(tmp_path):
    sr = 22050
    silent = np.zeros(sr, dtype=np.float32)
    active = (0.5 * np.sin(2 * np.pi * 440 * np.linspace(0, 1, sr, dtype=np.float32))).astype(np.float32)
    audio = np.concatenate([silent, active, silent])
    stereo = np.stack([audio, audio], axis=0)
    wav = torch.from_numpy(stereo)

    trimmed, lead, trail, original_length = audio_utils.trim_silence(wav, sr, top_db=30.0)
    # Активная область ~sr сэмплов; даём щедрый допуск для квантования frame'ов librosa
    assert original_length == 3 * sr
    assert lead > 0 and trail > 0
    assert abs(trimmed.shape[-1] - sr) < sr // 2


def test_restore_length_pads_to_target():
    stem = torch.ones((2, 1000))
    restored = audio_utils.restore_length(stem, lead_pad=500, trail_pad=300, target_length=1800)
    assert restored.shape == (2, 1800)
    assert torch.all(restored[:, :500] == 0)
    assert torch.all(restored[:, 1500:] == 0)
    assert torch.all(restored[:, 500:1500] == 1)


def test_save_wav_roundtrip(tmp_path):
    sr = 16000
    wav = torch.zeros(2, sr, dtype=torch.float32)
    out = tmp_path / "out.wav"
    audio_utils.save_wav(out, wav, sr)
    assert out.exists()
    data, read_sr = sf.read(out)
    assert read_sr == sr
    assert data.shape == (sr, 2)

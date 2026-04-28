"""Общие тестовые фикстуры: временный кэш-каталог, синтетический WAV-файл."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

# Устанавливаем env vars ДО любого импорта src.*. На уровне модуля, чтобы это
# отрабатывало в момент коллекции тестов, а не в фикстуре (когда модули могут
# уже захватить ссылку на `settings`).
_TEST_DIR = Path(tempfile.mkdtemp(prefix="stems-test-"))
os.environ.setdefault("STEMS_CACHE_DIR", str(_TEST_DIR / "cache"))
os.environ.setdefault("STEMS_UPLOAD_DIR", str(_TEST_DIR / "uploads"))

import numpy as np  # noqa: E402
import pytest  # noqa: E402


@pytest.fixture
def synthetic_wav(tmp_path: Path) -> Path:
    """Создаёт 5-секундный стерео WAV на 44.1 кГц с двумя разными синусами."""
    import soundfile as sf
    sr = 44100
    duration = 5.0
    t = np.linspace(0, duration, int(sr * duration), endpoint=False, dtype=np.float32)
    left = 0.3 * np.sin(2 * np.pi * 440.0 * t)   # A4
    right = 0.3 * np.sin(2 * np.pi * 261.63 * t)  # C4
    stereo = np.stack([left, right], axis=-1)
    out = tmp_path / "synthetic.wav"
    sf.write(out, stereo, sr, subtype="PCM_16")
    return out

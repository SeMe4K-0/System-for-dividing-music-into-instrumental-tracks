"""Интеграционный тест пайплайна — использует реальный Demucs (медленный, помечен маркером).

Запускать только когда установлены Demucs и torch:
    pytest tests/test_pipeline.py -m demucs
"""
from __future__ import annotations

import os

import pytest
import soundfile as sf

from src.separator import STEM_NAMES


# Маркер, чтобы тест можно было пропустить в CI / в быстрых прогонах.
demucs_test = pytest.mark.demucs


@demucs_test
def test_pipeline_end_to_end(synthetic_wav, tmp_path):
    """Полный пайплайн возвращает 4 стема с длительностью, равной входу."""
    pytest.importorskip("demucs.apply")
    from src import pipeline

    result = pipeline.run(synthetic_wav, model_name="htdemucs", make_zip=True)

    assert result.zip_path.exists()
    for name in STEM_NAMES:
        wav_path = result.stem_paths[name]
        assert wav_path.exists(), f"missing {name}.wav"
        data, sr = sf.read(wav_path)
        # Ожидаем 5 секунд на 44.1 кГц стерео (или нативной частоте модели)
        assert sr == result.sample_rate
        assert data.ndim == 2
        # Длина должна совпадать с оригиналом (5 секунд) с минимальной погрешностью
        expected_samples = int(5.0 * sr)
        assert abs(data.shape[0] - expected_samples) < sr // 100  # < 10 мс дрейфа
    # Спектрограммы сгенерированы
    for name in (*STEM_NAMES, "mix"):
        assert result.spectrogram_paths[name].exists()


@demucs_test
def test_pipeline_caches_second_run(synthetic_wav):
    """Повторный вызов на том же файле должен быть cache hit."""
    pytest.importorskip("demucs.apply")
    import shutil
    from src import cache, pipeline

    # Подчищаем кэш для этого файла, чтобы первый вызов был гарантированно miss
    # независимо от того, что наполняли предыдущие тесты в этой сессии.
    key = cache.cache_key(synthetic_wav, "htdemucs")
    cache_dir = cache.cache_path(key)
    if cache_dir.exists():
        shutil.rmtree(cache_dir)

    r1 = pipeline.run(synthetic_wav, model_name="htdemucs", make_zip=False)
    r2 = pipeline.run(synthetic_wav, model_name="htdemucs", make_zip=False)
    assert r1.cache_hit is False
    assert r2.cache_hit is True
    assert r2.duration_s < r1.duration_s


def test_zip_dir_excludes_destination(tmp_path):
    """Регрессия: _zip_dir НЕ должен включать выходной zip в свой же архив.

    Целевой zip лежит внутри исходного каталога; включение его в итерацию
    приводит к рекурсивно растущему zip и забивает диск.
    """
    from src.pipeline import _zip_dir
    import zipfile

    (tmp_path / "a.wav").write_bytes(b"hello")
    (tmp_path / ".done").touch()
    sub = tmp_path / "spectrograms"
    sub.mkdir()
    (sub / "mix.png").write_bytes(b"png-bytes")

    zip_path = tmp_path / "stems.zip"
    _zip_dir(tmp_path, zip_path)

    assert zip_path.exists()
    with zipfile.ZipFile(zip_path) as zf:
        names = sorted(zf.namelist())
    assert "a.wav" in names
    assert "spectrograms/mix.png" in names
    assert "stems.zip" not in names
    assert ".done" not in names
    # Sanity: один маленький файл должен давать маленький zip, не GB-масштаб
    assert zip_path.stat().st_size < 100_000

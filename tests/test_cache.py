"""Юнит-тесты для модуля cache."""
from __future__ import annotations

import time
from pathlib import Path

from src import cache
from src.config import settings


def test_sha256_file_stable(tmp_path: Path):
    f = tmp_path / "x.bin"
    f.write_bytes(b"hello world")
    h1 = cache.sha256_file(f)
    h2 = cache.sha256_file(f)
    assert h1 == h2
    assert h1 == "b94d27b9934d3e08a52e52d7da7dabfac484efe37a5380ee9088f7ace2efcde9"


def test_cache_key_includes_model(tmp_path: Path):
    f = tmp_path / "a.wav"
    f.write_bytes(b"\x00" * 100)
    a = cache.cache_key(f, "htdemucs")
    b = cache.cache_key(f, "htdemucs_ft")
    assert a != b
    assert a.endswith("_htdemucs")
    assert b.endswith("_htdemucs_ft")


def test_complete_marker_lifecycle(tmp_path):
    settings.cache_dir.mkdir(parents=True, exist_ok=True)
    d = settings.cache_dir / "fake_key"
    d.mkdir(exist_ok=True)
    assert not cache.is_complete(d)
    cache.mark_complete(d)
    assert cache.is_complete(d)


def test_lru_cleanup_evicts_oldest():
    root = settings.cache_dir
    root.mkdir(parents=True, exist_ok=True)
    # Подчищаем мусор от предыдущих фикстур
    for p in root.iterdir():
        if p.is_dir():
            import shutil
            shutil.rmtree(p)

    a = root / "a"
    b = root / "b"
    a.mkdir()
    b.mkdir()
    (a / "data.bin").write_bytes(b"\x00" * (1024 * 1024))  # 1 МиБ
    time.sleep(0.05)
    (b / "data.bin").write_bytes(b"\x00" * (1024 * 1024))  # 1 МиБ
    # Принудительно делаем mtime у `a` древним
    import os
    old = time.time() - 100
    os.utime(a, (old, old))

    freed = cache.lru_cleanup(max_bytes=1500 * 1024)  # помещается только одна запись
    assert freed > 0
    assert not a.exists()
    assert b.exists()

"""SHA256-кэш результатов разделения по содержимому файла.

Раскладка: <cache_dir>/<sha256>_<model>/{vocals,drums,bass,other}.wav,
                                        spectrograms/*.png, .done
"""
from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

from .config import settings


CHUNK = 1 << 20  # 1 МиБ


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()


def cache_key(file_path: Path, model_name: str) -> str:
    return f"{sha256_file(file_path)}_{model_name}"


def cache_path(key: str) -> Path:
    return settings.cache_dir / key


def is_complete(dir_path: Path) -> bool:
    return dir_path.exists() and (dir_path / ".done").exists()


def mark_complete(dir_path: Path) -> None:
    (dir_path / ".done").touch()


def total_size_bytes(root: Path) -> int:
    return sum(p.stat().st_size for p in root.rglob("*") if p.is_file())


def lru_cleanup(max_bytes: int | None = None) -> int:
    """Удаляет старейшие записи кэша, пока размер не опустится ниже лимита. Возвращает освобождённые байты."""
    max_bytes = max_bytes if max_bytes is not None else int(settings.cache_max_gb * 1024**3)
    root = settings.cache_dir
    if not root.exists():
        return 0
    entries = [p for p in root.iterdir() if p.is_dir()]
    entries.sort(key=lambda p: p.stat().st_mtime)
    freed = 0
    while total_size_bytes(root) > max_bytes and entries:
        victim = entries.pop(0)
        size = total_size_bytes(victim)
        shutil.rmtree(victim, ignore_errors=True)
        freed += size
    return freed

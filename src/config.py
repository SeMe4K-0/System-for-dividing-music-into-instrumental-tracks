"""Централизованные настройки через env vars (pydantic-settings)."""
from __future__ import annotations

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="STEMS_", env_file=".env", extra="ignore")

    model_name: str = "htdemucs"
    allowed_models: tuple[str, ...] = ("htdemucs", "htdemucs_ft")

    device: str = "auto"  # auto | mps | cuda | cpu

    cache_dir: Path = PROJECT_ROOT / "data" / "cache"
    upload_dir: Path = PROJECT_ROOT / "data" / "uploads"
    cache_max_gb: float = 5.0

    max_upload_mb: int = 50
    job_timeout_s: int = 300

    # Порог trim тишины (dB ниже пика); выше = агрессивнее
    silence_top_db: float = 35.0

    # Параметры инференса Demucs
    overlap: float = 0.25
    shifts: int = 1

    log_level: str = "INFO"

    def ensure_dirs(self) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.upload_dir.mkdir(parents=True, exist_ok=True)


settings = Settings()
settings.ensure_dirs()

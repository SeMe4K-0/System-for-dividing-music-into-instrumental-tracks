"""Обёртка над Demucs через низкоуровневый API `demucs.pretrained` + `demucs.apply`.

(В pip-релизе demucs 4.0.1 нет высокоуровневого модуля `demucs.api`,
который существует только на main-ветке GitHub.)
"""
from __future__ import annotations

# MPS fallback должен быть установлен ДО импорта torch где-либо в проекте.
import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

from typing import Dict

import torch
from demucs.apply import apply_model
from demucs.pretrained import get_model

from .config import settings
from .logging_setup import get_logger


log = get_logger(__name__)

# Канонический порядок стемов, в котором мы их отдаём наружу
# (vocals первым — соглашение этого проекта).
STEM_NAMES = ("vocals", "drums", "bass", "other")


def auto_device(preferred: str = "auto") -> str:
    """Выбор лучшего доступного устройства. preferred='auto' пробует mps→cuda→cpu."""
    if preferred != "auto":
        return preferred
    if torch.backends.mps.is_available() and torch.backends.mps.is_built():
        try:
            _ = torch.zeros(1, device="mps") + 1
            return "mps"
        except Exception:
            log.warning("mps_probe_failed")
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


class StemSeparator:
    """Лениво инициализируемый Demucs-сепаратор. Один экземпляр на пару (модель, устройство)."""

    _instances: Dict[tuple[str, str], "StemSeparator"] = {}

    def __init__(self, model_name: str, device: str):
        if model_name not in settings.allowed_models:
            raise ValueError(f"Model '{model_name}' not allowed. Use one of {settings.allowed_models}.")
        self.model_name = model_name
        self.device = device
        log.info("loading_model", extra={"model": model_name, "device": device})
        self._model = get_model(model_name)
        self._model.to(device)
        self._model.eval()
        # Demucs возвращает источники в нативном порядке модели (например, ['drums','bass','other','vocals']);
        # запоминаем его, чтобы корректно сопоставить выход модели с именами стемов.
        self.sources: list[str] = list(self._model.sources)
        missing = [s for s in STEM_NAMES if s not in self.sources]
        if missing:
            raise RuntimeError(f"Model '{model_name}' is missing stems {missing}. Got: {self.sources}")
        log.info("model_loaded", extra={"model": model_name, "device": device})

    @property
    def samplerate(self) -> int:
        return int(self._model.samplerate)

    @property
    def audio_channels(self) -> int:
        return int(self._model.audio_channels)

    def separate_tensor(self, wav: torch.Tensor, sr: int) -> dict[str, torch.Tensor]:
        """Запуск разделения для тензора `wav` формы (channels, samples) с частотой `sr`.

        Возвращает dict[имя_стема -> тензор (channels, samples)] на частоте self.samplerate.
        """
        if sr != self.samplerate:
            import torchaudio.functional as AF
            wav = AF.resample(wav, sr, self.samplerate)

        if wav.dim() == 1:
            wav = wav.unsqueeze(0)
        if wav.shape[0] == 1 and self.audio_channels == 2:
            wav = wav.repeat(2, 1)

        # Стандартная препроцессинг-нормализация Demucs: нормируем по среднему/std,
        # рассчитанным на моно-миксе, чтобы модель видела сигнал с примерно единичной
        # дисперсией. CLI Demucs делает то же самое.
        ref = wav.mean(dim=0)
        mean = float(ref.mean())
        std = float(ref.std()) + 1e-8

        wav_norm = (wav - mean) / std

        with torch.no_grad():
            mix = wav_norm.unsqueeze(0).to(self.device)
            sources = apply_model(
                self._model,
                mix,
                shifts=settings.shifts,
                split=True,                  # включает overlap-add chunking для произвольной длины
                overlap=settings.overlap,
                progress=False,
                device=self.device,
            )

        # apply_model для батча возвращает форму (1, num_sources, channels, samples)
        if sources.dim() == 4:
            sources = sources[0]
        sources = sources * std + mean
        sources = sources.cpu()

        return {name: sources[i] for i, name in enumerate(self.sources)}


def get_separator(model_name: str | None = None, device: str | None = None) -> StemSeparator:
    """Process-wide кэш экземпляров сепаратора; один на пару (модель, устройство)."""
    model_name = model_name or settings.model_name
    device = device or auto_device(settings.device)
    key = (model_name, device)
    inst = StemSeparator._instances.get(key)
    if inst is None:
        inst = StemSeparator(model_name, device)
        StemSeparator._instances[key] = inst
    return inst

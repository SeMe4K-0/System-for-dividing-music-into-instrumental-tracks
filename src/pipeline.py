"""End-to-end оркестровка: cache → load → trim → separate → save WAV + спектрограммы → ZIP."""
from __future__ import annotations

import time
import zipfile
from dataclasses import dataclass
from pathlib import Path

from . import audio_utils, cache
from .config import settings
from .logging_setup import get_logger
from .separator import STEM_NAMES, get_separator
from .visualization import render_spectrogram


log = get_logger(__name__)


@dataclass
class SeparationResult:
    out_dir: Path
    zip_path: Path
    stem_paths: dict[str, Path]
    spectrogram_paths: dict[str, Path]
    cache_hit: bool
    duration_s: float
    device: str
    model: str
    sample_rate: int


def _zip_dir(src_dir: Path, zip_path: Path) -> None:
    """Упаковывает содержимое src_dir в ZIP (стемы в корне, спектрограммы в подкаталоге).

    Пишет в соседний временный файл и атомарно переименовывает в zip_path. Это
    защищает от ловушки «zip включает сам себя в архив» (рекурсивный рост,
    забивающий диск) — поскольку zip_path лежит внутри src_dir.
    """
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = zip_path.with_suffix(zip_path.suffix + ".tmp")
    try:
        with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_STORED) as zf:
            for p in sorted(src_dir.rglob("*")):
                if not p.is_file():
                    continue
                if p.name == ".done":
                    continue
                # Пропускаем zip, который сейчас пишем, И любые предыдущие zip-артефакты.
                if p == zip_path or p == tmp_path or p.suffix == ".zip":
                    continue
                zf.write(p, arcname=p.relative_to(src_dir))
        tmp_path.replace(zip_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def run(
    input_path: Path,
    model_name: str | None = None,
    job_id: str | None = None,
    make_zip: bool = True,
) -> SeparationResult:
    """Запускает полный пайплайн. Идемпотентно: повторные вызовы с тем же входом дают cache hit."""
    model_name = model_name or settings.model_name
    sep = get_separator(model_name=model_name)
    t0 = time.perf_counter()

    file_hash = cache.sha256_file(input_path)
    key = f"{file_hash}_{model_name}"
    out_dir = cache.cache_path(key)
    spec_dir = out_dir / "spectrograms"
    zip_path = out_dir / "stems.zip"

    if cache.is_complete(out_dir) and (not make_zip or zip_path.exists()):
        log.info(
            "cache_hit",
            extra={"job_id": job_id, "file_hash": file_hash, "model": model_name, "cache_hit": True},
        )
        return _build_result(
            out_dir, zip_path, cache_hit=True, duration_s=time.perf_counter() - t0,
            device=sep.device, model=model_name, sample_rate=sep.samplerate,
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    spec_dir.mkdir(parents=True, exist_ok=True)

    log.info(
        "loading_audio",
        extra={"job_id": job_id, "file_hash": file_hash, "model": model_name, "device": sep.device},
    )
    wav, sr = audio_utils.load_audio(input_path)

    # Ресемплируем к частоте модели заранее, чтобы вся арифметика по сэмплам
    # (lead_pad/trail_pad/original_length) велась в одной системе координат.
    # Выходные стемы пишутся в sep.samplerate.
    if sr != sep.samplerate:
        import torchaudio.functional as AF
        wav = AF.resample(wav, sr, sep.samplerate)
        sr = sep.samplerate

    trimmed, lead_pad, trail_pad, original_length = audio_utils.trim_silence(
        wav, sr, top_db=settings.silence_top_db
    )

    log.info(
        "separating",
        extra={"job_id": job_id, "model": model_name, "device": sep.device, "duration_s": trimmed.shape[-1] / sr},
    )
    stems = sep.separate_tensor(trimmed, sr)

    # Восстанавливаем исходную длину и пишем WAV (всё уже в sep.samplerate)
    stem_paths: dict[str, Path] = {}
    for name in STEM_NAMES:
        s = stems[name]
        if s.dim() == 3:  # (1, channels, samples) — на всякий случай
            s = s.squeeze(0)
        restored = audio_utils.restore_length(s.cpu(), lead_pad, trail_pad, original_length)
        out_wav = out_dir / f"{name}.wav"
        audio_utils.save_wav(out_wav, restored, sep.samplerate)
        stem_paths[name] = out_wav

    # Спектрограммы (микс + 4 стема). wav уже в sep.samplerate.
    spectrogram_paths: dict[str, Path] = {}
    mix_png = spec_dir / "mix.png"
    render_spectrogram(wav.numpy(), sr, "mix", mix_png)
    spectrogram_paths["mix"] = mix_png
    for name in STEM_NAMES:
        png = spec_dir / f"{name}.png"
        # Перечитываем сохранённый стем, чтобы спектрограмма соответствовала записанному WAV
        s_wav, s_sr = audio_utils.load_audio(stem_paths[name])
        render_spectrogram(s_wav.numpy(), s_sr, name, png)
        spectrogram_paths[name] = png

    if make_zip:
        _zip_dir(out_dir, zip_path)

    cache.mark_complete(out_dir)
    cache.lru_cleanup()

    duration = time.perf_counter() - t0
    log.info(
        "separation_done",
        extra={
            "job_id": job_id,
            "file_hash": file_hash,
            "model": model_name,
            "device": sep.device,
            "cache_hit": False,
            "duration_s": round(duration, 3),
        },
    )
    return SeparationResult(
        out_dir=out_dir,
        zip_path=zip_path,
        stem_paths=stem_paths,
        spectrogram_paths=spectrogram_paths,
        cache_hit=False,
        duration_s=duration,
        device=sep.device,
        model=model_name,
        sample_rate=sep.samplerate,
    )


def _build_result(out_dir: Path, zip_path: Path, **meta) -> SeparationResult:
    spec_dir = out_dir / "spectrograms"
    return SeparationResult(
        out_dir=out_dir,
        zip_path=zip_path,
        stem_paths={n: out_dir / f"{n}.wav" for n in STEM_NAMES},
        spectrogram_paths={n: spec_dir / f"{n}.png" for n in (*STEM_NAMES, "mix")},
        **meta,
    )

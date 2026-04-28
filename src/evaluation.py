"""Пайплайн оценки качества: разделение на MUSDB18 sample → SDR/SIR/SAR через museval."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

from .config import settings
from .logging_setup import get_logger
from .separator import STEM_NAMES, get_separator


log = get_logger(__name__)


@dataclass
class TrackScore:
    track_name: str
    metrics: dict[str, dict[str, float]]  # стем -> {SDR, SIR, SAR, ISR}


def _stem_to_eval_format(stem_tensor, target_sr: int, model_sr: int) -> np.ndarray:
    """Конвертирует тензор (channels, samples) на model_sr в numpy (samples, channels) на target_sr."""
    import torchaudio.functional as AF
    if model_sr != target_sr:
        stem_tensor = AF.resample(stem_tensor, model_sr, target_sr)
    arr = stem_tensor.detach().cpu().numpy().T.astype(np.float32)  # (samples, channels)
    return arr


def evaluate_subset(n_tracks: int = 5, model_name: str | None = None) -> list[TrackScore]:
    """Оценивает модель на N треках из musdb-sample.

    Требует пакетов `musdb` и `museval`. musdb-sample автоматически скачивается
    при первом вызове (~60 MB).
    """
    import musdb
    import museval

    model_name = model_name or settings.model_name
    sep = get_separator(model_name=model_name)

    log.info("loading_musdb_sample")
    mus = musdb.DB(root=None, subsets="test", is_wav=False, download=True)
    if not mus.tracks:
        raise RuntimeError("MUSDB18 sample loaded but no tracks found.")

    n = min(n_tracks, len(mus.tracks))
    results: list[TrackScore] = []

    for i, track in enumerate(mus.tracks[:n]):
        log.info("evaluating_track", extra={"job_id": str(i), "model": model_name})
        # track.audio: numpy (samples, 2) на track.rate
        # Конвертируем в torch (channels, samples) на частоте модели
        import torch
        wav = torch.from_numpy(track.audio.T.astype(np.float32))
        stems_tensor = sep.separate_tensor(wav, int(track.rate))

        estimates = {
            name: _stem_to_eval_format(stems_tensor[name], int(track.rate), sep.samplerate)
            for name in STEM_NAMES
        }
        # museval требует, чтобы оценки совпадали по длине с референсом — паддим/обрезаем
        ref_len = track.audio.shape[0]
        for name, est in estimates.items():
            if est.shape[0] != ref_len:
                if est.shape[0] > ref_len:
                    estimates[name] = est[:ref_len]
                else:
                    pad = np.zeros((ref_len - est.shape[0], est.shape[1]), dtype=np.float32)
                    estimates[name] = np.concatenate([est, pad], axis=0)

        scores = museval.eval_mus_track(track, estimates)
        track_metrics: dict[str, dict[str, float]] = {}
        df = scores.df
        # df имеет колонки: target, metric, score, time
        for name in STEM_NAMES:
            sub = df[df["target"] == name]
            stem_metrics = {}
            for metric in ("SDR", "SIR", "SAR", "ISR"):
                vals = sub[sub["metric"] == metric]["score"].dropna().to_numpy()
                stem_metrics[metric] = float(np.nanmedian(vals)) if vals.size else float("nan")
            track_metrics[name] = stem_metrics
        results.append(TrackScore(track_name=track.name, metrics=track_metrics))

    return results


def aggregate(results: Iterable[TrackScore]) -> dict[str, dict[str, float]]:
    """Среднее по трекам от per-track медиан. Возвращает {стем: {метрика: значение}}."""
    by_stem: dict[str, dict[str, list[float]]] = {s: {m: [] for m in ("SDR", "SIR", "SAR", "ISR")} for s in STEM_NAMES}
    for r in results:
        for stem, metrics in r.metrics.items():
            for metric, val in metrics.items():
                if not np.isnan(val):
                    by_stem[stem][metric].append(val)
    summary: dict[str, dict[str, float]] = {}
    for stem, metrics in by_stem.items():
        summary[stem] = {m: float(np.mean(v)) if v else float("nan") for m, v in metrics.items()}
    return summary


def write_metrics_json(results: list[TrackScore], out_path: Path, model_name: str) -> dict:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary = aggregate(results)
    payload = {
        "model": model_name,
        "n_tracks": len(results),
        "per_track": [{"track": r.track_name, "metrics": r.metrics} for r in results],
        "summary_mean_of_track_medians": summary,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    return payload


def format_summary_table(summary: dict[str, dict[str, float]]) -> str:
    """Рендерит markdown-таблицу из результата aggregate()."""
    lines = ["| Stem | SDR (dB) | SIR (dB) | SAR (dB) | ISR (dB) |", "|---|---|---|---|---|"]
    for stem in STEM_NAMES:
        m = summary[stem]
        lines.append(
            f"| {stem} | {m['SDR']:.2f} | {m['SIR']:.2f} | {m['SAR']:.2f} | {m['ISR']:.2f} |"
        )
    return "\n".join(lines)


def render_metrics_plot(metrics_payload: dict, out_path: Path) -> None:
    """Рисует сетку 2×2 со столбчатыми диаграммами per-stem SDR/SIR/SAR/ISR из payload metrics.json."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    summary = metrics_payload["summary_mean_of_track_medians"]
    per_track = metrics_payload["per_track"]

    metric_names = ("SDR", "SIR", "SAR", "ISR")
    stem_colors = {"vocals": "#ec4899", "drums": "#f59e0b", "bass": "#10b981", "other": "#3b82f6"}

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), dpi=120)
    fig.suptitle(
        f"htdemucs on MUSDB18-sample (n={metrics_payload.get('n_tracks', len(per_track))} tracks)",
        fontsize=14,
        fontweight="bold",
    )

    for ax, metric in zip(axes.flat, metric_names):
        # Per-track значения каждого стема для strip-plot, плюс бар = среднее от медиан.
        x_positions = list(range(len(STEM_NAMES)))
        means = [summary[s][metric] for s in STEM_NAMES]
        bars = ax.bar(x_positions, means, color=[stem_colors[s] for s in STEM_NAMES], alpha=0.85, edgecolor="white")
        # Per-track точки (scatter)
        for i, stem in enumerate(STEM_NAMES):
            vals = [t["metrics"][stem][metric] for t in per_track if not _isnan(t["metrics"][stem][metric])]
            ax.scatter([i + 0.0] * len(vals), vals, color="#1f2433", s=18, zorder=3, edgecolor="white", linewidth=0.7)
        for bar, val in zip(bars, means):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.2,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="bold",
            )
        ax.set_title(f"{metric} (dB)", fontsize=12)
        ax.set_xticks(x_positions, STEM_NAMES)
        ax.set_ylabel("dB")
        ax.grid(axis="y", linestyle="--", alpha=0.3)
        ax.axhline(0, color="black", linewidth=0.5, alpha=0.5)

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path)
    plt.close(fig)


def _isnan(x) -> bool:
    return x != x  # NaN — единственное значение, не равное самому себе

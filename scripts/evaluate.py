"""CLI: оценка модели на MUSDB18-sample (auto-download) — выдаёт JSON + PNG-график + markdown-таблицу.

Использование:
    python -m scripts.evaluate --n 5 --out reports/metrics.json
"""
from __future__ import annotations

import argparse
from pathlib import Path

from src import evaluation
from src.config import settings


def main() -> int:
    p = argparse.ArgumentParser(description="Evaluate stem separation on MUSDB18 sample")
    p.add_argument("--n", type=int, default=5, help="Number of tracks (max ~7 for sample)")
    p.add_argument("--model", choices=settings.allowed_models, default=settings.model_name)
    p.add_argument("--out", type=Path, default=Path("reports/metrics.json"))
    args = p.parse_args()

    print(f"Running evaluation on {args.n} track(s) with {args.model}...")
    results = evaluation.evaluate_subset(n_tracks=args.n, model_name=args.model)
    payload = evaluation.write_metrics_json(results, args.out, args.model)

    print("\nPer-track median metrics:")
    for r in results:
        print(f"  {r.track_name}")
        for stem, m in r.metrics.items():
            print(f"    {stem:>7}: SDR={m['SDR']:6.2f}  SIR={m['SIR']:6.2f}  SAR={m['SAR']:6.2f}  ISR={m['ISR']:6.2f}")

    summary = payload["summary_mean_of_track_medians"]
    print("\nMean of per-track medians:")
    print(evaluation.format_summary_table(summary))
    plot_path = args.out.with_suffix(".png")
    evaluation.render_metrics_plot(payload, plot_path)
    print(f"\nWrote {args.out}")
    print(f"Wrote {plot_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
